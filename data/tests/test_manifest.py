"""Manifest roundtrip, listing parsing, and the committed pins themselves."""

import json
from pathlib import Path

import pytest

from dataprep import darus, paths
from dataprep.manifest import Manifest, ManifestFile, read_manifest, write_manifest

FIXTURES = Path(__file__).parent / "fixtures"

# Known values of the Step-1 pin (DaRUS-5806 general.zip).
STEP1_DOI = "doi:10.18419/DARUS-5806"
STEP1_GENERAL_ID = 548414
STEP1_GENERAL_MD5 = "ed980d99361de108a02b7bf4fa6eefa2"


def _listing() -> list[dict]:
    return json.loads((FIXTURES / "step1_files_listing.json").read_text())


def test_manifest_roundtrip(tmp_path: Path) -> None:
    original = Manifest(
        doi="doi:10/EXAMPLE",
        dataverse_url="https://example.org",
        version="3",
        files=(ManifestFile("a.zip", "", 1, 10, "00"), ManifestFile("b.zip", "sub", 2, 20, "ff")),
    )

    path = tmp_path / "m.yaml"
    write_manifest(original, path)
    assert read_manifest(path) == original


def test_file_named_fails_fast() -> None:
    manifest = Manifest("doi:10/X", "https://example.org", "1", ())
    with pytest.raises(KeyError, match="no file named"):
        manifest.file_named("missing.zip")


# A multi-directory manifest, PDEBench-shaped: one DOI, several problem directories.
MULTI = Manifest(
    doi="doi:10/MULTI",
    dataverse_url="https://example.org",
    version="8.0",
    files=(
        ManifestFile("darcy_b1.hdf5", "2D/DarcyFlow", 1, 10, "aa"),
        ManifestFile("darcy_b10.hdf5", "2D/DarcyFlow", 2, 10, "bb"),
        ManifestFile("rdb.h5", "2D/shallow-water", 3, 10, "cc"),
        ManifestFile("nested.h5", "2D/CFD/Train", 4, 10, "dd"),
        ManifestFile("readme.md", "", 5, 10, "ee"),
    ),
)


def test_restricted_by_directory_includes_nested() -> None:
    # The label itself and anything below it — but not sibling prefixes.
    assert [e.name for e in MULTI.restricted(directory="2D/CFD").files] == ["nested.h5"]
    assert [e.name for e in MULTI.restricted(directory="2D/DarcyFlow").files] == [
        "darcy_b1.hdf5",
        "darcy_b10.hdf5",
    ]


def test_restricted_by_files_is_exact_and_raises_on_missing() -> None:
    one = MULTI.restricted(directory="2D/DarcyFlow", files=["darcy_b1.hdf5"])
    assert [e.name for e in one.files] == ["darcy_b1.hdf5"]
    assert (one.doi, one.version) == (MULTI.doi, MULTI.version)

    # A requested name outside the directory restriction (or missing entirely) fails.
    with pytest.raises(KeyError, match="rdb.h5"):
        MULTI.restricted(directory="2D/DarcyFlow", files=["rdb.h5"])


def test_restricted_empty_result_fails() -> None:
    with pytest.raises(ValueError, match="matched no files"):
        MULTI.restricted(directory="3D/Nothing")


def test_files_from_listing_parses_real_step1_response() -> None:
    manifest = darus.files_from_listing(
        _listing(), doi=STEP1_DOI, dataverse_url="https://darus.uni-stuttgart.de", version="3"
    )

    assert len(manifest.files) == 5
    general = manifest.file_named("general.zip")
    assert (general.file_id, general.md5) == (STEP1_GENERAL_ID, STEP1_GENERAL_MD5)

    # Directory labels become relative paths.
    training = manifest.file_named("training_inputs_and_labels.zip")
    assert training.path == Path("training_data") / "training_inputs_and_labels.zip"
    assert training.size > 40_000_000_000


def test_fetch_manifest_via_mocked_dataverse() -> None:
    # The Dataverse REST call, served offline by a MockTransport.
    import httpx

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.params["persistentId"] == STEP1_DOI
        assert "/versions/3/files" in request.url.path
        return httpx.Response(200, json={"status": "OK", "data": _listing()})

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        manifest = darus.fetch_manifest(
            "https://darus.uni-stuttgart.de", STEP1_DOI, "3", client=client
        )

    assert manifest.version == "3"
    assert manifest.file_named("general.zip").md5 == STEP1_GENERAL_MD5


def test_fetch_manifest_rejects_error_status() -> None:
    import httpx

    error = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"status": "ERROR", "data": []})
    )
    with (
        httpx.Client(transport=error) as client,
        pytest.raises(ValueError, match="Dataverse answered"),
    ):
        darus.fetch_manifest("https://example.org", STEP1_DOI, "3", client=client)


def test_files_from_listing_rejects_non_md5() -> None:
    tampered = _listing()
    tampered[0]["dataFile"]["checksum"]["type"] = "SHA-1"
    with pytest.raises(ValueError, match="unsupported checksum type"):
        darus.files_from_listing(
            tampered, doi=STEP1_DOI, dataverse_url="https://darus.uni-stuttgart.de", version="3"
        )


def test_committed_manifests_are_readable_and_pinned() -> None:
    # The committed pins are the fetch contract; every step must parse and carry MD5s.
    for step, doi in [
        ("step1", STEP1_DOI),
        ("step2", "doi:10.18419/DARUS-5807"),
        ("step3", "doi:10.18419/DARUS-5808"),
        ("pdebench_darcy", "doi:10.18419/darus-2986"),
        ("pdebench_swe", "doi:10.18419/darus-2986"),
    ]:
        manifest = read_manifest(paths.MANIFESTS_DIR / f"{step}.yaml")
        assert manifest.doi == doi
        assert manifest.version
        assert all(len(entry.md5) == 32 for entry in manifest.files)

    # Spot-check the Step-1 pin against the known values.
    step1 = read_manifest(paths.MANIFESTS_DIR / "step1.yaml")
    assert step1.file_named("general.zip").md5 == STEP1_GENERAL_MD5

    # The PDEBench pins hold only their step's own file
    darcy = read_manifest(paths.MANIFESTS_DIR / "pdebench_darcy.yaml")
    assert [entry.name for entry in darcy.files] == ["2D_DarcyFlow_beta1.0_Train.hdf5"]
    swe = read_manifest(paths.MANIFESTS_DIR / "pdebench_swe.yaml")
    assert [entry.name for entry in swe.files] == ["2D_rdb_NA_NA.h5"]


def test_access_url() -> None:
    url = darus.access_url("https://darus.uni-stuttgart.de", STEP1_GENERAL_ID)
    assert url == f"https://darus.uni-stuttgart.de/api/access/datafile/{STEP1_GENERAL_ID}"
