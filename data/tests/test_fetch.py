"""data-fetch mechanics, exercised fully offline against tiny fabricated archives."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from dataprep import fetch
from dataprep.manifest import Manifest, ManifestFile


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)
    return buffer.getvalue()


def _manifest_for(
    payloads: dict[str, tuple[str, bytes]],
) -> tuple[Manifest, fetch.StreamFn, dict[str, int]]:
    """Build a manifest over in-memory payloads plus a counting fake stream function.

    ``payloads`` maps file name -> (directory label, raw bytes); file ids are assigned
    by enumeration and resolved back from the access URL by the fake transport.
    """
    entries = []
    by_id: dict[int, bytes] = {}
    calls: dict[str, int] = {}
    for file_id, (name, (directory, payload)) in enumerate(payloads.items()):
        by_id[file_id] = payload
        entries.append(
            ManifestFile(
                name=name,
                directory=directory,
                file_id=file_id,
                size=len(payload),
                md5=hashlib.md5(payload).hexdigest(),
            )
        )

    def fake_stream(url: str) -> Iterator[bytes]:
        file_id = int(url.rsplit("/", 1)[1])
        calls[url] = calls.get(url, 0) + 1
        yield by_id[file_id]

    manifest = Manifest(
        doi="doi:10/TEST", dataverse_url="https://example.org", version="1", files=tuple(entries)
    )
    return manifest, fake_stream, calls


def test_fetch_extracts_verifies_and_unwraps_nested_general(tmp_path: Path) -> None:
    """Fetch handles the published layout: a nested general.zip, a training zip, a plain PNG."""
    # Build archives mirroring the published layout
    inner = _zip_bytes({"general/dataset_info.yaml": b"nx: 3"})
    outer = _zip_bytes({"general.zip": inner})
    training = _zip_bytes({"Sim_0.npz": b"a", "Sim_1.npz": b"b"})
    manifest, stream_fn, _ = _manifest_for(
        {
            "general.zip": ("", outer),
            "training_inputs_and_labels.zip": ("training_data", training),
            "example.png": ("", b"png-bytes"),
        }
    )

    raw = tmp_path / "raw"
    fetch.fetch_step(manifest, raw, stream_fn=stream_fn)

    assert (raw / "general" / "dataset_info.yaml").read_bytes() == b"nx: 3"
    assert (raw / "training_data" / "Sim_0.npz").read_bytes() == b"a"
    assert (raw / "example.png").read_bytes() == b"png-bytes"
    # Archives are removed after extraction by default; markers record the MD5s.
    assert not (raw / fetch.ARCHIVE_DIR / "general.zip").exists()
    assert (raw / fetch.MARKER_DIR / "general.zip.md5").read_text().strip() == (
        manifest.file_named("general.zip").md5
    )


def test_refetch_skips_verified_entries(tmp_path: Path) -> None:
    manifest, stream_fn, calls = _manifest_for({"general.zip": ("", _zip_bytes({"g/x": b"1"}))})

    raw = tmp_path / "raw"
    fetch.fetch_step(manifest, raw, stream_fn=stream_fn)
    fetch.fetch_step(manifest, raw, stream_fn=stream_fn)

    assert sum(calls.values()) == 1  # the second run never touched the network


def test_md5_mismatch_deletes_download_and_raises(tmp_path: Path) -> None:
    manifest, stream_fn, _ = _manifest_for({"general.zip": ("", _zip_bytes({"g/x": b"1"}))})
    tampered = Manifest(
        doi=manifest.doi,
        dataverse_url=manifest.dataverse_url,
        version=manifest.version,
        files=(
            ManifestFile(
                name="general.zip",
                directory="",
                file_id=0,
                size=manifest.files[0].size,
                md5="0" * 32,
            ),
        ),
    )

    raw = tmp_path / "raw"
    with pytest.raises(ValueError, match="manifest pins"):
        fetch.fetch_step(tampered, raw, stream_fn=stream_fn)
    assert not any((raw / fetch.ARCHIVE_DIR).glob("*")), "failed download must not survive"
    assert not (raw / fetch.MARKER_DIR).exists()


def test_fetch_unwraps_inner_container_zips(tmp_path: Path) -> None:
    # test_inputs.zip nests an inputs.zip whose members sit under an inputs/ folder.
    inner = _zip_bytes({"inputs/Sim_900.npz": b"t"})
    outer = _zip_bytes({"inputs.zip": inner})
    manifest, stream_fn, _ = _manifest_for({"test_inputs.zip": ("test_data", outer)})

    raw = tmp_path / "raw"
    fetch.fetch_step(manifest, raw, stream_fn=stream_fn)

    assert (raw / "test_data" / "inputs" / "Sim_900.npz").read_bytes() == b"t"
    assert not (raw / "test_data" / "inputs.zip").exists()


def test_fetch_rejects_doubly_nested_archives(tmp_path: Path) -> None:
    threefold = _zip_bytes({"a.zip": _zip_bytes({"b.zip": _zip_bytes({"x": b"1"})})})
    manifest, stream_fn, _ = _manifest_for({"deep.zip": ("", threefold)})

    with pytest.raises(ValueError, match="doubly-nested"):
        fetch.fetch_step(manifest, tmp_path / "raw", stream_fn=stream_fn)


def test_full_fetch_selection_filters_and_fails_fast() -> None:
    manifest, _, _ = _manifest_for(
        {
            "general.zip": ("", b"g"),
            "test_inputs.zip": ("test_data", b"t"),
            "training_inputs_and_labels.zip": ("training_data", b"x"),
        }
    )

    everything = fetch.full_fetch_selection(manifest, None, exclude_directory="training_data")
    assert everything == ["general.zip", "test_inputs.zip"]

    filtered = fetch.full_fetch_selection(
        manifest, ["general.zip"], exclude_directory="training_data"
    )
    assert filtered == ["general.zip"]

    with pytest.raises(KeyError, match="no files"):
        fetch.full_fetch_selection(manifest, ["typo.zip"], exclude_directory="training_data")


def test_unknown_file_filter_fails_fast(tmp_path: Path) -> None:
    manifest, stream_fn, _ = _manifest_for({"general.zip": ("", b"x")})
    with pytest.raises(KeyError, match="no files"):
        fetch.fetch_step(manifest, tmp_path, files=["nope.zip"], stream_fn=stream_fn)


def test_keep_archives_retains_staged_zip(tmp_path: Path) -> None:
    manifest, stream_fn, _ = _manifest_for({"general.zip": ("", _zip_bytes({"g/x": b"1"}))})

    raw = tmp_path / "raw"
    fetch.fetch_step(manifest, raw, keep_archives=True, stream_fn=stream_fn)
    assert (raw / fetch.ARCHIVE_DIR / "general.zip").exists()
