"""The ranged subset flow, end-to-end offline.

A real zip is served through an httpx MockTransport with Range semantics and opened
remotely by stdlib zipfile.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import httpx
import pytest
from conftest import range_transport

from dataprep import httprange, subset
from dataprep.manifest import Manifest, ManifestFile


def _archive_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, payload in members.items():
            bundle.writestr(name, payload)
    return buffer.getvalue()


def _manifest_over(payload: bytes) -> tuple[Manifest, ManifestFile]:
    entry = ManifestFile(
        name="training_inputs_and_labels.zip",
        directory="training_data",
        file_id=1,
        size=len(payload),
        md5="00" * 16,  # subset mode never checks the whole-archive MD5
    )
    manifest = Manifest(
        doi="doi:10/TEST", dataverse_url="https://example.org", version="1", files=(entry,)
    )
    return manifest, entry


def test_select_members_sorts_numerically_and_limits() -> None:
    # Numeric Sim_<i> order; string order would put Sim_10 second.
    names = ["Sim_10.npz", "readme.txt", "sub/Sim_2.npz", "Sim_1.npz"]
    assert subset.select_members(names, 2) == ["Sim_1.npz", "sub/Sim_2.npz"]


def test_select_members_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        subset.select_members(["Sim_0.npz"], 0)
    with pytest.raises(ValueError, match="no Sim_"):
        subset.select_members(["readme.txt"], 3)
    with pytest.raises(ValueError, match="unparseable"):
        subset.select_members(["Sim_x.npz"], 1)


def test_http_range_file_rejects_empty_range_bodies() -> None:
    # A server answering 206 with no body raises instead of looping.
    transport = httpx.MockTransport(lambda request: httpx.Response(206, content=b""))
    with httpx.Client(transport=transport) as client:
        remote = httprange.HttpRangeFile("https://example.org/f", 100, client)
        with pytest.raises(RuntimeError, match="empty range response"):
            remote.read(10)


def test_fetch_subset_extracts_members_via_ranged_reads(tmp_path: Path) -> None:
    payload = _archive_bytes(
        {"Sim_0.npz": b"a" * 3000, "Sim_1.npz": b"b" * 3000, "Sim_2.npz": b"c" * 3000}
    )
    manifest, entry = _manifest_over(payload)

    with httpx.Client(transport=range_transport(payload)) as client:
        subset.fetch_subset(manifest, entry, tmp_path, 2, client=client)

    target = tmp_path / "training_data"
    assert (target / "Sim_0.npz").read_bytes() == b"a" * 3000
    assert (target / "Sim_1.npz").read_bytes() == b"b" * 3000
    assert not (target / "Sim_2.npz").exists()


def test_missing_range_support_maps_to_actionable_error(tmp_path: Path) -> None:
    payload = _archive_bytes({"Sim_0.npz": b"x"})
    manifest, entry = _manifest_over(payload)

    # A server that ignores Range headers answers 200 with the full body.
    full_body_only = httpx.MockTransport(lambda request: httpx.Response(200, content=payload))
    with (
        httpx.Client(transport=full_body_only) as client,
        pytest.raises(RuntimeError, match="full `data-fetch`"),
    ):
        subset.fetch_subset(manifest, entry, tmp_path, 1, client=client)


def test_http_range_file_reads_across_block_boundaries(monkeypatch) -> None:
    """Reads across fetch blocks, from the end, and at EOF return the right bytes."""
    # A payload several fetch blocks long
    payload = bytes(range(256)) * 40
    monkeypatch.setattr(httprange, "MIN_FETCH", 1024)

    # Read across a block boundary, then the tail, then past the end
    with httpx.Client(transport=range_transport(payload)) as client:
        remote = httprange.HttpRangeFile("https://example.org/f", len(payload), client)
        remote.seek(1000)
        assert remote.read(2000) == payload[1000:3000]  # spans two fetched blocks
        remote.seek(-16, io.SEEK_END)
        assert remote.read() == payload[-16:]
        assert remote.read(4) == b""
