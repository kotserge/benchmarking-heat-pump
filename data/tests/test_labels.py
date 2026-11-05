"""Ingestion of the restricted hidden-labels archive (offline; archives built in tmp).

Covers manifest verification, marker idempotence, and the extraction-layout check.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import numpy as np
import pytest

from dataprep import labels
from dataprep.manifest import Manifest, ManifestFile


def _build_archive(
    tmp_path: Path, *, top: str | None = labels.LABELS_DIRECTORY
) -> tuple[Path, Manifest]:
    """Build a tiny labels archive plus the matching single-entry manifest.

    ``top`` is the members' directory prefix; ``None`` packs them flat at the
    archive root (the step-2 layout).
    """
    archive = tmp_path / "test_labels_hidden.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for i in range(2):
            member = tmp_path / f"Sim_{i}.npz"
            np.savez(member, labels=np.full((4, 3, 3), 10.0))
            bundle.write(member, arcname=f"{top}/Sim_{i}.npz" if top else f"Sim_{i}.npz")
            member.unlink()

    entry = ManifestFile(
        name=archive.name,
        directory="",
        file_id=1,
        size=archive.stat().st_size,
        md5=hashlib.md5(archive.read_bytes()).hexdigest(),
    )
    return archive, Manifest("doi:10/TEST", "https://darus.invalid", "4.0", (entry,))


def test_ingest_verifies_extracts_and_keeps_the_archive(tmp_path: Path) -> None:
    archive, manifest = _build_archive(tmp_path)
    raw = tmp_path / "raw"

    target = labels.ingest_labels(manifest, archive, raw)

    assert target == raw / labels.LABELS_DIRECTORY
    assert sorted(p.name for p in target.glob("Sim_*.npz")) == ["Sim_0.npz", "Sim_1.npz"]
    assert archive.exists()  # the user's hand-downloaded copy is never consumed


def test_ingest_is_idempotent_via_the_marker(tmp_path: Path) -> None:
    archive, manifest = _build_archive(tmp_path)
    raw = tmp_path / "raw"
    labels.ingest_labels(manifest, archive, raw)

    # Corrupting the archive proves the second call short-circuits on the marker.
    archive.write_bytes(b"garbage")
    assert labels.ingest_labels(manifest, archive, raw) == raw / labels.LABELS_DIRECTORY

    # But a deleted extraction is re-done — and now fails against the corruption.
    for path in (raw / labels.LABELS_DIRECTORY).iterdir():
        path.unlink()
    (raw / labels.LABELS_DIRECTORY).rmdir()
    with pytest.raises(ValueError, match="md5"):
        labels.ingest_labels(manifest, archive, raw)


def test_ingest_accepts_flat_members_at_the_archive_root(tmp_path: Path) -> None:
    """Flat ``Sim_*.npz`` members (step 2) land in the same labels directory as step 1's."""
    archive, manifest = _build_archive(tmp_path, top=None)
    raw = tmp_path / "raw"

    target = labels.ingest_labels(manifest, archive, raw)

    assert target == raw / labels.LABELS_DIRECTORY
    assert sorted(p.name for p in target.glob("Sim_*.npz")) == ["Sim_0.npz", "Sim_1.npz"]
    assert not (raw / "Sim_0.npz").exists()  # nothing strays into the raw root


def test_ingest_rejects_a_pin_mismatch_before_extracting(tmp_path: Path) -> None:
    archive, manifest = _build_archive(tmp_path)
    entry = manifest.files[0]
    tampered = Manifest(
        manifest.doi,
        manifest.dataverse_url,
        manifest.version,
        (ManifestFile(entry.name, entry.directory, entry.file_id, entry.size, "0" * 32),),
    )

    with pytest.raises(ValueError, match="manifest pins"):
        labels.ingest_labels(tampered, archive, tmp_path / "raw")
    assert not (tmp_path / "raw" / labels.LABELS_DIRECTORY).exists()


def test_ingest_rejects_an_unexpected_archive_layout(tmp_path: Path) -> None:
    # Members outside hidden_labels/ (and not flat) raise ValueError.
    archive, manifest = _build_archive(tmp_path, top="something_else")

    with pytest.raises(ValueError, match="layout"):
        labels.ingest_labels(manifest, archive, tmp_path / "raw")


def test_ingest_accepts_a_renamed_archive_against_a_single_entry_pin(tmp_path: Path) -> None:
    """A single-entry manifest identifies the archive by MD5, not by its file name."""
    archive, manifest = _build_archive(tmp_path)
    renamed = archive.with_name("step-1-test-labels.zip")
    archive.rename(renamed)

    target = labels.ingest_labels(manifest, renamed, tmp_path / "raw")
    assert sorted(p.name for p in target.glob("Sim_*.npz")) == ["Sim_0.npz", "Sim_1.npz"]


def test_ingest_matches_a_multi_entry_pin_by_name(tmp_path: Path) -> None:
    """A multi-entry manifest matches by basename; an unknown name raises ``KeyError``."""
    archive, manifest = _build_archive(tmp_path)
    entry = manifest.files[0]
    decoy = ManifestFile("decoy.zip", "", 9, 9, "0" * 32)
    widened = Manifest(manifest.doi, manifest.dataverse_url, manifest.version, (entry, decoy))

    labels.ingest_labels(widened, archive, tmp_path / "raw")

    renamed = archive.with_name("other.zip")
    archive.rename(renamed)
    with pytest.raises(KeyError, match="other.zip"):
        labels.ingest_labels(widened, renamed, tmp_path / "raw2")
