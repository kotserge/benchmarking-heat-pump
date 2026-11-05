"""Manifest-verified download and extraction of a step's raw files.

Every file goes through the same staged path: stream into a staging area, verify
size and MD5 against the committed manifest (not against live metadata), extract
archives into the raw tree, and record a marker so re-runs skip verified work. A
failed verification deletes the download and raises ``ValueError``; unverified files
never reach the raw tree.
"""

from __future__ import annotations

import hashlib
import logging
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import httpx

from dataprep import darus, paths
from dataprep.manifest import Manifest, ManifestFile

log = logging.getLogger(__name__)

CHUNK_SIZE = 1 << 20

# Raw-tree bookkeeping: staged downloads (ARCHIVE_DIR) and verified-MD5 markers (MARKER_DIR)
ARCHIVE_DIR = ".archives"
MARKER_DIR = ".fetched"

# Directory label that marks the (large, subset-able) training archives.
TRAINING_DIRECTORY = "training_data"

type StreamFn = Callable[[str], Iterator[bytes]]


def stream_url(url: str) -> Iterator[bytes]:
    """Stream a URL's bytes in ``CHUNK_SIZE`` chunks (the default ``StreamFn``)."""
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response:
        response.raise_for_status()
        yield from response.iter_bytes(CHUNK_SIZE)


def fetch_step(
    manifest: Manifest,
    raw_dir: Path,
    *,
    files: Iterable[str] | None = None,
    keep_archives: bool = False,
    stream_fn: StreamFn = stream_url,
) -> None:
    """Download, verify, and extract the manifest's files into ``raw_dir``.

    ``files`` restricts the run to the named entries. Already-verified entries are
    skipped via their marker.

    Raises
    ------
    KeyError
        If ``files`` names an entry the manifest lacks.
    ValueError
        If a download's size or MD5 differs from the manifest.
    """
    selected = list(manifest.files)
    if files is not None:
        wanted = set(files)
        unknown = wanted - {entry.name for entry in manifest.files}
        if unknown:
            raise KeyError(f"manifest {manifest.doi} has no files {sorted(unknown)}")
        selected = [entry for entry in selected if entry.name in wanted]

    for entry in selected:
        _fetch_entry(manifest, entry, raw_dir, keep_archives=keep_archives, stream_fn=stream_fn)


def _fetch_entry(
    manifest: Manifest,
    entry: ManifestFile,
    raw_dir: Path,
    *,
    keep_archives: bool,
    stream_fn: StreamFn,
) -> None:
    # Skip work that a previous run already verified at this exact MD5.
    marker = raw_dir / MARKER_DIR / f"{entry.name}.md5"
    if marker.exists() and marker.read_text().strip() == entry.md5:
        log.info("%s: already fetched, skipping", entry.name)
        return

    # Stage the verified download, then extract (zips) or move (plain files) it into place
    staged = _download(manifest, entry, raw_dir / ARCHIVE_DIR, stream_fn)
    target_dir = raw_dir / entry.directory if entry.directory else raw_dir
    if staged.suffix == ".zip":
        extract_archive(staged, target_dir, keep_archive=keep_archives)
    else:
        paths.ensure_dir(target_dir)
        staged.replace(target_dir / entry.name)

    # Record the verified MD5
    paths.ensure_dir(marker.parent)
    marker.write_text(entry.md5 + "\n")
    log.info("%s: fetched and verified", entry.name)


def _download(
    manifest: Manifest, entry: ManifestFile, staging_dir: Path, stream_fn: StreamFn
) -> Path:
    """Stream one file into the staging area, verifying size and MD5 on the fly."""
    url = darus.access_url(manifest.dataverse_url, entry.file_id)
    paths.ensure_dir(staging_dir)
    target = staging_dir / entry.name
    partial = target.with_suffix(target.suffix + ".part")

    digest = hashlib.md5()
    size = 0
    log.info("%s: downloading %d bytes", entry.name, entry.size)
    with partial.open("wb") as sink:
        for chunk in stream_fn(url):
            sink.write(chunk)
            digest.update(chunk)
            size += len(chunk)

    # Verify against the manifest; a mismatch removes the download
    if size != entry.size or digest.hexdigest() != entry.md5:
        partial.unlink()
        raise ValueError(
            f"{entry.name}: got {size} bytes / md5 {digest.hexdigest()}, "
            f"manifest pins {entry.size} bytes / md5 {entry.md5}"
        )

    partial.replace(target)
    return target


def extract_archive(archive: Path, target_dir: Path, *, keep_archive: bool) -> None:
    """Extract a verified archive, unwrapping one level of inner container zips.

    Also used by the labels ingest (:mod:`dataprep.labels`) for archives that arrive
    outside the download path.

    The published archives wrap their payload in a second zip (general.zip nests a
    general.zip, test_inputs.zip nests an inputs.zip); exactly one level is unwrapped.
    Sim_*.npz files are zip containers themselves and stay packed.

    Parameters
    ----------
    archive
        The verified zip archive.
    target_dir
        Extraction directory (created if missing).
    keep_archive
        Keep ``archive`` after extraction instead of deleting it.

    Raises
    ------
    ValueError
        If an inner zip contains further root-level zips.
    """
    paths.ensure_dir(target_dir)
    inner_zips = _extract_zip(archive, target_dir)
    if not keep_archive:
        archive.unlink()

    for name in inner_zips:
        inner = target_dir / name
        deeper = _extract_zip(inner, target_dir)
        if deeper:
            raise ValueError(f"{inner}: unexpected doubly-nested archives {deeper}")
        inner.unlink()


def _extract_zip(archive: Path, target_dir: Path) -> list[str]:
    """Extract ``archive``; return the root-level ``*.zip`` members it produced."""
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.namelist()
        bundle.extractall(target_dir)
    return [name for name in members if "/" not in name and name.endswith(".zip")]


def full_fetch_selection(
    manifest: Manifest, files: Iterable[str] | None, *, exclude_directory: str
) -> list[str]:
    """List the entries subset mode fetches in full.

    Parameters
    ----------
    manifest
        The step manifest.
    files
        Optional filter of entry names; ``None`` keeps all.
    exclude_directory
        Directory label whose entries are excluded (the training archives).

    Returns
    -------
    list[str]
        Names of every entry outside ``exclude_directory`` that passes ``files``.

    Raises
    ------
    KeyError
        If ``files`` names an entry the manifest lacks.
    """
    known = {entry.name for entry in manifest.files}
    if files is not None:
        unknown = set(files) - known
        if unknown:
            raise KeyError(f"manifest {manifest.doi} has no files {sorted(unknown)}")

    return [
        entry.name
        for entry in manifest.files
        if entry.directory != exclude_directory and (files is None or entry.name in files)
    ]
