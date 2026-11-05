"""Ingestion of the restricted hidden test labels (the held-out benchmark labels).

DaRUS publishes ``test_data/test_labels_hidden.zip`` per heat-pump step with
restricted access, so ``data-fetch`` cannot stream it. The archive is downloaded
by hand (browser, or curl with an authorized API token) and ingested here against
the committed sidecar pin ``data/manifests/<step>_labels.yaml`` with the same
verify-then-extract steps as the fetch layer, minus the network.

The labels land in ``<raw step>/hidden_labels/``, not under ``test_data/``:
datapoint discovery rglobs ``Sim_*.npz``, and label files inside ``test_data/``
would collide with the input datapoints by name.
"""

from __future__ import annotations

import hashlib
import logging
import zipfile
from pathlib import Path

from dataprep import fetch, paths
from dataprep.manifest import Manifest

log = logging.getLogger(__name__)

# Labels directory under the raw step tree, read by the `test_labeled` converter split
LABELS_DIRECTORY = "hidden_labels"


def labels_manifest_path(step: str) -> Path:
    """Return the path of a step's labels manifest, ``data/manifests/<step>_labels.yaml``."""
    return paths.MANIFESTS_DIR / f"{step}_labels.yaml"


def ingest_labels(manifest: Manifest, archive: Path, raw_dir: Path) -> Path:
    """Verify a hand-downloaded ``archive`` against its pin and extract it.

    Idempotent via the fetch marker; the source archive is never deleted.

    Parameters
    ----------
    manifest
        The step's labels manifest. A single-entry manifest matches ``archive``
        regardless of its file name; otherwise the entry is looked up by name.
    archive
        The downloaded ``test_labels_hidden.zip``.
    raw_dir
        The step's raw tree.

    Returns
    -------
    Path
        The extracted labels directory ``raw_dir / LABELS_DIRECTORY``.

    Raises
    ------
    KeyError
        If a multi-entry manifest has no entry named like ``archive``.
    ValueError
        If size or MD5 differ from the manifest, or the archive layout is neither
        ``hidden_labels/Sim_*.npz`` nor flat ``Sim_*.npz``.
    """
    # Pick the pinned entry (downloads are often renamed; the MD5 check rejects a wrong file)
    entry = manifest.files[0] if len(manifest.files) == 1 else manifest.file_named(archive.name)
    labels_dir = raw_dir / LABELS_DIRECTORY

    # Skip work verified at this exact MD5, while the extracted directory still exists
    marker = raw_dir / fetch.MARKER_DIR / f"{entry.name}.md5"
    if marker.exists() and marker.read_text().strip() == entry.md5 and labels_dir.is_dir():
        log.info("%s: already ingested, skipping", entry.name)
        return labels_dir

    # Verify size and MD5 before anything is extracted
    size = archive.stat().st_size
    digest = hashlib.md5()
    with archive.open("rb") as source:
        while chunk := source.read(fetch.CHUNK_SIZE):
            digest.update(chunk)
    if size != entry.size or digest.hexdigest() != entry.md5:
        raise ValueError(
            f"{archive}: got {size} bytes / md5 {digest.hexdigest()}, "
            f"manifest pins {entry.size} bytes / md5 {entry.md5}"
        )

    # Route both published layouts (hidden_labels/ top level or flat) into the labels directory
    with zipfile.ZipFile(archive) as bundle:
        members = [name for name in bundle.namelist() if not name.endswith("/")]
    if members and all(name.startswith(f"{LABELS_DIRECTORY}/") for name in members):
        target_dir = raw_dir
    elif members and all("/" not in name for name in members):
        target_dir = labels_dir
    else:
        raise ValueError(
            f"{archive}: unexpected member layout — expected {LABELS_DIRECTORY}/Sim_*.npz "
            "or flat Sim_*.npz members; has the published archive changed?"
        )

    # Extract, check the result, and record the marker
    fetch.extract_archive(archive, target_dir, keep_archive=True)
    if not any(labels_dir.glob("Sim_*.npz")):
        raise ValueError(
            f"{archive}: extraction produced no {LABELS_DIRECTORY}/Sim_*.npz — "
            "has the published archive layout changed?"
        )

    paths.ensure_dir(marker.parent)
    marker.write_text(entry.md5 + "\n")
    log.info("%s: ingested %s -> %s", entry.name, archive, labels_dir)
    return labels_dir
