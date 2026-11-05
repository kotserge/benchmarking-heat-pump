"""``data-fetch`` — download a step's raw files against its committed manifest.

Full mode fetches and verifies everything. ``fetch.subset=n`` is the dev-machine
mode: everything *except* the training archives is fetched fully, and only the
first ``n`` training datapoints are pulled via ranged reads (no fetch marker — a
subset never satisfies a later full fetch).
"""

from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig

from dataprep import paths, subset
from dataprep.cli import CONFIG_PATH
from dataprep.fetch import TRAINING_DIRECTORY, fetch_step, full_fetch_selection
from dataprep.manifest import read_manifest

log = logging.getLogger(__name__)


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Download and verify the configured step's raw files.

    Parameters
    ----------
    cfg
        Hydra config; ``step`` selects the step, ``fetch`` the files, subset size and
        whether to keep archives after extraction.
    """
    # Resolve the step's manifest and raw directory
    manifest = read_manifest(paths.MANIFESTS_DIR / f"{cfg.step.name}.yaml")
    raw_dir = paths.raw_dir(str(cfg.step.family)) / cfg.step.name

    # Full fetch of the requested files (optionally restricted via fetch.files).
    files = list(cfg.fetch.files) if cfg.fetch.files is not None else None
    if cfg.fetch.subset is None:
        fetch_step(manifest, raw_dir, files=files, keep_archives=bool(cfg.fetch.keep_archives))
        return

    # Subset mode: other files fully (per fetch.files), training archives via ranged reads
    training = [entry for entry in manifest.files if entry.directory == TRAINING_DIRECTORY]
    others = full_fetch_selection(manifest, files, exclude_directory=TRAINING_DIRECTORY)
    fetch_step(manifest, raw_dir, files=others, keep_archives=bool(cfg.fetch.keep_archives))
    for entry in training:
        subset.fetch_subset(manifest, entry, raw_dir, int(cfg.fetch.subset))
