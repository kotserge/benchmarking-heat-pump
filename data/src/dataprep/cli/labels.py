"""``data-labels`` — ingest a hand-downloaded restricted hidden-labels archive.

The held-out test labels are access-restricted on DaRUS, so ``data-fetch`` cannot
stream them; download ``test_labels_hidden.zip`` with an authorized account and
ingest it against the committed sidecar pin ``data/manifests/<step>_labels.yaml``:

    data-labels step=step1 labels.archive=~/Downloads/test_labels_hidden.zip

The verified archive extracts to ``datasets/<family>/raw/<step>/hidden_labels/``,
where the ``test_labeled`` converter split picks it up.
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig

from dataprep import labels, paths
from dataprep.cli import CONFIG_PATH
from dataprep.manifest import read_manifest

log = logging.getLogger(__name__)


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Verify a hand-downloaded hidden-labels archive and extract it into the raw tree.

    Parameters
    ----------
    cfg
        Hydra config; ``step`` selects the step, ``labels.archive`` the archive path.

    Raises
    ------
    ValueError
        If the step is not a heat-pump step or ``labels.archive`` is unset.
    FileNotFoundError
        If the step has no labels manifest or the archive does not exist.
    """
    # Check the family and the required inputs before touching anything
    if str(cfg.step.family) != paths.HEAT_PUMPS_FAMILY:
        raise ValueError(
            f"step {cfg.step.name} is not a heat-pump step — "
            "PDEBench test splits are public and convert labeled already"
        )
    if cfg.labels.archive is None:
        raise ValueError("pass labels.archive=/path/to/test_labels_hidden.zip")

    manifest_path = labels.labels_manifest_path(str(cfg.step.name))
    if not manifest_path.exists():
        raise FileNotFoundError(f"no committed labels pin for {cfg.step.name}: {manifest_path}")

    archive = Path(str(cfg.labels.archive)).expanduser()
    if not archive.is_file():
        raise FileNotFoundError(f"labels archive not found: {archive}")

    # Verify against the pin and extract into the step's raw tree.
    raw_dir = paths.raw_dir(str(cfg.step.family)) / str(cfg.step.name)
    target = labels.ingest_labels(read_manifest(manifest_path), archive, raw_dir)
    log.info("labels ready under %s", target)
