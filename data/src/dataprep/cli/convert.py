"""``data-convert`` — turn a fetched raw step into schema HDF5 files.

Reads the step's committed manifest for provenance, converts the requested splits
(``convert.splits=[train]``, ``convert.limit=n``, ``convert.snapshots=last4``), and
writes ``datasets/<family>/<step>_<split>.h5``.
"""

from __future__ import annotations

import logging

import hydra
import sciml_data_schema as sds
from omegaconf import DictConfig

from dataprep import convert, labels, paths, pdebench
from dataprep.cli import CONFIG_PATH
from dataprep.manifest import Manifest, read_manifest

log = logging.getLogger(__name__)


def _compression(cfg: DictConfig) -> sds.Compression | None:
    """Build the storage-filter spec from config; ``compression: null`` yields ``None``."""
    if cfg.convert.compression is None:
        return None
    return sds.Compression(
        name=str(cfg.convert.compression),
        level=None if cfg.convert.compression_level is None else int(cfg.convert.compression_level),
        shuffle=bool(cfg.convert.shuffle),
    )


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Convert the configured step's raw files into schema HDF5 files.

    Parameters
    ----------
    cfg
        Hydra config; ``step`` selects the step, ``convert`` the splits and filters.

    Raises
    ------
    FileNotFoundError
        If a requested ``test_labeled`` split has no labels manifest.
    ValueError
        If the step's family is unknown, or ``convert.snapshots`` is not ``all`` for a
        PDEBench step.
    """
    # Load the step's download manifest
    manifest = read_manifest(paths.MANIFESTS_DIR / f"{cfg.step.name}.yaml")

    # Dispatch to the converter of the step's dataset family
    family = str(cfg.step.family)
    if family == paths.HEAT_PUMPS_FAMILY:
        splits = tuple(str(split) for split in cfg.convert.splits)

        # Load the labels sidecar manifest only when a requested split reads hidden labels
        labels_manifest: Manifest | None = None
        if any(
            convert.SPLITS[split].labels_directory is not None
            for split in splits
            if split in convert.SPLITS
        ):
            sidecar = labels.labels_manifest_path(str(cfg.step.name))
            if not sidecar.exists():
                raise FileNotFoundError(f"no committed labels pin for {cfg.step.name}: {sidecar}")
            labels_manifest = read_manifest(sidecar)

        outputs = convert.convert_step(
            step=str(cfg.step.name),
            manifest=manifest,
            raw_dir=paths.raw_dir(family) / cfg.step.name,
            out_dir=paths.datasets_dir(family),
            splits=splits,
            limit=None if cfg.convert.limit is None else int(cfg.convert.limit),
            snapshots=str(cfg.convert.snapshots),  # type: ignore[arg-type]  # validated in convert_split
            compression=_compression(cfg),
            labels_manifest=labels_manifest,
        )
    elif family == paths.PDEBENCH_FAMILY:
        if str(cfg.convert.snapshots) != "all":
            raise ValueError(
                "convert.snapshots is heat-pump-specific; PDEBench keeps the full axis"
            )
        outputs = pdebench.convert_problem(
            step=str(cfg.step.name),
            manifest=manifest,
            raw_dir=paths.raw_dir(family) / cfg.step.name,
            out_dir=paths.datasets_dir(family),
            splits=tuple(cfg.convert.splits),
            limit=None if cfg.convert.limit is None else int(cfg.convert.limit),
            compression=_compression(cfg),
        )
    else:
        raise ValueError(f"unsupported dataset family: {family!r}")

    # Report the written files
    for path in outputs:
        log.info("wrote %s", path)
