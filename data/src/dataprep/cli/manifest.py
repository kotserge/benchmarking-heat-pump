"""``data-manifest`` — pin a step's DaRUS file listing into a committed manifest.

Run once per step (and again only on a deliberate version bump); the resulting
``data/manifests/<step>.yaml`` is committed and is what ``data-fetch`` verifies
downloads against.
"""

from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig

from dataprep import darus, paths
from dataprep.cli import CONFIG_PATH
from dataprep.manifest import write_manifest

log = logging.getLogger(__name__)


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Write the configured step's DaRUS file listing to ``data/manifests/<step>.yaml``.

    Parameters
    ----------
    cfg
        Hydra config; ``step`` provides the DOI, version and optional file selection.
    """
    # Fetch the live listing of the pinned version
    manifest = darus.fetch_manifest(cfg.dataverse_url, cfg.step.doi, str(cfg.step.version))

    # Restrict multi-problem datasets to the step's own files
    selection = cfg.step.get("manifest")
    if selection is not None:
        directory = selection.get("directory")
        files = selection.get("files")
        manifest = manifest.restricted(
            directory=None if directory is None else str(directory),
            files=None if files is None else [str(name) for name in files],
        )

    # Write the manifest
    target = paths.MANIFESTS_DIR / f"{cfg.step.name}.yaml"
    write_manifest(manifest, target)
    log.info(
        "pinned %s version %s: %d files -> %s",
        manifest.doi,
        manifest.version,
        len(manifest.files),
        target,
    )
