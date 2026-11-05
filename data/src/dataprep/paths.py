"""Canonical repository paths, independent of the process working directory.

Hydra runs change the cwd per invocation, so every output location is anchored on the
repository root derived from this file's location instead.
"""

from __future__ import annotations

from pathlib import Path

# data/src/dataprep/paths.py -> dataprep -> src -> data -> <repo root>
REPO_ROOT = Path(__file__).resolve().parents[3]

# Committed download manifests; downloads are verified against them.
MANIFESTS_DIR = REPO_ROOT / "data" / "manifests"

# Known dataset families, each an artifact root under datasets/<family>/
HEAT_PUMPS_FAMILY = "heat-pumps"
PDEBENCH_FAMILY = "pdebench"
FAMILIES = (HEAT_PUMPS_FAMILY, PDEBENCH_FAMILY)


def datasets_dir(family: str) -> Path:
    """Return the artifact root of one dataset family (converted schema files live here).

    Parameters
    ----------
    family
        Dataset family; must be one of ``FAMILIES``.

    Returns
    -------
    Path
        ``<repo root>/datasets/<family>``.

    Raises
    ------
    ValueError
        If ``family`` is not a known family.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown dataset family: {family!r} (known: {FAMILIES})")
    return REPO_ROOT / "datasets" / family


def raw_dir(family: str) -> Path:
    """Return the raw-download root ``datasets/<family>/raw`` of one dataset family."""
    return datasets_dir(family) / "raw"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` and its parents (``mkdir -p``), naming the blocking component.

    A dangling symlink on the way (typically ``datasets/`` linked to a scratch
    filesystem that is not mounted on this node) is not a directory, so
    ``Path.mkdir(exist_ok=True)`` would raise a bare ``FileExistsError`` on it.

    Parameters
    ----------
    path
        Directory to create.

    Returns
    -------
    Path
        ``path``, now an existing directory.

    Raises
    ------
    NotADirectoryError
        If a component of ``path`` is a dangling symlink or an existing non-directory.
    """
    for component in (*reversed(path.parents), path):
        if not component.exists():
            # A dangling symlink exists() as False, yet os.mkdir on it fails with EEXIST
            if component.is_symlink():
                raise NotADirectoryError(
                    f"{component} is a symlink to {str(component.readlink())!r}, which does not "
                    f"exist here — create the target (or repoint the link) before running."
                )
            break
        if not component.is_dir():
            raise NotADirectoryError(f"{component} exists but is not a directory")

    path.mkdir(parents=True, exist_ok=True)
    return path
