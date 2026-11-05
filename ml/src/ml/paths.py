"""Canonical repository paths, independent of the process working directory.

Hydra runs change the cwd per invocation, so run outputs and dataset locations are
anchored on paths derived from this file's location instead.
"""

from __future__ import annotations

from pathlib import Path

# ml/src/ml/paths.py -> ml (package) -> src -> ml (project) -> <repo root>
ML_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[3]


def resolve_data_path(path: str | Path) -> Path:
    """Return ``path`` if absolute, else ``path`` resolved against the repository root."""
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path
