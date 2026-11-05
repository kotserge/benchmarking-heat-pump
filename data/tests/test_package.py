"""Smoke test: the package imports and exposes a version."""

from pathlib import Path

import pytest

import dataprep
from dataprep import paths


def test_package_imports() -> None:
    assert isinstance(dataprep.__version__, str) and dataprep.__version__


def test_dataset_family_paths() -> None:
    # The heat-pumps family resolves to datasets/heat-pumps.
    assert (
        paths.datasets_dir(paths.HEAT_PUMPS_FAMILY) == paths.REPO_ROOT / "datasets" / "heat-pumps"
    )
    assert paths.raw_dir(paths.PDEBENCH_FAMILY) == paths.REPO_ROOT / "datasets" / "pdebench" / "raw"

    # An unknown family raises instead of creating a new artifact root.
    with pytest.raises(ValueError, match="unknown dataset family"):
        paths.datasets_dir("heat_pumps")


def test_ensure_dir_creates_and_is_idempotent(tmp_path: Path) -> None:
    target = tmp_path / "datasets" / "pdebench" / "raw"
    assert paths.ensure_dir(target) == target
    assert target.is_dir()
    paths.ensure_dir(target)  # second call is a no-op, not an error


def test_ensure_dir_diagnoses_a_dangling_symlink(tmp_path: Path) -> None:
    """A dangling ``datasets/`` symlink raises ``NotADirectoryError`` naming its target."""
    link = tmp_path / "datasets"
    link.symlink_to(tmp_path / "scratch-that-does-not-exist")

    with pytest.raises(NotADirectoryError, match="symlink to .*scratch-that-does-not-exist"):
        paths.ensure_dir(link / "pdebench" / "raw")


def test_ensure_dir_diagnoses_a_file_in_the_way(tmp_path: Path) -> None:
    blocker = tmp_path / "datasets"
    blocker.write_text("not a directory")

    with pytest.raises(NotADirectoryError, match="exists but is not a directory"):
        paths.ensure_dir(blocker / "pdebench")
