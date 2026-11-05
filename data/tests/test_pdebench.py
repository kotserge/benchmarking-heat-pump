"""PDEBench converter: layout readers, reference splits, streaming, provenance."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import sciml_data_schema as sds

from dataprep import pdebench
from dataprep.manifest import Manifest, ManifestFile

# Tiny synthetic sources: 10 samples so the 90/10 split yields exactly one test sample.
N_SAMPLES, N_STEPS, NX, NY = 10, 5, 4, 6

DARCY_STEP = "pdebench_darcy"
SWE_STEP = "pdebench_swe"
DARCY_FILE = pdebench.PROBLEMS[DARCY_STEP].source_file
SWE_FILE = pdebench.PROBLEMS[SWE_STEP].source_file


# Synthetic source files in the two published layouts _______


def _write_flat_darcy(path: Path, *, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tensor = rng.normal(size=(N_SAMPLES, 1, NX, NY)).astype(np.float32)
    coefficient = rng.uniform(1.0, 2.0, size=(N_SAMPLES, NX, NY)).astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f[pdebench.TENSOR_KEY] = tensor
        f[pdebench.COEFFICIENT_KEY] = coefficient
        f[pdebench.X_COORDINATE_KEY] = np.linspace(0.0, 1.0, NX)
        f[pdebench.Y_COORDINATE_KEY] = np.linspace(0.0, 1.0, NY)
        f.attrs["beta"] = 1.0
    return tensor, coefficient


def _write_grouped_swe(path: Path, *, seed: int = 2, channels: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = rng.normal(1.0, 0.1, size=(N_SAMPLES, N_STEPS, NX, NY, channels)).astype(np.float32)

    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for i in range(N_SAMPLES):
            group = f.create_group(f"{i:04d}")
            group[pdebench.GROUP_DATA_KEY] = data[i]
            group[pdebench.GRID_X_KEY] = np.linspace(-2.5, 2.5, NX)
            group[pdebench.GRID_Y_KEY] = np.linspace(-2.5, 2.5, NY)
            group[pdebench.GRID_T_KEY] = np.linspace(0.0, 1.0, N_STEPS)
    return data


def _manifest(step: str) -> Manifest:
    problem = pdebench.PROBLEMS[step]
    directory = "2D/DarcyFlow" if problem.layout == "flat" else "2D/shallow-water"
    return Manifest(
        doi="doi:10.18419/darus-2986",
        dataverse_url="https://example.org",
        version="8.0",
        files=(ManifestFile(problem.source_file, directory, 1, 100, "ab" * 16),),
    )


def _convert(step: str, raw: Path, out: Path, **kwargs) -> list[Path]:
    return pdebench.convert_problem(
        step=step, manifest=_manifest(step), raw_dir=raw, out_dir=out, **kwargs
    )


def _read(path: Path) -> sds.Dataset:
    dataset = sds.read_dataset(path)
    dataset.validate()
    return dataset


# Split convention _______


def test_split_selection_flat_takes_first_tenth_as_test() -> None:
    ids = [str(i) for i in range(N_SAMPLES)]
    assert pdebench.split_selection(ids, "test", test_from_front=True) == ["0"]
    assert pdebench.split_selection(ids, "train", test_from_front=True) == ids[1:]


def test_split_selection_grouped_takes_last_tenth_as_test() -> None:
    ids = [f"{i:04d}" for i in range(N_SAMPLES)]
    assert pdebench.split_selection(ids, "test", test_from_front=False) == ["0009"]
    assert pdebench.split_selection(ids, "train", test_from_front=False) == ids[:-1]


def test_split_selection_fails_fast() -> None:
    with pytest.raises(ValueError, match="too few for the 90/10 split"):
        pdebench.split_selection(["0"], "train", test_from_front=True)
    with pytest.raises(ValueError, match="unsupported split"):
        pdebench.split_selection([str(i) for i in range(10)], "val", test_from_front=True)


# Flat layout end-to-end _______


def test_convert_flat_darcy(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    tensor, coefficient = _write_flat_darcy(raw / "2D/DarcyFlow" / DARCY_FILE)

    outputs = _convert(DARCY_STEP, raw, tmp_path / "out")
    assert [p.name for p in outputs] == [
        "pdebench_darcy_train.h5",
        "pdebench_darcy_test_labeled.h5",
    ]

    # Train: samples 1..9 (first tenth is test), one snapshot at t=0, both roles.
    train = _read(outputs[0])
    assert train.n_trajectories == N_SAMPLES - 1
    np.testing.assert_array_equal(train.coords["time"], [0.0])
    solution = next(f for f in train.fields if f.name == "solution")
    assert (solution.role, solution.data.shape) == ("state", (N_SAMPLES - 1, 1, NX, NY))
    np.testing.assert_array_equal(solution.data[0], tensor[1])
    diffusion = next(f for f in train.fields if f.name == "diffusion_coefficient")
    assert (diffusion.role, diffusion.data.shape) == ("coefficient", (N_SAMPLES - 1, NX, NY))
    np.testing.assert_array_equal(diffusion.data[0], coefficient[1])

    # Computed stats carry min/max (no official stats exist for PDEBench).
    stats = train.normalization["solution"]
    assert stats.min is not None and stats.max is not None
    np.testing.assert_allclose(stats.min, tensor[1:].min())
    np.testing.assert_allclose(stats.max, tensor[1:].max())

    # Test split: labeled, exactly the first sample.
    test = _read(outputs[1])
    assert test.n_trajectories == 1
    test_solution = next(f for f in test.fields if f.name == "solution")
    np.testing.assert_array_equal(test_solution.data[0], tensor[0])

    # Provenance records the pin, the variant, and the split rule.
    assert train.provenance is not None
    assert train.provenance["pdebench_problem"] == DARCY_STEP
    assert '"beta": 1.0' in train.provenance["pdebench_variant"]
    assert "90/10" in train.provenance["split_rule"]


# Grouped layout end-to-end _______


def test_convert_grouped_swe(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    data = _write_grouped_swe(raw / "2D/shallow-water" / SWE_FILE)

    outputs = _convert(SWE_STEP, raw, tmp_path / "out")
    train, test = (_read(p) for p in outputs)

    # Train: groups 0000..0008 (last tenth is test), full time axis preserved.
    assert train.n_trajectories == N_SAMPLES - 1
    np.testing.assert_allclose(train.coords["time"], np.linspace(0.0, 1.0, N_STEPS))
    depth = next(f for f in train.fields if f.name == "water_depth")
    assert (depth.role, depth.data.shape) == ("state", (N_SAMPLES - 1, N_STEPS, NX, NY))
    np.testing.assert_array_equal(depth.data[3], data[3, ..., 0])

    assert test.n_trajectories == 1
    test_depth = next(f for f in test.fields if f.name == "water_depth")
    np.testing.assert_array_equal(test_depth.data[0], data[-1, ..., 0])


# Rejected inputs _______


def test_convert_limit_restricts_samples(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_grouped_swe(raw / "2D/shallow-water" / SWE_FILE)

    outputs = _convert(SWE_STEP, raw, tmp_path / "out", splits=("train",), limit=2)
    assert _read(outputs[0]).n_trajectories == 2


def test_convert_rejects_non_finite(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    source = raw / "2D/DarcyFlow" / DARCY_FILE
    _write_flat_darcy(source)
    with h5py.File(source, "r+") as f:
        tensor = f[pdebench.TENSOR_KEY]
        assert isinstance(tensor, h5py.Dataset)
        tensor[2, 0, 0, 0] = np.nan

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="non-finite"):
        _convert(DARCY_STEP, raw, out, splits=("train",))
    assert not (out / "pdebench_darcy_train.h5").exists()  # no partial file


def test_convert_rejects_multichannel_state(tmp_path: Path) -> None:
    # Diffusion-reaction-shaped data (C=2) is not supported and raises ValueError.
    raw = tmp_path / "raw"
    _write_grouped_swe(raw / "2D/shallow-water" / SWE_FILE, channels=2)

    with pytest.raises(ValueError, match="channel state unsupported"):
        _convert(SWE_STEP, raw, tmp_path / "out")


def test_convert_unknown_problem_and_missing_fetch(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown PDEBench problem"):
        pdebench.convert_problem(
            step="pdebench_cfd",
            manifest=_manifest(SWE_STEP),
            raw_dir=tmp_path,
            out_dir=tmp_path,
        )
    with pytest.raises(FileNotFoundError, match="not fetched"):
        _convert(SWE_STEP, tmp_path / "empty", tmp_path / "out")
