"""PDEBench problem sets -> schema HDF5 files.

Converts the wired PDEBench problems (DARUS-2986) into the same
``sciml-data-schema`` artifacts as the heat-pump steps, so the whole ml stack runs
on them unchanged. Two published source layouts cover the wired problems:

- **flat** (Darcy): one file with ``tensor (N, 1, nx, ny)`` solutions, a per-sample
  coefficient field ``nu (N, nx, ny)``, and coordinate vectors;
- **grouped** (shallow water / diffusion-reaction): one HDF5 group per sample with
  ``data (T, nx, ny, C)`` and ``grid/{x,y,t}``.

Splits follow the PDEBench reference loaders' 90/10 convention: flat layouts
take the *first* 10 % of samples as test, grouped layouts the *last* 10 % of sorted
group names. Test labels are public here, so the ``test`` split converts *with*
labels and lands as ``<step>_test_labeled.h5`` — the eval side's labeled-test naming.

No PDEBench code is used; this module reads the published HDF5 layouts directly.

References
----------
.. [1] PDEBench, ``pdebench/models/fno/utils.py`` (reference loaders and their split)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import sciml_data_schema as sds
from sciml_data_schema import provenance as sds_provenance

import dataprep
from dataprep import paths
from dataprep.convert import DEFAULT_COMPRESSION, RunningStats
from dataprep.manifest import Manifest

log = logging.getLogger(__name__)

# Wired problems _______


@dataclass(frozen=True)
class Problem:
    """One wired PDEBench problem: its source file, layout, and field naming.

    Attributes
    ----------
    source_file
        Manifest entry name of the source HDF5 file.
    coefficient_name
        Flat layout only: name of the per-sample coefficient field (source key ``nu``).
    """

    source_file: str
    layout: Literal["flat", "grouped"]
    state_name: str
    state_unit: str
    coefficient_name: str | None = None
    coefficient_unit: str = "dimensionless"


# Step name -> problem spec; a new problem needs a step config, a manifest and an entry here
PROBLEMS: dict[str, Problem] = {
    "pdebench_darcy": Problem(
        source_file="2D_DarcyFlow_beta1.0_Train.hdf5",
        layout="flat",
        state_name="solution",
        state_unit="dimensionless",
        coefficient_name="diffusion_coefficient",
    ),
    "pdebench_swe": Problem(
        source_file="2D_rdb_NA_NA.h5",
        layout="grouped",
        state_name="water_depth",
        state_unit="m",
    ),
}

# Source-layout HDF5 keys, exactly as published.
TENSOR_KEY = "tensor"
COEFFICIENT_KEY = "nu"
X_COORDINATE_KEY = "x-coordinate"
Y_COORDINATE_KEY = "y-coordinate"
GROUP_DATA_KEY = "data"
GRID_X_KEY = "grid/x"
GRID_Y_KEY = "grid/y"
GRID_T_KEY = "grid/t"

# Rank of the per-file solution tensor (N, 1, nx, ny) and the per-group data (T, nx, ny, C).
FLAT_TENSOR_NDIM = 4
GROUP_DATA_NDIM = 4

# Test fraction of the reference split [1]
TEST_FRACTION = 0.1
SPLIT_RULE = (
    "reference 90/10 split: flat layouts take the first 10% of samples as test, "
    "grouped layouts the last 10% of sorted sample groups; both splits keep labels "
    "(public test data)"
)

# Split name -> output file suffix; the test split carries its labels here
SPLITS: dict[str, str] = {"train": "train", "test": "test_labeled"}

# Conversion progress is logged every this many samples (and at the last one).
LOG_EVERY_N_SAMPLES = 100


# Typed HDF5 access helpers _______


def _dataset(node: h5py.File | h5py.Group, key: str) -> h5py.Dataset:
    """Return the dataset at ``key``; raise ``ValueError`` if it is absent or not a dataset."""
    item = node.get(key)
    if not isinstance(item, h5py.Dataset):
        # Malformed source data (missing/renamed key), hence ValueError, not TypeError.
        raise ValueError(f"{node.file.filename}: expected HDF5 dataset at {key!r}")
    return item


def _scalar_attrs(node: h5py.File) -> dict[str, float | str]:
    """Return the file's scalar attributes (e.g. Darcy's ``beta``) as JSON-serializable values."""
    out: dict[str, float | str] = {}
    for key, value in node.attrs.items():
        array = np.asarray(value)
        if array.ndim != 0:
            continue
        out[str(key)] = float(array) if array.dtype.kind in "if" else str(array)
    return out


# Layout readers _______


class _FlatReader:
    """Sample access over the flat layout (``tensor`` + coefficient + coordinates)."""

    def __init__(self, h5: h5py.File, problem: Problem) -> None:
        self._problem = problem
        self._tensor = _dataset(h5, TENSOR_KEY)
        if self._tensor.ndim != FLAT_TENSOR_NDIM or self._tensor.shape[1] != 1:
            raise ValueError(f"{TENSOR_KEY}: shape {self._tensor.shape}, expected (N, 1, nx, ny)")

        # The per-sample coefficient field must exist and match the solution grid.
        if problem.coefficient_name is None:
            raise ValueError(f"flat layout requires a coefficient mapping: {problem}")
        self._coefficient = _dataset(h5, COEFFICIENT_KEY)
        n, _, nx, ny = self._tensor.shape
        if self._coefficient.shape != (n, nx, ny):
            raise ValueError(
                f"{COEFFICIENT_KEY}: shape {self._coefficient.shape}, expected {(n, nx, ny)}"
            )

        self.sample_ids: list[str] = [str(i) for i in range(n)]
        self.x = np.asarray(_dataset(h5, X_COORDINATE_KEY), dtype=np.float64)
        self.y = np.asarray(_dataset(h5, Y_COORDINATE_KEY), dtype=np.float64)
        self.time = np.zeros(1, dtype=np.float64)  # steady problem: one snapshot at t=0
        self.grid = (nx, ny)
        self.test_from_front = True

    def fields(self, n_traj: int) -> list[sds.Field]:
        """Return the streamed schema fields (state + coefficient) for ``n_traj`` samples."""
        nx, ny = self.grid
        problem = self._problem
        assert problem.coefficient_name is not None  # guaranteed in __init__
        return [
            _state_field(problem.state_name, problem.state_unit, (n_traj, 1, nx, ny)),
            _coefficient_field(
                problem.coefficient_name, problem.coefficient_unit, (n_traj, nx, ny)
            ),
        ]

    def sample(self, sample_id: str) -> dict[str, np.ndarray]:
        """Return one sample's state and coefficient arrays as float32, keyed by field name."""
        index = int(sample_id)
        problem = self._problem
        assert problem.coefficient_name is not None
        return {
            problem.state_name: np.asarray(self._tensor[index], dtype=np.float32),
            problem.coefficient_name: np.asarray(self._coefficient[index], dtype=np.float32),
        }


class _GroupedReader:
    """Sample access over the group-per-sample layout (``NNNN/data`` + ``grid``)."""

    def __init__(self, h5: h5py.File, problem: Problem) -> None:
        self._problem = problem
        self._h5 = h5
        self.sample_ids = sorted(str(name) for name in h5 if isinstance(h5.get(name), h5py.Group))
        if not self.sample_ids:
            raise ValueError(f"{h5.filename}: no sample groups found")

        # The first group fixes the shared grid and time axis, checked per sample on read
        first = _dataset(h5, f"{self.sample_ids[0]}/{GROUP_DATA_KEY}")
        if first.ndim != GROUP_DATA_NDIM:
            raise ValueError(f"{GROUP_DATA_KEY}: shape {first.shape}, expected (T, nx, ny, C)")
        if first.shape[3] != 1:
            # Multi-channel states (diffusion-reaction) are not supported.
            raise ValueError(f"{h5.filename}: {first.shape[3]}-channel state unsupported")
        self._data_shape = first.shape

        grid_group = self.sample_ids[0]
        self.x = np.asarray(_dataset(h5, f"{grid_group}/{GRID_X_KEY}"), dtype=np.float64)
        self.y = np.asarray(_dataset(h5, f"{grid_group}/{GRID_Y_KEY}"), dtype=np.float64)
        self.time = np.asarray(_dataset(h5, f"{grid_group}/{GRID_T_KEY}"), dtype=np.float64)
        if len(self.time) != first.shape[0] or np.any(np.diff(self.time) <= 0):
            raise ValueError(f"{h5.filename}: time axis disagrees with the data shape")
        self.grid = (first.shape[1], first.shape[2])
        self.test_from_front = False

    def fields(self, n_traj: int) -> list[sds.Field]:
        """Return the streamed schema field (state) for ``n_traj`` samples."""
        n_steps, nx, ny, _ = self._data_shape
        problem = self._problem
        return [_state_field(problem.state_name, problem.state_unit, (n_traj, n_steps, nx, ny))]

    def sample(self, sample_id: str) -> dict[str, np.ndarray]:
        """Return one sample's state as float32 ``(T, nx, ny)``, keyed by field name.

        Raises ``ValueError`` if its data shape differs from the first sample's.
        """
        data = _dataset(self._h5, f"{sample_id}/{GROUP_DATA_KEY}")
        if data.shape != self._data_shape:
            raise ValueError(
                f"sample {sample_id}: shape {data.shape} disagrees with {self._data_shape}"
            )
        return {self._problem.state_name: np.asarray(data[..., 0], dtype=np.float32)}


type Reader = _FlatReader | _GroupedReader


def _make_reader(h5: h5py.File, problem: Problem) -> Reader:
    if problem.layout == "flat":
        return _FlatReader(h5, problem)
    if problem.layout == "grouped":
        return _GroupedReader(h5, problem)
    raise ValueError(f"unsupported layout: {problem.layout!r}")


# Schema field construction _______


def _state_field(name: str, unit: str, shape: tuple[int, ...]) -> sds.Field:
    return sds.Field(
        name=name,
        data=sds.field_placeholder(shape, np.float32),
        tensor_order=0,
        role="state",
        unit=unit,
        dim_varying=True,
        time_varying=True,
        sample_varying=True,
    )


def _coefficient_field(name: str, unit: str, shape: tuple[int, ...]) -> sds.Field:
    return sds.Field(
        name=name,
        data=sds.field_placeholder(shape, np.float32),
        tensor_order=0,
        role="coefficient",
        unit=unit,
        dim_varying=True,
        time_varying=False,
        sample_varying=True,
    )


# Split selection _______


def split_selection(sample_ids: list[str], split: str, *, test_from_front: bool) -> list[str]:
    """Select the sample ids of one split under the reference 90/10 convention.

    Parameters
    ----------
    sample_ids
        All sample ids in source order.
    split
        ``"train"`` or ``"test"``.
    test_from_front
        Take the test samples from the front (flat layout) instead of the back.

    Returns
    -------
    list[str]
        The split's sample ids.

    Raises
    ------
    ValueError
        If fewer than 10 samples exist or ``split`` is unknown.
    """
    n_test = int(len(sample_ids) * TEST_FRACTION)
    if n_test == 0:
        raise ValueError(f"{len(sample_ids)} samples are too few for the 90/10 split")

    if split == "train":
        return sample_ids[n_test:] if test_from_front else sample_ids[:-n_test]
    if split == "test":
        return sample_ids[:n_test] if test_from_front else sample_ids[-n_test:]
    raise ValueError(f"unsupported split: {split!r} (known: {sorted(SPLITS)})")


# Conversion pass _______


def _provenance(
    manifest: Manifest, problem_step: str, variant: dict[str, float | str], selected: list[str]
) -> dict[str, str]:
    entry = manifest.file_named(PROBLEMS[problem_step].source_file)
    return {
        "source_doi": manifest.doi,
        "source_dataset_version": manifest.version,
        "source_files": json.dumps({entry.name: entry.md5}),
        "pdebench_problem": problem_step,
        "pdebench_variant": json.dumps(variant),
        "split_rule": SPLIT_RULE,
        "source_samples": json.dumps(
            {"first": selected[0], "last": selected[-1], "count": len(selected)}
        ),
        "converter": f"dataprep {dataprep.__version__}",
        "converter_git_revision": sds_provenance.git_revision(__file__),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def _convert_split(
    reader: Reader,
    *,
    selected: list[str],
    out_path: Path,
    dataset_name: str,
    provenance: dict[str, str],
    compression: sds.Compression | str | None,
) -> Path:
    """Stream one split's samples into a schema file, one sample in memory at a time."""
    # Describe the dataset with placeholder fields for the streamed samples
    fields = reader.fields(len(selected))
    dataset = sds.Dataset(
        dataset_name=dataset_name,
        representation="grid",
        grid_type="cartesian",
        n_spatial_dims=2,
        n_trajectories=len(selected),
        spatial_dims=["x", "y"],
        dimensions=[
            sds.Dimension("x", reader.x),
            sds.Dimension("y", reader.y),
            sds.Dimension("time", reader.time),
        ],
        fields=fields,
        provenance=provenance,
    )

    # One pass: stream every field, accumulate stats (min/max too), attach them before close
    field_names = [field.name for field in fields]
    accumulators = {name: RunningStats() for name in field_names}

    paths.ensure_dir(out_path.parent)
    with sds.DatasetWriter(
        dataset, out_path, streamed=field_names, compression=compression
    ) as writer:
        for trajectory, sample_id in enumerate(selected):
            arrays = reader.sample(sample_id)
            for name, values in arrays.items():
                if not np.isfinite(values).all():
                    raise ValueError(f"sample {sample_id}: non-finite values in {name}")
                writer.append(name, trajectory, values)
                accumulators[name].update(values)
            if (trajectory + 1) % LOG_EVERY_N_SAMPLES == 0 or trajectory + 1 == len(selected):
                log.info("%s: converted %d/%d", dataset_name, trajectory + 1, len(selected))

        for name, stats in accumulators.items():
            writer.update_normalization(name, stats.normalization(None))

    log.info("%s: wrote %s (%d samples)", dataset_name, out_path, len(selected))
    return out_path


def convert_problem(
    *,
    step: str,
    manifest: Manifest,
    raw_dir: Path,
    out_dir: Path,
    splits: tuple[str, ...] = ("train", "test"),
    limit: int | None = None,
    compression: sds.Compression | str | None = DEFAULT_COMPRESSION,
) -> list[Path]:
    """Convert one PDEBench problem's splits into files under ``out_dir``.

    Mirrors :func:`dataprep.convert.convert_step`'s surface; the ``test`` split is
    labeled and lands as ``<step>_test_labeled.h5``.

    Returns
    -------
    list[Path]
        The written files, in ``splits`` order.

    Raises
    ------
    ValueError
        If ``step`` or a split is unknown, or the source data are malformed.
    FileNotFoundError
        If the source file has not been fetched.
    """
    if step not in PROBLEMS:
        raise ValueError(f"unknown PDEBench problem: {step!r} (known: {sorted(PROBLEMS)})")
    problem = PROBLEMS[step]

    # Locate the fetched source file
    entry = manifest.file_named(problem.source_file)
    source_path = raw_dir / entry.path
    if not source_path.exists():
        raise FileNotFoundError(f"{source_path} not fetched — run data-fetch step={step} first")

    # Convert each requested split from one open source file
    outputs: list[Path] = []
    with h5py.File(source_path, "r") as h5:
        reader = _make_reader(h5, problem)
        variant = _scalar_attrs(h5)

        for split in splits:
            if split not in SPLITS:
                raise ValueError(f"unsupported split: {split!r} (known: {sorted(SPLITS)})")
            selected = split_selection(
                reader.sample_ids, split, test_from_front=reader.test_from_front
            )
            if limit is not None:
                selected = selected[:limit]

            suffix = SPLITS[split]
            outputs.append(
                _convert_split(
                    reader,
                    selected=selected,
                    out_path=out_dir / f"{step}_{suffix}.h5",
                    dataset_name=f"{step}_{suffix}",
                    provenance=_provenance(manifest, step, variant, selected),
                    compression=compression,
                )
            )
    return outputs
