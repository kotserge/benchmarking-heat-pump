"""Conversion of a raw step into `sciml-data-schema` HDF5, one datapoint at a time.

The mapping: temperature → `state`; the five static subsurface channels →
`coefficient`; the well flow-rate embedding → `forcing` (`time_varying=False`); the
shared injection series → `forcing` (`time_varying=True, dim_varying=False,
sample_varying=False`), resampled onto the label snapshot days. Everything
sample-varying streams through the schema's :class:`~sciml_data_schema.DatasetWriter`,
so peak memory is one datapoint; mean/std are accumulated during the pass and set on
close, while min/max carry the official statistics. A malformed datapoint (wrong
shape, non-finite values) raises ``ValueError`` and aborts the conversion.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import sciml_data_schema as sds
from sciml_data_schema import provenance as sds_provenance

import dataprep
from dataprep import general, paths
from dataprep.channels import INPUT_CHANNELS, N_INPUT_CHANNELS, TEMPERATURE, Channel
from dataprep.labels import LABELS_DIRECTORY
from dataprep.manifest import Manifest

log = logging.getLogger(__name__)

# Label time axis _______

# Snapshot days within each simulated year, repeated over ten years -> 40 label steps
SNAPSHOT_DAYS_PER_YEAR = (20, 110, 200, 290)
DAYS_PER_YEAR = 365
N_YEARS = 10
N_SNAPSHOTS = len(SNAPSHOT_DAYS_PER_YEAR) * N_YEARS

# Injection series sampling interval [d]; every snapshot day is a multiple of it
INJECTION_SAMPLE_INTERVAL_D = 5

# Snapshots a converted file keeps: the full 40-step trajectory or the evaluated last year
type Snapshots = Literal["all", "last4"]

# Injection forcing fields _______

INJECTION_FLOW_FIELD = "injection_flow_norm"
INJECTION_TEMPERATURE_FIELD = "injection_temperature"

# Default storage filters: gzip level 1 with byte-shuffle.
DEFAULT_COMPRESSION = sds.Compression("gzip", level=1, shuffle=True)

# Provenance note on the Darcy channels' scaling (their unit attribute stays "m/d").
DARCY_UNIT_CAVEAT = (
    "darcy_velocity_x/darcy_velocity_y store -K*grad(h) computed with an index-space "
    "gradient, i.e. the physical Darcy flux [m/d] scaled by the cell size "
    "(res_x, res_y). Values are kept exactly as published."
)


def snapshot_days() -> np.ndarray:
    """Return all 40 label snapshot days over the ten simulated years, ascending."""
    per_year = np.asarray(SNAPSHOT_DAYS_PER_YEAR)
    return np.concatenate([per_year + DAYS_PER_YEAR * year for year in range(N_YEARS)])


def resample_series(series: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Sample the 5-day injection series at the given snapshot days.

    Parameters
    ----------
    series
        Injection series at ``INJECTION_SAMPLE_INTERVAL_D`` resolution, starting at day 0.
    days
        Snapshot days; each must be a multiple of ``INJECTION_SAMPLE_INTERVAL_D``.

    Returns
    -------
    np.ndarray
        ``series`` at ``days`` (exact index lookup, no interpolation).

    Raises
    ------
    ValueError
        If a day is not on the injection grid.
    """
    if np.any(days % INJECTION_SAMPLE_INTERVAL_D):
        raise ValueError(f"snapshot days {days} are not on the 5-day injection grid")
    return series[days // INJECTION_SAMPLE_INTERVAL_D]


# Datapoint discovery and validation _______


def discover_datapoints(directory: Path) -> list[Path]:
    """Find all ``Sim_<i>.npz`` under ``directory`` (recursively), sorted by numeric index.

    Raises
    ------
    FileNotFoundError
        If there are none.
    ValueError
        If two files share a name or a name has no integer index.
    """
    found = list(directory.rglob("Sim_*.npz"))
    if not found:
        raise FileNotFoundError(f"no Sim_*.npz datapoints under {directory}")

    names = [path.name for path in found]
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate datapoint file names under {directory}")

    def index_of(path: Path) -> int:
        try:
            return int(path.stem.split("_")[1])
        except (IndexError, ValueError) as error:
            raise ValueError(f"unparseable datapoint name: {path.name}") from error

    return sorted(found, key=index_of)


def _load_datapoint(
    path: Path, info: general.DatasetInfo, *, with_labels: bool, time_slice: slice
) -> dict[str, np.ndarray]:
    """Load one npz into float32 per-field arrays.

    Raises ``ValueError`` on a wrong inputs/labels shape or non-finite values.
    """
    with np.load(path) as data:
        inputs = np.asarray(data["inputs"])
        labels = np.asarray(data["labels"]) if with_labels else None

    if inputs.shape != (N_INPUT_CHANNELS, info.nx, info.ny):
        raise ValueError(
            f"{path.name}: inputs shape {inputs.shape}, "
            f"expected {(N_INPUT_CHANNELS, info.nx, info.ny)}"
        )
    if not np.isfinite(inputs).all():
        raise ValueError(f"{path.name}: non-finite values in inputs")

    arrays = {ch.name: inputs[ch.index].astype(np.float32) for ch in INPUT_CHANNELS}

    if labels is not None:
        if labels.shape != (N_SNAPSHOTS, info.nx, info.ny):
            raise ValueError(
                f"{path.name}: labels shape {labels.shape}, "
                f"expected {(N_SNAPSHOTS, info.nx, info.ny)}"
            )
        if not np.isfinite(labels).all():
            raise ValueError(f"{path.name}: non-finite values in labels")
        arrays[TEMPERATURE.name] = labels[time_slice].astype(np.float32)

    return arrays


def _load_label_file(path: Path, info: general.DatasetInfo, *, n_snapshots: int) -> np.ndarray:
    """Load one labels-only npz (the hidden test labels) as float32 temperature.

    The labels must have shape ``(n_snapshots, nx, ny)`` and be finite, else
    ``ValueError``.
    """
    with np.load(path) as data:
        labels = np.asarray(data["labels"])

    if labels.shape != (n_snapshots, info.nx, info.ny):
        raise ValueError(
            f"{path.name}: labels shape {labels.shape}, expected {(n_snapshots, info.nx, info.ny)}"
        )
    if not np.isfinite(labels).all():
        raise ValueError(f"{path.name}: non-finite values in labels")
    return labels.astype(np.float32)


def _spatial_coordinates(path: Path, info: general.DatasetInfo) -> tuple[np.ndarray, np.ndarray]:
    """Return the x/y coordinate vectors of the grid.

    Taken from ``grid_points.npy`` when present (must agree with nx/ny/res, else
    ``ValueError``), otherwise synthesized at ``res * index`` with origin 0.
    """
    if not path.exists():
        return info.res_x * np.arange(info.nx), info.res_y * np.arange(info.ny)

    points = np.load(path)
    axes: list[np.ndarray] = []
    for axis, (n, res) in enumerate([(info.nx, info.res_x), (info.ny, info.res_y)]):
        unique = np.unique(points[:, axis])
        spacing = np.diff(unique)
        if unique.size != n or not np.allclose(spacing, res):
            raise ValueError(f"{path}: axis {axis} coordinates disagree with nx/ny/res")
        axes.append(unique)
    return axes[0], axes[1]


# Streaming statistics _______


@dataclass
class RunningStats:
    """Online mean/std/min/max over arbitrarily many array chunks.

    Accumulates in float64. Datasets without official stats (PDEBench) use the
    computed min/max as their normalization range.
    """

    count: int = 0
    total: float = 0.0
    total_sq: float = 0.0
    minimum: float = math.inf
    maximum: float = -math.inf

    def update(self, values: np.ndarray) -> None:
        """Add all elements of ``values`` to the running statistics (empty is a no-op)."""
        chunk = np.asarray(values, dtype=np.float64)
        if chunk.size == 0:
            return
        self.count += chunk.size
        self.total += float(chunk.sum())
        self.total_sq += float(np.square(chunk).sum())
        self.minimum = min(self.minimum, float(chunk.min()))
        self.maximum = max(self.maximum, float(chunk.max()))

    def normalization(self, official: general.ChannelStats | None) -> sds.Normalization:
        """Build the schema normalization entry from the accumulated values.

        Parameters
        ----------
        official
            Published statistics; when given, their min/max replace the computed range.

        Returns
        -------
        sds.Normalization
            Computed mean/std plus the official or computed min/max.

        Raises
        ------
        ValueError
            If no values were accumulated.
        """
        if self.count == 0:
            raise ValueError("no data accumulated")
        mean = self.total / self.count
        variance = max(self.total_sq / self.count - mean**2, 0.0)  # clamp fp cancellation below 0
        range_min = self.minimum if official is None else official.min
        range_max = self.maximum if official is None else official.max
        # np.asarray: the schema stores stats as (0-d) arrays, not numpy scalars.
        return sds.Normalization(
            mean=np.asarray(mean, dtype=np.float32),
            std=np.asarray(np.sqrt(variance), dtype=np.float32),
            min=np.asarray(range_min, dtype=np.float32),
            max=np.asarray(range_max, dtype=np.float32),
        )


# Dataset assembly _______


def _streamed_field(channel: Channel, shape: tuple[int, ...]) -> sds.Field:
    return sds.Field(
        name=channel.name,
        data=sds.field_placeholder(shape, np.float32),
        tensor_order=0,
        role=channel.role,
        unit=channel.unit,
        dim_varying=True,
        time_varying=channel.time_varying,
        sample_varying=True,
    )


def _injection_field(name: str, values: np.ndarray, unit: str) -> sds.Field:
    return sds.Field(
        name=name,
        data=values,
        tensor_order=0,
        role="forcing",
        unit=unit,
        dim_varying=False,
        time_varying=True,
        sample_varying=False,
    )


def _series_normalization(values: np.ndarray) -> sds.Normalization:
    """Compute stats over the *raw* 5-day series, not the resampled field values.

    The loader also normalizes the day-0 value from provenance, which must lie
    inside the stats' range.
    """
    return sds.Normalization(
        mean=np.asarray(values.mean(), dtype=np.float32),
        std=np.asarray(values.std(), dtype=np.float32),
        min=np.asarray(values.min(), dtype=np.float32),
        max=np.asarray(values.max(), dtype=np.float32),
    )


def _provenance(
    base: dict[str, str],
    flow: np.ndarray,
    injection_temperature: np.ndarray,
    datapoints: list[Path],
) -> dict[str, str]:
    return {
        **base,
        "converter": f"dataprep {dataprep.__version__}",
        "converter_git_revision": sds_provenance.git_revision(__file__),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "darcy_unit_caveat": DARCY_UNIT_CAVEAT,
        # The raw 5-day-resolution series, kept losslessly next to the resampled fields.
        "injection_flow_series_raw": json.dumps([float(v) for v in flow]),
        "injection_temperature_series_raw": json.dumps([float(v) for v in injection_temperature]),
        "datapoints": json.dumps([path.name for path in datapoints]),
    }


# Conversion pass _______


def convert_split(
    *,
    raw_dir: Path,
    split_dir: str,
    with_labels: bool,
    out_path: Path,
    dataset_name: str,
    provenance_base: dict[str, str] | None = None,
    limit: int | None = None,
    snapshots: Snapshots = "all",
    compression: sds.Compression | str | None = DEFAULT_COMPRESSION,
    labels_dir: str | None = None,
) -> Path:
    """Convert one split of a raw step into a single schema HDF5 file.

    ``raw_dir`` is the step's raw tree (shared metadata nested under ``general/``
    or flat at the root, per the published zip, plus ``split_dir``);
    ``with_labels`` distinguishes training data from the inputs-only test split.
    ``labels_dir`` sources labels from separate same-named npz files (the ingested
    hidden test labels) instead of the datapoints themselves. ``limit`` converts
    only the first n datapoints; ``snapshots="last4"`` keeps only the evaluated
    final year.

    Returns
    -------
    Path
        ``out_path``.

    Raises
    ------
    ValueError
        If ``labels_dir`` is given without ``with_labels`` or with ``snapshots`` other
        than ``"last4"``, the label files do not match the datapoints one to one, the
        metadata disagree, or a datapoint is malformed.
    FileNotFoundError
        If the shared metadata or the split's datapoints are missing.
    """
    # Separate label files ship only the evaluated final year, so they need snapshots="last4"
    if labels_dir is not None:
        if not with_labels:
            raise ValueError("labels_dir given but with_labels is False")
        if snapshots != "last4":
            raise ValueError(
                "separate label files carry only the evaluated final year — "
                "convert with snapshots='last4'"
            )

    # Step metadata: grid facts, official stats, and the shared injection series
    general_dir = general.resolve_general_dir(raw_dir)
    info = general.read_dataset_info(general_dir / general.DATASET_INFO_FILE)
    official = general.read_normalization_info(general_dir / general.NORMALIZATION_INFO_FILE)
    flow = general.load_injection_series(general_dir / general.FLOW_SERIES_FILE)
    injection_temperature = general.load_injection_series(
        general_dir / general.TEMPERATURE_SERIES_FILE
    )
    x_coords, y_coords = _spatial_coordinates(general_dir / general.GRID_POINTS_FILE, info)

    # The label time axis; the dataset's evaluated snapshot days must be its tail.
    days = snapshot_days()
    if tuple(days[-len(info.eval_snapshot_days) :]) != info.eval_snapshot_days:
        raise ValueError(
            f"dataset_info snapshot days {info.eval_snapshot_days} do not match "
            f"the derived time axis tail {tuple(days[-4:])}"
        )
    if snapshots == "all":
        time_slice = slice(None)
    elif snapshots == "last4":
        time_slice = slice(-4, None)
    else:
        raise ValueError(f"unsupported snapshots selection: {snapshots}")
    days = days[time_slice]

    # The datapoints of this split define the trajectory axis.
    datapoints = discover_datapoints(raw_dir / split_dir)

    # Pair datapoints with same-named label files over the FULL listings, before any limit
    labels_by_name: dict[str, Path] = {}
    if labels_dir is not None:
        labels_by_name = {path.name: path for path in discover_datapoints(raw_dir / labels_dir)}
        input_names = {path.name for path in datapoints}
        if input_names != set(labels_by_name):
            missing = sorted(input_names - set(labels_by_name))
            extra = sorted(set(labels_by_name) - input_names)
            raise ValueError(
                f"{raw_dir / labels_dir} does not match {split_dir}: "
                f"missing labels for {missing or 'none'}, extra labels {extra or 'none'}"
            )

    # Apply the datapoint limit
    if limit is not None:
        datapoints = datapoints[:limit]
    n_traj = len(datapoints)

    # Assemble the dataset: streamed per-datapoint fields plus the shared injection forcing
    streamed_channels = list(INPUT_CHANNELS) + ([TEMPERATURE] if with_labels else [])
    fields = [
        _streamed_field(
            ch,
            (n_traj, len(days), info.nx, info.ny)
            if ch.time_varying
            else (n_traj, info.nx, info.ny),
        )
        for ch in streamed_channels
    ]
    flow_values = resample_series(flow, days)
    temperature_values = resample_series(injection_temperature, days)
    fields += [
        _injection_field(INJECTION_FLOW_FIELD, flow_values, "dimensionless"),
        _injection_field(INJECTION_TEMPERATURE_FIELD, temperature_values, "K"),
    ]

    dataset = sds.Dataset(
        dataset_name=dataset_name,
        representation="grid",
        grid_type="cartesian",
        n_spatial_dims=2,
        n_trajectories=n_traj,
        spatial_dims=["x", "y"],
        dimensions=[
            sds.Dimension("x", x_coords),
            sds.Dimension("y", y_coords),
            sds.Dimension("time", days.astype(np.float64)),
        ],
        fields=fields,
        normalization={
            INJECTION_FLOW_FIELD: _series_normalization(flow),
            INJECTION_TEMPERATURE_FIELD: _series_normalization(injection_temperature),
        },
        provenance=_provenance(provenance_base or {}, flow, injection_temperature, datapoints),
    )

    # One pass: stream every per-datapoint field, accumulate stats, attach them before close
    streamed_names = [ch.name for ch in streamed_channels]
    accumulators = {name: RunningStats() for name in streamed_names}
    official_ranges = {ch.name: official.inputs[ch.name] for ch in INPUT_CHANNELS}
    official_ranges[TEMPERATURE.name] = official.temperature

    paths.ensure_dir(out_path.parent)
    with sds.DatasetWriter(
        dataset, out_path, streamed=streamed_names, compression=compression
    ) as writer:
        for trajectory, path in enumerate(datapoints):
            inline_labels = with_labels and labels_dir is None
            arrays = _load_datapoint(path, info, with_labels=inline_labels, time_slice=time_slice)
            if labels_dir is not None:
                arrays[TEMPERATURE.name] = _load_label_file(
                    labels_by_name[path.name], info, n_snapshots=len(days)
                )
            for name, values in arrays.items():
                writer.append(name, trajectory, values)
                accumulators[name].update(values)
            log.info("%s: converted %d/%d", dataset_name, trajectory + 1, n_traj)

        for name, stats in accumulators.items():
            writer.update_normalization(name, stats.normalization(official_ranges[name]))

    log.info("%s: wrote %s (%d datapoints)", dataset_name, out_path, n_traj)
    return out_path


# Step-level orchestration _______


@dataclass(frozen=True)
class SplitSpec:
    """How one split maps onto the raw tree.

    ``labels_directory`` names a sibling directory of separate labels-only npz files
    (the ingested hidden test labels).
    """

    directory: str
    with_labels: bool
    labels_directory: str | None = None


# Split name -> raw layout; `test_labeled` needs the labels ingested by `data-labels`
SPLITS: dict[str, SplitSpec] = {
    "train": SplitSpec("training_data", with_labels=True),
    "test": SplitSpec("test_data", with_labels=False),
    "test_labeled": SplitSpec("test_data", with_labels=True, labels_directory=LABELS_DIRECTORY),
}


def convert_step(
    *,
    step: str,
    manifest: Manifest,
    raw_dir: Path,
    out_dir: Path,
    splits: tuple[str, ...] = ("train", "test"),
    limit: int | None = None,
    snapshots: Snapshots = "all",
    compression: sds.Compression | str | None = DEFAULT_COMPRESSION,
    labels_manifest: Manifest | None = None,
) -> list[Path]:
    """Convert a raw step's splits into ``<step>_<split>.h5`` files under ``out_dir``.

    The manifest supplies the source pin (DOI, dataset version, archive MD5s) for
    each file's provenance; ``labels_manifest`` is the sidecar pin of the restricted
    labels archive, required by (and only by) the ``test_labeled`` split.

    Returns
    -------
    list[Path]
        The written files, in ``splits`` order.

    Raises
    ------
    ValueError
        If a split is unknown, or ``test_labeled`` is requested without
        ``labels_manifest``; see :func:`convert_split` for per-split errors.
    """
    outputs: list[Path] = []
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f"unsupported split: {split!r} (known: {sorted(SPLITS)})")
        spec = SPLITS[split]

        # Pin the source archives, plus the labels archive and its own version when used
        source_archives = {
            entry.name: entry.md5 for entry in manifest.files if entry.directory == spec.directory
        }
        provenance_base = {
            "source_doi": manifest.doi,
            "source_dataset_version": manifest.version,
        }
        if spec.labels_directory is not None:
            if labels_manifest is None:
                raise ValueError(
                    f"split {split!r} needs the labels manifest "
                    f"(manifests/{step}_labels.yaml) — ingest via data-labels first"
                )
            source_archives |= {entry.name: entry.md5 for entry in labels_manifest.files}
            provenance_base["source_labels_dataset_version"] = labels_manifest.version
        provenance_base["source_archives"] = json.dumps(source_archives)

        outputs.append(
            convert_split(
                raw_dir=raw_dir,
                split_dir=spec.directory,
                with_labels=spec.with_labels,
                out_path=out_dir / f"{step}_{split}.h5",
                dataset_name=f"heat_pumps_{step}_{split}",
                provenance_base=provenance_base,
                limit=limit,
                snapshots=snapshots,
                compression=compression,
                labels_dir=spec.labels_directory,
            )
        )
    return outputs
