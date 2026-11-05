"""Typed access to a step's ``general/`` metadata files.

Each prepared DaRUS dataset ships datapoint-independent information under ``general/``:
the grid and channel listing (``dataset_info.yaml``), global per-property min/max
statistics (``normalization_info.yaml``), and the pumps' shared operating cycle (two
5-day-resolution ``.npy`` series covering the full ten years). The parsers here
validate everything against :mod:`dataprep.channels`; a mismatch between a file and
the registry raises ``ValueError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from dataprep import channels

# The injection series cover ten years at 5-day resolution, both endpoints included.
INJECTION_SERIES_LENGTH = 731

# File names inside a step's shared-metadata directory (located by resolve_general_dir)
DATASET_INFO_FILE = "dataset_info.yaml"
NORMALIZATION_INFO_FILE = "normalization_info.yaml"
FLOW_SERIES_FILE = "normed_flow_injection_series.npy"
TEMPERATURE_SERIES_FILE = "temperature_injection_series.npy"
GRID_POINTS_FILE = "grid_points.npy"

# Top-level keys of the upstream YAML files (their naming, spaces included).
_KEY_INPUTS = "inputs"
_KEY_LABELS = "labels"
_KEY_SPATIAL = "spatial domain"
_KEY_TIMESTEPS = "timesteps"
_KEY_NORM_INPUTS = "Inputs"
_KEY_NORM_LABELS = "Labels"


@dataclass(frozen=True)
class DatasetInfo:
    """Grid geometry and the evaluated last-year snapshot days of one step."""

    nx: int
    ny: int
    res_x: float
    res_y: float
    eval_snapshot_days: tuple[int, ...]


@dataclass(frozen=True)
class ChannelStats:
    """Global min/max of one quantity across all of a step's datapoints."""

    min: float
    max: float


@dataclass(frozen=True)
class NormalizationInfo:
    """Official normalization statistics, keyed by canonical channel name."""

    inputs: dict[str, ChannelStats]
    temperature: ChannelStats


def resolve_general_dir(raw_dir: Path) -> Path:
    """Locate a fetched step's shared-metadata directory.

    The published ``general.zip`` differs between steps: step 1's carries an
    inner ``general/`` folder, step 2's holds the same files flat at the archive
    root; the fetch unwraps each as published, so both layouts occur on disk.

    Parameters
    ----------
    raw_dir
        The step's raw tree.

    Returns
    -------
    Path
        ``raw_dir / "general"`` or ``raw_dir``, whichever holds ``dataset_info.yaml``.

    Raises
    ------
    FileNotFoundError
        If neither candidate holds ``dataset_info.yaml``.
    """
    for candidate in (raw_dir / "general", raw_dir):
        if (candidate / DATASET_INFO_FILE).is_file():
            return candidate
    raise FileNotFoundError(
        f"no {DATASET_INFO_FILE} under {raw_dir / 'general'} or {raw_dir} — "
        "is the step fetched? (data-fetch)"
    )


def read_dataset_info(path: Path) -> DatasetInfo:
    """Parse ``dataset_info.yaml`` into grid facts and evaluated snapshot days.

    Raises ``ValueError`` if the input or label listing differs from
    :mod:`dataprep.channels` (order included).
    """
    raw = yaml.safe_load(path.read_text())

    # The upstream channel listing must match the registry exactly, order included
    expected = [channel.label for channel in channels.INPUT_CHANNELS]
    if raw[_KEY_INPUTS] != expected:
        raise ValueError(
            f"{path}: input channels {raw[_KEY_INPUTS]} do not match the registry {expected}"
        )
    if raw[_KEY_LABELS] != [channels.TEMPERATURE.label]:
        raise ValueError(
            f"{path}: labels {raw[_KEY_LABELS]} do not match [{channels.TEMPERATURE.label!r}]"
        )

    spatial = raw[_KEY_SPATIAL]
    return DatasetInfo(
        nx=int(spatial["nx"]),
        ny=int(spatial["ny"]),
        res_x=float(spatial["res_x"]),
        res_y=float(spatial["res_y"]),
        eval_snapshot_days=tuple(int(day) for day in raw[_KEY_TIMESTEPS]),
    )


def read_normalization_info(path: Path) -> NormalizationInfo:
    """Parse ``normalization_info.yaml`` into per-channel min/max statistics.

    Raises
    ------
    KeyError
        If an input label is not in the registry.
    ValueError
        If a file ``index`` disagrees with the registry or an input channel is missing.
    """
    raw = yaml.safe_load(path.read_text())

    # Resolve each entry through the registry; the file's own `index` must agree.
    inputs: dict[str, ChannelStats] = {}
    for label, entry in raw[_KEY_NORM_INPUTS].items():
        channel = channels.by_label(label)
        if int(entry["index"]) != channel.index:
            raise ValueError(
                f"{path}: {label!r} has index {entry['index']}, registry says {channel.index}"
            )
        inputs[channel.name] = ChannelStats(min=float(entry["min"]), max=float(entry["max"]))

    missing = {channel.name for channel in channels.INPUT_CHANNELS} - set(inputs)
    if missing:
        raise ValueError(f"{path}: missing statistics for input channels {sorted(missing)}")

    # The single label entry (temperature) sits at index 0 of the labels array.
    temperature_entry = raw[_KEY_NORM_LABELS][channels.TEMPERATURE.label]
    if int(temperature_entry["index"]) != channels.TEMPERATURE.index:
        raise ValueError(f"{path}: unexpected label index {temperature_entry['index']}")
    temperature = ChannelStats(
        min=float(temperature_entry["min"]), max=float(temperature_entry["max"])
    )

    return NormalizationInfo(inputs=inputs, temperature=temperature)


def load_injection_series(path: Path) -> np.ndarray:
    """Load one injection series as float32.

    Raises ``ValueError`` unless the series is 1-d of length
    ``INJECTION_SERIES_LENGTH`` and finite.
    """
    series = np.load(path)

    if series.ndim != 1 or series.shape[0] != INJECTION_SERIES_LENGTH:
        raise ValueError(
            f"{path}: expected injection series of shape ({INJECTION_SERIES_LENGTH},), "
            f"got {series.shape}"
        )
    if not np.isfinite(series).all():
        raise ValueError(f"{path}: injection series contains non-finite values")

    return series.astype(np.float32)
