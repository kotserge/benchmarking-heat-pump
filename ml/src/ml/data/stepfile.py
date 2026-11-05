"""Lazy, worker-safe access to one converted benchmark step file.

A `StepFile` loads everything *small* eagerly — root metadata, field roles/flags,
normalization statistics, coordinates, provenance, and the per-snapshot injection
series — and serves the bulk sample-varying fields as indexed HDF5 reads at the
(trajectory, snapshot) chunk granularity the converter wrote. The open handle is
dropped on pickling, so every DataLoader worker reopens its own after fork/spawn.

Canonical group/attribute names come from `sciml_data_schema.schema`; only the lazy
access pattern is implemented here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
from sciml_data_schema import schema as s

# Constants _______

# Converter provenance keys of the raw injection series from day 0 (virtual background values)
RAW_SERIES_KEYS = {
    "injection_flow_norm": "injection_flow_series_raw",
    "injection_temperature": "injection_temperature_series_raw",
}

# Normalization strategies
type Strategy = Literal["minmax", "zscore", "none"]
STRATEGIES: tuple[Strategy, ...] = ("minmax", "zscore", "none")


# HDF5 access helpers _______

# Untyped params erase h5py's loose attribute unions, as in sciml_data_schema.io


def _as_str(value) -> str:
    """Decode a bytes attribute as UTF-8, or stringify any other value."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _as_int(value) -> int:
    """Coerce an attribute to ``int``."""
    return int(value)


def _as_str_list(value) -> list[str]:
    """Coerce a scalar or array attribute to a list of strings."""
    return [_as_str(v) for v in np.atleast_1d(value)]


def _group(node: h5py.File | h5py.Group, name: str) -> h5py.Group:
    """Return member ``name`` of ``node``; raise ``TypeError`` if it is not a group."""
    member = node[name]
    if not isinstance(member, h5py.Group):
        raise TypeError(f"{name!r} is not an HDF5 group")
    return member


def _dataset(node: h5py.Group, name: str) -> h5py.Dataset:
    """Return member ``name`` of ``node``; raise ``TypeError`` if it is not a dataset."""
    member = node[name]
    if not isinstance(member, h5py.Dataset):
        raise TypeError(f"{name!r} is not an HDF5 dataset")
    return member


# Fields and normalization _______


@dataclass(frozen=True)
class FieldInfo:
    """One field's identity and storage facts, read once at open."""

    name: str
    role: str
    unit: str
    dim_varying: bool
    time_varying: bool
    sample_varying: bool
    group: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class FieldStats:
    """Shipped per-field statistics (scalars in this benchmark's files)."""

    mean: float
    std: float
    min: float | None
    max: float | None


class Normalizer:
    """Invertible per-field normalization from the shipped statistics.

    ``minmax`` (the default) reproduces the official baseline's (0,1) scaling from
    the min/max range stats; ``zscore`` uses the converter's accumulated mean/std;
    ``none`` is the identity, for architectures whose published setup feeds raw
    fields (PDEBench's own baselines, DPOT) or normalizes inside the model (AViT's
    reversible instance norm). ``apply``/``invert`` are exact inverses (up to
    float32 rounding) under every strategy.

    Raises
    ------
    ValueError
        On an unknown ``strategy``, a field without min/max stats under ``minmax``,
        or a zero scale.
    """

    def __init__(self, stats: dict[str, FieldStats], strategy: Strategy = "minmax") -> None:
        # Validate the strategy
        if strategy not in STRATEGIES:
            raise ValueError(f"unsupported normalization strategy: {strategy}")
        self._strategy: Strategy = strategy
        self._shift: dict[str, np.float32] = {}
        self._scale: dict[str, np.float32] = {}

        # Precompute per-field affine parameters; `none` registers fields too, so unknown names fail
        for name, field_stats in stats.items():
            if strategy == "none":
                shift, scale = 0.0, 1.0
            elif strategy == "minmax":
                if field_stats.min is None or field_stats.max is None:
                    raise ValueError(f"field {name!r}: no min/max stats for minmax strategy")
                shift, scale = field_stats.min, field_stats.max - field_stats.min
            else:
                shift, scale = field_stats.mean, field_stats.std
            if scale == 0:
                raise ValueError(f"field {name!r}: degenerate scale 0 under {strategy}")
            self._shift[name] = np.float32(shift)
            self._scale[name] = np.float32(scale)

    @property
    def strategy(self) -> Strategy:
        """Return the normalization strategy."""
        return self._strategy

    def apply(self, name: str, values: np.ndarray) -> np.ndarray:
        """Normalize physical ``values`` of field ``name``.

        Raises
        ------
        KeyError
            If ``name`` has no statistics.
        """
        if name not in self._shift:
            raise KeyError(f"no normalization statistics for field {name!r}")
        return (values - self._shift[name]) / self._scale[name]

    def invert(self, name: str, values: np.ndarray) -> np.ndarray:
        """Map normalized ``values`` of field ``name`` back to physical units.

        Raises
        ------
        KeyError
            If ``name`` has no statistics.
        """
        if name not in self._shift:
            raise KeyError(f"no normalization statistics for field {name!r}")
        return values * self._scale[name] + self._shift[name]


# Step file _______


class StepFile:
    """One converted step file: eager metadata, lazy bulk reads."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._handle: h5py.File | None = None

        with h5py.File(self._path, "r") as f:
            # Root metadata, field registry and provenance
            self.dataset_name = _as_str(f.attrs[s.ATTR_DATASET_NAME])
            self.n_trajectories = _as_int(f.attrs[s.ATTR_N_TRAJECTORIES])
            registry = s.registry_from_json(_as_str(f.attrs[s.ATTR_FIELD_REGISTRY]))
            self.provenance: dict[str, str] = (
                json.loads(_as_str(f.attrs[s.ATTR_PROVENANCE]))
                if s.ATTR_PROVENANCE in f.attrs
                else {}
            )

            # Coordinates (x, y, time) — the time vector is the snapshot days.
            dims = _group(f, s.GROUP_DIMENSIONS)
            self.coords = {
                name: np.asarray(dataset[()])
                for name, dataset in dims.items()
                if isinstance(dataset, h5py.Dataset)
            }

            # Field table, in present_fields order, flags from each dataset's attrs.
            self.fields: dict[str, FieldInfo] = {}
            for name in _as_str_list(f.attrs[s.ATTR_PRESENT_FIELDS]):
                spec = registry[name]
                group = s.FIELD_GROUPS[spec.tensor_order]
                dataset = _dataset(_group(f, group), name)
                self.fields[name] = FieldInfo(
                    name=name,
                    role=spec.role,
                    unit=spec.unit,
                    dim_varying=bool(dataset.attrs[s.ATTR_DIM_VARYING]),
                    time_varying=bool(dataset.attrs[s.ATTR_TIME_VARYING]),
                    sample_varying=bool(dataset.attrs[s.ATTR_SAMPLE_VARYING]),
                    group=group,
                    shape=tuple(dataset.shape),
                )

            # Shipped statistics per field.
            self.stats: dict[str, FieldStats] = {}
            norm_group = f.get(s.GROUP_NORMALIZATION)
            if isinstance(norm_group, h5py.Group):
                for name, sub in norm_group.items():
                    assert isinstance(sub, h5py.Group)
                    norm_min = sub.attrs.get(s.ATTR_MIN)
                    norm_max = sub.attrs.get(s.ATTR_MAX)
                    self.stats[str(name)] = FieldStats(
                        mean=float(np.asarray(sub.attrs[s.ATTR_MEAN])),
                        std=float(np.asarray(sub.attrs[s.ATTR_STD])),
                        min=None if norm_min is None else float(np.asarray(norm_min)),
                        max=None if norm_max is None else float(np.asarray(norm_max)),
                    )

            # Small (non-sample-varying) fields are cheap: load them eagerly.
            self._series: dict[str, np.ndarray] = {
                name: np.asarray(_dataset(_group(f, info.group), name)[()])
                for name, info in self.fields.items()
                if not info.sample_varying
            }

    def fields_with_role(self, role: str) -> list[str]:
        """Field names with ``role``, in stored (present_fields) order."""
        return [name for name, info in self.fields.items() if info.role == role]

    @property
    def state_fields(self) -> list[str]:
        """Prediction targets (empty for the inputs-only test split)."""
        return self.fields_with_role("state")

    @property
    def static_input_fields(self) -> list[str]:
        """Per-trajectory static conditioning channels (coefficients + static forcing)."""
        return [
            name
            for name, info in self.fields.items()
            if info.sample_varying and not info.time_varying and info.role != "state"
        ]

    @property
    def series_fields(self) -> list[str]:
        """Shared per-snapshot conditioning series (injection flow / temperature)."""
        return [
            name
            for name, info in self.fields.items()
            if not info.sample_varying and info.time_varying
        ]

    @property
    def snapshot_days(self) -> np.ndarray:
        """Return the stored snapshots' simulation days (the time coordinate)."""
        return self.coords[s.TIME_DIMENSION]

    def series(self, name: str) -> np.ndarray:
        """Return a non-sample-varying field's full (eagerly loaded) array.

        Raises
        ------
        KeyError
            If ``name`` is not a non-sample-varying field.
        """
        if name not in self._series:
            raise KeyError(f"not a shared series field: {name!r}")
        return self._series[name]

    def read(self, name: str, trajectory: int, t: int | None = None) -> np.ndarray:
        """Read one trajectory's slice of a sample-varying field (optionally one snapshot).

        Raises
        ------
        KeyError
            If ``name`` is not a field of the file.
        ValueError
            If the field is not sample-varying, or ``t`` is given for a field without
            a time axis.
        IndexError
            If ``trajectory`` is outside ``[0, n_trajectories)``.
        """
        # Validate the field and the trajectory index
        info = self.fields.get(name)
        if info is None:
            raise KeyError(f"unknown field: {name!r}")
        if not info.sample_varying:
            raise ValueError(f"field {name!r} is not sample-varying; use series()")
        if not 0 <= trajectory < self.n_trajectories:
            raise IndexError(f"trajectory {trajectory} outside [0, {self.n_trajectories})")

        # Read the whole trajectory, or one snapshot of it
        dataset = _dataset(_group(self._file(), info.group), name)
        if t is None:
            return np.asarray(dataset[trajectory])
        if not info.time_varying:
            raise ValueError(f"field {name!r} has no time axis")
        return np.asarray(dataset[trajectory, t])

    def day0_value(self, name: str) -> float:
        """Return a series field's value at day 0, from the raw series in provenance.

        The stored ``(n_steps,)`` fields start at the first snapshot (day 20); the
        virtual background state needs the value at day 0, which the converter
        stores in provenance.

        Raises
        ------
        KeyError
            If ``name`` has no raw series key or the provenance lacks it.
        """
        key = RAW_SERIES_KEYS.get(name)
        if key is None:
            raise KeyError(f"no raw provenance series known for field {name!r}")
        if key not in self.provenance:
            raise KeyError(f"provenance of {self._path.name} lacks {key!r}")
        return float(json.loads(self.provenance[key])[0])

    def normalizer(self, strategy: Strategy = "minmax") -> Normalizer:
        """Build a :class:`Normalizer` from this file's shipped statistics."""
        return Normalizer(self.stats, strategy)

    def _file(self) -> h5py.File:
        """Return the open HDF5 handle, opening it on first use."""
        if self._handle is None:
            self._handle = h5py.File(self._path, "r")
        return self._handle

    def close(self) -> None:
        """Close the HDF5 handle if open; the next read reopens it."""
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __getstate__(self) -> dict[str, Any]:
        """Return the pickle state with the HDF5 handle dropped.

        Each DataLoader worker reopens its own handle on first read.
        """
        state = dict(self.__dict__)
        state["_handle"] = None
        return state


# Shared view assembly _______


def static_inputs(stepfile: StepFile, normalizer: Normalizer, trajectory: int) -> np.ndarray:
    """Stack the normalized static input channels in stored order.

    Returns
    -------
    np.ndarray
        ``(C_static, nx, ny)``, with ``C_static = 0`` for datasets without static
        input fields (pure initial-value problems), so downstream concatenation
        shapes stay consistent.
    """
    names = stepfile.static_input_fields
    if not names:
        nx = int(stepfile.coords["x"].shape[0])
        ny = int(stepfile.coords["y"].shape[0])
        return np.zeros((0, nx, ny), dtype=np.float32)
    return np.stack([normalizer.apply(name, stepfile.read(name, trajectory)) for name in names])
