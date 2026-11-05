"""Shared fixtures: tiny synthetic step files mirroring the converter's output."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sciml_data_schema as sds

if TYPE_CHECKING:
    from omegaconf import DictConfig

# Small fixed geometry; the time axis is short but structurally like the real 40 steps.
NX, NY = 4, 5
N_STEPS = 8
N_TRAJ = 6

STATIC_FIELDS: list[tuple[str, sds.Role, str]] = [
    ("conductivity", "coefficient", "m/d"),
    ("hydraulic_head", "coefficient", "m a.s.l."),
    ("well_flow_rates", "forcing", "m^3/d"),
]
SERIES_FIELDS = ["injection_flow_norm", "injection_temperature"]

# Snapshot days on the 5-day injection grid, starting past day 0 like the real data.
SNAPSHOT_DAYS = 5.0 * np.arange(2, 2 + N_STEPS)

type Arrays = dict[str, np.ndarray]


def _stats(values: np.ndarray) -> sds.Normalization:
    # Widen the range slightly so normalized data lands strictly inside (0, 1).
    return sds.Normalization(
        mean=np.asarray(values.mean(), dtype=np.float32),
        std=np.asarray(values.std(), dtype=np.float32),
        min=np.asarray(values.min() - 0.5, dtype=np.float32),
        max=np.asarray(values.max() + 0.5, dtype=np.float32),
    )


def build_step_file(path: Path, *, with_state: bool, seed: int = 0) -> Arrays:
    """Write a converter-shaped step file; return its arrays for assertions."""
    rng = np.random.default_rng(seed)

    # Per-trajectory bulk fields + the shared per-snapshot series.
    arrays: Arrays = {
        name: rng.normal(size=(N_TRAJ, NX, NY)).astype(np.float32) for name, _, _ in STATIC_FIELDS
    }
    if with_state:
        arrays["temperature"] = rng.normal(10.0, 1.0, size=(N_TRAJ, N_STEPS, NX, NY)).astype(
            np.float32
        )
    raw_series = {name: rng.normal(size=200).astype(np.float32) for name in SERIES_FIELDS}
    for name in SERIES_FIELDS:
        # The stored series is the raw one sampled at the snapshot days (5-day grid).
        arrays[name] = raw_series[name][(SNAPSHOT_DAYS // 5).astype(int)]

    fields = [
        sds.Field(name=name, data=arrays[name], role=role, unit=unit, time_varying=False)
        for name, role, unit in STATIC_FIELDS
    ]
    if with_state:
        fields.append(
            sds.Field(name="temperature", data=arrays["temperature"], role="state", unit="degree C")
        )
    fields += [
        sds.Field(
            name=name,
            data=arrays[name],
            role="forcing",
            unit="dimensionless",
            dim_varying=False,
            sample_varying=False,
        )
        for name in SERIES_FIELDS
    ]

    dataset = sds.Dataset(
        dataset_name=f"synthetic_{'train' if with_state else 'test'}",
        representation="grid",
        n_spatial_dims=2,
        n_trajectories=N_TRAJ,
        spatial_dims=["x", "y"],
        dimensions=[
            sds.Dimension("x", 2.0 * np.arange(NX)),
            sds.Dimension("y", 2.0 * np.arange(NY)),
            sds.Dimension("time", SNAPSHOT_DAYS),
        ],
        fields=fields,
        normalization={name: _stats(values) for name, values in arrays.items()},
        provenance={
            "injection_flow_series_raw": json.dumps(
                [float(v) for v in raw_series["injection_flow_norm"]]
            ),
            "injection_temperature_series_raw": json.dumps(
                [float(v) for v in raw_series["injection_temperature"]]
            ),
        },
    )
    sds.write_dataset(dataset, path)

    arrays["_raw_flow"] = raw_series["injection_flow_norm"]
    arrays["_raw_temp"] = raw_series["injection_temperature"]
    return arrays


@pytest.fixture
def make_step_file(tmp_path: Path) -> Callable[..., tuple[Path, Arrays]]:
    """Return a factory that builds a train- or test-shaped synthetic step file in tmp_path."""

    def build(
        *, with_state: bool = True, seed: int = 0, name: str | None = None
    ) -> tuple[Path, Arrays]:
        path = tmp_path / (name or ("train.h5" if with_state else "test.h5"))
        arrays = build_step_file(path, with_state=with_state, seed=seed)
        return path, arrays

    return build


# PDEBench-shaped IVP files: state trajectory, optional static coefficient, no forcing series
IVP_STATE = "water_depth"
IVP_COEFFICIENT = "diffusion_coefficient"


def build_ivp_file(
    path: Path, *, n_steps: int = N_STEPS, with_coefficient: bool = False, seed: int = 0
) -> Arrays:
    """Write a PDEBench-converter-shaped file; return its arrays for assertions."""
    rng = np.random.default_rng(seed)

    arrays: Arrays = {
        IVP_STATE: rng.normal(1.0, 0.2, size=(N_TRAJ, n_steps, NX, NY)).astype(np.float32)
    }
    fields = [sds.Field(name=IVP_STATE, data=arrays[IVP_STATE], role="state", unit="m")]
    if with_coefficient:
        arrays[IVP_COEFFICIENT] = rng.uniform(1.0, 2.0, size=(N_TRAJ, NX, NY)).astype(np.float32)
        fields.append(
            sds.Field(
                name=IVP_COEFFICIENT,
                data=arrays[IVP_COEFFICIENT],
                role="coefficient",
                unit="dimensionless",
                time_varying=False,
            )
        )

    dataset = sds.Dataset(
        dataset_name="synthetic_ivp",
        representation="grid",
        n_spatial_dims=2,
        n_trajectories=N_TRAJ,
        spatial_dims=["x", "y"],
        dimensions=[
            sds.Dimension("x", 2.0 * np.arange(NX)),
            sds.Dimension("y", 2.0 * np.arange(NY)),
            sds.Dimension("time", np.linspace(0.0, 1.0, n_steps)),
        ],
        fields=fields,
        normalization={name: _stats(values) for name, values in arrays.items()},
    )
    sds.write_dataset(dataset, path)
    return arrays


@pytest.fixture
def make_ivp_file(tmp_path: Path) -> Callable[..., tuple[Path, Arrays]]:
    """Return a factory that builds a PDEBench-shaped (no-series) synthetic file in tmp_path."""

    def build(
        *,
        n_steps: int = N_STEPS,
        with_coefficient: bool = False,
        seed: int = 0,
        name: str = "ivp.h5",
    ) -> tuple[Path, Arrays]:
        path = tmp_path / name
        arrays = build_ivp_file(path, n_steps=n_steps, with_coefficient=with_coefficient, seed=seed)
        return path, arrays

    return build


def make_run_config(
    train_file: Path,
    runs_root: Path,
    *,
    paradigm: str = "steady",
    test_file: Path | None = None,
    window: dict | None = None,
    epochs: int = 1,
) -> DictConfig:
    """Build a minimal, complete run config over synthetic files.

    Shared by the training- and evaluation-path tests.
    """
    from omegaconf import OmegaConf

    paradigm_block = (
        {"name": "steady", "target_snapshots": 4, "eval_snapshots": "last4"}
        if paradigm == "steady"
        else {
            "name": "ar",
            "rollout_every_n_epochs": 1,
            "rollout_trajectories": 1,
            "rollout_seed": "background",
            "eval_snapshots": "last4",
        }
    )
    return OmegaConf.create(
        {
            "seed": 0,
            "split_seed": 0,
            "val_fraction": 0.34,
            "num_workers": 0,
            "normalization": "minmax",
            "budget": {"target_params": 44_000_000, "tolerance": 0.10},
            "trainer": {
                "accelerator": "cpu",
                "devices": 1,
                "deterministic": True,
                "progress_bar": False,
            },
            "runs_root": str(runs_root),
            "logger": {"tensorboard": True, "wandb": None},
            "step": {
                "name": "synthetic",
                "train_file": str(train_file),
                "test_file": None if test_file is None else str(test_file),
            },
            "paradigm": paradigm_block,
            "model": {
                "name": "debug_cnn",
                "hidden": 8,
                "budget_check": False,
                "window": window or {"t_in": 1, "t_out": 1, "stride": 1},
                "training": {
                    "optimizer": {"name": "adam", "lr": 1.0e-3},
                    "loss": "mse",
                    "batch_size": 2,
                    "epochs": epochs,
                },
            },
        }
    )
