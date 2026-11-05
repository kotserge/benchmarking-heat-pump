"""The views and input assembly on PDEBench-shaped files.

These files carry no conditioning series and optional or zero static inputs.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import IVP_COEFFICIENT, IVP_STATE, N_STEPS, NX, NY, make_run_config

from ml.data import batch as b
from ml.data.steady import SteadyStateDataset
from ml.data.stepfile import StepFile
from ml.data.windows import WindowedDataset
from ml.models import ModelIO
from ml.models._inputs import assemble_inputs, input_channels
from ml.training.setup import model_io

# Steady view on a Darcy-shaped file _______


def test_steady_view_darcy_shaped(make_ivp_file) -> None:
    path, arrays = make_ivp_file(n_steps=1, with_coefficient=True)
    sf = StepFile(path)
    dataset = SteadyStateDataset(sf, [0, 2], normalizer=sf.normalizer("minmax"), target_snapshots=1)

    sample = dataset[1]
    # One static channel (the coefficient), one target snapshot, no series keys.
    assert sample[b.KEY_INPUTS].shape == (1, NX, NY)
    assert sample[b.KEY_TARGET].shape == (1, NX, NY)
    assert b.KEY_INJECTION_FLOW not in sample
    assert b.KEY_INJECTION_TEMPERATURE not in sample
    np.testing.assert_array_equal(sample[b.KEY_SNAPSHOT_DAYS].numpy(), [0.0])
    assert int(sample[b.KEY_TRAJECTORY]) == 2

    # Values round-trip through the file's own stats.
    norm = sf.normalizer("minmax")
    np.testing.assert_allclose(
        sample[b.KEY_INPUTS].numpy()[0],
        norm.apply(IVP_COEFFICIENT, arrays[IVP_COEFFICIENT][2]),
        rtol=1e-6,
    )


# Steady view seeded from the t = 0 frame _______


def test_steady_initial_state_seeds_the_t0_frame(make_ivp_file, tmp_path) -> None:
    """Check that ``initial_state`` maps a trajectory's first frame to its trailing window."""
    path, arrays = make_ivp_file(n_steps=N_STEPS)
    sf = StepFile(path)
    norm = sf.normalizer("minmax")
    dataset = SteadyStateDataset(
        sf, [3], normalizer=norm, target_snapshots=4, input_source="initial_state"
    )

    sample = dataset[0]
    assert sample[b.KEY_INPUTS].shape == (1, NX, NY)
    np.testing.assert_allclose(
        sample[b.KEY_INPUTS].numpy()[0],
        norm.apply(IVP_STATE, arrays[IVP_STATE][3, 0]),  # the state field's own stats
        rtol=1e-6,
    )

    # The target stays the trailing window, so the seeded frame is never in it.
    np.testing.assert_allclose(
        sample[b.KEY_TARGET].numpy(),
        norm.apply(IVP_STATE, arrays[IVP_STATE][3, -4:]),
        rtol=1e-6,
    )
    assert not np.allclose(sample[b.KEY_INPUTS].numpy()[0], sample[b.KEY_TARGET].numpy()[0])

    # The run's tensor interface counts and names that one channel
    cfg = make_run_config(path, tmp_path / "runs")
    cfg.paradigm.input_source = "initial_state"
    io = model_io(sf, cfg, "steady")
    assert (io.static_channels, io.static_fields) == (1, (IVP_STATE,))
    assert input_channels(io) == 1


def test_steady_input_source_validation(make_ivp_file) -> None:
    path, _ = make_ivp_file(n_steps=N_STEPS)
    sf = StepFile(path)
    norm = sf.normalizer("minmax")

    # An unknown source value raises; there is no default fallback.
    with pytest.raises(ValueError, match="unsupported steady input source"):
        SteadyStateDataset(sf, [0], normalizer=norm, input_source="t0")  # type: ignore[arg-type]

    # Seeding the whole timeline would put the input frame inside the target.
    with pytest.raises(ValueError, match="part of the target"):
        SteadyStateDataset(
            sf,
            [0],
            normalizer=norm,
            target_snapshots=N_STEPS,
            input_source="initial_state",
        )

    # A file with coefficients offers two input contracts, which raises
    darcy_path, _ = make_ivp_file(n_steps=1, with_coefficient=True, name="darcy.h5")
    darcy = StepFile(darcy_path)
    with pytest.raises(ValueError, match="pick one input contract"):
        SteadyStateDataset(
            darcy,
            [0],
            normalizer=darcy.normalizer("minmax"),
            target_snapshots=1,
            input_source="initial_state",
        )


def test_steady_initial_state_needs_a_state_field(make_step_file) -> None:
    """Check that seeding from an inputs-only split raises at construction."""
    from ml.data.steady import input_fields

    path, _ = make_step_file(with_state=False)
    with pytest.raises(ValueError, match="needs a state field"):
        input_fields(StepFile(path), "initial_state")


# AR view on a state-only file _______


def test_windowed_view_state_only(make_ivp_file) -> None:
    path, arrays = make_ivp_file(n_steps=6)
    sf = StepFile(path)
    norm = sf.normalizer("minmax")
    dataset = WindowedDataset(sf, [1], normalizer=norm, t_in=2, t_out=1, virtual_background=False)

    sample = dataset[0]  # window over stored snapshots 0..2 (no virtual offset)
    assert sample[b.KEY_INPUTS].shape == (0, NX, NY)
    assert b.KEY_INJECTION_FLOW not in sample
    assert b.KEY_INJECTION_TEMPERATURE not in sample
    np.testing.assert_allclose(
        sample[b.KEY_STATE_IN].numpy(),
        norm.apply(IVP_STATE, arrays[IVP_STATE][1, 0:2]),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        sample[b.KEY_TARGET].numpy(),
        norm.apply(IVP_STATE, arrays[IVP_STATE][1, 2:3]),
        rtol=1e-6,
    )
    # Days come from the file's time axis directly (no virtual day 0 prepended).
    np.testing.assert_allclose(
        sample[b.KEY_SNAPSHOT_DAYS].numpy(), np.linspace(0.0, 1.0, 6)[0:3], rtol=1e-6
    )


def test_windowed_view_heat_pump_keys_unchanged(make_step_file) -> None:
    # The heat-pump file emits both series keys.
    path, _ = make_step_file(with_state=True)
    sf = StepFile(path)
    dataset = WindowedDataset(sf, [0], normalizer=sf.normalizer("minmax"))
    sample = dataset[0]
    assert b.KEY_INJECTION_FLOW in sample
    assert b.KEY_INJECTION_TEMPERATURE in sample


# Input assembly and channel accounting _______


def test_input_channels_counts_carried_series() -> None:
    io = ModelIO(0, 2, 1, grid=(NX, NY), static_fields=(), series_fields=())
    assert input_channels(io) == 2  # state window only

    with_series = ModelIO(3, 2, 1, grid=(NX, NY), static_fields=("a", "b", "c"))
    assert with_series.series_fields == tuple(b.SERIES_KEYS)  # heat-pump default
    assert input_channels(with_series) == 2 + 3 + 2 * (2 + 1)


def test_input_channels_steady_without_statics_fails() -> None:
    io = ModelIO(0, 0, 4, grid=(NX, NY), static_fields=(), series_fields=())
    with pytest.raises(ValueError, match="no input channels"):
        input_channels(io)


def test_assemble_inputs_without_series() -> None:
    batch: b.Batch = {
        b.KEY_INPUTS: torch.zeros(2, 0, NX, NY),
        b.KEY_STATE_IN: torch.ones(2, 3, NX, NY),
    }
    assembled = assemble_inputs(batch, use_state=True)
    assert assembled.shape == (2, 3, NX, NY)  # state only: no statics, no conditioning
    assert torch.all(assembled == 1.0)
