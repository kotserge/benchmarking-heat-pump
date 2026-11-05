"""The autoregressive windowed view: enumeration, virtual background, rollout seeds."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import N_STEPS, N_TRAJ, NX, NY

from ml.data import batch as b
from ml.data.stepfile import StepFile
from ml.data.windows import WindowedDataModule, WindowedDataset


def _normalized(sf: StepFile, name: str, values: np.ndarray) -> np.ndarray:
    stats = sf.stats[name]
    assert stats.min is not None and stats.max is not None
    return (values - np.float32(stats.min)) / np.float32(stats.max - stats.min)


# Window enumeration _______


def test_window_counts_hand_checked(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    sf = StepFile(path)
    norm = sf.normalizer()

    # Extended timeline: N_STEPS + 1 = 9. Span 3 -> starts 0..6 -> 7 windows/traj.
    with_virtual = WindowedDataset(sf, [0], normalizer=norm, t_in=2, t_out=1)
    assert len(with_virtual) == 7

    # Without the virtual snapshot: 8 - 3 + 1 = 6 starts.
    without = WindowedDataset(sf, [0], normalizer=norm, t_in=2, t_out=1, virtual_background=False)
    assert len(without) == 6

    # Stride thins the starts: ceil(7 / 3) = 3.
    strided = WindowedDataset(sf, [0], normalizer=norm, t_in=2, t_out=1, stride=3)
    assert len(strided) == 3

    # Windows never cross trajectories: the count scales linearly.
    both = WindowedDataset(sf, [0, 1], normalizer=norm, t_in=2, t_out=1)
    assert len(both) == 14

    with pytest.raises(ValueError, match="window span"):
        WindowedDataset(sf, [0], normalizer=norm, t_in=N_STEPS + 1, t_out=1)


# Window contents _______


def test_interior_window_matches_stored_snapshots(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)
    dataset = WindowedDataset(sf, [3], normalizer=sf.normalizer(), t_in=2, t_out=2)

    # Start 4 on the extended axis -> stored snapshots 3,4 in, 5,6 out.
    sample = dataset[4]
    expected_in = _normalized(sf, "temperature", arrays["temperature"][3, 3:5])
    expected_out = _normalized(sf, "temperature", arrays["temperature"][3, 5:7])
    np.testing.assert_allclose(sample[b.KEY_STATE_IN].numpy(), expected_in, rtol=1e-6)
    np.testing.assert_allclose(sample[b.KEY_TARGET].numpy(), expected_out, rtol=1e-6)

    # Conditioning covers the whole window (stored snapshots 3..6), days raw.
    np.testing.assert_allclose(
        sample[b.KEY_SNAPSHOT_DAYS].numpy(), sf.snapshot_days[3:7].astype(np.float32)
    )
    np.testing.assert_allclose(
        sample[b.KEY_INJECTION_FLOW].numpy(),
        _normalized(sf, "injection_flow_norm", arrays["injection_flow_norm"][3:7]),
        rtol=1e-6,
    )


def test_first_window_starts_from_virtual_background(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)
    dataset = WindowedDataset(sf, [0], normalizer=sf.normalizer(), t_in=1, t_out=1)

    sample = dataset[0]
    # The input frame is the constant background, normalized with the state stats.
    background = _normalized(sf, "temperature", np.full((NX, NY), 10.0, dtype=np.float32))
    np.testing.assert_allclose(sample[b.KEY_STATE_IN][0].numpy(), background, rtol=1e-6)
    # Its target is the first *stored* snapshot; the window's days start at 0.
    expected_target = _normalized(sf, "temperature", arrays["temperature"][0, 0])
    np.testing.assert_allclose(sample[b.KEY_TARGET][0].numpy(), expected_target, rtol=1e-6)
    assert sample[b.KEY_SNAPSHOT_DAYS][0] == 0.0
    # Day-0 conditioning comes from the raw provenance series.
    expected_flow0 = _normalized(
        sf, "injection_flow_norm", np.asarray(arrays["_raw_flow"][0], dtype=np.float32)
    )
    assert sample[b.KEY_INJECTION_FLOW][0].item() == pytest.approx(float(expected_flow0), rel=1e-6)


# Rollout seeds from an inputs-only file _______


def test_test_file_yields_rollout_seeds(make_step_file) -> None:
    train_path, _ = make_step_file(with_state=True)
    test_path, _ = make_step_file(with_state=False, seed=1)
    # State statistics must come from the labeled file.
    norm = StepFile(train_path).normalizer()
    sf = StepFile(test_path)

    dataset = WindowedDataset(sf, np.arange(sf.n_trajectories), normalizer=norm)
    assert len(dataset) == N_TRAJ

    sample = dataset[0]
    assert b.KEY_TARGET not in sample
    assert sample[b.KEY_STATE_IN].shape == (1, NX, NY)
    # Conditioning spans the full extended timeline: day 0 + all stored snapshots.
    assert sample[b.KEY_INJECTION_FLOW].shape == (N_STEPS + 1,)
    assert sample[b.KEY_SNAPSHOT_DAYS][0] == 0.0

    with pytest.raises(ValueError, match="virtual_background"):
        WindowedDataset(sf, [0], normalizer=norm, virtual_background=False)


# DataModule _______


def test_datamodule_shares_the_seeded_split(make_step_file) -> None:
    from ml.data.steady import SteadyStateDataModule

    train_path, _ = make_step_file(with_state=True)
    test_path, _ = make_step_file(with_state=False, seed=1)

    dm = WindowedDataModule(
        train_path,
        test_path,
        seed=11,
        split_seed=7,
        val_fraction=0.34,
        batch_size=2,
        t_in=2,
        t_out=1,
    )
    dm.setup()

    batch = next(iter(dm.train_dataloader()))
    assert batch[b.KEY_STATE_IN].shape == (2, 2, NX, NY)
    assert batch[b.KEY_TARGET].shape == (2, 1, NX, NY)
    assert batch[b.KEY_INPUTS].shape == (2, 3, NX, NY)

    # Same (split_seed, fraction) -> the steady view's validation trajectories
    steady = SteadyStateDataModule(train_path, seed=99, split_seed=7, val_fraction=0.34)
    steady.setup()
    steady_val = {int(s[b.KEY_TRAJECTORY]) for s in steady.val_dataloader().dataset}  # type: ignore[union-attr]
    windowed_val = {
        int(sample[b.KEY_TRAJECTORY])
        for sample in dm.val_dataloader().dataset  # type: ignore[union-attr]
    }
    assert steady_val == windowed_val

    seeds = next(iter(dm.predict_dataloader()))
    assert b.KEY_TARGET not in seeds


def test_datamodule_requires_train_file() -> None:
    with pytest.raises(ValueError, match="train file"):
        WindowedDataModule(None, seed=0, split_seed=0)


def test_multiworker_loading_survives_pickling(make_step_file) -> None:
    # Two workers force the StepFile through pickling + per-worker handle reopening.
    train_path, _ = make_step_file(with_state=True)
    dm = WindowedDataModule(train_path, seed=3, split_seed=3, batch_size=4, num_workers=2)
    dm.setup()

    batch = next(iter(dm.train_dataloader()))
    assert batch[b.KEY_STATE_IN].dtype == torch.float32
