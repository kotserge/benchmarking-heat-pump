"""The seeded split and the steady-state view against the synthetic step file."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import N_STEPS, N_TRAJ, NX, NY

from ml.data import batch as b
from ml.data.split import trajectory_split
from ml.data.steady import SteadyStateDataModule, SteadyStateDataset
from ml.data.stepfile import StepFile

# trajectory_split _______


def test_split_is_deterministic_disjoint_exhaustive() -> None:
    train_a, val_a = trajectory_split(100, seed=7, val_fraction=0.2)
    train_b, val_b = trajectory_split(100, seed=7, val_fraction=0.2)

    np.testing.assert_array_equal(train_a, train_b)
    np.testing.assert_array_equal(val_a, val_b)
    assert len(val_a) == 20
    assert set(train_a) & set(val_a) == set()
    assert sorted([*train_a, *val_a]) == list(range(100))

    train_c, _ = trajectory_split(100, seed=8, val_fraction=0.2)
    assert not np.array_equal(train_a, train_c)


def test_split_keeps_both_sides_nonempty() -> None:
    # Rounding at tiny counts must never empty a side (the Step-3 regime).
    train, val = trajectory_split(2, seed=0, val_fraction=0.2)
    assert len(train) == 1 and len(val) == 1


def test_split_input_validation() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        trajectory_split(1, seed=0)
    with pytest.raises(ValueError, match="val_fraction"):
        trajectory_split(10, seed=0, val_fraction=1.0)


# SteadyStateDataset _______


def test_sample_contents_match_hand_normalization(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)
    dataset = SteadyStateDataset(sf, [2], normalizer=sf.normalizer())

    sample = dataset[0]
    assert sample[b.KEY_INPUTS].shape == (3, NX, NY)
    assert sample[b.KEY_TARGET].shape == (4, NX, NY)
    assert sample[b.KEY_INPUTS].dtype == torch.float32

    # Inputs: per-channel min-max normalization of the stored static fields.
    stats = sf.stats["conductivity"]
    assert stats.min is not None and stats.max is not None
    expected = (arrays["conductivity"][2] - np.float32(stats.min)) / np.float32(
        stats.max - stats.min
    )
    np.testing.assert_allclose(sample[b.KEY_INPUTS][0].numpy(), expected, rtol=1e-6)

    # Target: the last four snapshots, normalized with the temperature stats.
    t_stats = sf.stats["temperature"]
    assert t_stats.min is not None and t_stats.max is not None
    expected_target = (arrays["temperature"][2, -4:] - np.float32(t_stats.min)) / np.float32(
        t_stats.max - t_stats.min
    )
    np.testing.assert_allclose(sample[b.KEY_TARGET].numpy(), expected_target, rtol=1e-6)

    # Conditioning aligns with the last four snapshots; days stay raw.
    assert sample[b.KEY_INJECTION_FLOW].shape == (4,)
    np.testing.assert_allclose(
        sample[b.KEY_SNAPSHOT_DAYS].numpy(), sf.snapshot_days[-4:].astype(np.float32)
    )
    assert int(sample[b.KEY_TRAJECTORY]) == 2


def test_target_snapshot_count_is_configurable(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    sf = StepFile(path)

    dataset = SteadyStateDataset(sf, [0], normalizer=sf.normalizer(), target_snapshots=N_STEPS)
    assert dataset[0][b.KEY_TARGET].shape == (N_STEPS, NX, NY)

    with pytest.raises(ValueError, match="target_snapshots"):
        SteadyStateDataset(sf, [0], normalizer=sf.normalizer(), target_snapshots=N_STEPS + 1)


def test_test_file_samples_have_no_target(make_step_file) -> None:
    path, _ = make_step_file(with_state=False)
    sf = StepFile(path)
    dataset = SteadyStateDataset(sf, np.arange(sf.n_trajectories), normalizer=sf.normalizer())

    sample = dataset[0]
    assert b.KEY_TARGET not in sample
    assert sample[b.KEY_INPUTS].shape == (3, NX, NY)


# SteadyStateDataModule _______


def test_datamodule_wires_split_and_loaders(make_step_file) -> None:
    train_path, _ = make_step_file(with_state=True)
    test_path, _ = make_step_file(with_state=False, seed=1)

    dm = SteadyStateDataModule(
        train_path,
        test_path,
        seed=11,
        split_seed=7,
        val_fraction=0.34,
        batch_size=2,
        num_workers=0,
    )
    dm.setup()

    assert dm.normalizer is not None
    train_batch = next(iter(dm.train_dataloader()))
    assert train_batch[b.KEY_INPUTS].shape == (2, 3, NX, NY)
    assert train_batch[b.KEY_TARGET].shape == (2, 4, NX, NY)

    # Split sizes: round(6 * 0.34) = 2 validation trajectories.
    assert len(dm.val_dataloader().dataset) == 2  # type: ignore[arg-type]
    assert len(dm.predict_dataloader().dataset) == N_TRAJ  # type: ignore[arg-type]

    # The split follows split_seed alone, not the run seed
    dm2 = SteadyStateDataModule(train_path, seed=99, split_seed=7, val_fraction=0.34)
    dm2.setup()
    val_a = [int(s[b.KEY_TRAJECTORY]) for s in dm.val_dataloader().dataset]  # type: ignore[union-attr]
    val_b = [int(s[b.KEY_TRAJECTORY]) for s in dm2.val_dataloader().dataset]  # type: ignore[union-attr]
    assert val_a == val_b


def test_datamodule_predict_only(make_step_file) -> None:
    test_path, _ = make_step_file(with_state=False)
    dm = SteadyStateDataModule(None, test_path, seed=0, split_seed=0)
    dm.setup()

    sample = next(iter(dm.predict_dataloader()))
    assert b.KEY_TARGET not in sample
