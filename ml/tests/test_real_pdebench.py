"""Smoke against the locally converted PDEBench problems (skipped when absent).

Checks the real converted files: shapes, the labeled test split, and the
data-seeded rollout timeline.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.data import batch as b
from ml.data.steady import SteadyStateDataModule
from ml.data.stepfile import StepFile
from ml.data.windows import RolloutEvalDataset, WindowedDataModule

DATASETS = Path(__file__).resolve().parents[2] / "datasets" / "pdebench"
DARCY_TRAIN = DATASETS / "pdebench_darcy_train.h5"
DARCY_TEST = DATASETS / "pdebench_darcy_test_labeled.h5"
SWE_TRAIN = DATASETS / "pdebench_swe_train.h5"
SWE_TEST = DATASETS / "pdebench_swe_test_labeled.h5"

GRID = (128, 128)
SWE_STEPS = 101  # as published: t = 0 .. 1 in 0.01 steps

darcy_only = pytest.mark.skipif(
    not (DARCY_TRAIN.exists() and DARCY_TEST.exists()),
    reason="converted PDEBench Darcy absent (run `just pipeline step=pdebench_darcy`)",
)
swe_only = pytest.mark.skipif(
    not (SWE_TRAIN.exists() and SWE_TEST.exists()),
    reason="converted PDEBench SWE absent (run `just pipeline step=pdebench_swe`)",
)


@darcy_only
def test_steady_view_on_real_darcy() -> None:
    dm = SteadyStateDataModule(DARCY_TRAIN, seed=0, split_seed=0, batch_size=2, target_snapshots=1)
    dm.setup()

    sample = next(iter(dm.train_dataloader()))
    # One coefficient channel in, one steady snapshot out; no conditioning series.
    assert sample[b.KEY_INPUTS].shape[1:] == (1, *GRID)
    assert sample[b.KEY_TARGET].shape[1:] == (1, *GRID)
    assert b.KEY_INJECTION_FLOW not in sample

    # Computed min/max stats put normalized real data inside [0, 1].
    for key in (b.KEY_INPUTS, b.KEY_TARGET):
        values = sample[key].numpy()
        assert values.min() >= -0.01 and values.max() <= 1.01


@darcy_only
def test_darcy_test_split_is_labeled() -> None:
    sf = StepFile(DARCY_TEST)
    assert sf.state_fields == ["solution"]  # public labels
    assert sf.n_trajectories > 0


@swe_only
def test_windowed_view_and_rollout_on_real_swe() -> None:
    dm = WindowedDataModule(
        SWE_TRAIN, seed=0, split_seed=0, batch_size=2, t_in=1, t_out=1, seed_mode="data"
    )
    dm.setup()

    sample = next(iter(dm.train_dataloader()))
    assert sample[b.KEY_STATE_IN].shape[1:] == (1, *GRID)
    assert sample[b.KEY_INPUTS].shape[1:] == (0, *GRID)  # no statics at all
    assert b.KEY_INJECTION_FLOW not in sample

    sf = StepFile(SWE_TRAIN)
    assert sf.snapshot_days.shape[0] == SWE_STEPS

    # The data-seeded rollout targets every post-seed snapshot, with no virtual day.
    rollout = RolloutEvalDataset(sf, [0], normalizer=sf.normalizer(), seed_mode="data", t_in=1)
    seeded = rollout[0]
    assert seeded[b.KEY_STATE_IN].shape == (1, *GRID)
    assert seeded[b.KEY_TARGET].shape == (SWE_STEPS - 1, *GRID)
    assert seeded[b.KEY_SNAPSHOT_DAYS].shape == (SWE_STEPS,)
