"""The rollout path: window bookkeeping, RolloutEvalDataset, cadence, an AR fit.

Window bookkeeping is checked against hand-computed sequences.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import N_STEPS, NX, NY, make_run_config
from omegaconf import OmegaConf
from torch import nn

from ml.data import batch as b
from ml.data.stepfile import StepFile
from ml.data.windows import RolloutEvalDataset
from ml.training.rollout import RolloutModule

TRAINING_CFG = OmegaConf.create(
    {"optimizer": {"name": "adam", "lr": 1e-3}, "loss": "mse", "batch_size": 2, "epochs": 1}
)


class _StepStub(nn.Module):
    """Deterministic adapter: mean of the state window plus a constant increment."""

    def __init__(self, t_out: int, delta: float) -> None:
        super().__init__()
        self._t_out = t_out
        self._delta = delta
        self._unused = nn.Parameter(torch.zeros(1))  # optimizers need a parameter

    def forward(self, batch: b.Batch) -> torch.Tensor:
        base = batch[b.KEY_STATE_IN].mean(dim=1, keepdim=True) + self._delta
        return base.expand(-1, self._t_out, -1, -1)


def _module(stepfile: StepFile, stub: _StepStub, *, t_in: int, t_out: int) -> RolloutModule:
    return RolloutModule(
        stub,
        TRAINING_CFG,
        normalizer=stepfile.normalizer(),
        t_in=t_in,
        t_out=t_out,
        rollout_every_n_epochs=1,
    )


def _seed_batch(n_steps: int, value: float = 0.5) -> b.Batch:
    series = torch.zeros(1, n_steps + 1)
    return {
        b.KEY_STATE_IN: torch.full((1, 1, 2, 2), value),
        b.KEY_INPUTS: torch.zeros(1, 3, 2, 2),
        b.KEY_INJECTION_FLOW: series,
        b.KEY_INJECTION_TEMPERATURE: series.clone(),
        b.KEY_SNAPSHOT_DAYS: series.clone(),
    }


def test_rollout_sequence_t_in_1_matches_hand_computation(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    module = _module(StepFile(path), _StepStub(t_out=1, delta=0.1), t_in=1, t_out=1)

    rolled = module.rollout(_seed_batch(n_steps=4))
    # From seed 0.5, each step adds 0.1: 0.6, 0.7, 0.8, 0.9.
    expected = torch.tensor([0.6, 0.7, 0.8, 0.9])
    torch.testing.assert_close(rolled[0, :, 0, 0], expected)


def test_rollout_sequence_t_in_2_pads_with_the_seed(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    module = _module(StepFile(path), _StepStub(t_out=1, delta=0.1), t_in=2, t_out=1)

    rolled = module.rollout(_seed_batch(n_steps=3))
    # Window [seed, seed] -> 0.6; [seed, 0.6] -> 0.65; [0.6, 0.65] -> 0.725.
    expected = torch.tensor([0.6, 0.65, 0.725])
    torch.testing.assert_close(rolled[0, :, 0, 0], expected)


def test_rollout_t_out_2_truncates_the_tail(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    module = _module(StepFile(path), _StepStub(t_out=2, delta=0.1), t_in=1, t_out=2)

    rolled = module.rollout(_seed_batch(n_steps=3))  # 2 + 2 predictions, 3 kept
    assert rolled.shape == (1, 3, 2, 2)
    # Steps: window seed -> [0.6, 0.6]; window 0.6 -> [0.7] (tail-truncated).
    torch.testing.assert_close(rolled[0, :, 0, 0], torch.tensor([0.6, 0.6, 0.7]))


def test_rollout_eval_dataset_contents(make_step_file) -> None:
    path, arrays = make_step_file(with_state=True)
    sf = StepFile(path)
    dataset = RolloutEvalDataset(sf, [1], normalizer=sf.normalizer())

    sample = dataset[0]
    assert sample[b.KEY_TARGET].shape == (N_STEPS, NX, NY)
    assert sample[b.KEY_INJECTION_FLOW].shape == (N_STEPS + 1,)
    assert sample[b.KEY_SNAPSHOT_DAYS][0] == 0.0
    # The target is the full normalized trajectory of that trajectory index.
    stats = sf.stats["temperature"]
    assert stats.min is not None and stats.max is not None
    expected = (arrays["temperature"][1] - np.float32(stats.min)) / np.float32(
        stats.max - stats.min
    )
    np.testing.assert_allclose(sample[b.KEY_TARGET].numpy(), expected, rtol=1e-6)


def test_rollout_eval_dataset_requires_labels(make_step_file) -> None:
    path, _ = make_step_file(with_state=False)
    sf = StepFile(path)
    with pytest.raises(ValueError, match="labeled"):
        RolloutEvalDataset(sf, [0], normalizer=StepFile(path).normalizer())


# Data-seeded rollout _______


def _data_seed_batch(n_steps: int, t_in: int, value: float = 0.5) -> b.Batch:
    """Build a rollout batch seeded from data: t_in seed frames, no virtual day-0 entry."""
    return {
        b.KEY_STATE_IN: torch.full((1, t_in, 2, 2), value),
        b.KEY_INPUTS: torch.zeros(1, 0, 2, 2),
        b.KEY_SNAPSHOT_DAYS: torch.zeros(1, n_steps),
    }


def test_rollout_from_data_seed_produces_the_post_seed_frames(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    module = _module(StepFile(path), _StepStub(t_out=1, delta=0.1), t_in=2, t_out=1)

    # 6 steps minus 2 seed frames leaves 4; each step adds 0.1 to the window mean, no padding
    rolled = module.rollout(_data_seed_batch(n_steps=6, t_in=2))
    assert rolled.shape == (1, 4, 2, 2)
    expected = torch.tensor([0.6, 0.65, 0.725, 0.7875])
    torch.testing.assert_close(rolled[0, :, 0, 0], expected)


def test_rollout_eval_dataset_data_seed_contents(make_ivp_file) -> None:
    from conftest import IVP_STATE

    path, arrays = make_ivp_file(n_steps=6)
    sf = StepFile(path)
    norm = sf.normalizer()
    dataset = RolloutEvalDataset(sf, [1], normalizer=norm, seed_mode="data", t_in=2)

    sample = dataset[0]
    # Seed = the trajectory's own first two frames; target = the remaining four.
    assert sample[b.KEY_STATE_IN].shape == (2, NX, NY)
    assert sample[b.KEY_TARGET].shape == (4, NX, NY)
    assert sample[b.KEY_SNAPSHOT_DAYS].shape == (6,)  # no virtual day-0 entry
    np.testing.assert_allclose(
        sample[b.KEY_STATE_IN].numpy(), norm.apply(IVP_STATE, arrays[IVP_STATE][1, :2]), rtol=1e-6
    )
    np.testing.assert_allclose(
        sample[b.KEY_TARGET].numpy(), norm.apply(IVP_STATE, arrays[IVP_STATE][1, 2:]), rtol=1e-6
    )


def test_rollout_eval_dataset_rejects_unusable_seeding(make_ivp_file) -> None:
    path, _ = make_ivp_file(n_steps=3)
    sf = StepFile(path)
    with pytest.raises(ValueError, match="unsupported rollout seed mode"):
        RolloutEvalDataset(sf, [0], normalizer=sf.normalizer(), seed_mode="first")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="nothing to roll out"):
        RolloutEvalDataset(sf, [0], normalizer=sf.normalizer(), seed_mode="data", t_in=3)


def test_evaluated_slice_windows() -> None:
    from ml.training.rollout import EVALUATED_SNAPSHOTS, evaluated_slice

    values = torch.arange(10.0).reshape(1, 10)
    assert values[:, evaluated_slice("last4")].shape == (1, EVALUATED_SNAPSHOTS)
    assert values[:, evaluated_slice("all")].shape == (1, 10)
    with pytest.raises(ValueError, match="unsupported evaluation window"):
        evaluated_slice("final")  # type: ignore[arg-type]


def test_ar_run_end_to_end_logs_rollout_metrics(make_step_file, tmp_path: Path) -> None:
    from ml import metrics
    from ml.training.train import run

    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(
        train_file,
        tmp_path / "runs",
        paradigm="ar",
        window={"t_in": 2, "t_out": 1, "stride": 2},
    )

    run_dir = run(cfg)
    assert (run_dir / "checkpoints" / "best.ckpt").exists()

    # The final epoch triggers the rollout; its benchmark metrics reach TensorBoard.
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(run_dir / "tb"))
    accumulator.Reload()
    assert f"val/{metrics.KEY_SHAPE_MISMATCH}" in accumulator.Tags()["scalars"]


def test_ar_checkpoint_selects_on_the_rollout_monitor(make_step_file, tmp_path: Path) -> None:
    """Check that off-cadence epochs log the monitor key and it turns finite after a rollout.

    Lightning's checkpoint callback raises on a missing monitor key.
    """
    from ml.training.rollout import ROLLOUT_MONITOR_KEY
    from ml.training.train import run

    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs", paradigm="ar", epochs=3)
    cfg.paradigm.rollout_every_n_epochs = 2  # epochs 1 and 3 are off-cadence

    run_dir = run(cfg)
    assert (run_dir / "checkpoints" / "best.ckpt").exists()

    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(str(run_dir / "tb"))
    accumulator.Reload()
    values = [event.value for event in accumulator.Scalars(ROLLOUT_MONITOR_KEY)]
    # inf before the first rollout (epoch 1), finite from the cadence epoch on.
    assert len(values) == 3 and values[0] == float("inf")
    assert all(v != float("inf") for v in values[1:])


def test_rollout_cadence(make_step_file) -> None:
    path, _ = make_step_file(with_state=True)
    module = _module(StepFile(path), _StepStub(t_out=1, delta=0.1), t_in=1, t_out=1)
    module._every = 3

    class _FakeTrainer:
        sanity_checking = False
        max_epochs = 7
        current_epoch = 0

    fake = _FakeTrainer()
    module.trainer = fake  # type: ignore[assignment]
    due = []
    for epoch in range(7):
        fake.current_epoch = epoch
        due.append(module._rollout_due())
    # Epochs 3 and 6 by cadence, 7 as the final epoch (1-based counting).
    assert due == [False, False, True, False, False, True, True]
