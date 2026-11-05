"""Multi-device support: batch splitting and the metric reduction over gloo.

The reduction is tested against an actual two-process group rather than a mock.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from conftest import make_run_config

from ml import metrics
from ml.training._base import MetricAccumulator
from ml.training.setup import accumulation_steps, device_count, per_device_batch_size

# Global vs per-device batch _______


def _cfg(devices, batch_size: int = 16, accumulate: int = 1):
    cfg = make_run_config(Path("unused.h5"), Path("runs"))
    cfg.trainer.devices = devices
    cfg.trainer.accumulate_grad_batches = accumulate
    cfg.model.training.batch_size = batch_size
    return cfg


def test_global_batch_splits_across_devices() -> None:
    """Check that the recipe's global batch divides by the device count into a per-device batch."""
    assert per_device_batch_size(_cfg(1)) == 16
    assert per_device_batch_size(_cfg(4)) == 4
    assert per_device_batch_size(_cfg([0, 1])) == 8
    assert device_count(_cfg([0, 1, 2])) == 3


def test_ambiguous_or_indivisible_device_counts_fail() -> None:
    with pytest.raises(ValueError, match="ambiguous"):
        per_device_batch_size(_cfg("auto"))
    with pytest.raises(ValueError, match="ambiguous"):
        per_device_batch_size(_cfg(-1))
    with pytest.raises(ValueError, match="not divisible"):
        per_device_batch_size(_cfg(3, batch_size=16))


def test_accumulation_is_the_second_divisor_of_the_global_batch() -> None:
    """Check that global = per-device x devices x accumulation, here for a global batch of 40."""
    for devices, accumulate, expected in ((1, 1, 40), (1, 4, 10), (2, 2, 10), (4, 2, 5)):
        cfg = _cfg(devices, batch_size=40, accumulate=accumulate)
        assert per_device_batch_size(cfg) == expected, (devices, accumulate)
        assert expected * devices * accumulate == 40

    assert accumulation_steps(_cfg(1)) == 1  # absent knob is a no-op


def test_indivisible_accumulation_fails_rather_than_rounding() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        per_device_batch_size(_cfg(2, batch_size=16, accumulate=3))
    with pytest.raises(ValueError, match="at least 1"):
        per_device_batch_size(_cfg(1, accumulate=0))


# Metric reduction over a real process group _______


def _shardable_batch(*, quiet_sample: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Eight trajectories; optionally one that MaskedMAE cannot score.

    The quiet sample is placed at an odd index so a two-rank shard puts it entirely
    on rank 1 — the asymmetric case, where a per-rank denominator would make the two
    ranks disagree and, through the checkpoint callback, select different weights.
    """
    torch.manual_seed(0)
    labels = 10.0 + torch.randn(8, 4, 3, 3)
    if quiet_sample:
        labels[3] = 10.0
        labels[3, :, 1, 1] = 10.5  # clears the plume mask, never the relevance mask
    return labels + 0.25 * torch.randn_like(labels), labels


def _worker(rank: int, world_size: int, port: str, queue, *, quiet_sample: bool) -> None:
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        predictions, labels = _shardable_batch(quiet_sample=quiet_sample)

        # Each rank sees only its shard, exactly as a distributed sampler splits it.
        shard = slice(rank, None, world_size)
        accumulator = MetricAccumulator()
        accumulator.update(predictions[shard], labels[shard])
        accumulator.reduce()

        one_shot = MetricAccumulator()
        one_shot.update(predictions, labels)
        queue.put((rank, accumulator.compute(), one_shot.compute(), accumulator.excluded_counts))
    finally:
        dist.destroy_process_group()


def _run_ranks(port: str, *, quiet_sample: bool) -> tuple[dict, dict, dict]:
    world_size = 2
    context = mp.get_context("spawn")
    queue = context.Queue()
    mp.start_processes(  # type: ignore[attr-defined]  # re-exported by torch.multiprocessing
        functools.partial(_worker, quiet_sample=quiet_sample),
        args=(world_size, port, queue),
        nprocs=world_size,
        join=True,
        start_method="spawn",
    )

    results, excluded, whole = {}, {}, {}
    for _ in range(world_size):
        rank, reduced, one_shot, rank_excluded = queue.get()
        results[rank] = reduced
        excluded[rank] = rank_excluded
        whole = one_shot

    assert set(results) == {0, 1}
    return results, whole, excluded


def test_sharded_metrics_reduce_to_the_single_process_result() -> None:
    results, whole, _ = _run_ranks("29517", quiet_sample=False)

    for key in metrics.RESULT_KEYS:
        # Ranks agree with each other and with the single-process result
        assert results[0][key] == pytest.approx(results[1][key]), key
        assert results[0][key] == pytest.approx(whole[key], rel=1e-5), key


def test_an_unscoreable_sample_on_one_rank_still_reduces_consistently() -> None:
    """Check that ranks agree when only rank 1's shard holds an unscoreable trajectory.

    That rank's MaskedMAE denominator is smaller; the counts must reduce with the sums.
    """
    results, whole, excluded = _run_ranks("29518", quiet_sample=True)

    for key in metrics.RESULT_KEYS:
        assert results[0][key] == pytest.approx(results[1][key]), key
        assert results[0][key] == pytest.approx(whole[key], rel=1e-5), key

    # The exclusion is counted once globally, not once per rank.
    assert excluded[0] == excluded[1] == {metrics.KEY_MASKED_MAE: 1}
