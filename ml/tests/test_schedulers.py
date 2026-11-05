"""Hand-computed LR trajectory for the vendored warmup-cosine scheduler."""

from __future__ import annotations

import math

import pytest
import torch
from omegaconf import OmegaConf

from ml.training._base import build_scheduler
from ml.training.schedulers import LinearWarmupCosineAnnealingLR


def test_warmup_then_cosine_trajectory() -> None:
    """Check a 5-of-10-epoch linear warmup to base_lr 1.0, then cosine down to eta_min 0."""
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_epochs=5, max_epochs=10)

    observed = []
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        observed.append(scheduler.get_last_lr()[0])

    warmup = [0.25, 0.5, 0.75, 1.0, 1.0]
    cosine = [0.5 * (1 + math.cos(math.pi * k / 5)) for k in range(1, 6)]
    assert observed == pytest.approx(warmup + cosine, abs=1e-9)
    assert observed[-1] == pytest.approx(0.0, abs=1e-9)  # lands on eta_min


def test_onecycle_epoch_axis_trajectory() -> None:
    """Check epoch-denominated OneCycle: rise to max_lr, anneal to initial_lr / final_div_factor."""
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    cfg = OmegaConf.create(
        {
            "name": "onecycle",
            "max_lr": 1.0,
            "total_steps": 10,
            "pct_start": 0.2,
            "div_factor": 10.0,
            "final_div_factor": 100.0,
        }
    )
    scheduler = build_scheduler(optimizer, cfg)

    observed = [scheduler.get_last_lr()[0]]
    for _ in range(9):
        optimizer.step()
        scheduler.step()
        observed.append(scheduler.get_last_lr()[0])

    assert observed[0] == pytest.approx(0.1)  # max_lr / div_factor
    # torch's phase math peaks after pct_start * total_steps - 1 boundaries
    assert max(observed) == pytest.approx(1.0)
    assert observed.index(max(observed)) == 1
    assert observed[2:] == sorted(observed[2:], reverse=True)  # cosine anneal down
    # end anneals to initial_lr / final_div_factor
    assert observed[-1] == pytest.approx(0.1 / 100.0, rel=1e-2)


def test_registry_builds_warmup_cosine_and_rejects_unknown_names() -> None:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)

    cfg = OmegaConf.create({"name": "warmup_cosine", "warmup_epochs": 5, "max_epochs": 200})
    scheduler = build_scheduler(optimizer, cfg)
    assert isinstance(scheduler, LinearWarmupCosineAnnealingLR)
    assert scheduler.max_epochs == 200

    with pytest.raises(KeyError, match="unknown scheduler"):
        build_scheduler(optimizer, OmegaConf.create({"name": "warmup_linear"}))
