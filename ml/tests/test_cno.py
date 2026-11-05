"""The vendored vanilla CNO2d: non-square capable and backpropagates."""

from __future__ import annotations

import torch

from ml.models.cno.vendor import CNO2d


def test_vendored_cno_forward_non_square() -> None:
    # 32 x 48 divides 2^N_layers = 4 — the per-axis generalization at work.
    model = CNO2d(
        in_dim=3, out_dim=2, size=(32, 48), N_layers=2, N_res=1, N_res_neck=1, channel_multiplier=8
    )
    out = model(torch.randn(2, 3, 32, 48))
    assert out.shape == (2, 2, 32, 48)
    assert torch.isfinite(out).all()


def test_vendored_cno_backpropagates_everywhere() -> None:
    model = CNO2d(
        in_dim=1, out_dim=1, size=(16, 24), N_layers=2, N_res=1, N_res_neck=1, channel_multiplier=8
    )
    model(torch.randn(2, 1, 16, 24)).sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing
