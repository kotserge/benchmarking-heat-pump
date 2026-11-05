"""The vendored FFNO subtree: complete, forward-capable, and backpropagates."""

from __future__ import annotations

import torch

from ml.models.ffno.vendor import FNOFactorized2DBlock

# The flagship flags at toy size (share_weight/ff_weight_norm exercised).
TINY_KWARGS = {
    "modes": 4,
    "width": 8,
    "input_dim": 3,
    "n_layers": 2,
    "share_weight": True,
    "factor": 4,
    "ff_weight_norm": True,
    "gain": 0.1,
    "output_dim": 4,  # the vendored parameterization
}


def test_vendored_ffno_forward_shapes_non_square() -> None:
    model = FNOFactorized2DBlock(**TINY_KWARGS)
    out = model(torch.randn(2, 12, 20, 3))  # channels-last (B, H, W, C)
    assert out["forecast"].shape == (2, 12, 20, 4)
    assert torch.isfinite(out["forecast"]).all()


def test_vendored_ffno_backpropagates_everywhere() -> None:
    model = FNOFactorized2DBlock(**TINY_KWARGS)
    model(torch.randn(1, 8, 8, 3))["forecast"].sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing
