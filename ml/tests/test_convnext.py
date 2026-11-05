"""The vendored ConvNeXt UNet: complete, forward-capable, and backpropagates."""

from __future__ import annotations

import torch

from ml.models.convnext.vendor import UNetConvNext


def test_vendored_unet_forward_shapes_non_square() -> None:
    # Grid axes divisible by 2^stages (default 4) — the U-Net's only shape demand.
    model = UNetConvNext(dim_in=3, dim_out=2, n_spatial_dims=2, init_features=8)
    out = model(torch.randn(2, 3, 32, 48))
    assert out.shape == (2, 2, 32, 48)
    assert torch.isfinite(out).all()


def test_vendored_unet_backpropagates_everywhere_but_resample_biases() -> None:
    """Check that only the 8 resample-layer biases (4 encoder + 4 decoder) stay gradient-free.

    The vendored channels_first "LayerNorm" in the resample layers computes
    ``F.normalize(x) * weight`` and never uses its bias.
    """
    model = UNetConvNext(dim_in=1, dim_out=1, n_spatial_dims=2, init_features=8)
    model(torch.randn(1, 1, 16, 16)).sum().backward()
    missing = {n for n, p in model.named_parameters() if p.requires_grad and p.grad is None}
    expected = {
        f"{coder}.{i}.resample.block.0.bias" for coder in ("encoder", "decoder") for i in range(4)
    }
    assert missing == expected
