"""The vendored scOT: transformers symbols present, non-square capable."""

from __future__ import annotations

import torch

from ml.models.scot.vendor import ScOT, ScOTConfig

# Tiny non-square config: axes divide 2^(4-1) * patch 4 = 32.
TINY_CONFIG = {
    "image_size": (32, 64),
    "patch_size": 4,
    "num_channels": 3,
    "num_out_channels": 4,
    "embed_dim": 6,
    "depths": [1, 1, 1, 1],
    "num_heads": [1, 2, 3, 6],
    "window_size": 4,
    "skip_connections": [1, 1, 1, 0],  # canonical shape: one entry per stage
    "use_conditioning": False,
}


def test_vendored_scot_imports_and_runs_non_square() -> None:
    """Check that scOT imports against the installed transformers and runs on a non-square grid."""
    model = ScOT(ScOTConfig(**TINY_CONFIG))
    out = model(pixel_values=torch.randn(2, 3, 32, 64)).output
    assert out.shape == (2, 4, 32, 64)
    assert torch.isfinite(out).all()


def test_vendored_scot_backpropagates_everywhere() -> None:
    model = ScOT(ScOTConfig(**TINY_CONFIG))
    model(pixel_values=torch.randn(1, 3, 32, 64)).output.sum().backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing
