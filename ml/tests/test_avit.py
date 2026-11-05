"""The vendored AViT: non-square capable at T=1, fully backpropagating."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from ml.models.avit.vendor import AViT, build_spacetime_block

PARAMS = SimpleNamespace(
    block_type="axial",
    time_type="attention",
    space_type="axial_attention",
    bias_type="rel",
    embed_dim=16,
    num_heads=2,
    gradient_checkpointing=False,
)


def _tiny_avit(n_states: int = 3) -> AViT:
    return AViT(
        patch_size=(16, 16),
        embed_dim=PARAMS.embed_dim,
        processor_blocks=2,
        n_states=n_states,
        override_block=build_spacetime_block(PARAMS),
    )


def test_vendored_avit_forward_non_square_single_frame() -> None:
    model = _tiny_avit()
    x = torch.randn(1, 2, 3, 32, 48)  # (T=1, B, C, H, W); axes divide 16
    labels = [torch.arange(3)]
    bcs = torch.zeros(1, 2)  # open boundaries on both axes
    out = model(x, labels, bcs)
    assert out.shape == (2, 3, 32, 48)
    assert torch.isfinite(out).all()


def test_vendored_avit_uniform_seed_is_not_pinned_to_the_mean() -> None:
    """Check that a spatially uniform seed channel still yields a deviating output and gradient.

    The uniform channel is the background frame a self-starting rollout begins from.
    """
    torch.manual_seed(0)
    model = _tiny_avit()

    # Channel 0 uniform (the seed state); the other channels carry structure.
    x = torch.randn(1, 2, 3, 32, 48)
    x[:, :, 0] = 0.5
    out = model(x, [torch.arange(3)], torch.zeros(1, 2))

    deviation = (out[:, 0] - 0.5).abs().max()
    assert deviation > 1e-4, f"seed-channel output still pinned (max dev {deviation:.2e})"

    # And the window must produce a real learning signal, not a ~1e-7 one.
    x.requires_grad_()
    model(x, [torch.arange(3)], torch.zeros(1, 2))[:, 0].sum().backward()
    assert x.grad is not None and x.grad.abs().max() > 1e-4


def test_vendored_avit_gradients_miss_only_rms_norm_biases() -> None:
    """Check that only the unused RMSInstanceNorm2d biases stay gradient-free."""
    model = _tiny_avit()
    out = model(torch.randn(1, 1, 3, 32, 48), [torch.arange(3)], torch.zeros(1, 2))
    out.sum().backward()
    missing = {n for n, p in model.named_parameters() if p.requires_grad and p.grad is None}
    assert missing and all(name.endswith(".bias") for name in missing)
    assert all("norm" in name or "proj" in name for name in missing)
