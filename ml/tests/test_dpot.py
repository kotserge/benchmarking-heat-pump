"""The vendored DPOT: non-square capable; only the unused cls_head is grad-free."""

from __future__ import annotations

import pytest
import torch

from ml.models.dpot.vendor import DPOTNet
from ml.models.dpot.vendor.dpot import AFNO2D

TINY_KWARGS = {
    "img_size": (16, 24),  # per-axis (the vendored generalization)
    "patch_size": 4,
    "in_channels": 3,
    "out_channels": 4,
    "in_timesteps": 1,
    "out_timesteps": 1,
    "embed_dim": 16,
    "depth": 2,
    "modes": 3,  # ceiling: min(4, 6 // 2 + 1) = 4
    "n_blocks": 4,
    "n_cls": 1,
}


def test_vendored_dpot_forward_non_square() -> None:
    model = DPOTNet(**TINY_KWARGS)
    prediction, cls_pred = model(torch.randn(2, 16, 24, 1, 3))  # (B, X, Y, T, C)
    assert prediction.shape == (2, 16, 24, 1, 4)
    assert cls_pred.shape == (2, 1)
    assert torch.isfinite(prediction).all()


def test_vendored_afno_mode_band_is_orientation_symmetric() -> None:
    """Check that a +f diagonal wave and its -f mirror both fall inside the processed band.

    The AFNO biases emit a constant band-limited pattern for any zero-band input, so
    "unprocessed" means output - input equals the zero-input response.
    """
    torch.manual_seed(0)
    afno = AFNO2D(width=8, num_blocks=4, modes=5)  # H=16: band rows 0-4 and 12-15
    baseline = afno(torch.zeros(1, 16, 24, 8))

    def wave(freq_x: int) -> torch.Tensor:
        i = torch.arange(16.0).view(-1, 1)
        j = torch.arange(24.0).view(1, -1)
        field = torch.cos(2 * torch.pi * (freq_x * i / 16 + 2 * j / 24))
        return field.expand(1, 8, 16, 24).permute(0, 2, 3, 1).contiguous()

    for freq_x in (3, -3):  # +3 (head band) and its mirror -3 (tail band)
        x = wave(freq_x)
        residual = afno(x) - x
        assert not torch.allclose(residual, baseline, atol=1e-5), freq_x

    # Outside the symmetric band the mixer must still truncate (residual only).
    x = wave(-6)
    assert torch.allclose(afno(x) - x, baseline, atol=1e-5)


def test_vendored_dpot_gradients_miss_only_the_cls_head() -> None:
    # With cls_pred unused, exactly the cls_head parameters stay grad-free.
    model = DPOTNet(**TINY_KWARGS)
    prediction, _ = model(torch.randn(1, 16, 24, 1, 3))
    prediction.sum().backward()
    missing = {n for n, p in model.named_parameters() if p.requires_grad and p.grad is None}
    assert missing == {n for n, _ in model.named_parameters() if n.startswith("cls_head.")}


# Per-step sizing _______


def _composed(overrides: list[str]):
    from hydra import compose, initialize_config_dir

    from ml.training.train import CONFIG_PATH

    with initialize_config_dir(version_base=None, config_dir=CONFIG_PATH):
        return compose(config_name="config", overrides=overrides)


def test_model_step_specialization_selects_per_step_embed_dim() -> None:
    """Check that the model_step group resizes DPOT at steps 2/3 and leaves other cells alone."""
    assert _composed(["model=dpot", "step=step1"]).model.embed_dim == 1024
    assert _composed(["model=dpot", "step=step2"]).model.embed_dim == 800
    assert _composed(["model=dpot", "step=step3"]).model.embed_dim == 384
    assert _composed(["model=tfno", "step=step2"]).model.hidden_channels == 176


@pytest.mark.parametrize(("step", "grid"), [("step2", (1280, 1280)), ("step3", (2560, 2560))])
def test_dpot_specializations_hold_the_budget(step: str, grid: tuple[int, int]) -> None:
    """Check that DPOT's per-step builds pass the registry's 44M +/- 10% budget check."""
    from ml.models import ModelIO, build_model

    cfg = _composed(["model=dpot", f"step={step}"])
    statics = tuple(f"field_{i}" for i in range(6))
    io = ModelIO(6, 1, 1, grid=grid, static_fields=statics)
    model = build_model(cfg.model, cfg.budget, paradigm="ar", io=io)
    del model
