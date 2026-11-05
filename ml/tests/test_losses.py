"""Hand-computed cases for the vendored relative losses and their registry entries."""

from __future__ import annotations

import pytest
import torch

from ml.training._base import build_loss
from ml.training.losses import FiniteDiff, RelativeH1Loss, RelativeL1Loss, RelativeL2Loss

# A constant-offset case with known norms: ||target|| = 6, ||diff|| = 2.
TARGET = torch.full((1, 1, 2, 2), 3.0)
OFFSET_PREDICTION = TARGET + 1.0


def test_relative_l2_exact_match_is_zero() -> None:
    loss = RelativeL2Loss()(TARGET.clone(), TARGET.clone())
    assert loss.item() == pytest.approx(0.0)


def test_relative_l2_hand_case() -> None:
    # sqrt(4 * 1) / sqrt(4 * 9) = 2/6.
    loss = RelativeL2Loss()(OFFSET_PREDICTION, TARGET)
    assert loss.item() == pytest.approx(1.0 / 3.0, rel=1e-5)


def test_relative_l2_is_scale_invariant() -> None:
    reference = RelativeL2Loss()(OFFSET_PREDICTION, TARGET)
    scaled = RelativeL2Loss()(7.0 * OFFSET_PREDICTION, 7.0 * TARGET)
    assert scaled.item() == pytest.approx(reference.item(), rel=1e-5)


def test_relative_l2_mean_reduces_over_batch_and_channels() -> None:
    # Sample 1: the 1/3 hand case; sample 2: exact -> mean over the batch = 1/6.
    prediction = torch.cat([OFFSET_PREDICTION, TARGET])
    target = torch.cat([TARGET, TARGET])
    loss = RelativeL2Loss()(prediction, target)
    assert loss.item() == pytest.approx(1.0 / 6.0, rel=1e-5)


def test_relative_l1_hand_case() -> None:
    # sum|diff| / sum|target| = 4 / 12 (the paper's eq.-70 shape per field).
    loss = RelativeL1Loss()(OFFSET_PREDICTION, TARGET)
    assert loss.item() == pytest.approx(1.0 / 3.0, rel=1e-5)
    assert RelativeL1Loss()(TARGET.clone(), TARGET.clone()).item() == pytest.approx(0.0)


def test_finite_diff_exact_on_linear_ramp() -> None:
    """Check that a plane with slopes (2, -3) differentiates to constants, boundaries included."""
    hx, hy = 0.5, 0.25
    x = torch.arange(5, dtype=torch.float32) * hx
    y = torch.arange(6, dtype=torch.float32) * hy
    grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
    u = 2.0 * grid_x - 3.0 * grid_y

    fd = FiniteDiff(dim=2, h=(hx, hy), periodic_in_x=False, periodic_in_y=False)
    assert torch.allclose(fd.dx(u), torch.full_like(u, 2.0), atol=1e-5)
    assert torch.allclose(fd.dy(u), torch.full_like(u, -3.0), atol=1e-5)


def test_relative_h1_constant_fields_reduce_to_value_term() -> None:
    # Constant fields have zero gradients: rel H1 = |c_pred - c_target| / |c_target|.
    target = torch.full((1, 1, 4, 4), 2.0)
    prediction = torch.full((1, 1, 4, 4), 3.0)
    loss = RelativeH1Loss()(prediction, target)
    assert loss.item() == pytest.approx(0.5, rel=1e-5)


def test_relative_h1_zero_prediction_is_one() -> None:
    """Check that a zero prediction gives relative H1 of exactly 1 on a non-constant target."""
    x = torch.arange(5, dtype=torch.float32)
    grid_x, grid_y = torch.meshgrid(x, x, indexing="ij")
    target = (1.5 * grid_x + 0.5 * grid_y).reshape(1, 1, 5, 5)
    loss = RelativeH1Loss()(torch.zeros_like(target), target)
    assert loss.item() == pytest.approx(1.0, rel=1e-5)


def test_registry_builds_the_new_losses_and_rejects_unknown_names() -> None:
    assert isinstance(build_loss("l2rel"), RelativeL2Loss)
    assert isinstance(build_loss("l1rel"), RelativeL1Loss)
    assert isinstance(build_loss("h1"), RelativeH1Loss)
    with pytest.raises(KeyError, match="unknown loss"):
        build_loss("h2")


def test_nmse_matches_hand_computation() -> None:
    """Check MPP's NMSE (per-field MSE over the target's mean square) against hand values."""
    # Target mean square (9+16)/4 = 6.25; a uniform +1 error has mean square 1 -> 0.16
    loss = build_loss("nmse")
    target = torch.tensor([[[[3.0, 4.0], [0.0, 0.0]]]])
    assert loss(target + 1.0, target).item() == pytest.approx(0.16)
    assert loss(target.clone(), target).item() == pytest.approx(0.0)

    # NMSE is the square of the per-field relative L2
    relative = build_loss("l2rel")
    assert loss(target + 1.0, target).item() == pytest.approx(
        relative(target + 1.0, target).item() ** 2, rel=1e-5
    )


def test_nmse_survives_an_all_zero_target() -> None:
    # The eps stabilizer keeps a zero field finite instead of producing inf.
    loss = build_loss("nmse")
    zeros = torch.zeros(1, 1, 2, 2)
    assert torch.isfinite(loss(zeros + 1.0, zeros))
