"""AbortOnDivergence: a non-finite or exploding training loss raises instead of finishing."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from conftest import make_run_config

from ml.training.callbacks import AbortOnDivergence


class _StubTrainer:
    """Only what the callback reads for its message."""

    current_epoch = 3
    world_size = 1


def _fire(outputs, batch_idx: int = 0) -> None:
    """Invoke the hook the way Lightning does, with stand-ins for the run."""
    callback = AbortOnDivergence()
    callback.on_train_batch_end(_StubTrainer(), None, outputs, None, batch_idx)  # type: ignore[arg-type]


def test_finite_losses_pass() -> None:
    for outputs in (torch.tensor(0.5), {"loss": torch.tensor(1e-9)}, None, {}):
        _fire(outputs)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_loss_aborts(value: float) -> None:
    with pytest.raises(RuntimeError, match="training loss not finite"):
        _fire({"loss": torch.tensor(value)}, batch_idx=7)


def test_a_diverging_run_fails_instead_of_writing_a_checkpoint(
    make_step_file, tmp_path: Path
) -> None:
    """Check end to end that a diverging learning rate aborts the run before the last epoch."""
    from ml.training.train import run

    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs", epochs=2)
    cfg.model.training.optimizer.lr = 1e30  # diverges within the first steps

    with pytest.raises(RuntimeError, match="not finite"):
        run(cfg)


# Finite explosion _______


def _run_losses(values: list[float], **kwargs) -> str | None:
    """Feed a loss sequence through the callback; return the abort message, if any."""
    callback = AbortOnDivergence(**kwargs)
    for step, value in enumerate(values):
        try:
            callback.on_train_batch_end(  # type: ignore[arg-type]  # stand-ins for the run
                _StubTrainer(),  # type: ignore[arg-type]
                None,  # type: ignore[arg-type]
                {"loss": torch.tensor(value)},
                None,
                step,
            )
        except RuntimeError as error:
            return str(error)
    return None


def test_a_finite_explosion_aborts() -> None:
    # FFNO's shape: ~1.0 for a while, then orders of magnitude larger while finite.
    message = _run_losses([1.0] * 60 + [3.26e9], grace_steps=50)
    assert message is not None
    assert "over 1e+04x its opening value" in message


def test_a_converging_run_is_never_flagged() -> None:
    """Check that a falling loss never trips the threshold anchored on the opening value."""
    decaying = [1.0 / (1 + step) for step in range(400)]
    assert _run_losses(decaying, grace_steps=50) is None

    # Even a late 100x spike over a converged loss stays under the opening anchor.
    assert _run_losses([*decaying, decaying[-1] * 100], grace_steps=50) is None


def test_the_grace_window_sets_the_reference() -> None:
    """Check that the reference is the grace window's largest loss, not a freak-low first batch."""
    assert _run_losses([1e-6, *([2.0] * 20), 5.0], grace_steps=10) is None


def test_the_explosion_check_can_be_disabled() -> None:
    assert _run_losses([1.0] * 60 + [1e30], grace_steps=50, factor=float("inf")) is None
    # ...but a NaN still aborts, whatever the factor.
    message = _run_losses([1.0] * 60 + [float("nan")], grace_steps=50, factor=float("inf"))
    assert message is not None and "not finite" in message


def test_a_nonsensical_factor_is_refused() -> None:
    with pytest.raises(ValueError, match="must exceed 1"):
        AbortOnDivergence(factor=1.0)
