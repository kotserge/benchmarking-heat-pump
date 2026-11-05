"""The steady training path end to end, offline on synthetic step files."""

from __future__ import annotations

from pathlib import Path

from conftest import make_run_config

from ml.training.train import run


def test_steady_run_produces_the_fixed_layout(make_step_file, tmp_path: Path) -> None:
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")

    run_dir = run(cfg)

    # The run identity ml-eval and analysis/ address.
    assert run_dir.name == "seed0"
    assert run_dir.parent.parent.parent.name == "synthetic"
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "checkpoints" / "best.ckpt").exists()
    assert (run_dir / "checkpoints" / "last.ckpt").exists()
    assert (run_dir / "tb").exists()


def test_gradient_clip_knob_reaches_training(make_step_file, tmp_path: Path) -> None:
    """Check that a near-zero clip norm changes the trained weights versus no clipping."""
    import torch

    train_file, _ = make_step_file(with_state=True)

    states = []
    for label, clip in (("off", None), ("on", 1e-12)):
        cfg = make_run_config(train_file, tmp_path / f"runs_clip_{label}")
        if clip is not None:
            cfg.model.training.gradient_clip = {"value": clip, "algorithm": "norm"}
        run_dir = run(cfg)
        state = torch.load(run_dir / "checkpoints" / "last.ckpt", weights_only=False)
        states.append(state["state_dict"])

    assert any(not torch.equal(states[0][key], states[1][key]) for key in states[0])


def test_steady_run_is_seed_reproducible(make_step_file, tmp_path: Path) -> None:
    import torch

    train_file, _ = make_step_file(with_state=True)

    checkpoints = []
    for attempt in ("a", "b"):
        cfg = make_run_config(train_file, tmp_path / f"runs_{attempt}")
        run_dir = run(cfg)
        state = torch.load(run_dir / "checkpoints" / "last.ckpt", weights_only=False)
        checkpoints.append(state["state_dict"])

    for key, value in checkpoints[0].items():
        assert torch.equal(value, checkpoints[1][key]), key
