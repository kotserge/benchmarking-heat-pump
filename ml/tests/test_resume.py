"""Resume, the status sidecar and the step cap.

The three interlocks: a relaunch without ``trainer.resume`` refuses an existing run;
``resume=auto`` continues under the checkpoint names `ml-eval` resolves; a resumed
segment with a different recipe raises; an aborted run records ``aborted`` in its
status sidecar.

Offline throughout: the synthetic step file and the debug model, no cluster.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from conftest import make_run_config
from lightning.pytorch import Callback, LightningModule, Trainer

from ml.training import train as train_module
from ml.training.callbacks import STATUS_FILE, read_status
from ml.training.train import run


class _StopAfterEpochs(Callback):
    """End the fit loop after ``epochs`` epochs, whatever the configured horizon.

    Stands in for a walltime kill: the next segment finds a `last.ckpt` short of the
    horizon under an unchanged config, which is what the resume path reads.
    """

    def __init__(self, epochs: int) -> None:
        self._epochs = epochs

    def on_train_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        # `current_epoch` increments after the epoch-end hooks
        if trainer.current_epoch + 1 >= self._epochs:
            trainer.should_stop = True


@pytest.fixture
def stop_after(monkeypatch: pytest.MonkeyPatch):
    """Return a factory that arms the *next* ``run()`` to stop after a given number of epochs."""

    def arm(epochs: int) -> None:
        real_trainer = train_module.Trainer

        def patched(**kwargs: Any) -> Trainer:
            kwargs["callbacks"] = [*kwargs["callbacks"], _StopAfterEpochs(epochs)]
            return real_trainer(**kwargs)

        monkeypatch.setattr(train_module, "Trainer", patched)

    return arm


def _status(run_dir: Path) -> dict[str, Any]:
    record = read_status(run_dir)
    assert record is not None, f"no {STATUS_FILE} in {run_dir}"
    return record


# Interlocks _______


def test_off_refuses_an_existing_checkpoint_and_names_both_escapes(
    make_step_file, tmp_path: Path
) -> None:
    """Check that rerunning into an existing run dir raises, naming ``trainer.resume=auto``."""
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")
    run_dir = run(cfg)

    with pytest.raises(FileExistsError) as excinfo:
        run(cfg)

    message = str(excinfo.value)
    assert "trainer.resume=auto" in message
    assert str(run_dir) in message


def test_auto_resumes_and_never_forks_the_checkpoint_names(
    make_step_file, tmp_path: Path, stop_after
) -> None:
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs", epochs=2)

    # Segment one: stopped one epoch short of the horizon
    stop_after(1)
    run_dir = run(cfg)
    assert _status(run_dir)["epochs_completed"] == 1

    # Segment two: the same config with only `resume` changed
    cfg.trainer.resume = "auto"
    assert run(cfg) == run_dir

    record = _status(run_dir)
    assert record["epochs_completed"] == 2, "the second segment must continue, not restart"
    assert record["state"] == "finished"

    # The names `ml-eval` resolves, and nothing beside them.
    assert sorted(p.name for p in (run_dir / "checkpoints").iterdir()) == [
        "best.ckpt",
        "last.ckpt",
    ]


def test_a_resumed_segment_may_not_re_document_the_run(
    make_step_file, tmp_path: Path, stop_after
) -> None:
    """Check that resuming with a different recipe raises instead of overwriting the snapshot."""
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs", epochs=2)

    stop_after(1)
    run(cfg)

    cfg.trainer.resume = "auto"
    cfg.model.training.optimizer.lr = 5.0e-3
    with pytest.raises(ValueError, match="model.training.optimizer.lr"):
        run(cfg)


def test_an_aborted_run_says_so_on_disk(make_step_file, tmp_path: Path) -> None:
    """Check that a diverging run writes state "aborted" and the error to its status sidecar."""
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs", epochs=2)
    cfg.model.training.optimizer.lr = 1e30  # diverges within the first steps

    with pytest.raises(RuntimeError, match="not finite"):
        run(cfg)

    run_dir = Path(str(cfg.runs_root)) / "synthetic" / "debug_cnn" / "steady" / "seed0"
    record = _status(run_dir)
    assert record["state"] == "aborted"
    assert "not finite" in str(record["error"])


# Other resume modes and the status sidecar _______


def test_auto_on_a_fresh_run_directory_starts_from_scratch(make_step_file, tmp_path: Path) -> None:
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")
    cfg.trainer.resume = "auto"

    run_dir = run(cfg)
    assert _status(run_dir)["state"] == "finished"


def test_an_explicit_checkpoint_path_resumes_and_a_missing_one_fails(
    make_step_file, tmp_path: Path, stop_after
) -> None:
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs", epochs=2)

    stop_after(1)
    run_dir = run(cfg)

    cfg.trainer.resume = str(run_dir / "checkpoints" / "last.ckpt")
    assert _status(run(cfg))["epochs_completed"] == 2

    cfg.trainer.resume = str(tmp_path / "nowhere.ckpt")
    with pytest.raises(FileNotFoundError, match="nowhere.ckpt"):
        run(cfg)


def test_an_unquoted_yaml_off_is_reported_as_the_boolean_it_is(
    make_step_file, tmp_path: Path
) -> None:
    """Check that YAML ``resume: off`` (a boolean False) raises a TypeError naming the boolean."""
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")
    cfg.trainer.resume = False

    with pytest.raises(TypeError, match="boolean"):
        run(cfg)


def test_max_steps_caps_a_run_short_of_its_epoch_horizon(make_step_file, tmp_path: Path) -> None:
    """Check that ``trainer.max_steps`` stops a run before its epoch horizon."""
    # Two optimizer steps per epoch (4 trajectories, batch 2): step 3 is inside epoch 2 of 5
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs", epochs=5)
    cfg.trainer.max_steps = 3

    record = _status(run(cfg))
    assert record["global_step"] == 3
    assert record["epochs_completed"] < 5


def test_the_status_sidecar_carries_the_states_and_their_timestamps(
    make_step_file, tmp_path: Path
) -> None:
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")

    run_dir = run(cfg)

    # Read as plain YAML too: the chain's scripts parse this file without torch.
    record = yaml.safe_load((run_dir / STATUS_FILE).read_text())
    assert record["state"] == "finished"
    assert record["epochs_completed"] == 1
    assert record["started"] <= record["updated"]
    assert "error" not in record
