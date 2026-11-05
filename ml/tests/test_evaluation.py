"""The evaluation pipeline, offline: train tiny synthetic runs, then evaluate them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sciml_data_schema as sds
import yaml
from conftest import N_STEPS, N_TRAJ, NX, NY, make_run_config
from omegaconf import DictConfig, OmegaConf

from ml import metrics
from ml.data.stepfile import StepFile
from ml.evaluation.core import evaluate_run
from ml.training.train import run

EVAL_DEFAULTS = {
    "eval": {
        "checkpoint": "best",
        "device": "cpu",
        "batch_size": None,
        "predictions": "test",
        "train": False,
        "limit": None,
        "run_dir": None,
    }
}


def results_path(out_dir: Path) -> Path:
    """Return the run's results file, which is named after the step it scored."""
    (path,) = out_dir.glob("*_metrics.yaml")
    return path


def _eval_cfg(run_cfg: DictConfig, **overrides) -> DictConfig:
    cfg = OmegaConf.merge(run_cfg, EVAL_DEFAULTS)
    for key, value in overrides.items():
        OmegaConf.update(cfg, f"eval.{key}", value)
    assert isinstance(cfg, DictConfig)
    return cfg


@pytest.fixture
def trained_steady_run(make_step_file, tmp_path: Path) -> DictConfig:
    """Train a tiny steady run over synthetic train + inputs-only test files; return its config."""
    train_file, _ = make_step_file(with_state=True)
    test_file, _ = make_step_file(with_state=False, seed=1)
    cfg = make_run_config(train_file, tmp_path / "runs", test_file=test_file)
    run(cfg)
    return cfg


def test_metrics_yaml_layout_and_val_block(trained_steady_run) -> None:
    out_dir = evaluate_run(_eval_cfg(trained_steady_run))

    results = yaml.safe_load(results_path(out_dir).read_text())
    # Complexity at the top level, identity in the provenance block (the reference file shape)
    assert results["n_params"] > 0
    assert results["model_size_MB"] > 0
    provenance = results["_provenance"]
    assert provenance["step"] == "synthetic"
    assert provenance["model"] == "debug_cnn"
    assert provenance["paradigm"] == "steady"
    assert provenance["seed"] == 0
    assert provenance["checkpoint"] == "best.ckpt"
    # Provenance records the file's label range, the scale of the "(normed)" keys
    stats = StepFile(Path(str(trained_steady_run.step.train_file))).stats["temperature"]
    assert stats.min is not None and stats.max is not None
    assert provenance["label_range"] == pytest.approx([float(stats.min), float(stats.max)])
    assert set(results["val"]) == set(metrics.RESULT_KEYS)
    # No labeled test file -> no test block, no train flag -> no train block.
    assert "test" not in results
    assert "train" not in results
    assert "limit" not in results


def test_eval_batch_size_is_deployment_not_protocol(trained_steady_run) -> None:
    """Check that capping ``eval.batch_size`` leaves every metric unchanged."""
    out_dir = evaluate_run(_eval_cfg(trained_steady_run))
    baseline = yaml.safe_load(results_path(out_dir).read_text())

    out_dir = evaluate_run(_eval_cfg(trained_steady_run, batch_size=1))
    capped = yaml.safe_load(results_path(out_dir).read_text())

    assert capped["val"] == pytest.approx(baseline["val"])


def test_test_predictions_are_schema_files_with_provenance(trained_steady_run) -> None:
    out_dir = evaluate_run(_eval_cfg(trained_steady_run))

    predictions = sds.read_dataset(out_dir / "predictions_test.h5")
    predictions.validate()
    field = predictions.fields[0]
    assert field.name == "temperature" and field.role == "state"
    assert field.data.shape == (N_TRAJ, 4, NX, NY)
    assert predictions.provenance["paradigm"] == "steady"
    assert predictions.provenance["checkpoint"] == "best.ckpt"


def test_labeled_test_file_yields_a_test_block(trained_steady_run, make_step_file) -> None:
    # The privileged-labels path: a labeled test file next to the inputs-only one.
    labeled, _ = make_step_file(with_state=True, seed=1, name="labeled.h5")
    cfg = _eval_cfg(trained_steady_run)
    OmegaConf.update(cfg, "step.test_labeled_file", str(labeled))

    results = yaml.safe_load(results_path(evaluate_run(cfg)).read_text())
    assert set(results["test"]) == set(metrics.RESULT_KEYS)


def test_eval_knobs(trained_steady_run) -> None:
    # predictions=none writes no tensors; limit is recorded; last checkpoint loads.
    out_dir = evaluate_run(
        _eval_cfg(trained_steady_run, predictions="none", limit=1, checkpoint="last")
    )

    assert not (out_dir / "predictions_test.h5").exists()
    results = yaml.safe_load(results_path(out_dir).read_text())
    assert results["_provenance"]["limit"] == 1
    assert results["_provenance"]["checkpoint"] == "last.ckpt"

    with pytest.raises(ValueError, match="predictions mode"):
        evaluate_run(_eval_cfg(trained_steady_run, predictions="everything"))


def test_predictions_all_includes_val(trained_steady_run) -> None:
    out_dir = evaluate_run(_eval_cfg(trained_steady_run, predictions="all"))

    val_predictions = sds.read_dataset(out_dir / "predictions_val.h5")
    # val_fraction 0.34 of 6 trajectories -> 2 validation trajectories.
    assert val_predictions.n_trajectories == 2


def test_ar_run_evaluates_via_rollout(make_step_file, tmp_path: Path) -> None:
    train_file, _ = make_step_file(with_state=True)
    test_file, _ = make_step_file(with_state=False, seed=1)
    cfg = make_run_config(train_file, tmp_path / "runs", paradigm="ar", test_file=test_file)
    run(cfg)

    out_dir = evaluate_run(_eval_cfg(cfg))
    results = yaml.safe_load(results_path(out_dir).read_text())
    assert results["_provenance"]["paradigm"] == "ar"
    assert set(results["val"]) == set(metrics.RESULT_KEYS)

    # AR test predictions come from self-starting rollouts over the seeds.
    predictions = sds.read_dataset(out_dir / "predictions_test.h5")
    assert predictions.fields[0].data.shape == (N_TRAJ, 4, NX, NY)
    assert predictions.coords["time"].shape == (4,)
    assert N_STEPS >= 4  # sanity: the synthetic timeline covers the evaluated cycle


def test_ar_data_seeded_run_evaluates_against_a_labeled_test_file(
    make_ivp_file, tmp_path: Path
) -> None:
    """Check a data-seeded AR run scoring every snapshot against a labeled-only test file."""
    train_file, _ = make_ivp_file(n_steps=N_STEPS)
    labeled_test, _ = make_ivp_file(n_steps=N_STEPS, seed=1, name="ivp_test_labeled.h5")
    cfg = make_run_config(
        train_file, tmp_path / "runs", paradigm="ar", window={"t_in": 2, "t_out": 1, "stride": 1}
    )
    cfg.paradigm.rollout_seed = "data"
    cfg.paradigm.eval_snapshots = "all"
    cfg.step.metric_set = metrics.PDEBENCH_METRICS
    run(cfg)

    eval_cfg = _eval_cfg(cfg, predictions="all")
    OmegaConf.update(eval_cfg, "step.test_labeled_file", str(labeled_test))
    out_dir = evaluate_run(eval_cfg)

    results = yaml.safe_load(results_path(out_dir).read_text())
    # The PDE-surrogate metric set: nRMSE and raw-unit errors, no plume metrics.
    assert set(results["val"]) == set(metrics.RESULT_KEYS_PDEBENCH)
    assert set(results["test"]) == set(metrics.RESULT_KEYS_PDEBENCH)  # no test_file needed
    assert results["val"][metrics.KEY_NRMSE] >= 0.0
    assert not (out_dir / "predictions_test.h5").exists()  # nothing unlabeled to predict

    # Val predictions cover every post-seed snapshot under the dataset's field name and unit
    predictions = sds.read_dataset(out_dir / "predictions_val.h5")
    predictions.validate()
    field = predictions.fields[0]
    assert field.name == "water_depth"
    assert field.unit == "m"
    assert field.data.shape == (2, N_STEPS - 2, NX, NY)
    assert predictions.coords["time"].shape == (N_STEPS - 2,)


def test_steady_initial_state_run_round_trips_through_train_and_eval(
    make_ivp_file, tmp_path: Path
) -> None:
    """Check that eval carries ``input_source`` over from the run snapshot.

    The statics path would have zero input channels on this file, so a completed
    eval shows the knob was carried over.
    """
    train_file, _ = make_ivp_file(n_steps=N_STEPS)
    cfg = make_run_config(train_file, tmp_path / "runs")
    cfg.paradigm.input_source = "initial_state"
    cfg.step.metric_set = metrics.PDEBENCH_METRICS
    run(cfg)

    results = yaml.safe_load(
        results_path(evaluate_run(_eval_cfg(cfg, predictions="none"))).read_text()
    )

    assert results["_provenance"]["paradigm"] == "steady"
    assert set(results["val"]) == set(metrics.RESULT_KEYS_PDEBENCH)


def test_vendored_model_round_trips_through_train_and_eval(make_step_file, tmp_path: Path) -> None:
    """Check that a vendored model's checkpoint loads in eval.

    TFNO's upstream BaseModel injects an unprefixed ``_metadata`` key into its state
    dict, which Lightning's strict load would reject.
    """
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")
    cfg.model = OmegaConf.create(
        {
            "name": "tfno",
            "hidden_channels": 8,
            "n_modes": [4, 4],
            "n_layers": 1,
            "factorization": "tucker",
            "rank": 0.1,
            "implementation": "factorized",
            "domain_padding": None,
            "budget_check": False,
            "window": {"t_in": 1, "t_out": 1, "stride": 1},
            "training": cfg.model.training,
        }
    )
    run(cfg)

    results = yaml.safe_load(results_path(evaluate_run(_eval_cfg(cfg))).read_text())
    assert results["_provenance"]["model"] == "tfno"
    assert set(results["val"]) == set(metrics.RESULT_KEYS)


def test_steady_eval_scores_the_final_cycle_with_wider_targets(
    make_step_file, tmp_path: Path
) -> None:
    """Check that steady predictions are sliced to the final cycle when targets exceed 4."""
    train_file, _ = make_step_file(with_state=True)
    cfg = make_run_config(train_file, tmp_path / "runs")
    cfg.paradigm.target_snapshots = 6
    run(cfg)

    results = yaml.safe_load(results_path(evaluate_run(_eval_cfg(cfg))).read_text())
    assert set(results["val"]) == set(metrics.RESULT_KEYS)


def test_missing_run_raises(trained_steady_run) -> None:
    cfg = _eval_cfg(trained_steady_run)
    OmegaConf.update(cfg, "model.name", "never_trained")
    with pytest.raises(FileNotFoundError, match="snapshot"):
        evaluate_run(cfg)


def test_labeled_test_file_is_found_by_the_naming_convention(make_step_file, tmp_path) -> None:
    """Check that eval finds ``step<n>_test_labeled.h5`` beside ``step<n>_test.h5`` by name."""
    train_file, _ = make_step_file(with_state=True)
    test_file, _ = make_step_file(with_state=False, seed=1, name="step1_test.h5")
    cfg = make_run_config(train_file, tmp_path / "runs", test_file=test_file)
    run(cfg)

    # Without the labels there is no test block at all...
    before = yaml.safe_load(results_path(evaluate_run(_eval_cfg(cfg))).read_text())
    assert "test" not in before

    # ...and dropping the labeled file next door is the whole handover.
    make_step_file(with_state=True, seed=1, name="step1_test_labeled.h5")
    after = yaml.safe_load(results_path(evaluate_run(_eval_cfg(cfg))).read_text())

    assert set(after["test"]) == set(metrics.RESULT_KEYS)


def test_the_convention_ignores_a_file_that_only_looks_like_the_test_split(
    make_step_file, tmp_path
) -> None:
    """Check that a test file not named ``*_test.h5`` is not treated as its own labels."""
    train_file, _ = make_step_file(with_state=True)
    test_file, _ = make_step_file(with_state=False, seed=1, name="inputs.h5")
    cfg = make_run_config(train_file, tmp_path / "runs", test_file=test_file)
    run(cfg)

    results = yaml.safe_load(results_path(evaluate_run(_eval_cfg(cfg))).read_text())

    assert "test" not in results


def test_a_configured_but_missing_labeled_file_raises(trained_steady_run) -> None:
    """Check that a configured but nonexistent labeled path raises."""
    cfg = _eval_cfg(trained_steady_run)
    OmegaConf.update(cfg, "step.test_labeled_file", "datasets/nope/step1_test_labeled.h5")

    with pytest.raises(FileNotFoundError, match="test_labeled_file missing"):
        evaluate_run(cfg)


def test_background_seeded_ar_scores_a_labeled_test_file(make_step_file, tmp_path) -> None:
    """Check that a background-seeded AR run scores against labels added after training."""
    train_file, _ = make_step_file(with_state=True)
    test_file, _ = make_step_file(with_state=False, seed=1)
    cfg = make_run_config(train_file, tmp_path / "runs", paradigm="ar", test_file=test_file)
    assert cfg.paradigm.rollout_seed == "background"
    run(cfg)

    labeled, _ = make_step_file(
        with_state=True, seed=1, name=Path(test_file).name.replace("_test", "_test_labeled")
    )
    eval_cfg = _eval_cfg(cfg)
    OmegaConf.update(eval_cfg, "step.test_labeled_file", str(labeled))

    results = yaml.safe_load(results_path(evaluate_run(eval_cfg)).read_text())

    assert set(results["test"]) == set(metrics.RESULT_KEYS)
    # The rollout self-starts, so no seed frame comes from the labels
    assert results["_provenance"]["paradigm"] == "ar"


def test_diagnostics_sit_beside_the_split_blocks(trained_steady_run) -> None:
    """Check that split blocks hold only official keys and diagnostics sit under the same names."""
    results = yaml.safe_load(results_path(evaluate_run(_eval_cfg(trained_steady_run))).read_text())

    assert set(results["val"]) == set(metrics.RESULT_KEYS)
    assert set(results["_provenance"]["diagnostics"]) <= {"val", "train", "test"}

    pooled = results["_provenance"]["diagnostics"]["val"]["pooled"]
    for key in (metrics.KEY_MASKED_MAE, metrics.KEY_SHAPE_MISMATCH):
        assert metrics.pooled_key(key) in pooled
    # The pooled names are distinct from the official ones, so nothing can collide.
    assert not set(pooled) & set(metrics.RESULT_KEYS)


def test_evaluated_slice_selects_the_final_cycle(make_step_file) -> None:
    """Check that ``last4`` selects the last four, evenly spaced, stored snapshots."""
    from ml.data.stepfile import StepFile
    from ml.training.rollout import evaluated_slice

    path, _ = make_step_file(with_state=True)
    days = StepFile(path).snapshot_days

    window = evaluated_slice("last4")
    assert window == slice(-4, None)
    assert len(days[window]) == 4
    assert list(days[window]) == list(days[-4:])

    # Evenly spaced, so the window is one cycle rather than a ragged tail.
    spacing = set(np.diff(days[window]))
    assert len(spacing) == 1

    # `all` scores every stored snapshot (the PDEBench policy).
    assert len(days[evaluated_slice("all")]) == N_STEPS

    with pytest.raises(ValueError):
        evaluated_slice("last8")  # type: ignore[arg-type]  # unknown windows raise
