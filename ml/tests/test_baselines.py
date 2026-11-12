"""The persistence, constant and background baselines: predictions, window, results files.

Expected values are computed by hand from the published nRMSE formula, not through
the metrics module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sciml_data_schema as sds
import yaml
from conftest import IVP_STATE, N_STEPS, N_TRAJ, make_run_config
from omegaconf import DictConfig

from ml import metrics
from ml.data.split import trajectory_split
from ml.evaluation.baselines import compute_baselines, scored_snapshots

# make_run_config's split of the 6 synthetic trajectories: 2 validation, 4 training
SPLIT_SEED = 0
VAL_FRACTION = 0.34


def _hand_nrmse(prediction: np.ndarray, target: np.ndarray) -> float:
    """PDEBench's nRMSE straight from the published formula.

    Per-snapshot spatial RMSE over the label's spatial RMS, averaged over the time
    axis (Takamoto et al. 2022, eq. 4) — recomputed here so the test does not
    validate ``ml.metrics`` against itself.
    """
    error = np.sqrt(((prediction - target) ** 2).mean(axis=(-2, -1)))
    reference = np.sqrt((target**2).mean(axis=(-2, -1)))
    return float((error / reference).mean())


def _ivp_config(train_file: Path, runs_root: Path, **paradigm_overrides) -> DictConfig:
    """Build a baselines config over a synthetic initial-value file (PDEBench metric set)."""
    cfg = make_run_config(train_file, runs_root)
    cfg.step.metric_set = metrics.PDEBENCH_METRICS
    for key, value in paradigm_overrides.items():
        cfg.paradigm[key] = value
    return cfg


def _written(runs_root: Path, baseline: str, paradigm: str = "steady") -> dict:
    path = runs_root / "synthetic" / f"baseline_{baseline}" / paradigm / "seed0" / "eval"
    # Named after the step, as `ml-eval` writes it (the reference's convention).
    (results,) = path.glob("*_metrics.yaml")
    return yaml.safe_load(results.read_text())


# Predictions _______


def test_persistence_holds_the_t0_frame_over_the_scored_window(
    make_ivp_file, tmp_path: Path
) -> None:
    path, arrays = make_ivp_file(n_steps=N_STEPS)
    runs_root = tmp_path / "runs"
    compute_baselines(_ivp_config(path, runs_root))

    # The bar: each val trajectory's own first frame, held over the last four.
    _, val_idx = trajectory_split(N_TRAJ, seed=SPLIT_SEED, val_fraction=VAL_FRACTION)
    state = arrays[IVP_STATE]
    expected = float(
        np.mean(
            [
                _hand_nrmse(np.repeat(state[t, 0][np.newaxis], 4, axis=0), state[t, -4:])
                for t in val_idx
            ]
        )
    )

    results = _written(runs_root, "persistence")
    assert results["val"][metrics.KEY_NRMSE] == pytest.approx(expected, rel=1e-5)


def test_constant_is_the_training_splits_window_mean(make_ivp_file, tmp_path: Path) -> None:
    path, arrays = make_ivp_file(n_steps=N_STEPS)
    runs_root = tmp_path / "runs"
    compute_baselines(_ivp_config(path, runs_root))

    # The bar: the training split's scored-frame mean, scored on each val trajectory
    train_idx, val_idx = trajectory_split(N_TRAJ, seed=SPLIT_SEED, val_fraction=VAL_FRACTION)
    state = arrays[IVP_STATE]
    constant = float(state[train_idx][:, -4:].mean())
    expected = float(
        np.mean(
            [_hand_nrmse(np.full((4, *state.shape[-2:]), constant), state[t, -4:]) for t in val_idx]
        )
    )

    results = _written(runs_root, "constant")
    assert results["val"][metrics.KEY_NRMSE] == pytest.approx(expected, rel=1e-5)

    # The constant differs from the val pool's own mean
    val_constant = float(state[val_idx][:, -4:].mean())
    assert constant != pytest.approx(val_constant, rel=1e-6)


# Scored window _______


def test_scored_window_follows_the_paradigms_policy(make_ivp_file, tmp_path: Path) -> None:
    path, _ = make_ivp_file(n_steps=N_STEPS)
    cfg = _ivp_config(path, tmp_path / "runs")

    # Steady: the trailing target window, then `eval_snapshots`.
    np.testing.assert_array_equal(scored_snapshots(cfg, N_STEPS), np.arange(N_STEPS)[-4:])
    cfg.paradigm.eval_snapshots = "all"
    np.testing.assert_array_equal(scored_snapshots(cfg, N_STEPS), np.arange(N_STEPS)[-4:])

    # AR: every predicted frame; data seeding consumes t_in stored frames, background none
    ar = make_run_config(
        path, tmp_path / "runs", paradigm="ar", window={"t_in": 2, "t_out": 1, "stride": 1}
    )
    ar.paradigm.rollout_seed = "data"
    ar.paradigm.eval_snapshots = "all"
    np.testing.assert_array_equal(scored_snapshots(ar, N_STEPS), np.arange(N_STEPS)[2:])

    ar.paradigm.rollout_seed = "background"
    np.testing.assert_array_equal(scored_snapshots(ar, N_STEPS), np.arange(N_STEPS))

    # ...and under the campaign's window the seed length stops mattering at all.
    ar.paradigm.eval_snapshots = "last4"
    np.testing.assert_array_equal(scored_snapshots(ar, N_STEPS), np.arange(N_STEPS)[-4:])


def test_a_task_that_scores_the_held_frame_has_no_bar(make_ivp_file, tmp_path: Path) -> None:
    """Check that a one-snapshot steady step, which scores the held frame itself, raises."""
    path, _ = make_ivp_file(n_steps=1)
    cfg = _ivp_config(path, tmp_path / "runs")
    cfg.paradigm.target_snapshots = 1

    with pytest.raises(ValueError, match="score it against itself"):
        compute_baselines(cfg)


def test_unknown_task_policies_raise(make_ivp_file, tmp_path: Path) -> None:
    path, _ = make_ivp_file(n_steps=N_STEPS)
    cfg = _ivp_config(path, tmp_path / "runs")

    cfg.paradigm.name = "diffusion"
    with pytest.raises(ValueError, match="unsupported paradigm"):
        scored_snapshots(cfg, N_STEPS)

    ar = make_run_config(path, tmp_path / "runs", paradigm="ar")
    ar.paradigm.rollout_seed = "oracle"
    with pytest.raises(ValueError, match="unsupported rollout seed mode"):
        scored_snapshots(ar, N_STEPS)


# Written record _______


def test_bars_land_where_the_collect_script_looks(make_ivp_file, tmp_path: Path) -> None:
    path, _ = make_ivp_file(n_steps=N_STEPS)
    runs_root = tmp_path / "runs"
    written = compute_baselines(_ivp_config(path, runs_root))

    # `runs/<step>/baseline_<name>/<paradigm>/seed0/eval/<step>_metrics.yaml`, as globbed
    assert [p.relative_to(runs_root).as_posix() for p in written] == [
        "synthetic/baseline_persistence/steady/seed0/eval/synthetic_metrics.yaml",
        "synthetic/baseline_constant/steady/seed0/eval/synthetic_metrics.yaml",
    ]

    results = _written(runs_root, "persistence")
    assert results["n_params"] == 0
    provenance = results["_provenance"]
    assert provenance["step"] == "synthetic"
    assert provenance["model"] == "baseline_persistence"
    assert provenance["paradigm"] == "steady"
    assert provenance["seed"] == 0
    # A split block is exactly the metric set's official keys.
    assert set(results["val"]) == set(metrics.RESULT_KEYS_PDEBENCH)
    assert "test" not in results  # no labeled test file configured


def test_a_labeled_test_split_gets_its_own_block(make_ivp_file, tmp_path: Path) -> None:
    path, _ = make_ivp_file(n_steps=N_STEPS)
    labeled, _ = make_ivp_file(n_steps=N_STEPS, seed=1, name="ivp_test_labeled.h5")
    runs_root = tmp_path / "runs"

    cfg = _ivp_config(path, runs_root)
    cfg.step.test_labeled_file = str(labeled)
    compute_baselines(cfg)

    results = _written(runs_root, "constant")
    assert set(results["test"]) == set(metrics.RESULT_KEYS_PDEBENCH)


def test_background_predicts_the_uniform_10_degc_state(make_step_file, tmp_path: Path) -> None:
    path, arrays = make_step_file(with_state=True)
    runs_root = tmp_path / "runs"
    compute_baselines(make_run_config(path, runs_root))

    # The bar: 10 degC everywhere, scored in degC on each val trajectory's last four frames
    _, val_idx = trajectory_split(N_TRAJ, seed=SPLIT_SEED, val_fraction=VAL_FRACTION)
    state = arrays["temperature"]
    expected_mae = float(np.mean([np.abs(state[t, -4:] - 10.0).mean() for t in val_idx]))

    results = _written(runs_root, "background")
    assert results["_provenance"]["model"] == "baseline_background"
    assert results["val"][metrics.KEY_MAE_C] == pytest.approx(expected_mae, rel=1e-5)
    # A uniform-background prediction draws an empty plume mask
    assert results["val"][metrics.KEY_SHAPE_MISMATCH] == pytest.approx(1.0)


def test_background_is_written_for_the_heat_pump_metric_set_only(
    make_ivp_file, tmp_path: Path
) -> None:
    path, _ = make_ivp_file(n_steps=N_STEPS)
    runs_root = tmp_path / "runs"
    compute_baselines(_ivp_config(path, runs_root))

    assert not (runs_root / "synthetic" / "baseline_background").exists()


def _write_last4_copy(arrays: dict[str, np.ndarray], path: Path) -> np.ndarray:
    """Write the scored last four frames of an IVP file, as `snapshots=last4` converts."""
    state = arrays[IVP_STATE][:, -4:]
    dataset = sds.Dataset(
        dataset_name="synthetic_ivp_last4",
        representation="grid",
        n_spatial_dims=2,
        n_trajectories=state.shape[0],
        spatial_dims=["x", "y"],
        dimensions=[
            sds.Dimension("x", 2.0 * np.arange(state.shape[-2])),
            sds.Dimension("y", 2.0 * np.arange(state.shape[-1])),
            sds.Dimension("time", np.linspace(0.0, 1.0, N_STEPS)[-4:]),
        ],
        fields=[sds.Field(name=IVP_STATE, data=state, role="state", unit="m")],
    )
    sds.write_dataset(dataset, path)
    return state


def test_a_last4_labeled_file_is_scored_on_its_own_snapshot_axis(
    make_ivp_file, tmp_path: Path
) -> None:
    path, arrays = make_ivp_file(n_steps=N_STEPS)
    state = _write_last4_copy(arrays, tmp_path / "last4.h5")
    runs_root = tmp_path / "runs"

    cfg = _ivp_config(path, runs_root)
    cfg.step.test_labeled_file = str(tmp_path / "last4.h5")
    compute_baselines(cfg)

    # Constant: the training-split mean against all four stored frames
    train_idx, _ = trajectory_split(N_TRAJ, seed=SPLIT_SEED, val_fraction=VAL_FRACTION)
    constant = float(arrays[IVP_STATE][train_idx][:, -4:].mean())
    expected = float(
        np.mean([_hand_nrmse(np.full(state.shape[1:], constant), state[t]) for t in range(N_TRAJ)])
    )
    results = _written(runs_root, "constant")
    assert results["test"][metrics.KEY_NRMSE] == pytest.approx(expected, rel=1e-5)

    # Persistence has no t = 0 frame to hold on this file
    assert "test" not in _written(runs_root, "persistence")


def test_a_configured_but_missing_labeled_file_raises(make_ivp_file, tmp_path: Path) -> None:
    path, _ = make_ivp_file(n_steps=N_STEPS)
    cfg = _ivp_config(path, tmp_path / "runs")
    cfg.step.test_labeled_file = str(tmp_path / "nope.h5")

    with pytest.raises(FileNotFoundError, match="test_labeled_file missing"):
        compute_baselines(cfg)


def test_the_heat_pump_metric_set_comes_out_of_the_same_path(
    make_step_file, tmp_path: Path
) -> None:
    """Check that a heat-pump step writes the heat-pump official keys and pooled diagnostics."""
    path, _ = make_step_file(with_state=True)
    runs_root = tmp_path / "runs"
    cfg = make_run_config(path, runs_root)
    assert cfg.step.get("metric_set") is None  # the heat-pump default
    compute_baselines(cfg)

    results = _written(runs_root, "persistence")
    assert set(results["val"]) == set(metrics.RESULT_KEYS)
    assert set(results["_provenance"]["diagnostics"]["val"]["pooled"]) == {
        metrics.pooled_key(metrics.KEY_MASKED_MAE),
        metrics.pooled_key(metrics.KEY_SHAPE_MISMATCH),
    }
