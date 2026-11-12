"""Trivial baseline predictions, scored exactly like a trained run.

Predictions that learn nothing, scored per (step, paradigm):

- **persistence** — the trajectory's own t = 0 frame, held over the scored window;
- **constant** — one number, the training split's mean over the scored window;
- **background** — the uniform background temperature :data:`ml.metrics.T_INIT_C`
  (10 degC); heat-pump metric set only, since other datasets have no such state.

All use the seeded :func:`ml.data.split.trajectory_split`, the paradigm's scored
window (:func:`ml.training.rollout.evaluated_slice`) and the step's metric set, and
are written in the results-file shape :mod:`ml.evaluation.core` writes, under
``runs/<step>/baseline_<name>/<paradigm>/seed0/eval/``.

No normalizer is applied: every scaling strategy is affine and persistence and
constant are affine-equivariant, so scoring on the file's physical values gives the
same numbers as a normalize/denormalize round trip. Background is a fixed physical
value and is compared in physical units directly, as a trained run's denormalized
prediction is.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import yaml
from omegaconf import DictConfig

from ml import metrics
from ml.data.split import trajectory_split
from ml.data.steady import SEED_SNAPSHOT
from ml.data.stepfile import StepFile
from ml.data.windows import SEED_MODES
from ml.paths import ML_ROOT, resolve_data_path
from ml.training._base import MetricAccumulator
from ml.training.rollout import evaluated_slice
from ml.training.setup import reporting_scale

log = logging.getLogger(__name__)


# Constants _______

# The baseline predictions this module scores
type Baseline = Literal["persistence", "constant", "background"]
BASELINES: tuple[Baseline, ...] = ("persistence", "constant", "background")

# Baselines that need the heat-pump background state; written only under that metric set
HEAT_PUMP_ONLY_BASELINES: frozenset[Baseline] = frozenset({"background"})

# Baselines are deterministic; their results go under seed slot 0
BASELINE_SEED = 0

# What a baseline row calls itself in the collected table
BASELINE_MODEL_PREFIX = "baseline_"


# Scored window _______


def baselines_for(metric_set: str) -> tuple[Baseline, ...]:
    """Return the baselines scored under ``metric_set``, in :data:`BASELINES` order.

    The heat-pump set gets every baseline; any other set drops
    :data:`HEAT_PUMP_ONLY_BASELINES`.
    """
    if metric_set == metrics.HEAT_PUMPS_METRICS:
        return BASELINES
    return tuple(b for b in BASELINES if b not in HEAT_PUMP_ONLY_BASELINES)


def scored_snapshots(cfg: DictConfig, n_steps: int) -> np.ndarray:
    """Return the stored snapshot indices a (paradigm, step) cell is scored on.

    Steady predicts the trailing ``target_snapshots`` frames; a rollout predicts
    everything after its seed (every stored frame when the seed is the virtual
    background, the post-``t_in`` remainder when it comes from data). The
    paradigm's ``eval_snapshots`` window then selects from that.

    Parameters
    ----------
    cfg
        Composed config with ``paradigm`` (and ``model.window`` for data seeding).
    n_steps
        Number of stored snapshots per trajectory.

    Returns
    -------
    np.ndarray
        Scored snapshot indices.

    Raises
    ------
    ValueError
        On an unknown paradigm or rollout seed mode, or when the window selects no
        snapshot.
    """
    paradigm = str(cfg.paradigm.name)

    if paradigm == "steady":
        predicted = np.arange(n_steps)[-int(cfg.paradigm.target_snapshots) :]
    elif paradigm == "ar":
        predicted = np.arange(n_steps)[_rollout_seed_frames(cfg) :]
    else:
        raise ValueError(f"unsupported paradigm: {paradigm!r}")

    window = str(cfg.paradigm.get("eval_snapshots", "last4"))
    scored = predicted[evaluated_slice(window)]  # type: ignore[arg-type]  # validated there
    if scored.size == 0:
        raise ValueError(
            f"{paradigm}/{window} leaves no scored snapshot on a {n_steps}-step trajectory"
        )
    return scored


def _rollout_seed_frames(cfg: DictConfig) -> int:
    """Return how many *stored* frames a rollout consumes before its first prediction.

    Zero under ``background`` seeding (the seed frame is virtual, day 0). Under
    ``data`` seeding it is the model's ``window.t_in``, so ``cfg.model`` must be set;
    it changes the result only when the scored window is ``all``, since ``last4``
    selects the same four trailing frames either way.

    Raises
    ------
    ValueError
        On an unknown ``rollout_seed`` mode.
    """
    seed_mode = str(cfg.paradigm.get("rollout_seed", "background"))
    if seed_mode == "background":
        return 0
    if seed_mode == "data":
        return int(cfg.model.window.t_in)
    raise ValueError(f"unsupported rollout seed mode: {seed_mode!r} (known: {SEED_MODES})")


# Predictions _______


def _target(stepfile: StepFile, trajectory: int, scored: np.ndarray) -> np.ndarray:
    """Read one trajectory's scored frames in the file's physical units."""
    state = stepfile.state_fields[0]
    return np.asarray(stepfile.read(state, trajectory)[scored], dtype=np.float32)


def train_window_mean(stepfile: StepFile, trajectories: np.ndarray, scored: np.ndarray) -> float:
    """Compute the mean state over the scored window of the given trajectories.

    Reads one trajectory at a time. Pass the training split only, so the constant
    baseline is not fitted on the labels it is scored against.

    Raises
    ------
    ValueError
        If ``trajectories`` or ``scored`` is empty.
    """
    total = 0.0
    count = 0
    for trajectory in trajectories:
        frames = _target(stepfile, int(trajectory), scored)
        total += float(frames.sum())
        count += frames.size

    if count == 0:
        raise ValueError("the training split is empty: no constant to fit")
    return total / count


def _prediction(
    baseline: Baseline,
    stepfile: StepFile,
    trajectory: int,
    target_shape: tuple[int, ...],
    *,
    constant: float,
) -> np.ndarray:
    """Build one trajectory's baseline prediction, shaped like its scored target.

    Raises
    ------
    ValueError
        On an unknown ``baseline``.
    """
    if baseline == "persistence":
        state = stepfile.state_fields[0]
        seed = np.asarray(stepfile.read(state, trajectory, SEED_SNAPSHOT), dtype=np.float32)
        return np.repeat(seed[np.newaxis], target_shape[0], axis=0)

    if baseline == "constant":
        return np.full(target_shape, constant, dtype=np.float32)

    if baseline == "background":
        return np.full(target_shape, metrics.T_INIT_C, dtype=np.float32)

    raise ValueError(f"unsupported baseline: {baseline!r} (known: {BASELINES})")


# Scoring _______


def score_baseline(
    baseline: Baseline,
    stepfile: StepFile,
    trajectories: np.ndarray,
    scored: np.ndarray,
    *,
    metric_set: str,
    constant: float,
    scale: metrics.ReportingScale,
) -> tuple[dict[str, float], dict[str, object]]:
    """Score one baseline over one split.

    Same shape as :func:`ml.evaluation.core._score`: one trajectory per accumulator
    update (batch axis 1).

    Parameters
    ----------
    baseline
        Which prediction to score.
    stepfile, trajectories
        The split's file and the trajectory indices in it.
    scored
        Scored snapshot indices (see :func:`scored_snapshots`).
    metric_set
        Name of the metric set (:data:`ml.metrics.METRIC_SETS`).
    constant
        Value of the ``constant`` baseline.
    scale
        Reporting scale from the **train** file, so val and test land on the same
        scale as the trained runs (a PDEBench test file's computed range differs).

    Returns
    -------
    tuple[dict[str, float], dict[str, object]]
        The official keys, and diagnostics (``n_excluded_empty_mask``, ``pooled``)
        when non-empty.

    Raises
    ------
    ValueError
        If the file has no state field.
    """
    if not stepfile.state_fields:
        raise ValueError(f"{stepfile.dataset_name}: no state field — nothing to score against")

    # Accumulate one trajectory per update
    accumulator = MetricAccumulator(metric_set, scale)
    for trajectory in trajectories:
        target = _target(stepfile, int(trajectory), scored)
        prediction = _prediction(
            baseline, stepfile, int(trajectory), target.shape, constant=constant
        )
        accumulator.update(
            torch.from_numpy(prediction)[np.newaxis], torch.from_numpy(target)[np.newaxis]
        )

    # Collect the non-empty diagnostics
    diagnostics: dict[str, object] = {}
    excluded = accumulator.excluded_counts
    if excluded:
        diagnostics["n_excluded_empty_mask"] = excluded
    pooled = accumulator.pooled_values
    if pooled:
        diagnostics["pooled"] = pooled

    return accumulator.compute(), diagnostics


# Pipeline _______


def compute_baselines(cfg: DictConfig) -> list[Path]:
    """Write each baseline's results file for one (step, paradigm).

    The baselines are :func:`baselines_for` the step's metric set.

    Returns
    -------
    list[Path]
        The written results-file paths.

    Raises
    ------
    ValueError
        If the scored window contains the held snapshot :data:`SEED_SNAPSHOT`, where
        persistence would score that frame against itself and report 0.0; or if the
        labeled test file does not store every scored day.
    FileNotFoundError
        If a configured ``test_labeled_file`` does not exist.
    """
    # Open the train file and resolve the scored window and metric set
    train_stepfile = StepFile(resolve_data_path(str(cfg.step.train_file)))
    scored = scored_snapshots(cfg, int(train_stepfile.snapshot_days.shape[0]))
    metric_set = str(cfg.step.get("metric_set", metrics.HEAT_PUMPS_METRICS))

    # Reject a scored window containing the held frame
    if SEED_SNAPSHOT in scored:
        raise ValueError(
            f"the held snapshot {SEED_SNAPSHOT} is inside the scored window {scored.tolist()}: "
            "persistence would score it against itself, so this task has no trivial bar"
        )

    # Split with the same seed the trained runs of this step use, then fit the constant
    train_idx, val_idx = trajectory_split(
        train_stepfile.n_trajectories,
        seed=int(cfg.split_seed),
        val_fraction=float(cfg.val_fraction),
    )
    constant = train_window_mean(train_stepfile, train_idx, scored)

    # One train-file reporting scale for every baseline, as `build_module` gives trained runs
    scale = reporting_scale(train_stepfile, train_stepfile.state_fields[0])

    # Labeled test split only from an explicit `test_labeled_file`, without eval's fallback
    labeled_test = _labeled_test_stepfile(cfg)
    train_days = np.asarray(train_stepfile.snapshot_days)
    test_scored = (
        aligned_snapshots(labeled_test, train_days[scored]) if labeled_test is not None else None
    )

    # Score and write each baseline
    written: list[Path] = []
    for baseline in baselines_for(metric_set):
        results: dict[str, object] = {"n_params": 0, "model_size_MB": 0.0}
        diagnostics: dict[str, object] = {}

        results["val"], diagnostics["val"] = score_baseline(
            baseline,
            train_stepfile,
            val_idx,
            scored,
            metric_set=metric_set,
            constant=constant,
            scale=scale,
        )
        if labeled_test is not None and test_scored is not None:
            if baseline == "persistence" and not _holds_seed_frame(labeled_test, train_days):
                log.warning(
                    "%s stores no day-%s seed frame (converted with snapshots=last4?): "
                    "persistence gets no test block",
                    labeled_test.dataset_name,
                    train_days[SEED_SNAPSHOT],
                )
            else:
                results["test"], diagnostics["test"] = score_baseline(
                    baseline,
                    labeled_test,
                    np.arange(labeled_test.n_trajectories),
                    test_scored,
                    metric_set=metric_set,
                    constant=constant,
                    scale=scale,
                )

        results["_provenance"] = _provenance(cfg, baseline, diagnostics, scale)

        # Write the baseline's results file
        written.append(_write(cfg, baseline, results))
    return written


def aligned_snapshots(stepfile: StepFile, days: np.ndarray) -> np.ndarray:
    """Return the indices of ``days`` on ``stepfile``'s own snapshot axis.

    A test file converted with ``convert.snapshots=last4`` stores only the evaluated
    frames, so its indices differ from the train file's for the same days.

    Raises
    ------
    ValueError
        If any of ``days`` is not stored in ``stepfile``.
    """
    lookup = {float(day): index for index, day in enumerate(stepfile.snapshot_days)}
    missing = [float(day) for day in days if float(day) not in lookup]
    if missing:
        raise ValueError(f"{stepfile.dataset_name}: scored days {missing} are not stored")
    return np.array([lookup[float(day)] for day in days], dtype=np.int64)


def _holds_seed_frame(stepfile: StepFile, train_days: np.ndarray) -> bool:
    """Return whether ``stepfile`` stores the train file's seed frame at :data:`SEED_SNAPSHOT`."""
    file_days = np.asarray(stepfile.snapshot_days)
    if file_days.size <= SEED_SNAPSHOT:
        return False
    return float(file_days[SEED_SNAPSHOT]) == float(train_days[SEED_SNAPSHOT])


def _provenance(
    cfg: DictConfig,
    baseline: Baseline,
    diagnostics: dict[str, object],
    scale: metrics.ReportingScale,
) -> dict[str, object]:
    """Build the provenance block of a baseline's results file.

    Same keys as a run's, minus the checkpoint; non-empty per-split diagnostics go
    under ``diagnostics``.
    """
    provenance: dict[str, object] = {
        "step": str(cfg.step.name),
        "model": f"{BASELINE_MODEL_PREFIX}{baseline}",
        "paradigm": str(cfg.paradigm.name),
        "seed": BASELINE_SEED,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "label_range": [scale.min, scale.max],
    }

    populated = {split: entries for split, entries in diagnostics.items() if entries}
    if populated:
        provenance["diagnostics"] = populated
    return provenance


def _labeled_test_stepfile(cfg: DictConfig) -> StepFile | None:
    """Open the configured labeled test split, or return ``None`` when unconfigured.

    Raises
    ------
    FileNotFoundError
        If ``step.test_labeled_file`` is set but the file does not exist.
    """
    configured = cfg.step.get("test_labeled_file")
    if not configured:
        return None

    path = resolve_data_path(str(configured))
    if not path.exists():
        raise FileNotFoundError(f"configured test_labeled_file missing: {path}")
    return StepFile(path)


def _write(cfg: DictConfig, baseline: Baseline, results: dict[str, object]) -> Path:
    """Write one baseline's results into the run-identity layout; return the path."""
    out_dir = (
        ML_ROOT
        / str(cfg.runs_root)
        / str(cfg.step.name)
        / f"{BASELINE_MODEL_PREFIX}{baseline}"
        / str(cfg.paradigm.name)
        / f"seed{BASELINE_SEED}"
        / "eval"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    # Named after the step, as `ml-eval` names its results file
    path = out_dir / f"{cfg.step.name}_metrics.yaml"
    with path.open("w") as sink:
        yaml.safe_dump(results, sink, sort_keys=False)
    log.info("baseline %s -> %s", baseline, path)
    return path
