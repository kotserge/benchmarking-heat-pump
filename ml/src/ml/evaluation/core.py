"""Evaluate one trained run: config-driven from its snapshot, plain-torch inference.

Splits: validation always (for AR via the **full-split self-starting rollout**,
unlike training-time rollout validation, which subsamples); train behind
``eval.train``; test predictions whenever the inputs-only file exists, test metrics
additionally when a labeled test file is present. All outputs live under
``run_dir/eval/`` and are overwritten as a unit.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path

import numpy as np
import sciml_data_schema as sds
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, Dataset

from ml import metrics
from ml.data import batch as b
from ml.data.split import trajectory_split
from ml.data.steady import SteadyStateDataset
from ml.data.stepfile import StepFile
from ml.data.windows import RolloutEvalDataset, WindowedDataset
from ml.evaluation.wandb_mirror import mirror_eval
from ml.models import build_model
from ml.paths import ML_ROOT, resolve_data_path
from ml.training._base import BenchmarkModule, MetricAccumulator
from ml.training.rollout import RolloutModule, evaluated_slice
from ml.training.setup import build_module, model_io, steady_input_source

log = logging.getLogger(__name__)


# Run resolution _______


def resolve_run_dir(cfg: DictConfig) -> Path:
    """Return ``eval.run_dir`` if set, else the directory of the composed run identity."""
    if cfg.eval.get("run_dir"):
        return Path(str(cfg.eval.run_dir))
    return (
        ML_ROOT
        / str(cfg.runs_root)
        / str(cfg.step.name)
        / str(cfg.model.name)
        / str(cfg.paradigm.name)
        / f"seed{int(cfg.seed)}"
    )


@dataclass
class LoadedRun:
    """A reconstructed run: authoritative snapshot, restored module, data handles."""

    run_dir: Path
    snapshot: DictConfig
    paradigm: str
    module: BenchmarkModule
    train_stepfile: StepFile
    checkpoint_name: str
    device: torch.device

    @property
    def eval_slice(self) -> slice:
        """Return the scored/exported time window of this run (``eval_snapshots``)."""
        window = str(self.snapshot.paradigm.get("eval_snapshots", "last4"))
        return evaluated_slice(window)  # type: ignore[arg-type]  # validated there

    @property
    def metric_set(self) -> str:
        """Return the name of the step's metric set (``step.metric_set``)."""
        return str(self.snapshot.step.get("metric_set", metrics.HEAT_PUMPS_METRICS))


def load_run(run_dir: Path, *, checkpoint: str = "best", device: str = "cpu") -> LoadedRun:
    """Rebuild model and module from the run's snapshot and restore a checkpoint.

    Parameters
    ----------
    run_dir
        Run directory holding ``config.yaml`` and ``checkpoints/``.
    checkpoint
        Checkpoint stem, e.g. ``"best"`` or ``"last"``.
    device
        Torch device string the module is moved to.

    Returns
    -------
    LoadedRun
        The restored run in eval mode.

    Raises
    ------
    FileNotFoundError
        If the snapshot or the checkpoint file does not exist.
    """
    # Read the run snapshot
    snapshot_path = run_dir / "config.yaml"
    if not snapshot_path.exists():
        raise FileNotFoundError(f"no run snapshot at {snapshot_path} — was the run trained?")
    snapshot = OmegaConf.load(snapshot_path)
    assert isinstance(snapshot, DictConfig)
    paradigm = str(snapshot.paradigm.name)

    # Rebuild model and module from the snapshot and the train file
    train_file = resolve_data_path(str(snapshot.step.train_file))
    stepfile = StepFile(train_file)
    model = build_model(
        snapshot.model,
        snapshot.budget,
        paradigm=paradigm,
        io=model_io(stepfile, snapshot, paradigm),
    )
    module = build_module(snapshot, paradigm, model, stepfile)

    # Restore the checkpoint
    checkpoint_file = run_dir / "checkpoints" / f"{checkpoint}.ckpt"
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"no checkpoint {checkpoint_file}")
    state = torch.load(checkpoint_file, map_location="cpu", weights_only=False)
    # Some TFNO checkpoints carry a stray unprefixed `_metadata` entry; match the rest strictly
    state["state_dict"].pop("_metadata", None)
    module.load_state_dict(state["state_dict"])

    # Move to the target device in eval mode
    resolved_device = torch.device(device)
    module.eval()
    module.to(resolved_device)
    return LoadedRun(
        run_dir=run_dir,
        snapshot=snapshot,
        paradigm=paradigm,
        module=module,
        train_stepfile=stepfile,
        checkpoint_name=checkpoint_file.name,
        device=resolved_device,
    )


# Inference _______


def _limited(trajectories: np.ndarray, limit: int | None) -> np.ndarray:
    """Return the first ``limit`` trajectories, or all when ``limit`` is ``None``."""
    return trajectories if limit is None else trajectories[:limit]


@torch.no_grad()
def _predict(run: LoadedRun, dataset: Dataset[b.Batch], batch_size: int) -> Iterator[b.Batch]:
    """Yield batches augmented with ``prediction``: the evaluated snapshots, normalized.

    Steady predicts the target snapshots directly; AR rolls the full timeline
    self-startingly and keeps the final annual cycle.
    """
    window = run.eval_slice
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for batch in loader:
        moved = {key: value.to(run.device) for key, value in batch.items()}
        if run.paradigm == "steady":
            # Slice like the targets: target snapshots beyond the evaluated cycle are dropped
            prediction = run.module.model(moved)[:, window]
        else:
            assert isinstance(run.module, RolloutModule)
            prediction = run.module.rollout(moved)[:, window]
        batch["prediction"] = prediction.cpu()
        yield batch


def _score(
    run: LoadedRun, dataset: Dataset[b.Batch], batch_size: int
) -> tuple[dict[str, float], dict[str, object], int]:
    """Score a labeled dataset with the run's metric set, accumulated batchwise in °C.

    Returns
    -------
    tuple[dict[str, float], dict[str, object], int]
        Exactly the official keys; the split's diagnostics
        (``n_excluded_empty_mask``, ``pooled``, each only when non-empty); and the
        number of scored samples.
    """
    # The reporting scale is the run's train-file scale, never the scored file's own range
    accumulator = MetricAccumulator(run.metric_set, run.module.reporting_scale)
    n_samples = 0
    for batch in _predict(run, dataset, batch_size):
        target = batch[b.KEY_TARGET][:, run.eval_slice]
        accumulator.update(
            run.module.denormalize_state(batch["prediction"]),
            run.module.denormalize_state(target),
        )
        n_samples += int(target.shape[0])

    diagnostics: dict[str, object] = {}

    # Per ratio key, the number of trajectories skipped for an empty label mask
    excluded = accumulator.excluded_counts
    if excluded:
        diagnostics["n_excluded_empty_mask"] = excluded

    # The same ratios aggregated as one ratio of sums (see metrics.heat_pumps_pooled_parts).
    pooled = accumulator.pooled_values
    if pooled:
        diagnostics["pooled"] = pooled

    # `compute` reports in the metric set's declared (official) key order.
    return accumulator.compute(), diagnostics, n_samples


# Split datasets _______


def _eval_dataset(
    run: LoadedRun, stepfile: StepFile, trajectories: np.ndarray, *, labeled: bool
) -> Dataset[b.Batch]:
    """Build the paradigm's evaluation dataset over the given trajectories.

    ``labeled=True`` builds the target-bearing datasets; ``labeled=False`` the
    inputs-only forms (steady samples without target / AR rollout seeds). The
    normalizer is always the run's, i.e. from the *train* file's state stats.

    Raises
    ------
    ValueError
        If ``labeled`` and the file has no state field.
    """
    if labeled and not stepfile.state_fields:
        raise ValueError(
            f"{stepfile.dataset_name}: no state field — an inputs-only file cannot be scored"
        )
    normalizer = run.module.normalizer
    snapshot = run.snapshot
    if run.paradigm == "steady":
        return SteadyStateDataset(
            stepfile,
            trajectories,
            normalizer=normalizer,
            target_snapshots=int(snapshot.paradigm.target_snapshots),
            # Read from the snapshot through the same helper training uses
            input_source=steady_input_source(snapshot),  # type: ignore[arg-type]  # validated in the dataset
        )
    seed_mode = str(snapshot.paradigm.get("rollout_seed", "background"))
    if labeled:
        return RolloutEvalDataset(
            stepfile,
            trajectories,
            normalizer=normalizer,
            seed_mode=seed_mode,  # type: ignore[arg-type]  # validated in the dataset
            t_in=int(snapshot.model.window.t_in),
        )
    return WindowedDataset(
        stepfile,
        trajectories,
        normalizer=normalizer,
        t_in=int(snapshot.model.window.t_in),
        t_out=int(snapshot.model.window.t_out),
        virtual_background=seed_mode == "background",
    )


# Prediction export _______


def _write_predictions(
    run: LoadedRun, stepfile: StepFile, dataset: Dataset[b.Batch], path: Path, split: str
) -> None:
    """Stream physical-unit predictions into a schema file with run provenance.

    Raises
    ------
    ValueError
        If ``dataset`` is empty.
    """
    n_traj = len(dataset)  # type: ignore[arg-type]  # our datasets are sized
    nx = stepfile.coords["x"].shape[0]
    ny = stepfile.coords["y"].shape[0]
    snapshot = run.snapshot

    # Export the train file's state field (the test file may carry none) under its own name and unit
    state = run.train_stepfile.state_fields[0]
    state_info = run.train_stepfile.fields[state]

    # Peek the first prediction for its length, which depends on paradigm, window and seed mode
    stream = _predict(run, dataset, batch_size=1)
    first = next(stream, None)
    if first is None:
        raise ValueError(f"{path}: nothing to predict — the split is empty")
    n_snapshots = int(first["prediction"].shape[1])
    days = stepfile.snapshot_days[-n_snapshots:]

    # Describe the output file: one streamed state field over the evaluated days
    prediction_field = sds.Field(
        name=state,
        data=sds.field_placeholder((n_traj, n_snapshots, nx, ny), np.float32),
        role="state",
        unit=state_info.unit,
    )
    dataset_out = sds.Dataset(
        dataset_name=f"predictions_{split}",
        representation="grid",
        n_spatial_dims=2,
        n_trajectories=n_traj,
        spatial_dims=["x", "y"],
        dimensions=[
            sds.Dimension("x", stepfile.coords["x"]),
            sds.Dimension("y", stepfile.coords["y"]),
            sds.Dimension("time", days.astype(np.float64)),
        ],
        fields=[prediction_field],
        provenance={
            "step": str(snapshot.step.name),
            "model": str(snapshot.model.name),
            "paradigm": run.paradigm,
            "seed": str(int(snapshot.seed)),
            "checkpoint": run.checkpoint_name,
            "source_file": stepfile.dataset_name,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )

    # Stream each trajectory's prediction in physical units
    compression = sds.Compression("gzip", level=1, shuffle=True)
    with sds.DatasetWriter(dataset_out, path, streamed=(state,), compression=compression) as writer:
        for index, batch in enumerate(chain([first], stream)):
            physical = run.module.denormalize_state(batch["prediction"])
            writer.append(state, index, physical[0].numpy().astype(np.float32))
    log.info("wrote %s (%d trajectories)", path, n_traj)


# Pipeline _______


def evaluate_run(cfg: DictConfig) -> Path:
    """Evaluate one run per the eval config and write ``<step>_metrics.yaml``.

    Returns
    -------
    Path
        The run's ``eval/`` output directory.

    Raises
    ------
    ValueError
        If ``eval.predictions`` is not one of ``none``, ``test``, ``all``.
    FileNotFoundError
        If the run snapshot, the checkpoint, or a configured labeled test file is
        missing.

    Notes
    -----
    ``eval.batch_size`` only sets the forward pass's memory footprint; metrics
    accumulate per sample. Without it, steady uses the recipe's global batch size,
    which a single-GPU eval forwards whole, and AR, whose samples carry full target
    trajectories, uses 1.
    """
    # Load the run and validate the eval options
    run_dir = resolve_run_dir(cfg)
    run = load_run(
        run_dir,
        checkpoint=str(cfg.eval.checkpoint),
        device=str(cfg.eval.device),
    )
    snapshot = run.snapshot
    limit = None if cfg.eval.get("limit") is None else int(cfg.eval.limit)
    predictions_mode = str(cfg.eval.predictions)
    if predictions_mode not in ("none", "test", "all"):
        raise ValueError(f"unsupported predictions mode: {predictions_mode!r}")

    # Batch size defaults to the recipe's global batch (steady) or 1 (AR)
    configured_batch = cfg.eval.get("batch_size")
    if configured_batch is not None:
        batch_size = int(configured_batch)
    else:
        batch_size = int(snapshot.model.training.batch_size) if run.paradigm == "steady" else 1

    out_dir = run_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Top level holds the complexity numbers and one block per split; the rest goes in _provenance
    results: dict[str, object] = {
        "n_params": metrics.count_parameters(run.module.model),
        "model_size_MB": metrics.model_size_mb(run.module.model),
    }

    # Recompute the seeded split from the snapshot (deterministic, identical to training's)
    train_idx, val_idx = trajectory_split(
        run.train_stepfile.n_trajectories,
        seed=int(snapshot.split_seed),
        val_fraction=float(snapshot.val_fraction),
    )

    # Score validation (and train when `eval.train`), optionally export val predictions
    diagnostics: dict[str, object] = {}
    n_samples: dict[str, int] = {}
    results["val"], diagnostics["val"], n_samples["val"] = _score(
        run,
        _eval_dataset(run, run.train_stepfile, _limited(val_idx, limit), labeled=True),
        batch_size,
    )
    if bool(cfg.eval.get("train", False)):
        results["train"], diagnostics["train"], n_samples["train"] = _score(
            run,
            _eval_dataset(run, run.train_stepfile, _limited(train_idx, limit), labeled=True),
            batch_size,
        )
    if predictions_mode == "all":
        _write_predictions(
            run,
            run.train_stepfile,
            _eval_dataset(run, run.train_stepfile, _limited(val_idx, limit), labeled=True),
            out_dir / "predictions_val.h5",
            "val",
        )

    # Test: predictions whenever the inputs-only file exists; metrics with labels.
    test_file = snapshot.step.get("test_file")
    if test_file and predictions_mode in ("test", "all"):
        test_stepfile = StepFile(resolve_data_path(str(test_file)))
        trajectories = _limited(np.arange(test_stepfile.n_trajectories), limit)
        _write_predictions(
            run,
            test_stepfile,
            _eval_dataset(run, test_stepfile, trajectories, labeled=False),
            out_dir / "predictions_test.h5",
            "test",
        )

    # Score the labeled test file when one is configured or found by convention
    labeled_test = _labeled_test_file(cfg, snapshot)
    if labeled_test is not None:
        labeled_stepfile = StepFile(labeled_test)
        trajectories = _limited(np.arange(labeled_stepfile.n_trajectories), limit)
        results["test"], diagnostics["test"], n_samples["test"] = _score(
            run, _eval_dataset(run, labeled_stepfile, trajectories, labeled=True), batch_size
        )

    # Attach run identity, scale and per-split diagnostics
    results["_provenance"] = _provenance(
        run, diagnostics=diagnostics, n_samples=n_samples, limit=limit
    )

    # Write the results file, named after the step (the run directory names the rest)
    results_path = out_dir / f"{snapshot.step.name}_metrics.yaml"
    with results_path.open("w") as sink:
        yaml.safe_dump(results, sink, sort_keys=False)
    log.info("evaluated %s -> %s", run_dir, results_path)

    # Mirror the results to W&B when the logger config asks for it
    mirror_eval(cfg.get("logger"), results)
    return out_dir


def _provenance(
    run: LoadedRun,
    *,
    diagnostics: dict[str, object],
    n_samples: dict[str, int],
    limit: int | None,
) -> dict[str, object]:
    """Build the ``_provenance`` block of a run's results file.

    Holds run identity, the scale the ``(normed)`` keys were computed on, how many
    samples each split covered, ``skipped_keys`` for a non-heat-pump metric set,
    ``limit`` when set, and the non-empty per-split diagnostics.
    """
    snapshot = run.snapshot
    scale = run.module.reporting_scale
    official_range = run.metric_set == metrics.HEAT_PUMPS_METRICS

    provenance: dict[str, object] = {
        "step": str(snapshot.step.name),
        "model": str(snapshot.model.name),
        "paradigm": run.paradigm,
        "seed": int(snapshot.seed),
        "checkpoint": run.checkpoint_name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "run_dir": str(run.run_dir),
        "metric_set": run.metric_set,
        "label_range": [scale.min, scale.max],
        "label_range_source": (
            "official normalization_info.yaml (degC)"
            if official_range
            else "computed from the train file, no official range published"
        ),
        "n_samples": n_samples,
    }

    # Name the official keys this problem lacks: the plume metrics need a background temperature
    if not official_range:
        provenance["skipped_keys"] = list(metrics.PLUME_KEYS)

    # Record a partial (limited) evaluation
    if limit is not None:
        provenance["limit"] = limit

    # Per-split diagnostics live here so the split blocks hold exactly the official keys
    populated = {split: entries for split, entries in diagnostics.items() if entries}
    if populated:
        provenance["diagnostics"] = populated

    return provenance


def _labeled_test_file(cfg: DictConfig, snapshot: DictConfig) -> Path | None:
    """Locate the labeled test file: explicit config key, else the naming convention.

    ``test_labeled_file`` from the eval-time config takes precedence over the
    snapshot's (labels typically arrive after training). Without one, a
    ``<name>_test_labeled.h5`` next to the snapshot's ``<name>_test.h5`` is used if it
    exists.

    Raises
    ------
    FileNotFoundError
        If an explicit ``test_labeled_file`` does not exist.
    """
    explicit = cfg.step.get("test_labeled_file") or snapshot.step.get("test_labeled_file")
    if explicit:
        path = resolve_data_path(str(explicit))
        if not path.exists():
            raise FileNotFoundError(f"configured test_labeled_file missing: {path}")
        return path

    if snapshot.step.get("test_file"):
        test_path = resolve_data_path(str(snapshot.step.test_file))
        labeled_name = test_path.name.replace("_test.h5", "_test_labeled.h5")
        # Only a `_test.h5` name has a labeled sibling; otherwise `replace` is a no-op
        if labeled_name != test_path.name:
            candidate = test_path.with_name(labeled_name)
            if candidate.exists():
                return candidate
    return None
