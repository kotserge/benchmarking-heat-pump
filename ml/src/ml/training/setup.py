"""Run reconstruction shared by `ml-train` and `ml-eval`.

Everything here is derived from one composed/snapshotted run config, so training and
evaluation wire a run identically by construction: the paradigm's DataModule, the
run-derived tensor interface (`ModelIO`), and the paradigm's Lightning module.
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig, ListConfig

from ml import metrics
from ml.data import batch as b
from ml.data.steady import SteadyStateDataModule, input_fields
from ml.data.stepfile import StepFile
from ml.data.windows import WindowedDataModule
from ml.models import ModelIO
from ml.training._base import BenchmarkModule
from ml.training.rollout import RolloutModule
from ml.training.steady import SteadyModule


def normalization_strategy(cfg: DictConfig) -> str:
    """Return the run's input/target normalization strategy.

    Precedence: ``model.normalization``, then ``step.normalization``, then the
    top-level ``normalization`` default. A step that must impose a scaling on every
    model declares it on the model_step specialization. Metrics are computed in
    physical units whatever the strategy (``denormalize_state`` inverts it).

    Parameters
    ----------
    cfg
        The composed run config.

    Returns
    -------
    str
        The normalization strategy name.
    """
    model_choice = cfg.model.get("normalization")
    if model_choice is not None:
        return str(model_choice)
    return str(cfg.step.get("normalization", cfg.normalization))


def steady_input_source(cfg: DictConfig) -> str:
    """Return the steady view's input source, ``paradigm.input_source``.

    Defaults to ``"statics"`` (the heat-pump contract) when the key is absent, as in
    older run snapshots; an unknown value raises in
    :func:`ml.data.steady.input_fields`. Training, the tensor interface and
    evaluation all read the knob through here.

    Parameters
    ----------
    cfg
        The composed run config.

    Returns
    -------
    str
        The input source name.
    """
    return str(cfg.paradigm.get("input_source", "statics"))


def device_count(cfg: DictConfig) -> int:
    """Return how many devices this run spans, from an explicit ``trainer.devices``.

    The count divides the global batch (:func:`per_device_batch_size`), so it must
    be explicit.

    Parameters
    ----------
    cfg
        The composed run config.

    Returns
    -------
    int
        A positive int ``trainer.devices``, or the length of a device list.

    Raises
    ------
    ValueError
        If ``trainer.devices`` is ``"auto"``, ``-1`` or otherwise not a positive
        count or a list.
    """
    devices = cfg.trainer.devices
    if isinstance(devices, int) and devices > 0:
        return devices
    if isinstance(devices, ListConfig | list):
        return len(devices)
    raise ValueError(
        f"trainer.devices={devices!r} is ambiguous for global-batch splitting — "
        "give an explicit count or a device list"
    )


def accumulation_steps(cfg: DictConfig) -> int:
    """Return how many micro-batches accumulate into one optimizer step.

    ``trainer.accumulate_grad_batches`` (default 1) splits the recipe's *global*
    batch (``model.training.batch_size``) further, like ``trainer.devices``; it does
    not change the global batch.

    Parameters
    ----------
    cfg
        The composed run config.

    Returns
    -------
    int
        The accumulation step count.

    Raises
    ------
    ValueError
        If the configured value is below 1.
    """
    steps = int(cfg.trainer.get("accumulate_grad_batches", 1))
    if steps < 1:
        raise ValueError(f"trainer.accumulate_grad_batches={steps} must be at least 1")
    return steps


def per_device_batch_size(cfg: DictConfig) -> int:
    """Return the per-device micro-batch that realizes the config's **global** batch.

    ``model.training.batch_size`` is the global batch; Lightning's ``batch_size`` is
    per device. The relation is

        global batch = per-device batch x devices x accumulation steps

    Parameters
    ----------
    cfg
        The composed run config.

    Returns
    -------
    int
        The per-device batch size.

    Raises
    ------
    ValueError
        If the global batch is not divisible by ``devices x accumulation steps``.
    """
    batch_size = int(cfg.model.training.batch_size)
    devices = device_count(cfg)
    steps = accumulation_steps(cfg)
    if batch_size % (devices * steps):
        raise ValueError(
            f"global batch_size {batch_size} is not divisible by {devices} devices x "
            f"{steps} accumulation steps — the per-device batch would not be integral"
        )
    return batch_size // (devices * steps)


def build_datamodule(cfg: DictConfig, paradigm: str, train_file: Path, test_file: Path | None):
    """Build the paradigm's DataModule from the composed run config.

    Parameters
    ----------
    cfg
        The composed run config.
    paradigm
        ``"steady"`` or ``"ar"``.
    train_file, test_file
        The step's train file and optional test file.

    Returns
    -------
    SteadyStateDataModule | WindowedDataModule
        The DataModule for ``paradigm``.

    Raises
    ------
    ValueError
        If ``paradigm`` is unsupported.
    """
    shared = {
        "seed": int(cfg.seed),
        "split_seed": int(cfg.split_seed),
        "val_fraction": float(cfg.val_fraction),
        "batch_size": per_device_batch_size(cfg),
        "num_workers": int(cfg.num_workers),
        "normalization": normalization_strategy(cfg),
    }
    if paradigm == "steady":
        return SteadyStateDataModule(
            train_file,
            test_file,
            target_snapshots=int(cfg.paradigm.target_snapshots),
            input_source=steady_input_source(cfg),  # type: ignore[arg-type]
            **shared,  # type: ignore[arg-type]
        )
    if paradigm == "ar":
        window = cfg.model.window
        return WindowedDataModule(
            train_file,
            test_file,
            t_in=int(window.t_in),
            t_out=int(window.t_out),
            stride=int(window.stride),
            # Absent in older run snapshots (heat-pump default); the DataModule validates it
            seed_mode=str(cfg.paradigm.get("rollout_seed", "background")),  # type: ignore[arg-type]
            **shared,  # type: ignore[arg-type]
        )
    raise ValueError(f"unsupported paradigm: {paradigm!r}")


def model_io(stepfile: StepFile, cfg: DictConfig, paradigm: str) -> ModelIO:
    """Return the run-derived tensor interface (channels, grid, field names).

    Parameters
    ----------
    stepfile
        The run's train step file.
    cfg
        The composed run config.
    paradigm
        ``"steady"`` or ``"ar"``.

    Returns
    -------
    ModelIO
        The interface the adapter is built against.
    """
    # Conditioning series carried by the file, in canonical order (possibly none)
    series = tuple(name for name in b.SERIES_KEYS if name in stepfile.series_fields)
    grid = (int(stepfile.coords["x"].shape[0]), int(stepfile.coords["y"].shape[0]))

    # Steady names its source's channels; `initial_state` yields one channel named as the state
    if paradigm == "steady":
        source = steady_input_source(cfg)
        steady_fields = input_fields(stepfile, source)  # type: ignore[arg-type]  # validated there
        return ModelIO(
            len(steady_fields),
            0,
            int(cfg.paradigm.target_snapshots),
            grid=grid,
            static_fields=steady_fields,
            series_fields=series,
        )

    fields = tuple(stepfile.static_input_fields)
    return ModelIO(
        len(fields),
        int(cfg.model.window.t_in),
        int(cfg.model.window.t_out),
        grid=grid,
        static_fields=fields,
        series_fields=series,
    )


def reporting_scale(stepfile: StepFile, state_field: str) -> metrics.ReportingScale:
    """Return the scale the ``(normed)`` metric keys are reported on.

    The scale is the state field's min/max stats in the step file. For the heat-pump
    data these are the dataset's official min/max (``normalization_info.yaml``),
    which reproduce the reference's ``(normed)`` values; PDEBench ships no official
    range, so the converter's computed min/max is used.

    Parameters
    ----------
    stepfile
        The run's train step file.
    state_field
        Name of the predicted field.

    Returns
    -------
    metrics.ReportingScale
        The ``(min, max)`` reporting scale.

    Raises
    ------
    ValueError
        If the field has no min/max stats.
    """
    stats = stepfile.stats.get(state_field)
    if stats is None or stats.min is None or stats.max is None:
        raise ValueError(
            f"{stepfile.dataset_name}: no min/max stats on {state_field!r} — the "
            "reporting scale for the (normed) metric keys cannot be determined"
        )
    return metrics.ReportingScale(float(stats.min), float(stats.max))


def build_module(cfg: DictConfig, paradigm: str, model, stepfile: StepFile) -> BenchmarkModule:
    """Build the paradigm's Lightning module with the run's normalizer and policy config.

    Parameters
    ----------
    cfg
        The composed run config.
    paradigm
        ``"steady"`` or ``"ar"``.
    model
        The adapter from :func:`ml.models.build_model`.
    stepfile
        The run's train step file.

    Returns
    -------
    BenchmarkModule
        A :class:`SteadyModule` or :class:`RolloutModule`.

    Raises
    ------
    ValueError
        If ``paradigm`` is unsupported or the reporting scale is unavailable.
    """
    normalizer = stepfile.normalizer(normalization_strategy(cfg))  # type: ignore[arg-type]
    # Denormalize on the file's own state field ("temperature" is only the heat-pump name)
    state_field = stepfile.state_fields[0] if stepfile.state_fields else b.STATE_FIELD
    # The dataset's reported metric set; absent in older snapshots (heat-pump set).
    metric_set = str(cfg.step.get("metric_set", metrics.HEAT_PUMPS_METRICS))
    scale = reporting_scale(stepfile, state_field)
    if paradigm == "steady":
        return SteadyModule(
            model,
            cfg.model.training,
            normalizer=normalizer,
            state_field=state_field,
            metric_set=metric_set,
            reporting_scale=scale,
        )
    if paradigm == "ar":
        return RolloutModule(
            model,
            cfg.model.training,
            normalizer=normalizer,
            state_field=state_field,
            metric_set=metric_set,
            reporting_scale=scale,
            t_in=int(cfg.model.window.t_in),
            t_out=int(cfg.model.window.t_out),
            rollout_every_n_epochs=int(cfg.paradigm.rollout_every_n_epochs),
            rollout_trajectories=(
                None
                if cfg.paradigm.rollout_trajectories is None
                else int(cfg.paradigm.rollout_trajectories)
            ),
            eval_snapshots=str(cfg.paradigm.get("eval_snapshots", "last4")),  # type: ignore[arg-type]
        )
    raise ValueError(f"unsupported paradigm: {paradigm!r}")
