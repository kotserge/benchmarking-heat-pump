"""Shared training mechanism: config-driven policy, metric accumulation.

The harness is mechanism, the model config is policy: the optimizer, optional LR
scheduler, and loss are built from the model's ``training:`` block by registry
lookup (``KeyError`` for an unknown name). Everything benchmark-specific that must be identical
across models — the batchwise metric accumulation reproducing
:func:`ml.metrics.evaluate`, the denormalized evaluation, the logged keys — lives
here, in exactly one place.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from dadaptation import DAdaptAdan
from lightning.pytorch import LightningModule
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn

from ml import metrics
from ml.data import batch as b
from ml.data.stepfile import Normalizer
from ml.training.losses import (
    NormalizedMSELoss,
    RelativeH1Loss,
    RelativeL1Loss,
    RelativeL2Loss,
)
from ml.training.schedulers import LinearWarmupCosineAnnealingLR

# Registries _______

# Config-selectable components, looked up by name; an unknown name raises KeyError
LOSSES: dict[str, type[nn.Module]] = {
    "mse": nn.MSELoss,
    "l1": nn.L1Loss,
    "l2rel": RelativeL2Loss,
    "l1rel": RelativeL1Loss,
    "h1": RelativeH1Loss,
    "nmse": NormalizedMSELoss,  # AViT/MPP's published loss
}

OPTIMIZERS: dict[str, type[torch.optim.Optimizer]] = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "dadapt_adan": DAdaptAdan,  # AViT's published optimizer
    "sgd": torch.optim.SGD,
}

SCHEDULERS: dict[str, type[torch.optim.lr_scheduler.LRScheduler]] = {
    "cosine": torch.optim.lr_scheduler.CosineAnnealingLR,
    "onecycle": torch.optim.lr_scheduler.OneCycleLR,
    "step": torch.optim.lr_scheduler.StepLR,
    "warmup_cosine": LinearWarmupCosineAnnealingLR,
}


# Builders _______


def _kwargs(cfg: DictConfig) -> dict[str, Any]:
    """Return a config block as plain kwargs, minus the registry-lookup ``name`` key."""
    block = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(block, dict)
    return {str(k): v for k, v in block.items() if k != "name"}


def build_loss(name: str) -> nn.Module:
    """Instantiate the registered loss ``name`` with its default arguments.

    Parameters
    ----------
    name
        Key of :data:`LOSSES`.

    Returns
    -------
    nn.Module
        The loss module.

    Raises
    ------
    KeyError
        If ``name`` is not a registered loss.
    """
    if name not in LOSSES:
        raise KeyError(f"unknown loss: {name!r} (available: {sorted(LOSSES)})")
    return LOSSES[name]()


def build_optimizer(params: Iterable[Tensor] | nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    """Build the configured optimizer.

    With ``no_decay_norm_bias: true`` the parameters are split into two groups:
    biases and parameters with ``ndim <= 1`` (norm weights) get weight decay 0, the
    rest get the configured ``weight_decay``.

    Parameters
    ----------
    params
        The module (required for ``no_decay_norm_bias``) or its parameters.
    cfg
        Optimizer block: ``name`` (key of :data:`OPTIMIZERS`) plus constructor kwargs.

    Returns
    -------
    torch.optim.Optimizer
        The constructed optimizer.

    Raises
    ------
    KeyError
        If ``cfg.name`` is not a registered optimizer.
    TypeError
        If ``no_decay_norm_bias`` is set and ``params`` is not an ``nn.Module``.
    """
    name = str(cfg.name)
    if name not in OPTIMIZERS:
        raise KeyError(f"unknown optimizer: {name!r} (available: {sorted(OPTIMIZERS)})")

    kwargs = _kwargs(cfg)
    if kwargs.pop("no_decay_norm_bias", False):
        if not isinstance(params, nn.Module):
            raise TypeError("no_decay_norm_bias needs the module, not bare parameters")
        weight_decay = float(kwargs.pop("weight_decay", 0.0))
        decay: list[Tensor] = []
        no_decay: list[Tensor] = []
        for param_name, param in params.named_parameters():
            if not param.requires_grad:
                continue
            exempt = param.ndim <= 1 or param_name.endswith(".bias")
            (no_decay if exempt else decay).append(param)
        groups = [
            {"params": no_decay, "weight_decay": 0.0},
            {"params": decay, "weight_decay": weight_decay},
        ]
        return OPTIMIZERS[name](groups, **kwargs)

    if isinstance(params, nn.Module):
        params = params.parameters()
    return OPTIMIZERS[name](params, **kwargs)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: DictConfig
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build the configured LR scheduler around ``optimizer``.

    Parameters
    ----------
    optimizer
        The optimizer to schedule.
    cfg
        Scheduler block: ``name`` (key of :data:`SCHEDULERS`) plus constructor kwargs.

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler
        The constructed scheduler.

    Raises
    ------
    KeyError
        If ``cfg.name`` is not a registered scheduler.
    """
    name = str(cfg.name)
    if name not in SCHEDULERS:
        raise KeyError(f"unknown scheduler: {name!r} (available: {sorted(SCHEDULERS)})")
    return SCHEDULERS[name](optimizer, **_kwargs(cfg))


# Metric accumulation _______


def _all_reduce(value: float, op: torch.distributed.ReduceOp.RedOpType) -> float:
    """Combine one scalar across ranks; a no-op outside a process group.

    NCCL only reduces device tensors, so the scalar rides on the current CUDA
    device when that is the backend.
    """
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return value

    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.distributed.get_backend() == "nccl"
        else torch.device("cpu")
    )
    tensor = torch.tensor(value, dtype=torch.float64, device=device)
    torch.distributed.all_reduce(tensor, op=op)
    return float(tensor.item())


class MetricAccumulator:
    """Batchwise accumulation reproducing a metric set's ``evaluate`` exactly.

    Sample-count-weighted means are exact for the per-sample-mean metrics and the
    elementwise ones (equal element counts per sample). Two keys need special
    handling: the L-infinity error accumulates by max, and RMSE is derived from the
    accumulated MSE at compute time (a mean of per-batch RMSEs would be wrong).
    The metric set selects which keys those are.

    Multi-device runs shard the validation set, so each rank holds only part of the
    total. :meth:`reduce` combines them — weighted sums and the sample count add,
    the L-infinity error takes the maximum — leaving every rank with identical
    totals, so the checkpoint callback sees the same monitor value on every rank.

    Parameters
    ----------
    metric_set
        Name of the metric set (see :func:`ml.metrics.metric_set`).
    scale
        Reporting scale passed to the set's ``evaluate``.
    """

    def __init__(
        self,
        metric_set: str = metrics.HEAT_PUMPS_METRICS,
        scale: metrics.ReportingScale = metrics.OFFICIAL_TEMPERATURE_SCALE,
    ) -> None:
        self._set = metrics.metric_set(metric_set)
        self._scale = scale
        self._sums: dict[str, float] = {}
        self._counts: dict[str, int] = {}
        self._excluded: dict[str, int] = {}
        # Seeded from the static key lists so every rank reduces the same keys, even with no batches
        self._pooled: dict[str, list[float]] = {key: [0.0, 0.0] for key in self._set.pooled_keys}
        self._maxima: dict[str, float] = dict.fromkeys(self._set.max_keys, 0.0)
        # Integer counts so the percentage is bit-identical to scoring the split at once
        self._counted: dict[str, list[int]] = {key: [0, 0] for key in self._set.counted_keys}
        self._count = 0
        self._reduced = False

    def update(self, predictions_c: Tensor, labels_c: Tensor) -> None:
        """Add one batch of physical-unit predictions and labels to the running totals.

        Parameters
        ----------
        predictions_c, labels_c
            Denormalized prediction and label tensors with the batch on dim 0.
        """
        values = self._set.evaluate(predictions_c, labels_c, self._scale)
        support = self._set.support(labels_c)
        n = labels_c.shape[0]

        for key in self._set.averaged_keys:
            # Weight by samples actually scored: ratio keys skip samples with an empty label mask
            scored = support.get(key, n)
            self._excluded[key] = self._excluded.get(key, 0) + (n - scored)
            if key not in values:
                continue
            self._sums[key] = self._sums.get(key, 0.0) + values[key] * scored
            self._counts[key] = self._counts.get(key, 0) + scored

        # Pooled diagnostic: one ratio of summed parts, not a mean of per-sample ratios
        if self._set.pooled_parts is not None:
            for key, (numerator, denominator) in self._set.pooled_parts(
                predictions_c, labels_c
            ).items():
                parts = self._pooled.setdefault(key, [0.0, 0.0])
                parts[0] += numerator
                parts[1] += denominator

        # PAT: sum integer counts, divide once in compute() so it is exact for any batch layout
        if self._set.count_parts is not None:
            for key, (above, total) in self._set.count_parts(predictions_c, labels_c).items():
                parts = self._counted[key]
                parts[0] += above
                parts[1] += total

        for key in self._set.max_keys:
            self._maxima[key] = max(self._maxima[key], values[key])
        self._count += n

    def reduce(self) -> None:
        """Combine the per-rank state so every rank holds the run's totals.

        **Collective**: every rank must call it at the same point, which is why it
        sits at the top of the epoch hook rather than inside ``has_data`` — a rank
        that drew no validation batches must still take part or the group hangs.
        Idempotent within an epoch, so a paradigm that reduces before reading the
        monitor does not double-count when the base hook reduces again.
        """
        if self._reduced:
            return
        self._reduced = True

        # Sorted keys keep every rank's collective sequence in lockstep; counts reduce with sums
        for key in sorted(self._set.averaged_keys):
            self._sums[key] = _all_reduce(self._sums.get(key, 0.0), torch.distributed.ReduceOp.SUM)
            self._counts[key] = int(
                _all_reduce(float(self._counts.get(key, 0)), torch.distributed.ReduceOp.SUM)
            )
            self._excluded[key] = int(
                _all_reduce(float(self._excluded.get(key, 0)), torch.distributed.ReduceOp.SUM)
            )
        for key in sorted(self._set.pooled_keys):
            parts = self._pooled[key]
            parts[0] = _all_reduce(parts[0], torch.distributed.ReduceOp.SUM)
            parts[1] = _all_reduce(parts[1], torch.distributed.ReduceOp.SUM)

        for key in sorted(self._set.counted_keys):
            parts = self._counted[key]
            parts[0] = int(_all_reduce(float(parts[0]), torch.distributed.ReduceOp.SUM))
            parts[1] = int(_all_reduce(float(parts[1]), torch.distributed.ReduceOp.SUM))

        for key in sorted(self._set.max_keys):
            self._maxima[key] = _all_reduce(self._maxima[key], torch.distributed.ReduceOp.MAX)

        self._count = int(_all_reduce(float(self._count), torch.distributed.ReduceOp.SUM))

    @property
    def has_data(self) -> bool:
        """Whether at least one sample has been accumulated."""
        return self._count > 0

    @property
    def monitor_key(self) -> str:
        """The set's model-selection metric (AR checkpoint selection)."""
        return self._set.monitor_key

    @property
    def excluded_counts(self) -> dict[str, int]:
        """Samples each key could not be scored on, by key (0 entries dropped).

        The excluded trajectories are the ones with an empty label mask (the
        quietest), so a reported MaskedMAE is conditioned on trajectories with a
        plume and should be read next to this count.
        """
        return {key: count for key, count in sorted(self._excluded.items()) if count}

    def compute(self) -> dict[str, float]:
        """Return the accumulated metric values in the set's declared key order.

        Returns
        -------
        dict[str, float]
            Metric key to value; keys with no scored samples are omitted.

        Raises
        ------
        ValueError
            If no batch has been accumulated.
        """
        if self._count == 0:
            raise ValueError("no batches accumulated")
        out = {
            key: total / self._counts[key]
            for key, total in self._sums.items()
            if self._counts.get(key)
        }
        out.update(self._maxima)

        # int64 count / int total promotes to float32 as in the reference; that rounding is kept
        for key, (above, total) in self._counted.items():
            if total:
                out[key] = float(torch.tensor(above) / total * 100.0)

        for rmse_key, mse_key in self._set.derived_rmse:
            out[rmse_key] = out[mse_key] ** 0.5

        # Order the keys as the set declares them (the reference and results-file order)
        return {key: out[key] for key in self._set.keys if key in out}

    @property
    def pooled_values(self) -> dict[str, float]:
        """The pooled counterpart of each ratio key, where the split had support.

        Not part of :meth:`compute`: those are the official keys and downstream
        consumers check that key set exactly.
        """
        return {
            metrics.pooled_key(key): numerator / denominator
            for key, (numerator, denominator) in sorted(self._pooled.items())
            if denominator
        }

    def reset(self) -> None:
        """Clear all accumulated state for the next epoch."""
        self._sums.clear()
        self._counts.clear()
        self._excluded.clear()
        self._pooled = {key: [0.0, 0.0] for key in self._set.pooled_keys}
        self._maxima = dict.fromkeys(self._set.max_keys, 0.0)
        self._counted = {key: [0, 0] for key in self._set.counted_keys}
        self._count = 0
        self._reduced = False


# Lightning module _______


class BenchmarkModule(LightningModule):
    """Paradigm-independent Lightning core for every benchmark model.

    Optimizer, scheduler and loss come from the model's ``training:`` block; the
    benchmark metrics are accumulated over validation in physical units.

    Parameters
    ----------
    model
        The adapter returned by :func:`ml.models.build_model`.
    training_cfg
        The model's ``training:`` block (``loss``, ``optimizer``, optional
        ``scheduler``).
    normalizer
        The run's normalizer; inverts model-space predictions to physical units.
    state_field
        Name of the predicted field in the normalizer.
    metric_set
        Name of the validation metric set.
    reporting_scale
        Scale the ``(normed)`` metric keys are reported on.
    """

    def __init__(
        self,
        model: nn.Module,
        training_cfg: DictConfig,
        *,
        normalizer: Normalizer,
        state_field: str = b.STATE_FIELD,
        metric_set: str = metrics.HEAT_PUMPS_METRICS,
        reporting_scale: metrics.ReportingScale = metrics.OFFICIAL_TEMPERATURE_SCALE,
    ) -> None:
        super().__init__()
        self.model = model
        self._training_cfg = training_cfg
        self.loss = build_loss(str(training_cfg.loss))
        self._normalizer = normalizer
        self._state_field = state_field
        self._reporting_scale = reporting_scale
        self._val_metrics = MetricAccumulator(metric_set, reporting_scale)

    @property
    def normalizer(self) -> Normalizer:
        """The run's normalizer (evaluation datasets must share it with the module)."""
        return self._normalizer

    @property
    def reporting_scale(self) -> metrics.ReportingScale:
        """The scale the ``(normed)`` keys are reported on.

        Carried on the module so training-time validation and `ml-eval` cannot drift
        onto different scales for the same key name; `ml.training.setup.build_module`
        reads it off the run's train file.
        """
        return self._reporting_scale

    def on_fit_start(self) -> None:
        """Raise ``RuntimeError`` if ``world_size > 1`` but no process group exists.

        The metric accumulation all-reduces across ranks, which needs an
        initialized ``torch.distributed`` process group.
        """
        if self.trainer.world_size > 1 and not torch.distributed.is_initialized():
            raise RuntimeError(
                f"world_size {self.trainer.world_size} without an initialized process "
                "group: the benchmark metrics could not be combined across ranks"
            )

    def configure_optimizers(self) -> OptimizerLRScheduler:
        """Return the configured optimizer, plus the scheduler when one is configured."""
        optimizer = build_optimizer(self, self._training_cfg.optimizer)
        if "scheduler" not in self._training_cfg:
            return optimizer
        scheduler = build_scheduler(optimizer, self._training_cfg.scheduler)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def denormalize_state(self, values: Tensor) -> Tensor:
        """Map normalized model-space state values to physical °C on the CPU."""
        inverted = self._normalizer.invert(self._state_field, values.detach().cpu().numpy())
        return torch.from_numpy(inverted)

    def accumulate_val_metrics(self, prediction: Tensor, target: Tensor) -> None:
        """Denormalize a validation prediction/target pair and add it to the metrics."""
        self._val_metrics.update(self.denormalize_state(prediction), self.denormalize_state(target))

    def on_validation_epoch_end(self) -> None:
        """Reduce the metrics across ranks, log them (rank zero) and reset."""
        # Collective: every rank must reduce, even one with no batches, before checking has_data
        self._val_metrics.reduce()

        # Log the official keys on rank zero and reset; cadenced paradigms skip off epochs
        if not self._val_metrics.has_data:
            return
        for key, value in self._val_metrics.compute().items():
            self.log(f"val/{key}", value, rank_zero_only=True)
        self._val_metrics.reset()
