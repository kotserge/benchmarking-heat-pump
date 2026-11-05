"""Shared benchmark metrics: the official metric set and the PDE-surrogate set.

Key strings, formulas and aggregation match the reference evaluation, so a results
file produced here compares directly against one the reference produced.

Units: :func:`evaluate` takes predictions and labels in **physical °C**. The
"(unnormed)" keys are computed on those values directly; the "(normed)" keys on the
dataset's official label min/max (see :class:`ReportingScale`). MAPE is reported as
sklearn's epsilon-clamped *fraction* under the ``[%]`` key, and MaskedMAE carries a
``[degC]`` unit on what is a dimensionless ratio; both strings are the official keys.

The two ratio metrics (MaskedMAE, shape mismatch) divide by a mask drawn from the
label. A sample whose label never leaves the threshold has an empty mask; under
:func:`evaluate` it is left out of the batch average and counted through
:func:`heat_pumps_support`.

Datasets outside the heat-pump benchmark select a different **metric set**
(:data:`METRIC_SETS`). They keep the classical keys and drop the four plume keys,
whose thresholds are temperature differences around a background state such a
dataset does not have. They add :func:`nrmse`, and their reporting scale is the
train file's computed min/max.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

# Empty-label-mask policy of the ratio metrics: raise ValueError, or skip the sample
type EmptyPolicy = Literal["raise", "skip"]

# Benchmark constants _______

# Background temperature and official thresholds [°C]; shape and masked MAE reuse the PAT ones
T_INIT_C = 10.0
PAT_LOW_THRESHOLD_C = 0.1
PAT_HIGH_THRESHOLD_C = 1.0
SHAPE_THRESHOLD_C = PAT_LOW_THRESHOLD_C
MASKED_MAE_THRESHOLD_C = PAT_HIGH_THRESHOLD_C

# Shortest time axis f_shape accepts.
MIN_SHAPE_SNAPSHOTS = 3

# Tensor ranks the per-sample metrics accept: one (T, H, W) sample or a (B, T, H, W) batch
SAMPLE_NDIM = 3
BATCH_NDIM = 4

# Official result keys, verbatim, in the official reporting order.
KEY_MSE = "MSE (normed) [-]"
KEY_MSE_C = "MSE (unnormed) [degC^2]"
KEY_RMSE = "RMSE (normed) [-]"
KEY_RMSE_C = "RMSE (unnormed) [degC]"
KEY_MAE = "MAE (normed) [-]"
KEY_MAE_C = "MAE (unnormed) [degC]"
KEY_MAX_ERROR = "Max Error (normed) [-]"
KEY_MAX_ERROR_C = "Max Error (unnormed) [degC]"
KEY_MAPE = "MAPE (normed) [%]"
KEY_PAT = "PAT 0.1degC (unnormed) [%]"
KEY_PAT_HIGH = "PAT 1.0degC (unnormed) [%]"
KEY_MASKED_MAE = "MaskedMAE (unnormed) [degC]"
KEY_SHAPE_MISMATCH = "Shape mismatch (unnormed) [-]"

# Keys every dataset gets; PDEBench files keep the "[degC]" strings so one table holds all
CLASSICAL_KEYS = (
    KEY_MSE,
    KEY_MSE_C,
    KEY_MAE,
    KEY_MAE_C,
    KEY_MAX_ERROR,
    KEY_MAX_ERROR_C,
    KEY_MAPE,
)

# Keys thresholded around the degC background state, which only the heat-pump problem has
PLUME_KEYS = (
    KEY_PAT,
    KEY_PAT_HIGH,
    KEY_MASKED_MAE,
    KEY_SHAPE_MISMATCH,
)

# RMSE keys come last in the official order; they are derived from the accumulated MSE
RMSE_KEYS = (KEY_RMSE, KEY_RMSE_C)

RESULT_KEYS = (*CLASSICAL_KEYS, *PLUME_KEYS, *RMSE_KEYS)

# The PAT threshold [°C] behind each PAT key.
PAT_THRESHOLDS: dict[str, float] = {
    KEY_PAT: PAT_LOW_THRESHOLD_C,
    KEY_PAT_HIGH: PAT_HIGH_THRESHOLD_C,
}

# The PDE-surrogate set: the classical keys and the RMSE keys, plus nRMSE.
KEY_NRMSE = "nRMSE [-]"

RESULT_KEYS_PDEBENCH = (*CLASSICAL_KEYS, *RMSE_KEYS, KEY_NRMSE)


# Reporting scale _______


@dataclass(frozen=True)
class ReportingScale:
    """Min/max range mapped onto (0, 1) for the ``(normed)`` keys.

    The ``(normed)`` values match the official ones only on the dataset's
    **official** label min/max (the publishers' ``normalization_info.yaml``, stored
    in the step files as the state field's min/max stats), not on the nominal range
    of :data:`OFFICIAL_TEMPERATURE_SCALE`.

    Build one from a step file with ``ml.training.setup.reporting_scale``.
    :data:`OFFICIAL_TEMPERATURE_SCALE` is the default for a call without a file.

    Parameters
    ----------
    min, max
        Range bounds in physical units.

    Raises
    ------
    ValueError
        If ``max`` is not greater than ``min``.
    """

    min: float
    max: float

    def __post_init__(self) -> None:
        """Validate the range bounds."""
        if not self.max > self.min:
            raise ValueError(f"degenerate reporting scale: min {self.min}, max {self.max}")

    def normalize(self, values_c: Tensor) -> Tensor:
        """Map physical-unit values onto this (0, 1) reporting scale."""
        return (values_c - self.min) / (self.max - self.min)


# Nominal benchmark temperature range [°C]; differs from the official per-dataset stats
OFFICIAL_TEMPERATURE_SCALE = ReportingScale(5.0, 15.0)


def _check_shapes(prediction: Tensor, label: Tensor) -> None:
    """Raise ``ValueError`` if ``prediction`` and ``label`` differ in shape."""
    if prediction.shape != label.shape:
        raise ValueError(
            f"shape mismatch: prediction {tuple(prediction.shape)}, label {tuple(label.shape)}"
        )


# Elementwise metrics _______


def max_error(prediction: Tensor, label: Tensor) -> Tensor:
    """Compute the L-infinity error over all elements."""
    _check_shapes(prediction, label)
    return torch.max(torch.abs(prediction - label))


def pat(prediction: Tensor, label: Tensor, threshold: float) -> Tensor:
    """Compute the percentage of cells whose absolute error exceeds ``threshold`` [%].

    Parameters
    ----------
    prediction, label
        Tensors of equal shape.
    threshold
        Positive difference in the same units as the tensors (physical °C for the
        official keys).

    Returns
    -------
    Tensor
        Scalar percentage, **float32 regardless of input dtype**: an integer count
        divided by an integer count promotes to torch's default dtype, so the value
        carries ~7 significant digits.

    Raises
    ------
    ValueError
        If the shapes differ or ``threshold`` is not positive.
    """
    above, total = pat_counts(prediction, label, threshold)
    return torch.tensor(above) / total * 100.0


def pat_counts(prediction: Tensor, label: Tensor, threshold: float) -> tuple[int, int]:
    """Count the cells above ``threshold`` and the cells in total.

    Summing both counts over batches and dividing once gives the same value as
    :func:`pat` on the whole split in one call; averaging per-batch percentages
    agrees only to float32.

    Returns
    -------
    tuple[int, int]
        ``(cells with absolute error above threshold, total cells)``.

    Raises
    ------
    ValueError
        If the shapes differ or ``threshold`` is not positive.
    """
    _check_shapes(prediction, label)
    if threshold <= 0:
        raise ValueError(f"PAT threshold must be positive, got {threshold}")
    return int(torch.sum(torch.abs(prediction - label) > threshold)), prediction.numel()


def mape_fraction(prediction: Tensor, label: Tensor) -> Tensor:
    """Compute sklearn's mean absolute percentage error, as a fraction (not x100).

    The label magnitude is clamped below at float64 machine epsilon, as sklearn does.
    """
    _check_shapes(prediction, label)
    eps = torch.finfo(torch.float64).eps
    ratio = torch.abs(label - prediction) / torch.clamp(torch.abs(label), min=eps)
    return torch.mean(ratio)


# Per-sample metrics _______


def masked_mae(
    prediction: Tensor,
    label: Tensor,
    *,
    threshold: float = MASKED_MAE_THRESHOLD_C,
    t_init: float = T_INIT_C,
    on_empty: EmptyPolicy = "raise",
) -> Tensor:
    """Compute the paper's normed masked MAE (f²_mask) beyond ``t_init ± threshold``.

    The value is a scale-invariant ratio, so the physical-°C value equals the
    normalized one.

    Parameters
    ----------
    prediction, label
        ``(T, H, W)`` for one sample, or ``(B, T, H, W)``, whose per-sample values
        are averaged over the batch.
    threshold
        Positive half-width of the band around ``t_init`` that is masked out.
    t_init
        Background value the band is centred on.
    on_empty
        What a sample whose label never leaves ``t_init ± threshold`` (an empty
        mask, so no denominator) does: ``"raise"`` raises, ``"skip"`` averages over
        the remaining samples only.

    Returns
    -------
    Tensor
        Scalar ratio.

    Raises
    ------
    ValueError
        If the shapes differ, ``threshold`` is not positive, the rank is neither 3
        nor 4, a 3D label mask is empty, every sample's mask is empty, or any
        sample's mask is empty under ``on_empty="raise"``.
    """
    _check_shapes(prediction, label)
    if threshold <= 0:
        raise ValueError(f"masked-MAE threshold must be positive, got {threshold}")

    # Signed excess of each cell beyond the band t_init ± threshold
    def mask(values: Tensor) -> Tensor:
        above = torch.where(values > t_init + threshold, values - t_init - threshold, 0.0)
        below = torch.where(values < t_init - threshold, values - t_init + threshold, 0.0)
        return above + below

    label_masked, prediction_masked = mask(label), mask(prediction)

    # Masked error over masked label magnitude, per sample and batch-averaged for 4D input
    if label.ndim == SAMPLE_NDIM:
        denominator = torch.mean(torch.abs(label_masked))
        if denominator == 0:
            raise ValueError("empty label mask: no cell deviates beyond the threshold")
        return torch.mean(torch.abs(label_masked - prediction_masked)) / denominator
    if label.ndim == BATCH_NDIM:
        denominator = torch.mean(torch.abs(label_masked), dim=(1, 2, 3))
        supported = denominator != 0
        if not bool(supported.any()):
            raise ValueError("empty label mask in every sample")
        if on_empty == "raise" and not bool(supported.all()):
            raise ValueError("empty label mask in at least one sample")

        # Select before dividing, so an unsupported sample never forms a nan.
        per_sample = torch.mean(torch.abs(label_masked - prediction_masked), dim=(1, 2, 3))
        return torch.mean(per_sample[supported] / denominator[supported])
    raise ValueError(f"masked_mae expects (T,H,W) or (B,T,H,W), got {tuple(label.shape)}")


def shape_mismatch(
    prediction: Tensor,
    label: Tensor,
    *,
    threshold: float = SHAPE_THRESHOLD_C,
    t_init: float = T_INIT_C,
    on_empty: EmptyPolicy = "raise",
) -> Tensor:
    """Compute the paper's f_shape: mismatch of the time-union plume masks (f¹_mask).

    The plume mask is the union over all timesteps of the cells deviating from
    ``t_init`` by more than ``threshold``; the value is
    ``sum |mask_label - mask_pred| / sum mask_label``, a scale-invariant ratio.
    Values above 1.0 occur whenever the prediction marks more plume cells than the
    label; a uniform-background prediction gives exactly 1.0.

    Parameters
    ----------
    prediction, label
        ``(T, H, W)`` for one sample, or ``(B, T, H, W)``, whose per-sample values
        are averaged over the batch. ``T`` must be at least
        :data:`MIN_SHAPE_SNAPSHOTS`.
    threshold
        Deviation from ``t_init`` above which a cell belongs to the plume.
    t_init
        Background value.
    on_empty
        As in :func:`masked_mae`, for a sample whose label has no plume cell.

    Returns
    -------
    Tensor
        Scalar ratio, **float32 regardless of input dtype** (integer division, as
        in :func:`pat`).

    Raises
    ------
    ValueError
        If the shapes differ, the time axis is too short, the rank is neither 3 nor
        4, a 3D label has no plume, every sample lacks a plume, or any sample lacks
        one under ``on_empty="raise"``.
    """
    _check_shapes(prediction, label)
    # Reject a time axis shorter than MIN_SHAPE_SNAPSHOTS
    if label.shape[-3] < MIN_SHAPE_SNAPSHOTS:
        raise ValueError(
            f"shape_mismatch needs at least {MIN_SHAPE_SNAPSHOTS} snapshots on the "
            f"time axis, got {label.shape[-3]}"
        )

    def single(pred: Tensor, lab: Tensor) -> Tensor | None:
        # Union over the time axis: a cell belongs to the plume if it ever deviates.
        pred_mask = (torch.abs(pred - t_init) > threshold).amax(dim=0).to(torch.int64)
        lab_mask = (torch.abs(lab - t_init) > threshold).amax(dim=0).to(torch.int64)
        lab_total = torch.sum(lab_mask)
        # An empty label plume has no denominator; the caller applies on_empty
        if lab_total == 0:
            return None
        return torch.sum(torch.abs(lab_mask - pred_mask)) / lab_total

    # Apply per sample and batch-average for 4D input
    if label.ndim == SAMPLE_NDIM:
        value = single(prediction, label)
        if value is None:
            raise ValueError("empty label plume: cannot compute the shape metric")
        return value
    if label.ndim == BATCH_NDIM:
        values = [single(p, y) for p, y in zip(prediction, label, strict=True)]
        supported = [value for value in values if value is not None]
        if not supported:
            raise ValueError("empty label plume in every sample")
        if on_empty == "raise" and len(supported) != len(values):
            raise ValueError("empty label plume in at least one sample")
        return torch.stack(supported).mean()
    raise ValueError(f"shape_mismatch expects (T,H,W) or (B,T,H,W), got {tuple(label.shape)}")


# PDE-surrogate metric _______


def nrmse(prediction: Tensor, label: Tensor) -> Tensor:
    """Compute the normalized RMSE.

    ``||pred - label||_2 / ||label||_2`` per snapshot: the spatial RMSE divided by
    the label's spatial RMS, averaged over the time axis and then over the batch
    ([1]_, eq. 4).

    Parameters
    ----------
    prediction, label
        ``(T, H, W)`` for one sample, or ``(B, T, H, W)``.

    Returns
    -------
    Tensor
        Scalar nRMSE.

    Raises
    ------
    ValueError
        If the shapes differ, the rank is neither 3 nor 4, or any label snapshot is
        all zeros.

    References
    ----------
    .. [1] M. Takamoto et al., "PDEBench: An Extensive Benchmark for Scientific
       Machine Learning", NeurIPS 2022 Datasets and Benchmarks.
    """
    _check_shapes(prediction, label)

    # Promote one sample to a batch of one
    if label.ndim == SAMPLE_NDIM:
        prediction, label = prediction[None], label[None]
    elif label.ndim != BATCH_NDIM:
        raise ValueError(f"nrmse expects (T,H,W) or (B,T,H,W), got {tuple(label.shape)}")

    # Spatial RMSE over spatial label RMS, per snapshot
    spatial = (-2, -1)
    error = torch.sqrt(torch.mean((prediction - label) ** 2, dim=spatial))
    reference = torch.sqrt(torch.mean(label**2, dim=spatial))
    if torch.any(reference == 0):
        raise ValueError("all-zero label snapshot: the normalized RMSE is undefined")
    return torch.mean(error / reference)


# Evaluation dicts _______


def _batch_size(labels: Tensor) -> int:
    """Return the sample count of a ``(T,H,W)`` or ``(B,T,H,W)`` tensor."""
    return 1 if labels.ndim == SAMPLE_NDIM else labels.shape[0]


def heat_pumps_pat_counts(predictions_c: Tensor, labels_c: Tensor) -> dict[str, tuple[int, int]]:
    """Count above-threshold and total cells for both PAT keys.

    Returns
    -------
    dict[str, tuple[int, int]]
        PAT key -> :func:`pat_counts` at that key's threshold.
    """
    return {
        key: pat_counts(predictions_c, labels_c, threshold)
        for key, threshold in PAT_THRESHOLDS.items()
    }


def heat_pumps_support(labels_c: Tensor) -> dict[str, int]:
    """Count the samples of a batch each official key can be scored on.

    Every key but the two ratio keys covers every sample. The ratio keys divide by a
    mask drawn from the label, so a sample whose label never deviates from
    :data:`T_INIT_C` by more than the key's threshold is not counted for that key.

    Parameters
    ----------
    labels_c
        ``(T, H, W)`` or ``(B, T, H, W)`` labels in physical °C.

    Returns
    -------
    dict[str, int]
        Result key -> number of supported samples.
    """
    n = _batch_size(labels_c)
    flat = labels_c.reshape(n, -1)
    deviation = torch.abs(flat - T_INIT_C)

    counts: dict[str, int] = dict.fromkeys(RESULT_KEYS, n)
    counts[KEY_SHAPE_MISMATCH] = int((deviation > SHAPE_THRESHOLD_C).any(dim=1).sum())
    counts[KEY_MASKED_MAE] = int((deviation > MASKED_MAE_THRESHOLD_C).any(dim=1).sum())
    return counts


def full_support(labels: Tensor) -> dict[str, int]:
    """Count every sample as supported for every PDE-surrogate key."""
    counts: dict[str, int] = dict.fromkeys(RESULT_KEYS_PDEBENCH, _batch_size(labels))
    return counts


# Suffix of a ratio key's pooled variant: one ratio of sums, not a mean of per-sample ratios
POOLED_SUFFIX = " (pooled)"


def pooled_key(key: str) -> str:
    """Return the pooled diagnostic key of a ratio key."""
    return f"{key}{POOLED_SUFFIX}"


def heat_pumps_pooled_parts(
    predictions_c: Tensor, labels_c: Tensor
) -> dict[str, tuple[float, float]]:
    """Sum numerators and denominators of the two ratio keys over supported samples.

    The official aggregation is a mean of per-sample ratios, in which one sample with
    a tiny denominator can dominate. Dividing the summed numerator by the summed
    denominator instead weights each sample by its mask size. Unsupported samples
    (empty label mask) are left out of both sums, so the pooled value covers the
    same samples as the official key.

    Parameters
    ----------
    predictions_c, labels_c
        ``(T, H, W)`` or ``(B, T, H, W)`` tensors in physical °C.

    Returns
    -------
    dict[str, tuple[float, float]]
        Ratio key -> ``(numerator sum, denominator sum)``.
    """
    if labels_c.ndim == SAMPLE_NDIM:
        predictions_c, labels_c = predictions_c[None], labels_c[None]

    # MaskedMAE: mean masked absolute error against the mean masked label.
    threshold, t_init = MASKED_MAE_THRESHOLD_C, T_INIT_C

    def mask(values: Tensor) -> Tensor:
        above = torch.where(values > t_init + threshold, values - t_init - threshold, 0.0)
        below = torch.where(values < t_init - threshold, values - t_init + threshold, 0.0)
        return above + below

    label_masked, prediction_masked = mask(labels_c), mask(predictions_c)
    denominator = torch.mean(torch.abs(label_masked), dim=(1, 2, 3))
    numerator = torch.mean(torch.abs(label_masked - prediction_masked), dim=(1, 2, 3))
    supported = denominator != 0

    # f_shape: mismatched plume cells against the label's plume cells.
    plume = (torch.abs(labels_c - t_init) > SHAPE_THRESHOLD_C).amax(dim=1)
    predicted = (torch.abs(predictions_c - t_init) > SHAPE_THRESHOLD_C).amax(dim=1)
    shape_denominator = plume.sum(dim=(1, 2))
    shape_numerator = (plume.to(torch.int64) - predicted.to(torch.int64)).abs().sum(dim=(1, 2))
    shape_supported = shape_denominator != 0

    return {
        KEY_MASKED_MAE: (
            float(numerator[supported].sum()),
            float(denominator[supported].sum()),
        ),
        KEY_SHAPE_MISMATCH: (
            float(shape_numerator[shape_supported].sum()),
            float(shape_denominator[shape_supported].sum()),
        ),
    }


def _classical(values: Tensor, labels: Tensor, scale: ReportingScale) -> dict[str, float]:
    """Compute the classical keys and the two RMSE keys.

    Each classical metric is computed on ``scale`` (the ``(normed)`` keys) and on the
    values as given (the ``(unnormed)`` keys). RMSE is the square root of the MSE.
    """
    normed_values, normed_labels = scale.normalize(values), scale.normalize(labels)

    mse_normed = torch.mean((normed_values - normed_labels) ** 2)
    mse_direct = torch.mean((values - labels) ** 2)
    return {
        KEY_MSE: mse_normed.item(),
        KEY_MSE_C: mse_direct.item(),
        KEY_MAE: torch.mean(torch.abs(normed_values - normed_labels)).item(),
        KEY_MAE_C: torch.mean(torch.abs(values - labels)).item(),
        KEY_MAX_ERROR: max_error(normed_values, normed_labels).item(),
        KEY_MAX_ERROR_C: max_error(values, labels).item(),
        KEY_MAPE: mape_fraction(normed_values, normed_labels).item(),
        KEY_RMSE: torch.sqrt(mse_normed).item(),
        KEY_RMSE_C: torch.sqrt(mse_direct).item(),
    }


def evaluate(
    predictions_c: Tensor,
    labels_c: Tensor,
    scale: ReportingScale = OFFICIAL_TEMPERATURE_SCALE,
) -> dict[str, float]:
    """Compute all heat-pump benchmark metrics.

    Parameters
    ----------
    predictions_c, labels_c
        ``(T, H, W)`` or ``(B, T, H, W)`` tensors in **physical °C**.
    scale
        The dataset's official label range (see :class:`ReportingScale`); the
        default is the nominal range.

    Returns
    -------
    dict[str, float]
        Official key -> value. A ratio key with no supported sample in the batch is
        omitted.

    Raises
    ------
    ValueError
        If the shapes differ.
    """
    _check_shapes(predictions_c, labels_c)
    results = _classical(predictions_c, labels_c, scale)

    # Plume metrics threshold °C differences around the background state, never normalized values
    for key, threshold in PAT_THRESHOLDS.items():
        results[key] = pat(predictions_c, labels_c, threshold).item()

    # Ratio keys skip empty-mask samples and are omitted when no sample is supported
    support = heat_pumps_support(labels_c)
    if support[KEY_MASKED_MAE]:
        results[KEY_MASKED_MAE] = masked_mae(predictions_c, labels_c, on_empty="skip").item()
    if support[KEY_SHAPE_MISMATCH]:
        results[KEY_SHAPE_MISMATCH] = shape_mismatch(
            predictions_c, labels_c, on_empty="skip"
        ).item()
    return results


def evaluate_pdebench(
    predictions: Tensor,
    labels: Tensor,
    scale: ReportingScale = OFFICIAL_TEMPERATURE_SCALE,
) -> dict[str, float]:
    """Compute the classical keys, the RMSE keys and nRMSE.

    Parameters
    ----------
    predictions, labels
        ``(T, H, W)`` or ``(B, T, H, W)`` tensors.
    scale
        The train file's computed min/max (PDEBench publishes no official range).

    Returns
    -------
    dict[str, float]
        Key of :data:`RESULT_KEYS_PDEBENCH` -> value.

    Raises
    ------
    ValueError
        If the shapes differ, or as :func:`nrmse`.
    """
    _check_shapes(predictions, labels)

    results = _classical(predictions, labels, scale)
    results[KEY_NRMSE] = nrmse(predictions, labels).item()
    return results


# Metric sets _______


@dataclass(frozen=True)
class MetricSet:
    """One dataset family's reported metrics and how they accumulate batchwise.

    ``max_keys`` accumulate by maximum and each ``derived_rmse`` pair rebuilds an
    RMSE key from its MSE key at compute time; every other key is a
    sample-count-weighted mean. ``monitor_key`` is the set's model-selection metric.
    ``support`` reports how many samples of a batch each key can be scored on, which
    is the weight the accumulator gives that key.

    Notes
    -----
    ``pooled_keys`` must be static: the accumulator's reduce is collective, so every
    rank iterates the same keys in the same order even if it drew no batches;
    otherwise the process group hangs.
    """

    keys: tuple[str, ...]
    evaluate: Callable[[Tensor, Tensor, ReportingScale], dict[str, float]]
    support: Callable[[Tensor], dict[str, int]]
    max_keys: tuple[str, ...]
    # (rmse key, mse key) pairs: a mean of per-batch RMSEs would be wrong.
    derived_rmse: tuple[tuple[str, str], ...]
    monitor_key: str
    # Keys accumulated as two summed integers and divided once (see :func:`pat_counts`).
    counted_keys: tuple[str, ...] = ()
    count_parts: Callable[[Tensor, Tensor], dict[str, tuple[int, int]]] | None = None
    # Pooled diagnostic keys and their (numerator, denominator) sums
    pooled_keys: tuple[str, ...] = ()
    pooled_parts: Callable[[Tensor, Tensor], dict[str, tuple[float, float]]] | None = None

    @property
    def averaged_keys(self) -> tuple[str, ...]:
        """Keys the accumulator carries as a sample-weighted mean."""
        special = {
            *self.max_keys,
            *self.counted_keys,
            *(rmse for rmse, _ in self.derived_rmse),
        }
        return tuple(key for key in self.keys if key not in special)


HEAT_PUMPS_METRICS = "heat_pumps"
PDEBENCH_METRICS = "pdebench"

METRIC_SETS: dict[str, MetricSet] = {
    HEAT_PUMPS_METRICS: MetricSet(
        keys=RESULT_KEYS,
        evaluate=evaluate,
        support=heat_pumps_support,
        max_keys=(KEY_MAX_ERROR, KEY_MAX_ERROR_C),
        derived_rmse=((KEY_RMSE, KEY_MSE), (KEY_RMSE_C, KEY_MSE_C)),
        monitor_key=KEY_MAE,
        counted_keys=(KEY_PAT, KEY_PAT_HIGH),
        count_parts=heat_pumps_pat_counts,
        pooled_keys=(KEY_MASKED_MAE, KEY_SHAPE_MISMATCH),
        pooled_parts=heat_pumps_pooled_parts,
    ),
    PDEBENCH_METRICS: MetricSet(
        keys=RESULT_KEYS_PDEBENCH,
        evaluate=evaluate_pdebench,
        support=full_support,
        max_keys=(KEY_MAX_ERROR, KEY_MAX_ERROR_C),
        derived_rmse=((KEY_RMSE, KEY_MSE), (KEY_RMSE_C, KEY_MSE_C)),
        monitor_key=KEY_NRMSE,
    ),
}


def metric_set(name: str) -> MetricSet:
    """Return the named metric set.

    Raises
    ------
    KeyError
        If ``name`` is not a key of :data:`METRIC_SETS`.
    """
    if name not in METRIC_SETS:
        raise KeyError(f"unknown metric set: {name!r} (known: {sorted(METRIC_SETS)})")
    return METRIC_SETS[name]


# Model complexity _______


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters (the official n_params)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """Return trainable parameter memory in MiB (the official model_size_MB)."""
    n_bytes = sum(p.element_size() * p.numel() for p in model.parameters() if p.requires_grad)
    return n_bytes / (1024 * 1024)
