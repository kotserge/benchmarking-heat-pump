"""The MODELS registry: the seam every benchmark architecture plugs into.

An adapter is an ``nn.Module`` consuming the canonical batch (:mod:`ml.data.batch`)
and returning the paradigm's prediction tensor — ``(B, T_target, H, W)`` steady,
``(B, t_out, H, W)`` autoregressive; the adapter owns the conditioning
representation. A registry entry declares which paradigms a model supports;
:func:`build_model` enforces the configured parameter budget unless the model
config opts out (``budget_check: false``, debug models only).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from omegaconf import DictConfig
from torch import nn

from ml import metrics
from ml.data import batch as b
from ml.models.avit import build_avit
from ml.models.cno import build_cno
from ml.models.convnext import build_convnext
from ml.models.debug_cnn import build_debug_cnn
from ml.models.dpot import build_dpot
from ml.models.ffno import build_ffno
from ml.models.scot import build_scot
from ml.models.tfno import build_tfno

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelIO:
    """The run-derived tensor interface an adapter must fit.

    Channel counts of the canonical batch for this run: the static input channels,
    the state-window length fed to AR models (0 for steady), and the number of
    output snapshots (``target_snapshots`` steady / ``t_out`` AR) — plus the run's
    grid shape ``(nx, ny)`` for resolution-dependent architectures (CNO's fixed
    pyramid, the patching adapters) and the static input field names, in channel
    order, for adapters that address fields by name (AViT's well channel).
    Architecture hyper-parameters come from the model config; these come from the
    run context.

    ``series_fields`` names the conditioning series the run's files carry, in
    canonical order; it defaults to the benchmark's two shared injection series and
    must be overridden for datasets without them.
    """

    static_channels: int
    state_channels: int
    out_channels: int
    grid: tuple[int, int] = field(kw_only=True)
    static_fields: tuple[str, ...] = field(kw_only=True)
    series_fields: tuple[str, ...] = field(kw_only=True, default=tuple(b.SERIES_KEYS))


@dataclass(frozen=True)
class ModelSpec:
    """A registered architecture: how to build it, and which paradigms it supports."""

    build: Callable[[DictConfig, ModelIO], nn.Module]
    paradigms: frozenset[str]


def build_model(
    model_cfg: DictConfig, budget_cfg: DictConfig, *, paradigm: str, io: ModelIO
) -> nn.Module:
    """Build the configured model, checking paradigm support and the size budget.

    Parameters
    ----------
    model_cfg
        The ``model`` config block; ``name`` selects the :data:`MODELS` entry.
    budget_cfg
        The ``budget`` block (``target_params``, ``tolerance`` as a fraction).
    paradigm
        ``"steady"`` or ``"ar"``.
    io
        The run's tensor interface.

    Returns
    -------
    nn.Module
        The built adapter.

    Raises
    ------
    KeyError
        If ``model_cfg.name`` is not registered.
    ValueError
        If the model does not support ``paradigm``, or (with ``budget_check``
        enabled) its trainable parameter count lies outside
        ``target_params ± tolerance``.
    """
    name = str(model_cfg.name)
    spec = MODELS.get(name)
    if spec is None:
        raise KeyError(f"unknown model: {name!r} (registered: {sorted(MODELS)})")
    if paradigm not in spec.paradigms:
        raise ValueError(
            f"model {name!r} does not support paradigm {paradigm!r} "
            f"(supports: {sorted(spec.paradigms)})"
        )

    model = spec.build(model_cfg, io)

    # Always log the size; enforce the budget unless the model config opts out.
    n_params = metrics.count_parameters(model)
    log.info("%s: %d trainable parameters (%.2f MB)", name, n_params, metrics.model_size_mb(model))
    if bool(model_cfg.get("budget_check", True)):
        target = int(budget_cfg.target_params)
        tolerance = float(budget_cfg.tolerance)
        if abs(n_params - target) > tolerance * target:
            raise ValueError(
                f"model {name!r} has {n_params:,} trainable parameters, outside the "
                f"budget {target:,} ± {tolerance:.0%}"
            )
    return model


MODELS: dict[str, ModelSpec] = {
    "debug_cnn": ModelSpec(build=build_debug_cnn, paradigms=frozenset({"steady", "ar"})),
    "tfno": ModelSpec(build=build_tfno, paradigms=frozenset({"steady", "ar"})),
    "convnext": ModelSpec(build=build_convnext, paradigms=frozenset({"steady", "ar"})),
    "ffno": ModelSpec(build=build_ffno, paradigms=frozenset({"steady", "ar"})),
    "cno": ModelSpec(build=build_cno, paradigms=frozenset({"steady", "ar"})),
    "scot": ModelSpec(build=build_scot, paradigms=frozenset({"steady", "ar"})),
    "dpot": ModelSpec(build=build_dpot, paradigms=frozenset({"steady", "ar"})),
    "avit": ModelSpec(build=build_avit, paradigms=frozenset({"ar"})),  # AR-only
}
