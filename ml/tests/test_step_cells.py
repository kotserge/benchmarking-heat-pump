"""The heat-pump campaign's cells at Steps 2 and 3 (1280² and 2560² grids).

Offline and instantiation-only: every cell composes from committed config and builds
through `build_model`, whose 44 M ± 10 % check is the assertion. A cell may differ
from its canonical model block only by the `model_step` sizing entries listed in
``WHITELISTED_DEVIATIONS``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from ml.data import batch as b
from ml.models import ModelIO, build_model
from ml.training.setup import normalization_strategy

CONF_DIR = Path(__file__).parents[1] / "conf"

# The two large steps and their grids
GRIDS = {"step2": (1280, 1280), "step3": (2560, 2560)}

# Static channels in `dataprep.channels` order; AViT resolves `well_flow_rates` by name
STATIC_FIELDS = (
    "conductivity",
    "hydraulic_head",
    "aquifer_thickness",
    "darcy_velocity_x",
    "darcy_velocity_y",
    "well_flow_rates",
)

# Both heat-pump conditioning series; unlike the PDEBench cells, these files carry them.
SERIES_FIELDS = tuple(b.SERIES_KEYS)

# AViT is AR-only, so it has no steady cell.
STEADY_MODELS = ["tfno", "convnext", "ffno", "cno", "scot", "dpot"]
AR_MODELS = [*STEADY_MODELS, "avit"]

# model -> dotted paths a campaign cell may change in its canonical block
WHITELISTED_DEVIATIONS: dict[str, set[str]] = {"dpot": {"embed_dim"}}

# The committed sizings, per `conf/model_step/dpot_step{2,3}.yaml`.
DPOT_EMBED_DIMS = {"step2": 800, "step3": 384}

CELLS = [
    (step, paradigm, model)
    for step in GRIDS
    for paradigm, models in (("steady", STEADY_MODELS), ("ar", AR_MODELS))
    for model in models
]


def _composed(step: str, model: str, paradigm: str) -> DictConfig:
    """Compose the run config for one cell (specializations included)."""
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[f"step={step}", f"model={model}", f"paradigm={paradigm}"],
        )
    assert isinstance(cfg, DictConfig)
    return cfg


def _canonical(model: str) -> DictConfig:
    """Load the committed canonical block straight off disk."""
    cfg = OmegaConf.load(CONF_DIR / "model" / f"{model}.yaml")
    assert isinstance(cfg, DictConfig)
    return cfg


def _flat(cfg: DictConfig) -> dict[str, Any]:
    """Flatten a config block to ``dotted.path -> leaf value``.

    Interpolations stay **unresolved** (``${..epochs}`` remains a string), so a
    scheduler horizon that tracks the run length compares equal on both sides
    instead of reporting the horizon twice.
    """
    container = OmegaConf.to_container(cfg, resolve=False)
    assert isinstance(container, dict)

    flat: dict[str, Any] = {}

    def walk(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():  # type: ignore[misc]  # container leaves are Any
                walk(value, f"{prefix}{key}.")
            return
        flat[prefix.rstrip(".")] = node

    walk(container, "")
    return flat


def _io(cfg: DictConfig, paradigm: str, grid: tuple[int, int]) -> ModelIO:
    """Build the cell's tensor interface, as `ml.training.setup.model_io` derives it.

    Steady takes the six statics in and predicts the evaluated final cycle; AR takes
    the same statics plus the canonical one-frame state window. Both carry the two
    injection series, which the adapters represent themselves.
    """
    if paradigm == "steady":
        return ModelIO(
            len(STATIC_FIELDS),
            0,
            int(cfg.paradigm.target_snapshots),
            grid=grid,
            static_fields=STATIC_FIELDS,
            series_fields=SERIES_FIELDS,
        )
    return ModelIO(
        len(STATIC_FIELDS),
        int(cfg.model.window.t_in),
        int(cfg.model.window.t_out),
        grid=grid,
        static_fields=STATIC_FIELDS,
        series_fields=SERIES_FIELDS,
    )


@pytest.mark.parametrize(("step", "paradigm", "model"), CELLS)
def test_campaign_cell_builds_within_budget(step: str, paradigm: str, model: str) -> None:
    cfg = _composed(step, model, paradigm)
    # build_model enforces the 44 M ± 10 % budget itself
    build_model(cfg.model, cfg.budget, paradigm=paradigm, io=_io(cfg, paradigm, GRIDS[step]))


@pytest.mark.parametrize(("step", "paradigm", "model"), CELLS)
def test_campaign_cell_runs_its_canonical_block(step: str, paradigm: str, model: str) -> None:
    """Check that a cell differs from its canonical block only by whitelisted sizings.

    Compared over every flattened key, so any key a `model_step` file adds or
    changes is reported.
    """
    cell = _flat(_composed(step, model, paradigm).model)
    canonical = _flat(_canonical(model))

    deviations = {
        key
        for key in canonical.keys() | cell.keys()
        if canonical.get(key, object()) != cell.get(key, object())
    }
    assert deviations == WHITELISTED_DEVIATIONS.get(model, set()), (step, paradigm, model)

    # The resolved input scaling is the canonical block's
    assert normalization_strategy(_composed(step, model, paradigm)) == str(
        _canonical(model).normalization
    )


@pytest.mark.parametrize("step", sorted(GRIDS))
def test_dpot_carries_its_per_step_sizing(step: str) -> None:
    """Check that DPOT's embed_dim takes its per-step sizing on both paradigms."""
    for paradigm in ("steady", "ar"):
        cell = _composed(step, "dpot", paradigm).model
        assert int(cell.embed_dim) == DPOT_EMBED_DIMS[step], paradigm
        assert int(cell.embed_dim) != int(_canonical("dpot").embed_dim)


def test_no_step_2_or_3_specialization_exists_beyond_dpots() -> None:
    """Check that the only Step 2/3 `model_step` files are DPOT's two sizings."""
    specializations = {
        path.stem
        for path in (CONF_DIR / "model_step").glob("*.yaml")
        if path.stem.endswith(("_step2", "_step3"))
    }
    assert specializations == {"dpot_step2", "dpot_step3"}
