"""The shallow-water dataset-swap matrix.

Thirteen cells — 6 steady, 7 autoregressive — run every architecture on PDEBench
shallow water at its own campaign configuration. Each cell composes onto its
canonical ``conf/model`` block, differing only by ``WHITELISTED_DEVIATIONS``, and
builds within budget; the steady cells use the 1-in / 4-out shape (one seeded input
channel, the trailing target window).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from ml.models import ModelIO, build_model
from ml.training.setup import normalization_strategy

CONF_DIR = Path(__file__).parents[1] / "conf"

# Two step names for one artifact, so their specializations stay apart
CAMPAIGN_STEP = "pdebench_swe_campaign"
ANCHOR_STEP = "pdebench_swe"
GRID = (128, 128)

# The single state field, also the steady cells' one input under `initial_state`
STATE_FIELD = "water_depth"

# AViT is AR-only, so it has no steady cell.
STEADY_MODELS = ["tfno", "convnext", "ffno", "cno", "scot", "dpot"]
AR_MODELS = [*STEADY_MODELS, "avit"]

# model -> dotted paths a swap cell may change in its canonical block
WHITELISTED_DEVIATIONS: dict[str, set[str]] = {
    "dpot": {"embed_dim", "modes"},
    "ffno": {"training.epochs"},
}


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

    Interpolations are kept **unresolved** (``${..epochs}`` stays a string), so a
    scheduler horizon that tracks the run length compares equal on both sides
    instead of reporting the horizon change twice.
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


def _io(cfg: DictConfig, paradigm: str) -> ModelIO:
    """Build the swap cell's tensor interface at the 128 x 128 grid.

    Steady takes the seeded t = 0 frame as its one input channel and predicts the
    trailing window; AR conditions on the canonical one-frame window. Neither
    paradigm carries conditioning series — the dataset has no forcing.
    """
    if paradigm == "steady":
        return ModelIO(
            1,
            0,
            int(cfg.paradigm.target_snapshots),
            grid=GRID,
            static_fields=(STATE_FIELD,),
            series_fields=(),
        )
    return ModelIO(
        0,
        int(cfg.model.window.t_in),
        int(cfg.model.window.t_out),
        grid=GRID,
        static_fields=(),
        series_fields=(),
    )


CELLS = [("steady", name) for name in STEADY_MODELS] + [("ar", name) for name in AR_MODELS]


@pytest.mark.parametrize(("paradigm", "model"), CELLS)
def test_swap_cell_builds_within_budget(paradigm: str, model: str) -> None:
    cfg = _composed(CAMPAIGN_STEP, model, paradigm)
    # build_model enforces the 44 M +-10 % budget itself.
    build_model(cfg.model, cfg.budget, paradigm=paradigm, io=_io(cfg, paradigm))


@pytest.mark.parametrize(("paradigm", "model"), CELLS)
def test_swap_cell_runs_its_canonical_block(paradigm: str, model: str) -> None:
    """Check that a swap cell differs from its canonical block only by whitelisted keys.

    Compared over every flattened key, so any key a `model_step` file adds or
    changes is reported.
    """
    cell = _flat(_composed(CAMPAIGN_STEP, model, paradigm).model)
    canonical = _flat(_canonical(model))

    deviations = {
        key
        for key in canonical.keys() | cell.keys()
        if canonical.get(key, object()) != cell.get(key, object())
    }
    assert deviations == WHITELISTED_DEVIATIONS.get(model, set()), (paradigm, model)

    # The resolved input scaling is the canonical block's
    assert normalization_strategy(_composed(CAMPAIGN_STEP, model, paradigm)) == str(
        _canonical(model).normalization
    )


def test_ffno_horizon_is_the_only_recipe_row_and_carries_its_arithmetic() -> None:
    """Check that FFNO's swap horizon is 11 epochs, its scheduler following.

    720 train trajectories x 100 window starts / batch 8 = 9,000 optimizer steps per
    epoch, so the published 100,000 steps land at 11 epochs.
    """
    for paradigm in ("steady", "ar"):
        training = _composed(CAMPAIGN_STEP, "ffno", paradigm).model.training
        assert int(training.epochs) == 11
        # The scheduler horizon tracks the 11-epoch run, not the canonical 28.
        assert int(training.scheduler.max_epochs) == 11
        assert int(training.batch_size) == int(_canonical("ffno").training.batch_size)


def test_ar_cells_run_the_campaigns_one_frame_window() -> None:
    """Check that every AR swap cell uses t_in = 1, not the `pdebench_swe` windows."""
    for model in AR_MODELS:
        assert int(_composed(CAMPAIGN_STEP, model, "ar").model.window.t_in) == 1, model


def test_the_swap_step_selects_its_task_policies() -> None:
    steady = _composed(CAMPAIGN_STEP, "tfno", "steady")
    assert steady.step.metric_set == "pdebench"
    assert steady.step.train_file.endswith("pdebench_swe_train.h5")  # the pdebench_swe artifact
    assert steady.step.test_labeled_file.endswith("pdebench_swe_test_labeled.h5")
    assert steady.step.get("test_file") is None  # labeled test only
    # The file carries no coefficients, so the steady input is the t = 0 state.
    assert steady.paradigm.input_source == "initial_state"
    assert steady.paradigm.target_snapshots == 4

    ar = _composed(CAMPAIGN_STEP, "avit", "ar")
    assert ar.step.metric_set == "pdebench"
    assert ar.paradigm.rollout_seed == "data"  # no defined background state

    # The scored window is the campaign's inherited `last4`
    assert steady.paradigm.eval_snapshots == "last4"
    assert ar.paradigm.eval_snapshots == "last4"


def test_dpot_carries_the_grid_sizing_but_not_a_recipe() -> None:
    """Check that the DPOT swap cell changes embed_dim and modes but keeps its recipe."""
    for paradigm in ("steady", "ar"):
        cell = _composed(CAMPAIGN_STEP, "dpot", paradigm).model
        assert (int(cell.embed_dim), int(cell.modes)) == (1120, 9)
        canonical = _canonical("dpot").training
        assert str(cell.training.optimizer.name) == str(canonical.optimizer.name)
        assert int(cell.training.batch_size) == int(canonical.batch_size)
        assert int(cell.training.epochs) == int(canonical.epochs)


def test_the_swap_step_does_not_perturb_its_neighbours() -> None:
    """Check that the swap step's specializations apply to neither neighbouring step.

    The anchor (`pdebench_swe`) cells keep their pinned recipes and `all` scoring, and
    the heat-pump steps keep the statics input path.
    """
    anchor = _composed(ANCHOR_STEP, "dpot", "ar")
    assert anchor.paradigm.eval_snapshots == "all"
    assert anchor.paradigm.rollout_seed == "data"
    assert int(anchor.model.window.t_in) == 10
    assert int(anchor.model.training.epochs) == 1000

    anchor_ffno = _composed(ANCHOR_STEP, "ffno", "ar")
    assert int(anchor_ffno.model.training.epochs) == 101

    heat_pump = _composed("step1", "dpot", "ar")
    assert heat_pump.step.metric_set == "heat_pumps"
    assert heat_pump.paradigm.rollout_seed == "background"
    assert int(heat_pump.model.embed_dim) == int(_canonical("dpot").embed_dim)

    heat_pump_steady = _composed("step1", "tfno", "steady")
    assert heat_pump_steady.paradigm.input_source == "statics"
