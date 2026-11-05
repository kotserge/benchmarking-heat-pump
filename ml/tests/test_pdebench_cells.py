"""The PDEBench validation matrix.

Every cell composes from committed config, builds inside the 44 M budget at the
128 x 128 grid, and resolves the recipe, scaling and policies pinned below.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from ml.models import MODELS, ModelIO, build_model

CONF_DIR = Path(__file__).parents[1] / "conf"

# The wired problems and their grid.
DARCY_STEP = "pdebench_darcy"
SWE_STEP = "pdebench_swe"
GRID = (128, 128)

# Darcy: steady, one coefficient in, one snapshot out; SWE: AR, no statics; no series in either
STEADY_MODELS = ["tfno", "convnext", "ffno", "cno", "scot", "dpot"]
AR_MODELS = [*STEADY_MODELS, "avit"]


def _composed(step: str, model: str, paradigm: str) -> DictConfig:
    """Compose the run config for one cell (specializations included)."""
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[f"step={step}", f"model={model}", f"paradigm={paradigm}"],
        )
    assert isinstance(cfg, DictConfig)
    return cfg


def _io(cfg: DictConfig, paradigm: str) -> ModelIO:
    if paradigm == "steady":
        return ModelIO(
            1,
            0,
            int(cfg.paradigm.target_snapshots),
            grid=GRID,
            static_fields=("diffusion_coefficient",),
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


@pytest.mark.parametrize(
    ("step", "paradigm", "model"),
    [(DARCY_STEP, "steady", name) for name in STEADY_MODELS]
    + [(SWE_STEP, "ar", name) for name in AR_MODELS],
)
def test_validation_cell_builds_within_budget(step: str, paradigm: str, model: str) -> None:
    cfg = _composed(step, model, paradigm)
    # build_model enforces the 44 M +-10 % budget itself.
    build_model(cfg.model, cfg.budget, paradigm=paradigm, io=_io(cfg, paradigm))


def test_pdebench_steps_select_their_policies() -> None:
    darcy = _composed(DARCY_STEP, "tfno", "steady")
    assert darcy.step.metric_set == "pdebench"
    assert darcy.paradigm.target_snapshots == 1  # paradigm_step specialization
    assert darcy.paradigm.eval_snapshots == "all"
    assert darcy.step.get("test_file") is None  # labeled test only
    assert darcy.step.test_labeled_file.endswith("pdebench_darcy_test_labeled.h5")

    swe = _composed(SWE_STEP, "avit", "ar")
    assert swe.step.metric_set == "pdebench"
    assert swe.paradigm.rollout_seed == "data"
    assert swe.paradigm.eval_snapshots == "all"

    # DPOT's grid-dependent size class comes from its model_step specialization.
    dpot = _composed(SWE_STEP, "dpot", "ar")
    assert (int(dpot.model.embed_dim), int(dpot.model.modes)) == (1120, 9)


def test_cells_run_published_recipes_not_heat_pump_ones() -> None:
    """Check that each cell resolves the recipe its own authors used on this problem.

    Pinned per cell: optimizer, learning rate, loss and gradient-clip value.
    """
    # (step, paradigm, model) -> (optimizer, lr, loss, gradient clip value)
    expected = {
        # PDEBench's own FNO baseline (Adam 1e-3, mean MSE) — the anchor's recipe.
        (DARCY_STEP, "steady", "tfno"): ("adam", 1.0e-3, "mse", None),
        (SWE_STEP, "ar", "tfno"): ("adam", 1.0e-3, "mse", None),
        # The Well's *selected* 2D-fluid lr, not the 1e-2 ceiling of their sweep.
        (DARCY_STEP, "steady", "convnext"): ("adamw", 5.0e-4, "mse", None),
        (SWE_STEP, "ar", "convnext"): ("adamw", 5.0e-4, "mse", None),
        # fourierflow's own recipe; its lr is backed by the vendored gain-0.1 init.
        (DARCY_STEP, "steady", "ffno"): ("adamw", 2.5e-3, "l2rel", None),
        (SWE_STEP, "ar", "ffno"): ("adamw", 2.5e-3, "l2rel", None),
        # CNO's Darcy row (Table 12) and its time-dependent variant.
        (DARCY_STEP, "steady", "cno"): ("adamw", 1.0e-3, "l1rel", None),
        (SWE_STEP, "ar", "cno"): ("adamw", 7.5e-4, "l1rel", None),
        # Poseidon's from-scratch recipe, clip included.
        (DARCY_STEP, "steady", "scot"): ("adamw", 5.0e-4, "l1rel", 5.0),
        (SWE_STEP, "ar", "scot"): ("adamw", 5.0e-4, "l1rel", 5.0),
        # DPOT's single-dataset from-scratch recipe (already canonical).
        (DARCY_STEP, "steady", "dpot"): ("adam", 1.0e-3, "l2rel", None),
        (SWE_STEP, "ar", "dpot"): ("adam", 1.0e-3, "l2rel", None),
        # MPP's published recipe: parameter-free lr, NMSE, clip.
        (SWE_STEP, "ar", "avit"): ("dadapt_adan", 1.0, "nmse", 1.0),
    }

    for (step, paradigm, model), (optimizer, lr, loss, clip) in expected.items():
        training = _composed(step, model, paradigm).model.training
        assert str(training.optimizer.name) == optimizer, (step, model)
        assert float(training.optimizer.lr) == pytest.approx(lr), (step, model)
        assert str(training.loss) == loss, (step, model)
        clip_block = training.get("gradient_clip")
        assert (None if clip_block is None else float(clip_block.value)) == clip, (step, model)


# (model, step) -> {recipe field differing from the canonical block: value}; `None` = absent
PINNED_AGAINST_CANONICAL_DRIFT = {
    ("dpot", DARCY_STEP): {"optimizer_name": "adam", "batch_size": 8, "epochs": 1000},
    ("dpot", SWE_STEP): {"optimizer_name": "adam", "batch_size": 8, "epochs": 1000},
    ("ffno", DARCY_STEP): {"gradient_clip": None, "epochs": 101},
    ("ffno", SWE_STEP): {"gradient_clip": None, "epochs": 101},
    ("cno", DARCY_STEP): {"optimizer_name": "adamw"},
    ("cno", SWE_STEP): {"optimizer_name": "adamw"},
    ("scot", DARCY_STEP): {"batch_size": 16},
    ("scot", SWE_STEP): {"batch_size": 8},
    ("tfno", DARCY_STEP): {"loss": "mse", "batch_size": 16, "epochs": 500},
    ("tfno", SWE_STEP): {"loss": "mse", "batch_size": 8, "epochs": 500},
    ("convnext", DARCY_STEP): {"weight_decay": 1.0e-2, "batch_size": 16},
    ("convnext", SWE_STEP): {"weight_decay": 1.0e-2, "batch_size": 8},
    ("avit", SWE_STEP): {"batch_size": 8},
}


def test_pdebench_cells_do_not_drift_with_the_canonical_blocks() -> None:
    """Check that the PDEBench cells resolve their pinned fields, not the canonical ones.

    Each cell states its own values for the fields in ``PINNED_AGAINST_CANONICAL_DRIFT``
    rather than inheriting them from the canonical `training:` block.
    """
    paradigms = {DARCY_STEP: "steady", SWE_STEP: "ar"}

    for (model, step), pinned in PINNED_AGAINST_CANONICAL_DRIFT.items():
        training = _composed(step, model, paradigms[step]).model.training
        for field, expected in pinned.items():
            if field == "optimizer_name":
                actual = str(training.optimizer.name)
            elif field == "weight_decay":
                actual = float(training.optimizer.weight_decay)
            elif field == "gradient_clip":
                actual = training.get(field)
            elif field == "loss":
                actual = str(training.loss)
            else:
                actual = int(training.get(field))
            assert actual == expected, (model, step, field)

    # AViT's SWE drop path is upstream's effective 0.2, not the canonical block's 0.1
    assert float(_composed(SWE_STEP, "avit", "ar").model.drop_path) == 0.2


def test_cells_use_their_canonical_normalization() -> None:
    """Check that each cell resolves its architecture's published input scaling.

    CNO min-maxes inputs and labels, scOT/ConvNeXt/FFNO z-score, DPOT and PDEBench's
    own baselines feed raw fields, and AViT normalizes inside the model, so it
    resolves to ``none``.
    """
    from ml.training.setup import normalization_strategy

    expected = {
        "tfno": "none",  # PDEBench's FNO baseline; neuraloperator disables its encoders
        "convnext": "zscore",  # The Well's shipped per-field stats
        "ffno": "zscore",  # fourierflow's accumulated running normalizer
        "cno": "minmax",  # CNO's [0,1] on inputs *and* labels
        "scot": "zscore",  # Poseidon's per-field constants
        "dpot": "none",  # `normalize: 0` in every published config
    }
    for model, strategy in expected.items():
        assert normalization_strategy(_composed(DARCY_STEP, model, "steady")) == strategy, model
        assert normalization_strategy(_composed(SWE_STEP, model, "ar")) == strategy, model
    assert normalization_strategy(_composed(SWE_STEP, "avit", "ar")) == "none"


def test_no_cell_wastes_its_first_epoch_at_zero_learning_rate() -> None:
    """Check that every scheduled cell starts at a positive learning rate.

    Lightning steps schedulers per epoch and the warmup returns ``warmup_start_lr``
    at epoch 0, so a zero ``warmup_start_lr`` would train the whole first epoch at
    rate zero.
    """
    from torch import nn

    from ml.training._base import build_optimizer, build_scheduler

    for step, paradigm, models in (
        (DARCY_STEP, "steady", STEADY_MODELS),
        (SWE_STEP, "ar", AR_MODELS),
    ):
        for model in models:
            training = _composed(step, model, paradigm).model.training
            if "scheduler" not in training:
                continue
            optimizer = build_optimizer(nn.Linear(2, 2), training.optimizer)
            build_scheduler(optimizer, training.scheduler)
            first = optimizer.param_groups[0]["lr"]
            assert first > 0.0, f"{step}/{model} starts training at lr 0"


def test_scaling_is_the_models_own_on_both_sides() -> None:
    """Check that each model resolves the same scaling on the heat-pump steps and on PDEBench."""
    from ml.training.setup import normalization_strategy

    published = {
        "tfno": "none",
        "convnext": "zscore",
        "ffno": "zscore",
        "cno": "minmax",
        "scot": "zscore",
        "dpot": "none",
    }
    for model, scaling in published.items():
        assert normalization_strategy(_composed("step1", model, "steady")) == scaling, model
        assert normalization_strategy(_composed(SWE_STEP, model, "ar")) == scaling, model

    assert normalization_strategy(_composed("step1", "avit", "ar")) == "none"


def test_ar_cells_use_their_published_conditioning_windows() -> None:
    """Check each AR cell's published input window.

    PDEBench's ``initial_step`` 10, MPP's ``T_S`` 16, The Well's 4, fourierflow's Markov 1.
    """
    windows = {"tfno": 10, "dpot": 10, "avit": 16, "convnext": 4, "ffno": 1, "cno": 1, "scot": 1}
    for model, t_in in windows.items():
        cfg = _composed(SWE_STEP, model, "ar")
        assert int(cfg.model.window.t_in) == t_in, model


def test_heat_pump_steps_keep_their_defaults() -> None:
    # The PDEBench specializations do not apply to the heat-pump steps.
    cfg = _composed("step1", "dpot", "ar")
    assert cfg.step.metric_set == "heat_pumps"
    assert cfg.paradigm.rollout_seed == "background"
    assert cfg.paradigm.eval_snapshots == "last4"
    canonical = OmegaConf.load(CONF_DIR / "model" / "dpot.yaml")
    assert isinstance(canonical, DictConfig)
    assert int(cfg.model.embed_dim) == int(canonical.embed_dim)
    assert int(cfg.model.modes) == int(canonical.modes)
    # Nor do the per-problem recipes.
    assert int(cfg.model.window.t_in) == int(canonical.window.t_in)
    assert str(cfg.model.training.loss) == str(canonical.training.loss)
    tfno_step1 = _composed("step1", "tfno", "steady").model.training
    tfno_canonical = OmegaConf.load(CONF_DIR / "model" / "tfno.yaml")
    assert isinstance(tfno_canonical, DictConfig)
    assert float(tfno_step1.optimizer.lr) == float(tfno_canonical.training.optimizer.lr)

    assert MODELS["avit"].paradigms == frozenset({"ar"})  # AR-only, so no Darcy cell
