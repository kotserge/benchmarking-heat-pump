"""The canonical training blocks match the recipes their papers publish.

Each ``conf/model/*.yaml`` ``training:`` block, composed on a step without model
specializations, is pinned field by field: optimizer, learning rate, weight decay,
loss, batch size, epochs, gradient clipping and input scaling. Values the paper does
not state are pinned as well, so any edit to a recipe fails here.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

CONF_DIR = Path(__file__).parents[1] / "conf"

# Step 1 carries no model specialization, so composing on it yields the canonical block
CANONICAL_STEP = "step1"

# model -> (optimizer name, lr, weight decay, loss, batch, epochs, clip as (value, algorithm))
CANONICAL_RECIPES = {
    "tfno": ("adam", 1.0e-3, 1.0e-4, "h1", 16, 500, None),
    "convnext": ("adamw", 5.0e-4, 1.0e-2, "mse", 16, 200, None),
    "ffno": ("adamw", 2.5e-3, 1.0e-4, "l2rel", 8, 28, (0.1, "value")),
    "cno": ("adam", 1.0e-3, 1.0e-6, "l1", 32, 1000, None),
    "scot": ("adamw", 5.0e-4, 1.0e-6, "l1rel", 40, 400, (5.0, "norm")),
    "dpot": ("adamw", 1.0e-3, 1.0e-6, "l2rel", 160, 500, None),
    "avit": ("dadapt_adan", 1.0, 1.0e-3, "nmse", 40, 500, (1.0, "norm")),
}

# Published input scaling, declared per model in its canonical block.
CANONICAL_NORMALIZATION = {
    "tfno": "none",
    "convnext": "zscore",
    "ffno": "zscore",
    "cno": "minmax",
    "scot": "zscore",
    "dpot": "none",
    "avit": "none",
}

# AViT is AR-only; every other row is exercised on the steady paradigm.
PARADIGMS = {"avit": "ar"}


def _canonical(model: str) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name="config",
            overrides=[
                f"step={CANONICAL_STEP}",
                f"model={model}",
                f"paradigm={PARADIGMS.get(model, 'steady')}",
            ],
        )
    assert isinstance(cfg, DictConfig)
    return cfg


@pytest.mark.parametrize("model", sorted(CANONICAL_RECIPES))
def test_canonical_block_matches_its_published_source(model: str) -> None:
    optimizer, lr, weight_decay, loss, batch, epochs, clip = CANONICAL_RECIPES[model]
    training = _canonical(model).model.training

    assert str(training.optimizer.name) == optimizer
    assert float(training.optimizer.lr) == pytest.approx(lr)
    assert float(training.optimizer.weight_decay) == pytest.approx(weight_decay)
    assert str(training.loss) == loss
    assert int(training.batch_size) == batch
    assert int(training.epochs) == epochs

    clip_block = training.get("gradient_clip")
    if clip is None:
        assert clip_block is None
    else:
        assert (float(clip_block.value), str(clip_block.algorithm)) == clip


@pytest.mark.parametrize("model", sorted(CANONICAL_RECIPES))
def test_no_recipe_stops_early(model: str) -> None:
    """Check that no canonical block sets ``early_stopping_patience``.

    Every cell trains its full published horizon, so ``last.ckpt`` is the final
    epoch on every cell, including scOT and CNO, whose papers publish early stopping.
    """
    training = _canonical(model).model.training
    assert training.get("early_stopping_patience") is None


def test_dpot_carries_its_published_betas() -> None:
    # The paper states (0.9, 0.9); without the key torch's (0.9, 0.999) applies.
    betas = _canonical("dpot").model.training.optimizer.betas
    assert [float(b) for b in betas] == [0.9, 0.9]


def test_avit_drop_path_follows_the_paper_not_the_build_path() -> None:
    """Check that AViT's drop path is the paper's 0.1 (App. C.2), not upstream's unread 0.2."""
    assert float(_canonical("avit").model.drop_path) == pytest.approx(0.1)


@pytest.mark.parametrize("model", sorted(CANONICAL_NORMALIZATION))
def test_canonical_block_declares_its_published_scaling(model: str) -> None:
    """Check that the model block's normalization is the strategy that resolves on its step."""
    from ml.training.setup import normalization_strategy

    assert normalization_strategy(_canonical(model)) == CANONICAL_NORMALIZATION[model]
