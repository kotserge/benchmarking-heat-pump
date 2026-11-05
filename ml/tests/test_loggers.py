"""The logger config group: TB default, opt-in W&B raising ImportError without the extra."""

from __future__ import annotations

from importlib.util import find_spec

import pytest
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf

from ml.training.train import build_loggers


def _cfg(*, tensorboard: bool, wandb: dict | None):
    return OmegaConf.create({"logger": {"tensorboard": tensorboard, "wandb": wandb}})


def test_default_is_tensorboard_only(tmp_path) -> None:
    loggers = build_loggers(
        _cfg(tensorboard=True, wandb=None), tmp_path, "step1/debug_cnn/steady/seed0"
    )
    assert len(loggers) == 1
    assert isinstance(loggers[0], TensorBoardLogger)
    assert loggers[0].log_dir.startswith(str(tmp_path))


def test_all_disabled_yields_no_loggers(tmp_path) -> None:
    assert build_loggers(_cfg(tensorboard=False, wandb=None), tmp_path, "x") == []


@pytest.mark.skipif(find_spec("wandb") is not None, reason="wandb is installed here")
def test_wandb_without_the_extra_raises(tmp_path) -> None:
    cfg = _cfg(
        tensorboard=False,
        wandb={"project": "p", "entity": None, "group": None, "tags": [], "offline": True},
    )
    with pytest.raises(ImportError, match="--extra wandb"):
        build_loggers(cfg, tmp_path, "x")
