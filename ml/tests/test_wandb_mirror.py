"""The opt-in W&B eval mirror.

The payload names the cell and checkpoint a number came from, requesting W&B without
the extra raises before the eval, and the default configuration mirrors nothing.

Offline throughout — the init path runs under `WANDB_MODE=disabled`, which neither
touches the network nor writes a run directory.
"""

from __future__ import annotations

import pytest
from omegaconf import DictConfig, OmegaConf

from ml.evaluation import wandb_mirror

# A results file as `evaluate_run` writes one: complexity, split blocks, `_provenance`
RESULTS: dict[str, object] = {
    "n_params": 44_761_409,
    "val": {"MAE (normed) [-]": 0.25, "PAT 0.1degC (unnormed) [%]": 12.5},
    "test": {"MAE (normed) [-]": 0.5},
    "_provenance": {
        "step": "step1",
        "model": "tfno",
        "paradigm": "ar",
        "seed": 0,
        "checkpoint": "last.ckpt",
        "created": "2026-08-19T12:00:00+00:00",
        "diagnostics": {"val": {"excluded": {"MaskedMAE (unnormed) [degC]": 1}}},
    },
}


def _with_provenance(**overrides: object) -> dict[str, object]:
    """RESULTS with extra provenance entries (e.g. a partial eval's `limit`)."""
    provenance = {**RESULTS["_provenance"], **overrides}  # type: ignore[dict-item]
    return {**RESULTS, "_provenance": provenance}


def _logger_cfg(**overrides: object) -> DictConfig:
    """Build a composed `logger` group carrying a wandb block."""
    cfg = OmegaConf.create(
        {
            "tensorboard": True,
            "wandb": {
                "project": "heat-pumps-benchmark",
                "entity": None,
                "group": None,
                "tags": [],
                "offline": False,
                **overrides,
            },
        }
    )
    assert isinstance(cfg, DictConfig)
    return cfg


def test_the_run_name_carries_the_identity_and_the_checkpoint() -> None:
    """Check that the eval run name is ml-train's prefix plus the checkpoint stem."""
    assert wandb_mirror.eval_run_name(RESULTS) == "step1/tfno/ar/seed0/eval-last"


def test_the_run_config_has_one_shape_whether_or_not_a_limit_was_set() -> None:
    full = wandb_mirror.eval_run_config(RESULTS)
    assert set(full) == set(wandb_mirror.RUN_CONFIG_KEYS)
    assert full["limit"] is None  # a full eval writes no `limit` key at all
    assert (full["step"], full["checkpoint"], full["n_params"]) == (
        "step1",
        "last.ckpt",
        44_761_409,
    )

    partial = wandb_mirror.eval_run_config(_with_provenance(limit=4))
    assert set(partial) == set(full)
    assert partial["limit"] == 4


def test_the_summary_is_the_scored_splits_and_nothing_else() -> None:
    summary = wandb_mirror.eval_summary(RESULTS)

    assert summary == {
        "val/MAE (normed) [-]": 0.25,
        "val/PAT 0.1degC (unnormed) [%]": 12.5,
        "test/MAE (normed) [-]": 0.5,
    }
    # Neither diagnostics nor identity scalars reach the summary
    assert not any(key.startswith("diagnostics") for key in summary)
    assert "n_params" not in summary


def test_the_default_logger_mirrors_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that ``logger=tb`` and a config without a logger group never touch W&B."""

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the default configuration must not touch W&B")

    monkeypatch.setattr(wandb_mirror, "find_spec", fail)

    wandb_mirror.mirror_eval(None, RESULTS)
    wandb_mirror.mirror_eval(OmegaConf.create({"tensorboard": True, "wandb": None}), RESULTS)


def test_requesting_wandb_without_the_extra_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    # As in `ml-train`: the ImportError names the sync command.
    monkeypatch.setattr(wandb_mirror, "find_spec", lambda _name: None)

    with pytest.raises(ImportError, match="--extra wandb"):
        wandb_mirror.mirror_eval(_logger_cfg(), RESULTS)


def test_the_eval_config_composes_the_logger_group() -> None:
    """Check that the eval config composes ml-train's logger group with its W&B-free default."""
    from hydra import compose, initialize_config_dir

    from ml.evaluation.cli import CONFIG_PATH

    with initialize_config_dir(version_base=None, config_dir=CONFIG_PATH):
        default = compose(config_name="eval")
    assert default.logger.wandb is None

    with initialize_config_dir(version_base=None, config_dir=CONFIG_PATH):
        mirrored = compose(config_name="eval", overrides=["logger=wandb"])
    assert str(mirrored.logger.wandb.project) == "heat-pumps-benchmark"


def test_the_init_path_runs_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("wandb", reason="the wandb extra is optional")

    # Leave `offline` false: setting it would override WANDB_MODE
    monkeypatch.setenv("WANDB_MODE", "disabled")

    wandb_mirror.mirror_eval(_logger_cfg(), RESULTS)
