"""``ml-eval`` — evaluate one trained run into ``run_dir/eval/``.

Hydra multirun sweeps a grid, e.g.
``ml-eval -m step=step1,step2 seed=0,1``.
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from ml.evaluation.core import evaluate_run

CONFIG_PATH = str(Path(__file__).resolve().parents[3] / "conf")


@hydra.main(config_path=CONFIG_PATH, config_name="eval", version_base=None)
def main(cfg: DictConfig) -> None:
    """Evaluate the run the composed ``eval`` config addresses."""
    evaluate_run(cfg)
