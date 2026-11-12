"""``ml-baselines`` — score the trivial baseline predictions for one (step, paradigm).

Writes
``runs/<step>/baseline_{persistence,constant,background}/<paradigm>/seed0/eval/<step>_metrics.yaml``,
which the collect script picks up as ordinary rows. Hydra multirun covers a grid in
one call, e.g.
``ml-baselines -m step=pdebench_swe_campaign paradigm=steady,ar``.
"""

from __future__ import annotations

from pathlib import Path

import hydra
from omegaconf import DictConfig

from ml.evaluation.baselines import compute_baselines

CONFIG_PATH = str(Path(__file__).resolve().parents[3] / "conf")


@hydra.main(config_path=CONFIG_PATH, config_name="baselines", version_base=None)
def main(cfg: DictConfig) -> None:
    """Write each baseline's results file for the composed ``baselines`` config."""
    compute_baselines(cfg)
