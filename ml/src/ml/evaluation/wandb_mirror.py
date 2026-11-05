"""Mirror one eval's numbers into a W&B run of its own.

`ml-eval` writes `eval/<step>_metrics.yaml` first; this module then copies its
numbers to W&B and never replaces the file as the record.

Each eval invocation creates its own W&B run of `job_type="eval"` in the training
run's project, so `best` and `last` arrive as two runs and a re-eval is a new run.
It is a plain `wandb.init`, enabled through the same `logger` group as training:
`tb` (the default) does not mirror; `wandb` / `tb_wandb` do.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.util import find_spec
from typing import Any, cast

from omegaconf import DictConfig

# Constants _______

# W&B job type of the mirrored run; the dashboard filters eval runs on it
EVAL_JOB_TYPE = "eval"

# Split blocks `evaluate_run` may write, in report order; only these carry the official keys
EVAL_SPLITS = ("train", "val", "test")

# Results-file block holding run identity
PROVENANCE_KEY = "_provenance"

# Dashboard config keys of a mirrored eval: identity, checkpoint, partial-run limit, model size
RUN_CONFIG_KEYS = ("step", "model", "paradigm", "seed", "checkpoint", "limit", "n_params")


# Results-file views _______


def _provenance(results: Mapping[str, object]) -> Mapping[str, object]:
    """Return the results file's provenance block, or an empty mapping."""
    block = results.get(PROVENANCE_KEY)
    return cast("Mapping[str, object]", block) if isinstance(block, Mapping) else {}


def eval_run_name(results: Mapping[str, object]) -> str:
    """Return the mirrored run's name: the run identity plus the checkpoint it scored.

    The name is ``<step>/<model>/<paradigm>/seed<k>/eval-<checkpoint>``; the prefix
    is the one `ml-train` uses, so training and eval runs sort together.

    Raises
    ------
    KeyError
        If the provenance block lacks ``step``, ``model``, ``paradigm``, ``seed`` or
        ``checkpoint``.
    """
    provenance = _provenance(results)
    identity = "/".join(str(provenance[key]) for key in ("step", "model", "paradigm"))
    checkpoint = str(provenance["checkpoint"]).removesuffix(".ckpt")
    return f"{identity}/seed{provenance['seed']}/eval-{checkpoint}"


def eval_run_config(results: Mapping[str, object]) -> dict[str, object]:
    """Return the mirrored run's config block, read from the results file.

    Every key of :data:`RUN_CONFIG_KEYS` is present, as ``None`` when the results
    lack it (`limit` is written only for a partial eval). A top-level key
    (`n_params`) is read from the results, the rest from the provenance block.
    """
    provenance = _provenance(results)
    return {
        key: results.get(key) if key in results else provenance.get(key) for key in RUN_CONFIG_KEYS
    }


def eval_summary(results: Mapping[str, object]) -> dict[str, float]:
    """Flatten the scored splits to ``<split>/<official metric key>`` summary values.

    Non-numeric entries of a split block are skipped.
    """
    summary: dict[str, float] = {}

    for split in EVAL_SPLITS:
        block = results.get(split)
        if not isinstance(block, Mapping):
            continue

        # Copy whatever keys the metric set produced for this split
        for key, value in cast("Mapping[str, object]", block).items():
            if isinstance(value, int | float):
                summary[f"{split}/{key}"] = float(value)

    return summary


# W&B mirror _______


def mirror_eval(logger_cfg: DictConfig | None, results: Mapping[str, object]) -> None:
    """Mirror `results` to W&B when the composed logger has a ``wandb`` block.

    Does nothing when ``logger_cfg`` is ``None`` or has no ``wandb`` entry. Errors
    raised by W&B propagate.

    Raises
    ------
    ImportError
        If W&B is requested but the ``wandb`` package is not installed.
    """
    # Skip unless the logger config has a wandb block
    wandb_cfg = None if logger_cfg is None else logger_cfg.get("wandb")
    if wandb_cfg is None:
        return

    if find_spec("wandb") is None:
        raise ImportError(
            "wandb logging requested but wandb is not installed — "
            "sync with the extra: uv sync --extra cpu --extra wandb"
        )

    import wandb

    # `mode` is passed only to force offline; unset, the environment's `WANDB_MODE` decides
    init_kwargs: dict[str, Any] = {
        "project": str(wandb_cfg.project),
        "entity": wandb_cfg.entity,
        "group": wandb_cfg.group,
        "tags": list(wandb_cfg.tags),
        "job_type": EVAL_JOB_TYPE,
        "name": eval_run_name(results),
        "config": eval_run_config(results),
    }
    if bool(wandb_cfg.offline):
        init_kwargs["mode"] = "offline"

    # Create the eval run and upload the summary
    run = wandb.init(**init_kwargs)
    run.summary.update(eval_summary(results))
    run.finish()
