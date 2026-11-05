"""``ml-train`` — one benchmark training run.

Composes step x model x paradigm from ``ml/conf``, seeds everything, builds the
DataModule and the registered model via the shared reconstruction helpers
(:mod:`ml.training.setup`), and trains under the fixed run identity
``ml/runs/<step>/<model>/<paradigm>/seed<seed>/`` (TensorBoard logs, ``best.ckpt`` /
``last.ckpt``, resolved-config snapshot) — the layout `ml-eval` and `analysis/`
address runs by.
"""

from __future__ import annotations

import logging
import math
from importlib.util import find_spec
from pathlib import Path

import hydra
import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import Logger, TensorBoardLogger
from omegaconf import DictConfig, ListConfig, OmegaConf

from ml.data.stepfile import StepFile
from ml.models import build_model
from ml.paths import ML_ROOT, resolve_data_path
from ml.training.callbacks import AbortOnDivergence, RunStatus
from ml.training.rollout import ROLLOUT_MONITOR_KEY
from ml.training.setup import (
    accumulation_steps,
    build_datamodule,
    build_module,
    model_io,
)

# Constants _______

log = logging.getLogger(__name__)

CONFIG_PATH = str(Path(__file__).resolve().parents[3] / "conf")

# Checkpoint-selection metric per paradigm; AR's is re-logged every epoch by RolloutModule
CHECKPOINT_MONITORS = {"steady": "val/loss", "ar": ROLLOUT_MONITOR_KEY}

# Lightning clipping algorithms: ``norm`` clips the global norm, ``value`` each element
CLIP_ALGORITHMS = frozenset({"norm", "value"})

# Named `trainer.resume` modes; any other value is an explicit checkpoint path
RESUME_OFF = "off"
RESUME_AUTO = "auto"

# Run-directory file names; `ml-eval` resolves checkpoints by these exact names
SNAPSHOT_FILE = "config.yaml"
CHECKPOINT_DIR = "checkpoints"
LAST_CHECKPOINT = "last.ckpt"

# Keys a chained segment may compose differently from the snapshot it resumes into
SNAPSHOT_MASKED_KEYS = ("trainer.resume",)


# Run setup _______


def gradient_clipping(training: DictConfig) -> tuple[float | None, str | None]:
    """Return the run's ``(clip value, algorithm)`` from an optional ``gradient_clip`` block.

    An absent block means no clipping. When present, the block needs both ``value``
    and ``algorithm``: the same number means very different clipping as an
    elementwise value and as a global norm.

    Parameters
    ----------
    training
        The model's ``training:`` block.

    Returns
    -------
    tuple[float | None, str | None]
        ``(value, algorithm)``, or ``(None, None)`` without a ``gradient_clip`` block.

    Raises
    ------
    ValueError
        If ``algorithm`` is not one of :data:`CLIP_ALGORITHMS`.
    """
    block = training.get("gradient_clip")
    if block is None:
        return None, None

    algorithm = str(block.algorithm)
    if algorithm not in CLIP_ALGORITHMS:
        raise ValueError(
            f"unknown gradient_clip.algorithm: {algorithm!r} (available: {sorted(CLIP_ALGORITHMS)})"
        )

    return float(block.value), algorithm


def resume_checkpoint(cfg: DictConfig, run_dir: Path) -> Path | None:
    """Return the checkpoint this run resumes from, or ``None`` for a fresh ``fit()``.

    ``trainer.resume`` selects the mode:

    - ``off`` (the config default) starts fresh, and raises when the run directory
      already holds a ``last.ckpt``: Lightning would write ``last-v1.ckpt`` beside
      it, which `ml-eval` never reads.
    - ``auto`` (what a chained slurm segment passes) continues the run directory's
      ``last.ckpt`` when there is one and starts fresh when there is not.
    - anything else is an explicit checkpoint path.

    Parameters
    ----------
    cfg
        The composed run config.
    run_dir
        The run directory.

    Returns
    -------
    Path | None
        The checkpoint to pass as ``ckpt_path``, or ``None``.

    Raises
    ------
    TypeError
        If ``trainer.resume`` is a boolean (an unquoted YAML ``off``/``on``).
    FileExistsError
        If the mode is ``off`` and ``last.ckpt`` already exists.
    FileNotFoundError
        If an explicit checkpoint path does not exist.
    """
    resume = cfg.trainer.get("resume", RESUME_OFF)

    # YAML 1.1 reads a bare `off` as False, so an unquoted config value arrives as a bool
    if isinstance(resume, bool):
        raise TypeError(
            f"trainer.resume={resume} is a boolean — YAML reads a bare `off`/`on` as "
            f'one. Quote the value in the config file: resume: "{RESUME_OFF}".'
        )

    resume = str(resume)
    last = run_dir / CHECKPOINT_DIR / LAST_CHECKPOINT

    if resume == RESUME_OFF:
        if last.exists():
            raise FileExistsError(
                f"{last} already exists and trainer.resume={RESUME_OFF} would train a "
                "second run beside it, into checkpoint files `ml-eval` never reads. "
                f"Continue this run with trainer.resume={RESUME_AUTO}, or clear the "
                f"run directory {run_dir} to start it over."
            )
        return None

    if resume == RESUME_AUTO:
        return last if last.exists() else None

    pinned = Path(resume)
    if not pinned.exists():
        raise FileNotFoundError(
            f"trainer.resume={resume!r} is neither {RESUME_OFF!r} nor {RESUME_AUTO!r} "
            "and does not exist as a checkpoint path"
        )
    return pinned


def _flatten_config(cfg: DictConfig | ListConfig) -> dict[str, object]:
    """Return a config as ``dotted.path -> leaf value``, interpolations left unresolved.

    Leaving interpolations unresolved makes a value written as ``${..epochs}``
    compare equal to the same interpolation, not to what it resolved to when the
    snapshot was written.
    """
    container = OmegaConf.to_container(cfg, resolve=False)
    flat: dict[str, object] = {}

    def walk(node: object, prefix: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():  # pyright: ignore[reportUnknownVariableType]
                walk(value, f"{prefix}{key}.")
            return
        flat[prefix.rstrip(".")] = node

    walk(container, "")
    return flat


def snapshot_differences(snapshot: DictConfig, cfg: DictConfig) -> list[str]:
    """Return the dotted keys where the composed config departs from the snapshot.

    Keys in :data:`SNAPSHOT_MASKED_KEYS` are ignored.

    Parameters
    ----------
    snapshot
        The config snapshot on disk.
    cfg
        The composed run config.

    Returns
    -------
    list[str]
        Sorted dotted keys whose values differ or that exist on one side only.
    """
    left = _flatten_config(snapshot)
    right = _flatten_config(cfg)
    for key in SNAPSHOT_MASKED_KEYS:
        left.pop(key, None)
        right.pop(key, None)

    # Sentinel, so a key holding None differs from an absent key
    missing = object()
    return sorted(
        key
        for key in left.keys() | right.keys()
        if left.get(key, missing) != right.get(key, missing)
    )


def write_snapshot(cfg: DictConfig, run_dir: Path) -> None:
    """Write the run's config snapshot, which `ml-eval` and `analysis/` rebuild runs from.

    Parameters
    ----------
    cfg
        The composed run config.
    run_dir
        The run directory; the snapshot goes to ``run_dir / SNAPSHOT_FILE``.

    Raises
    ------
    ValueError
        If an existing snapshot is not a mapping, or differs from ``cfg`` outside
        :data:`SNAPSHOT_MASKED_KEYS`.
    """
    path = run_dir / SNAPSHOT_FILE
    if path.exists():
        existing = OmegaConf.load(path)
        if not isinstance(existing, DictConfig):
            raise ValueError(f"{path} is not a run config snapshot")
        differing = snapshot_differences(existing, cfg)
        if differing:
            raise ValueError(
                f"{path} describes a different run than the one being launched — "
                f"differing keys: {differing}. A resumed segment must compose the "
                "config it resumes into; clear the run directory to start a new run."
            )

    OmegaConf.save(cfg, path)


def apply_accelerator_settings(cfg: DictConfig) -> None:
    """Apply the global torch backend throughput settings from ``trainer``.

    ``trainer.float32_matmul_precision`` (default ``highest``, torch's default): at
    ``high`` or ``medium`` fp32 matmuls run on tensor cores (TF32) at reduced
    mantissa. ``trainer.cudnn_benchmark`` (default false) autotunes convolution
    algorithms, at the cost of a slow first step; it helps only for fixed input
    shapes.

    Parameters
    ----------
    cfg
        The composed run config.

    Raises
    ------
    ValueError
        If ``float32_matmul_precision`` is not ``highest``, ``high`` or ``medium``.
    """
    matmul = str(cfg.trainer.get("float32_matmul_precision", "highest"))
    if matmul not in ("highest", "high", "medium"):
        raise ValueError(f"unsupported float32_matmul_precision: {matmul!r}")
    torch.set_float32_matmul_precision(matmul)  # type: ignore[arg-type]  # validated above

    torch.backends.cudnn.benchmark = bool(cfg.trainer.get("cudnn_benchmark", False))


def build_loggers(cfg: DictConfig, run_dir: Path, run_name: str) -> list[Logger]:
    """Build the run's Lightning loggers from the ``logger`` config group.

    TensorBoard is the default; W&B is opt-in (``logger=wandb`` or
    ``logger=tb_wandb``) and needs the ``wandb`` extra.

    Parameters
    ----------
    cfg
        The composed run config.
    run_dir
        The run directory the loggers write into.
    run_name
        The W&B run name.

    Returns
    -------
    list[Logger]
        The configured loggers (possibly empty).

    Raises
    ------
    ImportError
        If W&B logging is requested but ``wandb`` is not installed.
    """
    loggers: list[Logger] = []

    # Local TensorBoard: logs live inside the run identity.
    if bool(cfg.logger.tensorboard):
        loggers.append(TensorBoardLogger(save_dir=run_dir, name="", version="tb"))

    # Optional W&B: the run is named by the run identity, as on disk.
    if cfg.logger.get("wandb") is not None:
        if find_spec("wandb") is None:
            raise ImportError(
                "wandb logging requested but wandb is not installed — "
                "sync with the extra: uv sync --extra cpu --extra wandb"
            )
        from lightning.pytorch.loggers import WandbLogger

        wandb_cfg = cfg.logger.wandb
        loggers.append(
            WandbLogger(
                save_dir=str(run_dir),
                name=run_name,
                project=str(wandb_cfg.project),
                entity=wandb_cfg.entity,
                group=wandb_cfg.group,
                tags=list(wandb_cfg.tags),
                offline=bool(wandb_cfg.offline),
            )
        )
    return loggers


# Entry point _______


def run(cfg: DictConfig) -> Path:
    """Execute one training run.

    Parameters
    ----------
    cfg
        The composed run config.

    Returns
    -------
    Path
        The run directory.
    """
    seed_everything(int(cfg.seed), workers=True)
    paradigm = str(cfg.paradigm.name)

    # The fixed run identity; reruns of one cell write into the same directory.
    identity = (str(cfg.step.name), str(cfg.model.name), paradigm, f"seed{int(cfg.seed)}")
    run_dir = ML_ROOT / str(cfg.runs_root) / Path(*identity)
    run_dir.mkdir(parents=True, exist_ok=True)

    # Resume and snapshot checks run before any data or model is built.
    resume_from = resume_checkpoint(cfg, run_dir)
    write_snapshot(cfg, run_dir)

    # Data + the run-derived model interface (metadata read is cheap).
    train_file = resolve_data_path(str(cfg.step.train_file))
    test_file = resolve_data_path(str(cfg.step.test_file)) if cfg.step.get("test_file") else None
    datamodule = build_datamodule(cfg, paradigm, train_file, test_file)
    stepfile = StepFile(train_file)
    model = build_model(
        cfg.model, cfg.budget, paradigm=paradigm, io=model_io(stepfile, cfg, paradigm)
    )
    module = build_module(cfg, paradigm, model, stepfile)

    # Trainer from the model's training policy and the deployment knobs
    apply_accelerator_settings(cfg)
    clip_value, clip_algorithm = gradient_clipping(cfg.model.training)
    trainer = Trainer(
        max_epochs=int(cfg.model.training.epochs),
        # Optional step cap; -1 leaves the epoch horizon in charge
        max_steps=int(cfg.trainer.get("max_steps", -1)),
        accelerator=str(cfg.trainer.accelerator),
        devices=cfg.trainer.devices,
        # The per-device batch is already divided by it, so the global batch is unchanged
        accumulate_grad_batches=accumulation_steps(cfg),
        deterministic=bool(cfg.trainer.deterministic),
        # Spectral adapters run their FFTs in fp32 regardless of this setting
        precision=str(cfg.trainer.get("precision", "32-true")),  # type: ignore[arg-type]  # Lightning validates
        default_root_dir=run_dir,
        # Optional per-model policy: absent -> no clipping.
        gradient_clip_val=clip_value,
        gradient_clip_algorithm=clip_algorithm,
        logger=build_loggers(cfg, run_dir, run_name="/".join(identity)) or False,
        callbacks=[
            # Keep `best.ckpt` (lowest monitor) and `last.ckpt`; `eval.checkpoint` picks one
            ModelCheckpoint(
                dirpath=run_dir / CHECKPOINT_DIR,
                filename="best",
                monitor=CHECKPOINT_MONITORS[paradigm],
                save_last=True,
                # Overwrite in place instead of writing `-v1` copies, which eval never resolves
                enable_version_counter=False,
            ),
            # Abort on a non-finite or exploded loss; `divergence_factor: null` disables the latter
            AbortOnDivergence(factor=float(cfg.trainer.get("divergence_factor") or math.inf)),
            # The run-status sidecar read by chained segments.
            RunStatus(run_dir, resumed_from=resume_from),
        ],
        enable_progress_bar=bool(cfg.trainer.get("progress_bar", True)),
    )
    # Fit; the trainer drives datamodule.setup and ckpt_path=None is a fresh fit
    trainer.fit(module, datamodule=datamodule, ckpt_path=resume_from)
    log.info("run complete: %s", run_dir)
    return run_dir


@hydra.main(config_path=CONFIG_PATH, config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run ``ml-train`` on the Hydra-composed config."""
    run(cfg)
