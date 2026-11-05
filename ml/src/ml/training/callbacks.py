"""Training callbacks: divergence abort and the run-status sidecar."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from lightning.pytorch import Callback, LightningModule, Trainer
from lightning.pytorch.utilities.types import STEP_OUTPUT
from torch import Tensor

log = logging.getLogger(__name__)

# Run-status sidecar file name and the states a chained slurm segment dispatches on
STATUS_FILE = "status.yaml"

type RunState = Literal["running", "finished", "aborted"]


class AbortOnDivergence(Callback):
    """Raise ``RuntimeError`` as soon as the training loss diverges.

    Two signatures, both checked once per step on the step's loss scalar:

    - **non-finite** — NaN or infinity, after which the weights stay corrupted
      (with Adam, even a zero learning rate propagates it: ``0 * NaN``).
    - **exploded** — the loss exceeds ``factor`` times a reference taken as the
      largest loss of the first ``grace_steps`` steps. The reference is the opening
      loss, not the running best: a best-relative threshold shrinks as the loss
      falls and eventually flags ordinary batch-to-batch variation.

    Parameters
    ----------
    factor
        Multiple of the opening loss that counts as exploded; must exceed 1.
    grace_steps
        Number of opening steps that set the reference and are not judged.

    Raises
    ------
    ValueError
        If ``factor <= 1``.
    """

    def __init__(self, factor: float = 1.0e4, grace_steps: int = 50) -> None:
        if factor <= 1.0:
            raise ValueError(f"divergence factor must exceed 1, got {factor}")
        self._factor = factor
        self._grace_steps = grace_steps
        self._reference = 0.0
        self._steps = 0

    def _verdict(self, value: float | None) -> str | None:
        """Return this rank's reason to abort, or ``None`` to carry on."""
        if value is None:
            return None
        if not math.isfinite(value):
            return f"not finite ({value})"

        # Establish the reference from the opening steps, judging nothing yet.
        self._steps += 1
        if self._steps <= self._grace_steps:
            self._reference = max(self._reference, value)
            return None

        threshold = self._factor * self._reference
        if self._reference > 0.0 and value > threshold:
            return f"{value:.3g}, over {self._factor:.0g}x its opening value {self._reference:.3g}"
        return None

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Check the step's loss and raise ``RuntimeError`` on divergence on any rank."""
        loss = outputs.get("loss") if isinstance(outputs, Mapping) else outputs
        reason = self._verdict(float(loss.item()) if isinstance(loss, Tensor) else None)

        # All ranks agree before raising; one rank aborting alone hangs the others' collectives
        if trainer.world_size > 1 and torch.distributed.is_initialized():
            flag = torch.tensor(float(reason is not None), device=pl_module.device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            if flag.item() and reason is None:
                reason = "diverged on another rank"

        if reason is None:
            return

        raise RuntimeError(
            f"training loss {reason} at epoch {trainer.current_epoch}, batch "
            f"{batch_idx} — aborting rather than training on a model that cannot "
            "recover. Usual causes: a learning rate the architecture cannot take at "
            "this size class, a missing stabilizer its published recipe relies on, "
            "or a degenerate sample (a constant input field normalizes to exactly "
            "zero under min-max, whose gradient is undefined in a normalizing "
            "attention)."
        )


def read_status(run_dir: Path) -> dict[str, Any] | None:
    """Return the run's status sidecar, or ``None`` when it is absent or malformed.

    Reads only the YAML file (no torch, no checkpoint).

    Parameters
    ----------
    run_dir
        The run directory holding :data:`STATUS_FILE`.

    Returns
    -------
    dict[str, Any] | None
        The parsed record, or ``None`` if the file is missing or not a mapping.
    """
    path = run_dir / STATUS_FILE
    if not path.exists():
        return None

    with path.open() as source:
        record: object = yaml.safe_load(source)

    # A truncated or hand-edited file that does not parse to a mapping is "no record".
    if not isinstance(record, dict):
        return None
    return {str(key): value for key, value in record.items()}  # pyright: ignore[reportUnknownVariableType]


def _timestamp() -> str:
    """Return the current UTC time as ISO-8601, to the second."""
    return datetime.now(UTC).isoformat(timespec="seconds")


class RunStatus(Callback):
    """Maintain ``<run_dir>/status.yaml``: what the Trainer actually did.

    The checkpoint filenames (``best.ckpt``, ``last.ckpt``) carry no progress and an
    aborted run leaves no other marker, so this sidecar is what lets a chained slurm
    segment tell *finished* from *killed at the wall* from *aborted*.

    States:

    - ``running`` — a fit is in flight, or died without reaching a hook (a SIGKILL at
      the wall clock). A successor segment resumes from ``last.ckpt``.
    - ``finished`` — the fit reached its horizon. A successor segment exits 0, which
      is what terminates the chain.
    - ``aborted`` — the fit raised (:class:`AbortOnDivergence`, an OOM, a bug). A
      successor segment refuses to continue and asks for a human.

    Parameters
    ----------
    run_dir
        The run directory; the sidecar is written to ``run_dir / STATUS_FILE``.
    resumed_from
        Checkpoint this segment resumes from, or ``None`` for a fresh fit.
    """

    def __init__(self, run_dir: Path, *, resumed_from: Path | None = None) -> None:
        self.path = run_dir / STATUS_FILE
        self._resumed_from = resumed_from
        # Carry a predecessor segment's record forward so `started` is when the run began
        self._record: dict[str, Any] = read_status(run_dir) or {}

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Mark the segment live before anything can crash without a record."""
        self._record.setdefault("started", _timestamp())
        self._write(trainer, "running")

    def on_train_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Log the restored epoch and step when the segment resumed from a checkpoint.

        Lightning restores the loop state *after* the fit-start hooks, so this is the
        first hook where the epoch and step counters are the resumed ones.
        """
        if self._resumed_from is None:
            return
        log.info(
            "resumed from epoch %d (global step %d), checkpoint %s",
            trainer.current_epoch,
            trainer.global_step,
            self._resumed_from,
        )

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Rewrite the ``running`` record after each (non-sanity) validation."""
        # The sanity check runs this hook before training has done anything.
        if trainer.sanity_checking:
            return
        self._write(trainer, "running")

    def on_exception(
        self, trainer: Trainer, pl_module: LightningModule, exception: BaseException
    ) -> None:
        """Record ``aborted`` with the exception's type and message.

        Lightning routes every fit-time exception through this hook, including one
        raised by another callback, so :class:`AbortOnDivergence`'s ``RuntimeError``
        lands here whichever order the callbacks run in.
        """
        self._write(trainer, "aborted", error=f"{type(exception).__name__}: {exception}")

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Record ``finished``."""
        self._write(trainer, "finished")

    def teardown(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        """Log the peak allocated GPU memory in GiB (not stored in the sidecar)."""
        if not torch.cuda.is_available():
            return
        peak_gib = torch.cuda.max_memory_allocated() / 1024**3
        log.info("peak GPU memory allocated: %.2f GiB (%s)", peak_gib, stage)

    def _write(self, trainer: Trainer, state: RunState, **extra: Any) -> None:
        """Replace the sidecar atomically, from global rank zero only."""
        if not trainer.is_global_zero:
            return

        # `current_epoch` counts completed epochs: the epoch a resumed segment restarts from
        self._record.update(
            state=state,
            epochs_completed=int(trainer.current_epoch),
            global_step=int(trainer.global_step),
            updated=_timestamp(),
            **extra,
        )
        if state != "aborted":
            self._record.pop("error", None)  # drop an earlier segment's error

        # Write temp-then-rename so a concurrent reader never sees a torn file.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_name(f"{self.path.name}.tmp")
        with temp_path.open("w") as sink:
            yaml.safe_dump(self._record, sink, sort_keys=False)
        temp_path.replace(self.path)
