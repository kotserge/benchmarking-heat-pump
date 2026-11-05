"""The autoregressive training path: teacher-forced windows, self-starting rollout.

Training and the per-epoch validation loss use teacher-forced windows (cheap). On a
cadence — every ``rollout_every_n_epochs`` and at the final epoch — each validation
trajectory is rolled out from the virtual background state and the benchmark metrics
are computed on the denormalized final annual cycle: AR models are thereby validated
on what the benchmark actually evaluates, and the rollout MAE drives checkpoint
selection via :data:`ROLLOUT_MONITOR_KEY`.

Rollout bookkeeping: the state window holds the last ``t_in`` frames; before day 0
it is padded with repeated background frames and day-0 conditioning (physically the
system at rest), which the index-clamping below implements. Datasets without a known
day-0 state seed the rollout from their own first frames instead
(:data:`ml.data.windows.SEED_MODES`) and score the whole
predicted trajectory (:func:`evaluated_slice`).
"""

from __future__ import annotations

from typing import Literal

import torch
from omegaconf import DictConfig
from torch import Tensor

from ml import metrics
from ml.data import batch as b
from ml.data.stepfile import Normalizer
from ml.training._base import BenchmarkModule

# The benchmark scores the final annual cycle (4 snapshots) of the rollout.
EVALUATED_SNAPSHOTS = 4

# Scored snapshots: the final annual cycle, or everything predicted (PDEBench's protocol)
type EvalWindow = Literal["last4", "all"]
EVAL_WINDOWS: tuple[EvalWindow, ...] = ("last4", "all")


def evaluated_slice(window: EvalWindow) -> slice:
    """Return the time slice scored/exported under an evaluation-window setting.

    Parameters
    ----------
    window
        ``"last4"`` (the final :data:`EVALUATED_SNAPSHOTS` snapshots) or ``"all"``.

    Returns
    -------
    slice
        Slice over the time axis of a ``(B, T, H, W)`` prediction.

    Raises
    ------
    ValueError
        If ``window`` is not one of :data:`EVAL_WINDOWS`.
    """
    if window == "last4":
        return slice(-EVALUATED_SNAPSHOTS, None)
    if window == "all":
        return slice(None)
    raise ValueError(f"unsupported evaluation window: {window!r} (known: {EVAL_WINDOWS})")


# AR checkpoint-selection key, re-logged every epoch (see RolloutModule Notes)
ROLLOUT_MONITOR_KEY = "val/rollout_monitor"


class RolloutModule(BenchmarkModule):
    """Teacher-forced ``training_step``; cadenced rollout validation.

    Parameters
    ----------
    model, training_cfg, normalizer, state_field, metric_set, reporting_scale
        As for :class:`~ml.training._base.BenchmarkModule`.
    t_in, t_out
        State-window length fed to the model and snapshots predicted per call.
    rollout_every_n_epochs
        Rollout validation cadence in epochs (the final epoch always rolls out);
        must be >= 1.
    rollout_trajectories
        Cap on validation trajectories rolled out per rank, or ``None`` for all.
    eval_snapshots
        Evaluation window scored on the rollout (see :func:`evaluated_slice`).

    Raises
    ------
    ValueError
        If ``rollout_every_n_epochs < 1`` or ``eval_snapshots`` is unknown.

    Notes
    -----
    :data:`ROLLOUT_MONITOR_KEY` carries the last rollout's monitor metric and is logged
    on every validation epoch, because ``ModelCheckpoint`` raises on a missing monitored
    key. It is infinity until the first rollout; stale re-logs never win because the
    checkpoint comparison is strictly-less.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        training_cfg: DictConfig,
        *,
        normalizer: Normalizer,
        t_in: int,
        t_out: int,
        rollout_every_n_epochs: int,
        rollout_trajectories: int | None = None,
        eval_snapshots: EvalWindow = "last4",
        state_field: str = b.STATE_FIELD,
        metric_set: str = metrics.HEAT_PUMPS_METRICS,
        reporting_scale: metrics.ReportingScale = metrics.OFFICIAL_TEMPERATURE_SCALE,
    ) -> None:
        super().__init__(
            model,
            training_cfg,
            normalizer=normalizer,
            state_field=state_field,
            metric_set=metric_set,
            reporting_scale=reporting_scale,
        )
        if rollout_every_n_epochs < 1:
            raise ValueError(f"rollout_every_n_epochs must be >= 1, got {rollout_every_n_epochs}")
        self._t_in, self._t_out = t_in, t_out
        self._every = rollout_every_n_epochs
        self._rollout_trajectories = rollout_trajectories
        self._eval_slice = evaluated_slice(eval_snapshots)
        self._last_rollout_monitor = float("inf")  # no rollout scored yet

    def training_step(self, batch: b.Batch, batch_idx: int) -> Tensor:
        """Return the teacher-forced loss of one window batch (logged as ``train/loss``)."""
        prediction = self.model(batch)
        loss = self.loss(prediction, batch[b.KEY_TARGET])
        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch: b.Batch, batch_idx: int) -> None:
        """Log the teacher-forced validation loss of one window batch as ``val/loss``."""
        prediction = self.model(batch)
        loss = self.loss(prediction, batch[b.KEY_TARGET])
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)

    def _rollout_due(self) -> bool:
        """Return whether this epoch is a rollout epoch (cadence hit or final epoch)."""
        if self.trainer.sanity_checking:
            return False
        epoch = self.trainer.current_epoch + 1
        final = self.trainer.max_epochs is not None and epoch == self.trainer.max_epochs
        return final or epoch % self._every == 0

    def on_validation_epoch_end(self) -> None:
        """Score a rollout when due, log the monitor key, then log the metrics."""
        if self._rollout_due():
            datamodule = self.trainer.datamodule  # type: ignore[attr-defined]
            loader = datamodule.rollout_dataloader(
                limit=self._rollout_trajectories,
                rank=self.trainer.global_rank,
                world_size=self.trainer.world_size,
            )
            for batch in loader:
                prediction = self.rollout(batch)
                self._val_metrics.update(
                    self.denormalize_state(prediction[:, self._eval_slice]),
                    self.denormalize_state(batch[b.KEY_TARGET][:, self._eval_slice]),
                )
            # Reduce before reading the monitor so every rank selects the same checkpoint
            self._val_metrics.reduce()
            scored = self._val_metrics.compute()
            self._last_rollout_monitor = scored[self._val_metrics.monitor_key]

        # Selection signal for the checkpoint callback, present on every epoch.
        self.log(ROLLOUT_MONITOR_KEY, self._last_rollout_monitor)
        super().on_validation_epoch_end()

    @torch.no_grad()
    def rollout(self, batch: b.Batch) -> Tensor:
        """Roll the timeline forward from the batch's seed frames.

        The rollout-eval batch carries the seed frames and the conditioning over the
        whole timeline. Seeding the virtual background contributes one frame at
        index 0 (stored snapshot k then sits at index k+1); seeding from data
        contributes the trajectory's first ``t_in`` frames. Either way the seed
        occupies the timeline's head and the rollout produces the rest.

        A single virtual seed is repeated to fill the ``t_in`` state window (the system
        at rest before day 0). For ``t_in > 1`` that padding is off the training
        distribution: training windows never contain repeated frames.

        Parameters
        ----------
        batch
            Rollout-eval batch with the seed state, static inputs and full-timeline
            conditioning.

        Returns
        -------
        Tensor
            The predicted timeline after the seed, ``(B, T, H, W)``.
        """
        seed = batch[b.KEY_STATE_IN].to(self.device)  # (B, n_seed, H, W)
        inputs = batch[b.KEY_INPUTS].to(self.device)
        conditioning = {
            key: batch[key].to(self.device)
            for key in (b.KEY_SNAPSHOT_DAYS, *b.SERIES_KEYS.values())
            if key in batch
        }
        n_seed = seed.shape[1]
        last_index = conditioning[b.KEY_SNAPSHOT_DAYS].shape[1] - 1
        n_steps = last_index + 1 - n_seed

        # Fill the t_in state window (a data seed already has t_in frames), then roll out
        state = seed if n_seed == self._t_in else seed[:, :1].repeat(1, self._t_in, 1, 1)
        produced = 0
        chunks: list[Tensor] = []
        while produced < n_steps:
            # Timeline indices: inputs end at the last available frame, outputs follow
            window = [
                *(max(0, produced + n_seed - self._t_in + j) for j in range(self._t_in)),
                *(produced + n_seed + j for j in range(self._t_out)),
            ]
            window = [min(index, last_index) for index in window]  # clamp to the tail

            step_batch: b.Batch = {
                b.KEY_INPUTS: inputs,
                b.KEY_STATE_IN: state,
                **{key: values[:, window] for key, values in conditioning.items()},
            }
            prediction = self.model(step_batch)  # (B, t_out, H, W)

            take = min(self._t_out, n_steps - produced)
            chunks.append(prediction[:, :take])
            state = torch.cat([state, prediction[:, :take]], dim=1)[:, -self._t_in :]
            produced += take

        return torch.cat(chunks, dim=1)
