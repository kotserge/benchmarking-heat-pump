"""The steady (field-to-field) training path: canonical batch in, target field out."""

from __future__ import annotations

from torch import Tensor

from ml.data import batch as b
from ml.training._base import BenchmarkModule


class SteadyModule(BenchmarkModule):
    """Loss on the target snapshots; benchmark metrics on denormalized validation."""

    def training_step(self, batch: b.Batch, batch_idx: int) -> Tensor:
        """Return the loss of the model's prediction against the batch target.

        Parameters
        ----------
        batch
            Canonical batch carrying ``b.KEY_TARGET``.
        batch_idx
            Index of the batch within the epoch (unused).

        Returns
        -------
        Tensor
            Scalar training loss, also logged as ``train/loss``.
        """
        prediction = self.model(batch)
        loss = self.loss(prediction, batch[b.KEY_TARGET])
        self.log("train/loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch: b.Batch, batch_idx: int) -> None:
        """Log the validation loss and accumulate the denormalized benchmark metrics.

        Parameters
        ----------
        batch
            Canonical batch carrying ``b.KEY_TARGET``.
        batch_idx
            Index of the batch within the epoch (unused).
        """
        prediction = self.model(batch)
        loss = self.loss(prediction, batch[b.KEY_TARGET])
        self.log("val/loss", loss, prog_bar=True, sync_dist=True)
        self.accumulate_val_metrics(prediction, batch[b.KEY_TARGET])
