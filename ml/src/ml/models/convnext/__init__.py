"""ConvNeXt UNet adapter.

Wraps the vendored `UNetConvNext` (:mod:`ml.models.convnext.vendor`) behind the
canonical-batch protocol.

- **Full-resolution training, no patching/subsampling.** Grid axes must be
  divisible by ``2**stages`` (16 at ``stages: 4``).
- **Steady:** the static channels in, the target snapshots out; the
  sample-invariant injection series is omitted.
- **AR:** state window ⊕ statics ⊕ the window's injection series broadcast as
  constant channels (:mod:`ml.models._inputs`); ``snapshot_days`` unused.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b
from ml.models._inputs import assemble_inputs, input_channels
from ml.models.convnext.vendor import UNetConvNext

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO


class ConvNextAdapter(nn.Module):
    """Apply the vendored UNet to the shared input assembly (ml.models._inputs).

    Parameters
    ----------
    model
        The vendored UNetConvNext.
    use_state
        Whether the input assembly includes the state window (AR runs).
    """

    def __init__(self, model: nn.Module, *, use_state: bool):
        super().__init__()
        self._use_state = use_state
        self.model = model

    def forward(self, batch: b.Batch) -> Tensor:
        """Return the ``(B, out_channels, H, W)`` prediction for a canonical batch."""
        return self.model(assemble_inputs(batch, use_state=self._use_state))


def build_convnext(cfg: DictConfig, io: ModelIO) -> ConvNextAdapter:
    """Build the vendored ConvNeXt UNet sized from config for the run's channels.

    Parameters
    ----------
    cfg
        The ``model`` config block (``stages``, ``blocks_per_stage``,
        ``blocks_at_neck``, ``init_features``).
    io
        The run's tensor interface.

    Returns
    -------
    ConvNextAdapter
        The adapter around the constructed model.
    """
    use_state = io.state_channels > 0

    model = UNetConvNext(
        dim_in=input_channels(io),
        dim_out=io.out_channels,
        n_spatial_dims=2,
        stages=int(cfg.stages),
        blocks_per_stage=int(cfg.blocks_per_stage),
        blocks_at_neck=int(cfg.blocks_at_neck),
        init_features=int(cfg.init_features),
    )
    return ConvNextAdapter(model, use_state=use_state)
