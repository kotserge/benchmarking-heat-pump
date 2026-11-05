"""FFNO adapter.

Wraps the vendored `FNOFactorized2DBlock` (:mod:`ml.models.ffno.vendor`) behind
the canonical-batch protocol.

- **Full-resolution spectral training, no patching/subsampling.** One ``modes``
  count applies to both axes and must not exceed half the short axis.
- **Input assembly:** the shared representation (:mod:`ml.models._inputs`) plus
  two ``linspace(0, 1)`` coordinate channels (the model has no internal grid
  embedding), rearranged channels-first → channels-last; the model's
  ``['forecast']`` output is unwrapped.
- **Training noise** (upstream's ``noise_std``): Gaussian noise on the signal the
  model conditions on, only in training mode — the state window under AR, the
  static fields under steady. The coordinate channels and the conditioning series
  stay clean.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b
from ml.models._inputs import assemble_inputs, input_channels
from ml.models.ffno.vendor import FNOFactorized2DBlock

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO

# The two linspace(0, 1) coordinate channels of the canonical FFNO input.
COORDINATE_CHANNELS = 2

# Fixed flags of the published FFNO configuration; the model config sets size and noise
FF_FACTOR = 4
GAIN = 0.1


class FFNOAdapter(nn.Module):
    """Shared input assembly + FFNO's coordinate/layout/noise handling.

    Parameters
    ----------
    model
        The vendored FNOFactorized2DBlock.
    use_state
        Whether the input assembly includes the state window (AR runs).
    noise_std
        Standard deviation of the training-time input noise; 0 disables.
    """

    def __init__(self, model: nn.Module, *, use_state: bool, noise_std: float):
        super().__init__()
        self._use_state = use_state
        self._noise_std = noise_std
        self.model = model

    def _coordinates(self, x: Tensor) -> Tensor:
        """Return ``(B, 2, H, W)`` grid coordinates in [0, 1] matching ``x``."""
        batch_size, _, height, width = x.shape
        ys = torch.linspace(0, 1, height, device=x.device, dtype=x.dtype)
        xs = torch.linspace(0, 1, width, device=x.device, dtype=x.dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([grid_y, grid_x]).unsqueeze(0).expand(batch_size, -1, -1, -1)

    def forward(self, batch: b.Batch) -> Tensor:
        """Return the ``(B, out_channels, H, W)`` prediction for a canonical batch."""
        # Training-time noise on the conditioning signal (AR: state window, steady: statics)
        if self.training and self._noise_std > 0:
            key = b.KEY_STATE_IN if self._use_state else b.KEY_INPUTS
            signal = batch[key]
            batch = {**batch, key: signal + self._noise_std * torch.randn_like(signal)}

        x = assemble_inputs(batch, use_state=self._use_state)
        x = torch.cat([x, self._coordinates(x)], dim=1)

        # The vendored model is channels-last in, dict out.
        forecast = self.model(x.permute(0, 2, 3, 1))["forecast"]
        return forecast.permute(0, 3, 1, 2)


def build_ffno(cfg: DictConfig, io: ModelIO) -> FFNOAdapter:
    """Build the vendored FFNO sized from config for the run's channel counts.

    The architecture flags (shared weights, :data:`FF_FACTOR`, weight norm,
    :data:`GAIN`) are fixed.

    Parameters
    ----------
    cfg
        The ``model`` config block (``modes``, ``width``, ``n_layers``,
        ``noise_std``).
    io
        The run's tensor interface.

    Returns
    -------
    FFNOAdapter
        The adapter around the constructed model.
    """
    model = FNOFactorized2DBlock(
        modes=int(cfg.modes),
        width=int(cfg.width),
        input_dim=input_channels(io) + COORDINATE_CHANNELS,
        n_layers=int(cfg.n_layers),
        share_weight=True,
        factor=FF_FACTOR,
        ff_weight_norm=True,
        gain=GAIN,
        output_dim=io.out_channels,
    )
    return FFNOAdapter(model, use_state=io.state_channels > 0, noise_std=float(cfg.noise_std))
