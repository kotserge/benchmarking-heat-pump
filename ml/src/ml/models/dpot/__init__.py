"""DPOT adapter.

Wraps the vendored `DPOTNet` (:mod:`ml.models.dpot.vendor`) behind the
canonical-batch protocol, trained **from scratch** (no pretrained weights; see the
vendor header for licensing).

- **Patching:** grid axes must divide ``patch_size``, and the Fourier ``modes``
  must not exceed the patch-grid ceiling ``min(gh, gw // 2 + 1)``. The AFNO
  keep-set on the full-FFT axis is the vendored symmetric band ``±(modes - 1)``:
  upstream's plain ``[:modes]`` slice is orientation-asymmetric whenever
  ``modes`` is below the axis length.
- **Interface:** the shared assembly enters as a single-frame temporal stack
  ``(B, X, Y, 1, C)``; the multi-dataset ``cls_pred`` head output is ignored (its
  parameters are unused but counted); ``normalize=False``, since the run's
  normalization is already applied.
- **Training noise:** Gaussian noise on the state window scaled by its global L2
  norm (upstream's ``noise_scale * ||x||_2``), only in training mode; statics and
  conditioning stay clean.
- **Grid-dependent parameter count:** the learned position embedding is sized by
  the patch grid, so the parameter count grows with the step resolution; the
  ``model_step`` specializations set a per-step ``embed_dim``.
- **Narrow patch stem in AR:** the vendored stem's intermediate width is
  ``out_channels * patch_size + 3`` — 11 channels for the one-step AR window
  (``out_channels = t_out = 1``), against 35 for steady.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b
from ml.models._inputs import assemble_inputs, input_channels
from ml.models.dpot.vendor import DPOTNet

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO


class DPOTAdapter(nn.Module):
    """Shared input assembly + DPOT's temporal-stack layout and noise policy.

    Parameters
    ----------
    model
        The vendored DPOTNet.
    use_state
        Whether the input assembly includes the state window (AR runs).
    noise_scale
        Training-noise scale relative to the state window's L2 norm; 0 disables.
    """

    def __init__(self, model: nn.Module, *, use_state: bool, noise_scale: float):
        super().__init__()
        self._use_state = use_state
        self._noise_scale = noise_scale
        self.model = model

    def forward(self, batch: b.Batch) -> Tensor:
        """Return the ``(B, out_channels, H, W)`` prediction for a canonical batch."""
        # Training-time norm-relative noise on the state window, before assembly
        if self._use_state and self.training and self._noise_scale > 0:
            state = batch[b.KEY_STATE_IN]
            norm = torch.linalg.vector_norm(state, dim=(1, 2, 3), keepdim=True)
            batch = {
                **batch,
                b.KEY_STATE_IN: state + self._noise_scale * norm * torch.randn_like(state),
            }

        x = assemble_inputs(batch, use_state=self._use_state)
        # (B, C, H, W) -> the model's single-frame temporal stack (B, X, Y, 1, C).
        x = x.permute(0, 2, 3, 1).unsqueeze(-2)
        prediction, _ = self.model(x)  # the second output is the unused cls head
        return prediction.squeeze(-2).permute(0, 3, 1, 2)


def build_dpot(cfg: DictConfig, io: ModelIO) -> DPOTAdapter:
    """Build the vendored DPOT sized from config at the run's grid.

    Parameters
    ----------
    cfg
        The ``model`` config block (``patch_size``, ``embed_dim``, ``depth``,
        ``modes``, ``n_blocks``, ``mlp_ratio``, ``time_agg``, ``noise_scale``).
    io
        The run's tensor interface.

    Returns
    -------
    DPOTAdapter
        The adapter around the constructed model.

    Raises
    ------
    ValueError
        If a grid axis is not divisible by ``patch_size`` or ``modes`` exceeds the
        patch-grid ceiling.
    """
    patch = int(cfg.patch_size)
    if any(axis % patch for axis in io.grid):
        raise ValueError(f"dpot needs grid axes divisible by patch {patch}, got {io.grid}")

    grid_h, grid_w = io.grid[0] // patch, io.grid[1] // patch
    ceiling = min(grid_h, grid_w // 2 + 1)
    if int(cfg.modes) > ceiling:
        raise ValueError(
            f"dpot modes {int(cfg.modes)} exceed the patch-grid ceiling {ceiling} "
            f"for grid {io.grid} at patch {patch}"
        )

    model = DPOTNet(
        img_size=io.grid,
        patch_size=patch,
        in_channels=input_channels(io),  # the model appends its own grid coords
        out_channels=io.out_channels,
        in_timesteps=1,
        out_timesteps=1,
        embed_dim=int(cfg.embed_dim),
        depth=int(cfg.depth),
        modes=int(cfg.modes),
        n_blocks=int(cfg.n_blocks),
        mlp_ratio=float(cfg.mlp_ratio),
        time_agg=str(cfg.time_agg),
        n_cls=1,
        normalize=False,
    )
    return DPOTAdapter(model, use_state=io.state_channels > 0, noise_scale=float(cfg.noise_scale))
