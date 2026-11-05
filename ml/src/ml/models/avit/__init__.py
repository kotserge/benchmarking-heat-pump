"""AViT adapter.

Wraps the vendored `AViT` (:mod:`ml.models.avit.vendor`) behind the canonical-batch
protocol, trained from scratch.

- **AR-only**: the architecture predicts the next step of the *same* channel stack
  it consumes, so only the AR paradigm is registered.
- **Conditioning as current-forcing fields**: the model's per-sample instance
  normalization standardizes constant broadcast channels to exactly zero, so the
  injection series enters as spatially structured forcing — per window frame,
  ``well_flow_rates × flow_k`` and ``(well ≠ 0) × temperature_k``. Absolute
  amplitude is still normalized away per sample, as it is for the temperature
  state.
- **Vendored deviation — normalization std floor**: the instance normalization is
  singular at a *uniform* virtual background seed (per-sample std 0; upstream's
  ``+ 1e-7`` pins the from-background step to the mean and scales its gradients by
  ~1e-7). The vendored forward floors the std at ``STD_FLOOR = 1e-2`` (~0.1 K in
  normalized units); observed states are far above the floor.
- **Degenerate time axis**: with a ``t_in=1`` window the axial time attention runs
  over a single token.
- **Unused parameters**: the non-temperature output rows of ``hMLP_output``
  receive no loss signal (the adapter returns the temperature slice), and
  upstream's ``RMSInstanceNorm2d`` carries bias parameters it never applies; both
  count towards the parameter budget.
- **Unforced datasets**: without the well embedding the model runs on state
  history and statics alone, as upstream MPP trains it on PDEBench.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b
from ml.models.avit.vendor import AViT, build_spacetime_block

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO

# The hMLP stem downsamples x4 x2 x2: grid axes must divide 16.
GRID_DIVISOR = 16
# The converter's fixed name for the well embedding channel (dataprep.channels).
WELL_FIELD = "well_flow_rates"


class AViTAdapter(nn.Module):
    """Current-forcing assembly + the vendored AViT's temporal-stack interface.

    Parameters
    ----------
    model
        The vendored AViT.
    well_index
        Channel index of the well embedding within the statics, or ``None`` for
        datasets without it (the model then runs on state history and statics
        alone).
    t_out
        Number of predicted snapshots returned.
    """

    def __init__(self, model: nn.Module, *, well_index: int | None, t_out: int):
        super().__init__()
        self._well_index = well_index
        self._t_out = t_out
        self.model = model

    def _forcing(self, batch: b.Batch, statics: Tensor) -> Tensor:
        """Return the current-forcing channels, ``(B, 2 * T_window, H, W)``.

        Flow rates are multiplied by the well field and injection temperatures by
        the well mask, giving spatial structure that survives the model's
        per-sample instance normalization.
        """
        assert self._well_index is not None
        well = statics[:, self._well_index]
        well_mask = (well != 0).to(statics.dtype)
        flow = batch[b.KEY_INJECTION_FLOW]
        temperature = batch[b.KEY_INJECTION_TEMPERATURE]
        return torch.cat(
            [
                flow[:, :, None, None] * well[:, None],
                temperature[:, :, None, None] * well_mask[:, None],
            ],
            dim=1,
        )

    def forward(self, batch: b.Batch) -> Tensor:
        """Return the ``(B, t_out, H, W)`` temperature prediction for a canonical batch."""
        state = batch[b.KEY_STATE_IN]
        statics = batch[b.KEY_INPUTS]

        parts = [state, statics]
        if self._well_index is not None:
            parts.append(self._forcing(batch, statics))

        x = torch.cat(parts, dim=1)
        stack = x.unsqueeze(0)  # (T=1, B, C, H, W)
        labels = [torch.arange(x.shape[1], device=x.device)]
        bcs = torch.zeros(1, 2, device=x.device)  # open boundaries on both axes

        prediction = self.model(stack, labels, bcs)
        return prediction[:, : self._t_out]  # the temperature slice leads


def build_avit(cfg: DictConfig, io: ModelIO) -> AViTAdapter:
    """Build the vendored AViT sized from config, wired via the run's field names.

    Parameters
    ----------
    cfg
        The ``model`` config block (``embed_dim``, ``num_heads``,
        ``processor_blocks``, ``bias_type``, ``drop_path``).
    io
        The run's tensor interface.

    Returns
    -------
    AViTAdapter
        The adapter around the constructed model.

    Raises
    ------
    ValueError
        If a grid axis is not divisible by :data:`GRID_DIVISOR`, or the run carries
        conditioning series but no :data:`WELL_FIELD` static field.
    """
    if any(axis % GRID_DIVISOR for axis in io.grid):
        raise ValueError(
            f"avit needs grid axes divisible by {GRID_DIVISOR} (hMLP stem), got {io.grid}"
        )

    # Forcing series are embedded through the well field; a run without series needs none
    has_well = WELL_FIELD in io.static_fields
    if io.series_fields and not has_well:
        raise ValueError(
            f"avit conditions through {WELL_FIELD!r}, absent from {io.static_fields}, "
            f"but the run carries the series {io.series_fields}"
        )

    # Channels: state window + statics + one forcing frame per series and window step.
    forcing_channels = (
        len(io.series_fields) * (io.state_channels + io.out_channels) if has_well else 0
    )
    n_states = io.state_channels + io.static_channels + forcing_channels

    # Mirrors upstream build_avit: the spacetime block from a params namespace.
    params = SimpleNamespace(
        block_type="axial",
        time_type="attention",
        space_type="axial_attention",
        bias_type=str(cfg.bias_type),
        embed_dim=int(cfg.embed_dim),
        num_heads=int(cfg.num_heads),
        gradient_checkpointing=False,
    )
    model = AViT(
        patch_size=(GRID_DIVISOR, GRID_DIVISOR),
        embed_dim=int(cfg.embed_dim),
        processor_blocks=int(cfg.processor_blocks),
        n_states=n_states,
        override_block=build_spacetime_block(params),
        drop_path=float(cfg.drop_path),
    )
    return AViTAdapter(
        model,
        well_index=io.static_fields.index(WELL_FIELD) if has_well else None,
        t_out=io.out_channels,
    )
