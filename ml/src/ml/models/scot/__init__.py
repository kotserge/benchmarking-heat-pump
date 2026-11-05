"""scOT adapter.

Wraps the vendored scalable Operator Transformer (:mod:`ml.models.scot.vendor`)
behind the canonical-batch protocol, trained **from scratch** (the CC-BY-NC
Poseidon weights are not used).

- **Patching:** patch size 4, three patch mergings, windowed SwinV2 attention
  (padded internally); grid axes must divide :data:`GRID_DIVISOR`.
- **Bottleneck attention on non-square grids:** the vendored SwinV2 rule clamps
  the window to the smaller axis and disables shifting once it covers it. At
  Step 1's deepest stage (10 × 40 patches) that yields four independent 10×10
  windows with no cross-window mixing along the long (flow) axis in the
  bottleneck blocks; on a square grid the same rule gives global attention.
- **Conditioning:** the shared broadcast channels (:mod:`ml.models._inputs`);
  scOT's lead-time-conditioned LayerNorm is off (``use_conditioning=False``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b
from ml.models._inputs import assemble_inputs, input_channels
from ml.models.scot.vendor import ScOT, ScOTConfig

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO

# Patch size 4 with three mergings: the grid must divide 4 * 2^3.
PATCH_SIZE = 4
GRID_DIVISOR = 32


class ScOTAdapter(nn.Module):
    """Apply the vendored scOT to the shared input assembly (ml.models._inputs).

    Parameters
    ----------
    model
        The vendored ScOT.
    use_state
        Whether the input assembly includes the state window (AR runs).
    """

    def __init__(self, model: nn.Module, *, use_state: bool):
        super().__init__()
        self._use_state = use_state
        self.model = model

    def forward(self, batch: b.Batch) -> Tensor:
        """Return the ``(B, out_channels, H, W)`` prediction for a canonical batch."""
        pixel_values = assemble_inputs(batch, use_state=self._use_state)
        return self.model(pixel_values=pixel_values).output


def build_scot(cfg: DictConfig, io: ModelIO) -> ScOTAdapter:
    """Build the vendored scOT sized from config at the run's grid.

    Parameters
    ----------
    cfg
        The ``model`` config block (``embed_dim``, ``depths``, ``num_heads``,
        ``window_size``, ``skip_connections``).
    io
        The run's tensor interface.

    Returns
    -------
    ScOTAdapter
        The adapter around the constructed model.

    Raises
    ------
    ValueError
        If a grid axis is not divisible by :data:`GRID_DIVISOR`.
    """
    if any(axis % GRID_DIVISOR for axis in io.grid):
        raise ValueError(
            f"scot needs grid axes divisible by {GRID_DIVISOR} "
            f"(patch {PATCH_SIZE} x three mergings), got {io.grid}"
        )

    config = ScOTConfig(
        image_size=io.grid,
        patch_size=PATCH_SIZE,
        num_channels=input_channels(io),
        num_out_channels=io.out_channels,
        embed_dim=int(cfg.embed_dim),
        depths=list(cfg.depths),
        num_heads=list(cfg.num_heads),
        window_size=int(cfg.window_size),
        skip_connections=list(cfg.skip_connections),
        use_conditioning=False,
    )
    return ScOTAdapter(ScOT(config), use_state=io.state_channels > 0)
