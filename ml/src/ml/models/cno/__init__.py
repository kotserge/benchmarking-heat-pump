"""CNO adapter.

Wraps the vendored vanilla `CNO2d` (:mod:`ml.models.cno.vendor`) behind the
canonical-batch protocol.

- **Fixed-grid training**: the model is constructed per run at ``ModelIO.grid``
  (full resolution, no patching/subsampling); both axes must divide
  ``2^N_layers``.
- **Vanilla variant**: the authors' pure-torch simplification, not the classic
  variant with designed filters (NVIDIA-licensed CUDA kernel) behind the published
  NeurIPS numbers.
- **Input assembly**: the shared representation (:mod:`ml.models._inputs`),
  channels-first, no coordinate channels, plain tensor out.
- **Memory**: the alias-free activation materializes a 2×-upsampled tensor per
  activation call.
- **BatchNorm under AR rollout**: with ``use_bn: true``, running stats are
  estimated on teacher-forced windows but used in eval mode during self-starting
  rollouts, a train/eval distribution shift.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b
from ml.models._inputs import assemble_inputs, input_channels
from ml.models.cno.vendor import CNO2d

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO


class CNOAdapter(nn.Module):
    """Apply the vendored CNO2d to the shared input assembly (ml.models._inputs).

    Parameters
    ----------
    model
        The vendored CNO2d.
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


def build_cno(cfg: DictConfig, io: ModelIO) -> CNOAdapter:
    """Build the vendored vanilla CNO2d sized from config at the run's grid.

    Parameters
    ----------
    cfg
        The ``model`` config block (``N_layers``, ``N_res``, ``N_res_neck``,
        ``channel_multiplier``, ``use_bn``).
    io
        The run's tensor interface.

    Returns
    -------
    CNOAdapter
        The adapter around the constructed model.

    Raises
    ------
    ValueError
        If a grid axis is not divisible by ``2**N_layers``.
    """
    n_layers = int(cfg.N_layers)

    # The pyramid halves each axis N_layers times; an indivisible grid would be floored
    divisor = 2**n_layers
    if any(axis % divisor for axis in io.grid):
        raise ValueError(f"cno needs grid axes divisible by 2^N_layers = {divisor}, got {io.grid}")

    model = CNO2d(
        in_dim=input_channels(io),
        out_dim=io.out_channels,
        size=io.grid,
        N_layers=n_layers,
        N_res=int(cfg.N_res),
        N_res_neck=int(cfg.N_res_neck),
        channel_multiplier=int(cfg.channel_multiplier),
        use_bn=bool(cfg.use_bn),
    )
    return CNOAdapter(model, use_state=io.state_channels > 0)
