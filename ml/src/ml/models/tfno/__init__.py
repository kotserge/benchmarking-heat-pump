"""TFNO adapter.

Wraps the vendored tensorized FNO (:mod:`ml.models.tfno.vendor`) behind the
canonical-batch protocol.

- **Full-resolution spectral training, no patching/subsampling.** FNO is
  resolution-agnostic, so one architecture config serves every step; ``n_modes``
  must not exceed half the smallest grid axis (160 on Step 1's 320-cell axis).
- **Steady:** the static channels in, the target snapshots out. The injection
  series is sample-invariant within a step, so it is omitted.
- **AR:** state window ⊕ statics ⊕ the window's injection series broadcast as
  constant channels (series × (t_in + t_out) values). ``snapshot_days`` is
  unused: space enters through the model's grid embedding, time through the
  series values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b
from ml.models._inputs import assemble_inputs, input_channels
from ml.models.tfno.vendor import TFNO

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO

# State-dict key under which upstream's `BaseModel` stashes its constructor kwargs
_VENDOR_METADATA_KEY = "_metadata"


class TFNOAdapter(nn.Module):
    """Apply the vendored TFNO to the shared input assembly (ml.models._inputs).

    Parameters
    ----------
    model
        The vendored TFNO.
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

    def state_dict(self, *args, **kwargs):  # type: ignore[no-untyped-def]  # mirrors nn.Module's loose signature
        """Return the module's state dict without the vendored ``_metadata`` entry.

        Upstream's ``BaseModel.state_dict`` writes its constructor kwargs into the
        dict under ``_metadata`` — **unprefixed**, so recursion lands it at the top
        level of whatever parent collects it — and only upstream's own
        ``load_state_dict`` removes it again. The Lightning module's strict load
        would reject the key as unexpected.
        """
        state = super().state_dict(*args, **kwargs)
        state.pop(_VENDOR_METADATA_KEY, None)
        return state


def build_tfno(cfg: DictConfig, io: ModelIO) -> TFNOAdapter:
    """Build the vendored TFNO sized from config for the run's channel counts.

    Parameters
    ----------
    cfg
        The ``model`` config block (``n_modes``, ``hidden_channels``, ``n_layers``,
        ``factorization``, ``rank``, ``domain_padding``, optional
        ``implementation``).
    io
        The run's tensor interface.

    Returns
    -------
    TFNOAdapter
        The adapter around the constructed model.
    """
    use_state = io.state_channels > 0

    model = TFNO(
        n_modes=tuple(int(m) for m in cfg.n_modes),
        in_channels=input_channels(io),
        out_channels=io.out_channels,
        hidden_channels=int(cfg.hidden_channels),
        n_layers=int(cfg.n_layers),
        factorization=str(cfg.factorization),
        rank=float(cfg.rank),
        # "factorized" (upstream) or "reconstructed" (dense einsum; same math and parameters)
        implementation=str(cfg.get("implementation", "factorized")),
        domain_padding=None if cfg.domain_padding is None else float(cfg.domain_padding),
    )
    return TFNOAdapter(model, use_state=use_state)
