"""A tiny debug adapter (~50 k parameters): exercises the harness loop end to end.

Steady: ``inputs`` → ``target_snapshots`` channels; AR: ``state_in ⊕ inputs`` →
``t_out`` channels. Conditioning is ignored. Exempt from the budget check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from ml.data import batch as b

if TYPE_CHECKING:  # typing only — the registry package imports this module
    from ml.models import ModelIO


class DebugCNN(nn.Module):
    """Three 3x3 conv layers over the concatenated state/static channels.

    Parameters
    ----------
    in_channels, out_channels
        Input and output channel counts.
    hidden
        Hidden channel width.
    use_state
        Whether to prepend the state window to the statics (AR runs).
    """

    def __init__(self, in_channels: int, out_channels: int, *, hidden: int, use_state: bool):
        super().__init__()
        self._use_state = use_state
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, batch: b.Batch) -> Tensor:
        """Return the ``(B, out_channels, H, W)`` prediction for a canonical batch."""
        parts = [batch[b.KEY_INPUTS]]
        if self._use_state:
            parts.insert(0, batch[b.KEY_STATE_IN])
        return self.net(torch.cat(parts, dim=1))


def build_debug_cnn(cfg: DictConfig, io: ModelIO) -> DebugCNN:
    """Build the debug CNN with ``cfg.hidden`` channels for the run's interface."""
    return DebugCNN(
        in_channels=io.static_channels + io.state_channels,
        out_channels=io.out_channels,
        hidden=int(cfg.hidden),
        use_state=io.state_channels > 0,
    )
