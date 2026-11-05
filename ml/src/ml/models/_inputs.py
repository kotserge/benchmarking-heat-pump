"""Shared adapter input assembly for the grid adapters.

The canonical batch is concatenated as: the state window (AR only) first, then the
static channels, then the window's injection series broadcast as constant channels.

Contract: the state window occupies the **leading** channels of the assembled
tensor, statics follow, conditioning comes last. Adapters needing to touch a
part (e.g. FFNO's training noise on the state) modify the batch dict *before*
assembly rather than slicing afterwards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ml.data import batch as b

if TYPE_CHECKING:  # typing only — ml.models imports the adapters that import us
    from ml.models import ModelIO


def input_channels(io: ModelIO) -> int:
    """Return the assembled input's channel count for a run's tensor interface.

    AR conditioning spans the whole window: one channel per carried series x
    (t_in + t_out) values; steady (no state window) omits the sample-invariant
    series entirely.

    Parameters
    ----------
    io
        The run's tensor interface.

    Returns
    -------
    int
        Channel count of :func:`assemble_inputs`' output.

    Raises
    ------
    ValueError
        If the run is steady and carries no static input fields.
    """
    if io.state_channels == 0:
        if io.static_channels == 0:
            raise ValueError(
                "steady assembly has no input channels: the dataset carries no static input fields"
            )
        return io.static_channels
    conditioning = len(io.series_fields) * (io.state_channels + io.out_channels)
    return io.state_channels + io.static_channels + conditioning


def assemble_inputs(batch: b.Batch, *, use_state: bool) -> Tensor:
    """Concatenate state window ⊕ statics ⊕ broadcast conditioning.

    Parameters
    ----------
    batch
        Canonical batch.
    use_state
        Whether to include the state window and the conditioning series (AR runs).

    Returns
    -------
    Tensor
        The ``(B, C, H, W)`` input, ``C`` as given by :func:`input_channels`.
    """
    parts = [batch[b.KEY_INPUTS]]
    if use_state:
        height, width = batch[b.KEY_INPUTS].shape[-2:]
        # Conditioning: whichever canonical series the batch carries, in order.
        series = [batch[key] for key in b.SERIES_KEYS.values() if key in batch]
        parts.insert(0, batch[b.KEY_STATE_IN])
        if series:
            conditioning = torch.cat(series, dim=1)
            parts.append(conditioning[:, :, None, None].expand(-1, -1, height, width))
    return torch.cat(parts, dim=1)
