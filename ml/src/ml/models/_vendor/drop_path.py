"""DropPath, per-sample stochastic depth.

Vendored from timm; local changes are marked ``# vendored:``.

Notes
-----
License: Apache-2.0 (see THIRD_PARTY_LICENSES.md).

Only the DropPath subset is vendored; Copyright 2020 Ross Wightman.

References
----------
.. [1] Huang et al., "Deep Networks with Stochastic Depth", ECCV 2016, arXiv:1603.09382.
.. [2] https://github.com/huggingface/pytorch-image-models, ``timm/layers/drop.py``.
"""

from torch import nn


def drop_path(x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of
    residual blocks)."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of
    residual blocks)."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super().__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f"drop_prob={round(self.drop_prob, 3):0.3f}"
