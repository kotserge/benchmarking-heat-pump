"""`UNetConvNext`, The Well benchmark's ConvNeXt-block U-Net (vendored subtree).

Vendored from The Well v1.2.0; local changes are marked ``# vendored:``.

Notes
-----
License: BSD-3-Clause; the timm `DropPath` it uses is Apache-2.0 (see THIRD_PARTY_LICENSES.md).

Everything outside the vendor tree consumes only the model re-exported here.

References
----------
.. [1] Liu et al., "A ConvNet for the 2020s", CVPR 2022, arXiv:2201.03545.
.. [2] Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation", MICCAI
   2015, arXiv:1505.04597.
.. [3] https://github.com/PolymathicAI/the_well, ``the_well/benchmark/models/unet_convnext/`` @
   ``bf4e08a3``.
"""

from ml.models.convnext.vendor.unet_convnext import UNetConvNext

__all__ = ["UNetConvNext"]
