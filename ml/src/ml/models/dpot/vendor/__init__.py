"""`DPOTNet`, the auto-regressive denoising operator transformer (vendored subtree).

Vendored from DPOT; local changes are marked ``# vendored:``.

Notes
-----
License: thu-ml portions: upstream ships no LICENSE file; ``AFNO2D`` is NVIDIA-derived and keeps
CC-BY-NC-SA-4.0 (see the file header and THIRD_PARTY_LICENSES.md).

Everything outside the vendor tree consumes only the model re-exported here.

References
----------
.. [1] Hao et al., "DPOT: Auto-Regressive Denoising Operator Transformer for Large-Scale PDE
   Pre-Training", ICML 2024, arXiv:2403.03542.
.. [2] https://github.com/thu-ml/DPOT, ``models/dpot.py`` @
   ``dcd2f9a9359765e19ad63e2f3f879a2a8ce1aa17``.
"""

from ml.models.dpot.vendor.dpot import DPOTNet

__all__ = ["DPOTNet"]
