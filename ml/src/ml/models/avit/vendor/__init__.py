"""`AViT`, the axial spatiotemporal vision transformer (vendored subtree).

Vendored from multiple_physics_pretraining; local changes are marked ``# vendored:``.

Notes
-----
License: MIT (see THIRD_PARTY_LICENSES.md).

Files mirror the upstream ``models/`` layout; everything outside the vendor tree consumes only the
symbols re-exported here.

References
----------
.. [1] McCabe et al., "Multiple Physics Pretraining for Physical Surrogate Models", 2023,
   arXiv:2310.02994.
.. [2] https://github.com/PolymathicAI/multiple_physics_pretraining, ``models/`` @ ``e751fc25``.
"""

from ml.models.avit.vendor.avit import AViT
from ml.models.avit.vendor.mixed_modules import build_spacetime_block

__all__ = ["AViT", "build_spacetime_block"]
