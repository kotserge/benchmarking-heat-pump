"""`FNOFactorized2DBlock`, the factorized Fourier neural operator (vendored subtree).

Vendored from fourierflow; local changes are marked ``# vendored:``.

Notes
-----
License: MIT (see THIRD_PARTY_LICENSES.md).

Files mirror the upstream ``fourierflow/modules/`` layout; everything outside the vendor tree
consumes only the model re-exported here.

References
----------
.. [1] Tran et al., "Factorised Fourier Neural Operators", ICLR 2023, arXiv:2111.13802.
.. [2] https://github.com/alasdairtran/fourierflow, ``fourierflow/modules/`` @ ``82d1689e``.
"""

from ml.models.ffno.vendor.factorized_fno.grid_2d import FNOFactorized2DBlock

__all__ = ["FNOFactorized2DBlock"]
