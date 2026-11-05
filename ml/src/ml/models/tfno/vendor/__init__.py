"""Minimal file set behind :class:`TFNO`, the tensorized FNO (vendored subtree).

Vendored from neuraloperator 2.0.0; local changes are marked ``# vendored:``.

Notes
-----
License: MIT (see THIRD_PARTY_LICENSES.md).

The factorized-tensor machinery is the external ``tensorly`` + ``tensorly-torch`` dependency. Files
mirror the upstream ``neuralop/`` layout; everything outside the vendor tree consumes only the
models re-exported here.

References
----------
.. [1] Kossaifi et al., "Multi-Grid Tensorized Fourier Neural Operator for High-Resolution PDEs",
   2023, arXiv:2310.00120.
.. [2] https://github.com/neuraloperator/neuraloperator, ``neuralop/`` @ ``b307030d``.
"""

from ml.models.tfno.vendor.models.fno import FNO, TFNO

__all__ = ["FNO", "TFNO"]
