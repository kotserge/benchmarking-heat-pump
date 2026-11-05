"""`CNO2d`, the authors' "vanilla CNO" (vendored subtree).

Vendored from ConvolutionalNeuralOperator; local changes are marked ``# vendored:``.

Notes
-----
License: MIT (see THIRD_PARTY_LICENSES.md).

Only the ``CNO2d_simplified`` variant is vendored, without the classic variant's NVIDIA-licensed
CUDA kernel; everything outside the vendor tree consumes only the model re-exported here.

References
----------
.. [1] Raonic et al., "Convolutional Neural Operators for robust and accurate learning of PDEs",
   NeurIPS 2023, arXiv:2302.01178.
.. [2] https://github.com/camlab-ethz/ConvolutionalNeuralOperator, ``CNO2d_simplified/`` @
   ``6e765198``.
"""

from ml.models.cno.vendor.cno2d import CNO2d

__all__ = ["CNO2d"]
