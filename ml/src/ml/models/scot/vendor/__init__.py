"""`ScOT`, the scalable Operator Transformer behind Poseidon (vendored subtree).

Vendored from poseidon; local changes are marked ``# vendored:``.

Notes
-----
License: upstream ships no LICENSE file; see THIRD_PARTY_LICENSES.md.

Trained from scratch (the CC-BY-NC Poseidon weights are not used); the Swinv2 machinery comes from
the pinned ``transformers`` dependency. Everything outside the vendor tree consumes only the symbols
re-exported here.

References
----------
.. [1] Herde et al., "Poseidon: Efficient Foundation Models for PDEs", NeurIPS 2024,
   arXiv:2405.19101.
.. [2] https://github.com/camlab-ethz/poseidon, ``scOT/model.py`` @
   ``b8fa28f59bd7f7673323f28d11a12c6f3a215c61``.
"""

from ml.models.scot.vendor.model import ScOT, ScOTConfig

__all__ = ["ScOT", "ScOTConfig"]
