"""Scaling-factor validation helper for the FNO layers.

Vendored from neuraloperator 2.0.0; local changes are marked ``# vendored:``.

Notes
-----
License: MIT (see THIRD_PARTY_LICENSES.md).

Local change: trimmed to ``validate_scaling_factor``, the only symbol the subtree uses.

References
----------
.. [1] Kossaifi et al., "Multi-Grid Tensorized Fourier Neural Operator for High-Resolution PDEs",
   2023, arXiv:2310.00120.
.. [2] https://github.com/neuraloperator/neuraloperator, ``neuralop/utils.py`` @
   ``b307030d9b7ee530823d6a05bddb8238ba22a743``.
"""

Number = int | float


def validate_scaling_factor(
    scaling_factor: None | Number | list[Number] | list[list[Number]],
    n_dim: int,
    n_layers: int | None = None,
) -> None | list[float] | list[list[float]]:
    """
    Parameters
    ----------
    scaling_factor : None OR float OR list[float] Or list[list[float]]
    n_dim : int
    n_layers : int or None; defaults to None
        If None, return a single list (rather than a list of lists)
        with `factor` repeated `dim` times.
    """
    if scaling_factor is None:
        return None
    if isinstance(scaling_factor, (float, int)):
        if n_layers is None:
            return [float(scaling_factor)] * n_dim

        return [[float(scaling_factor)] * n_dim] * n_layers

    if (
        isinstance(scaling_factor, list)
        and len(scaling_factor) > 0
        and all(isinstance(s, (float, int)) for s in scaling_factor)
    ):
        if n_layers is None and len(scaling_factor) == n_dim:
            # this is a dim-wise scaling
            return [float(s) for s in scaling_factor]
        return [[float(s)] * n_dim for s in scaling_factor]

    if (
        isinstance(scaling_factor, list)
        and len(scaling_factor) > 0
        and all(isinstance(s, (list)) for s in scaling_factor)
    ):
        s_sub_pass = True
        for s in scaling_factor:
            if all(isinstance(s_sub, (int, float)) for s_sub in s):
                pass
            else:
                s_sub_pass = False
            if s_sub_pass:
                return scaling_factor

    return None
