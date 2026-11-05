"""Relative data losses for canonical model recipes.

Torch ships no relative-norm losses. This module carries the neuraloperator
implementations and exposes registry-ready configurations (:class:`RelativeL2Loss`,
:class:`RelativeL1Loss`, :class:`RelativeH1Loss`, :class:`NormalizedMSELoss`) for
``_base.LOSSES`` — 2-D fields, batch/channel-mean reduction, and (for H1)
non-periodic finite differences on both axes, since the aquifer domain is not
periodic.

``LpLoss``, ``H1Loss`` and ``FiniteDiff`` (trimmed to the 2-D first-order path) are
vendored from neuraloperator; local changes are marked ``# vendored:``.

Notes
-----
License: MIT (see THIRD_PARTY_LICENSES.md).

References
----------
.. [1] https://github.com/neuraloperator/neuraloperator, ``neuralop/losses/data_losses.py``
   and ``neuralop/losses/differentiation.py`` @ ``b307030d9b7ee530823d6a05bddb8238ba22a743``.
"""

from __future__ import annotations

import math
import warnings

import torch
from torch import nn

# The only spatial dimensionality the trimmed FiniteDiff/H1Loss support.
SUPPORTED_DIM = 2

# FiniteDiff (vendored) _______


class FiniteDiff:
    """Finite differences on a regular 2-D grid.

    Interior points use second-order central differences; non-periodic boundaries
    use third-order one-sided differences; periodic axes wrap via ``torch.roll``.

    Notes
    -----
    vendored: trimmed to the 2-D first-order path; other dims and orders raise ``ValueError``.
    """

    def __init__(
        self,
        dim: int,
        h: float | tuple[float, ...] | list[float] = 1.0,
        *,
        periodic_in_x: bool = True,
        periodic_in_y: bool = True,
    ):
        if dim != SUPPORTED_DIM:  # vendored: trimmed (upstream: 1, 2, or 3)
            raise ValueError(f"only dim={SUPPORTED_DIM} is supported, got {dim}")

        self.dim = dim

        # Set up grid spacing
        if isinstance(h, (int, float)):
            # Create tuple of length dim with repeated h value
            self.h = tuple(h for _ in range(dim))
        else:
            # h is already a tuple/list
            if len(h) != dim:
                raise ValueError(f"For {dim}D, h must be a float or a tuple of length {dim}")
            self.h = tuple(h)  # Convert to tuple

        # Set up periodic conditions
        self.periodic_in_x = periodic_in_x
        self.periodic_in_y = periodic_in_y

    def dx(self, u, order=1):
        """Compute derivative with respect to x."""
        if order != 1:  # vendored: trimmed (upstream also implements order=2)
            raise ValueError("only first-order derivatives are supported")
        return self._dx_1st_2d(u)

    def dy(self, u, order=1):
        """Compute derivative with respect to y."""
        if order != 1:  # vendored: trimmed (upstream also implements order=2)
            raise ValueError("only first-order derivatives are supported")
        return self._dy_1st_2d(u)

    def _dx_1st_2d(self, u):
        """First order derivative with respect to x (2D)."""
        if self.periodic_in_x:
            # Periodic: wrap via torch.roll, central difference (f_{i+1,j} - f_{i-1,j})/(2h_x)
            dx = (torch.roll(u, -1, dims=-2) - torch.roll(u, 1, dims=-2)) / (2.0 * self.h[0])

        else:
            # Non-periodic case: handle boundaries separately
            dx = torch.zeros_like(u)

            # Interior points, 2nd-order central: (f_{i+1,j} - f_{i-1,j})/(2h_x)
            dx[..., 1:-1, :] = (u[..., 2:, :] - u[..., :-2, :]) / (2.0 * self.h[0])

            # Left boundary, 3rd-order forward: (-11f_{0} + 18f_{1} - 9f_{2} + 2f_{3})/(6h_x)
            dx[..., 0, :] = (
                -11 * u[..., 0, :] + 18 * u[..., 1, :] - 9 * u[..., 2, :] + 2 * u[..., 3, :]
            ) / (6.0 * self.h[0])

            # Right boundary, 3rd-order backward: (-2f_{n-4}+9f_{n-3}-18f_{n-2}+11f_{n-1})/(6h_x)
            dx[..., -1, :] = (
                -2 * u[..., -4, :] + 9 * u[..., -3, :] - 18 * u[..., -2, :] + 11 * u[..., -1, :]
            ) / (6.0 * self.h[0])

        return dx

    def _dy_1st_2d(self, u):
        """First order derivative with respect to y (2D)."""
        if self.periodic_in_y:
            # Periodic: wrap via torch.roll, central difference (f_{i,j+1} - f_{i,j-1})/(2h_y)
            dy = (torch.roll(u, -1, dims=-1) - torch.roll(u, 1, dims=-1)) / (2.0 * self.h[1])

        else:
            # Non-periodic case: handle boundaries separately
            dy = torch.zeros_like(u)

            # Interior points, 2nd-order central: (f_{i,j+1} - f_{i,j-1})/(2h_y)
            dy[..., :, 1:-1] = (u[..., :, 2:] - u[..., :, :-2]) / (2.0 * self.h[1])

            # Bottom boundary, 3rd-order forward: (-11f_{0} + 18f_{1} - 9f_{2} + 2f_{3})/(6h_y)
            dy[..., :, 0] = (
                -11 * u[..., :, 0] + 18 * u[..., :, 1] - 9 * u[..., :, 2] + 2 * u[..., :, 3]
            ) / (6.0 * self.h[1])

            # Top boundary, 3rd-order backward: (-2f_{n-4}+9f_{n-3}-18f_{n-2}+11f_{n-1})/(6h_y)
            dy[..., :, -1] = (
                -2 * u[..., :, -4] + 9 * u[..., :, -3] - 18 * u[..., :, -2] + 11 * u[..., :, -1]
            ) / (6.0 * self.h[1])

        return dy


# LpLoss (vendored) _______


class LpLoss:
    """LpLoss provides the Lp norm between two discretized d-dimensional functions.

    Note that LpLoss always averages over the spatial dimensions.

    Parameters
    ----------
    d : int, optional
        dimension of data on which to compute, by default 1
    p : int, optional
        order of L-norm, by default 2
    measure : float or list, optional
        measure of the domain, by default 1.0
        either single scalar for each dim, or one per dim
    reduction : str, optional
        whether to reduce across the batch and channel dimensions
        by summing ('sum') or averaging ('mean')
    eps : float, optional
        small number added to the denominator for numerical stability when using
        the relative loss
    """

    def __init__(
        self,
        d: int = 1,
        p: int = 2,
        measure: float | list[float] = 1.0,
        reduction: str = "sum",
        eps: float = 1e-8,
    ):
        super().__init__()

        self.d = d
        self.p = p
        self.eps = eps

        allowed_reductions = ["sum", "mean"]
        assert reduction in allowed_reductions, (
            f"error: expected `reduction` to be one of {allowed_reductions}, got {reduction}"
        )
        self.reduction = reduction

        # vendored: also accept int (upstream keeps an int scalar and crashes uniform_quadrature)
        if isinstance(measure, (int, float)):
            self.measure = [float(measure)] * self.d
        else:
            self.measure = measure

    @property
    def name(self):
        """Loss name, ``L<p>_<d>Dloss``."""
        return f"L{self.p}_{self.d}Dloss"

    def uniform_quadrature(self, x):
        """Return quadrature weights ``measure / size`` per spatial dim of ``x``.

        The weights make the norm an average over the spatial dims.
        """
        quadrature = [0.0] * self.d
        for j in range(self.d, 0, -1):
            quadrature[-j] = self.measure[-j] / x.size(-j)

        return quadrature

    def reduce_all(self, x):
        """Reduce x across the batch according to `self.reduction`."""
        return torch.sum(x) if self.reduction == "sum" else torch.mean(x)

    def abs(self, x, y, quadrature=None, *, take_root=True):
        """Absolute Lp-norm (quadrature: scalar or one weight per dimension)."""
        # Assume uniform mesh
        if quadrature is None:
            quadrature = self.uniform_quadrature(x)
        else:
            if isinstance(quadrature, float):
                quadrature = [quadrature] * self.d

        diff_flat = torch.flatten(x, start_dim=-self.d) - torch.flatten(y, start_dim=-self.d)

        if self.p == 1:
            const = math.prod(quadrature)
            diff = const * torch.sum(torch.abs(diff_flat), dim=-1, keepdim=False)
        elif self.p % 2 == 0:  # Even power p: no need for abs() since x^p > 0
            const = math.prod(quadrature)
            diff = const * torch.sum(diff_flat**self.p, dim=-1, keepdim=False)
        else:
            const = math.prod(quadrature)
            diff = const * torch.sum(torch.abs(diff_flat) ** self.p, dim=-1, keepdim=False)

        if take_root and self.p != 1:
            diff = diff ** (1.0 / self.p)

        return self.reduce_all(diff).squeeze()

    def rel(self, x, y, *, take_root=True):
        """Relative LpLoss: computes ||x-y||/(||y|| + eps)."""
        diff_flat = torch.flatten(x, start_dim=-self.d) - torch.flatten(y, start_dim=-self.d)
        y_flat = torch.flatten(y, start_dim=-self.d)

        if self.p == 1:
            diff = torch.sum(torch.abs(diff_flat), dim=-1, keepdim=False)
            ynorm = torch.sum(torch.abs(y_flat), dim=-1, keepdim=False)
        elif self.p % 2 == 0:  # Even power p: no need for abs() since x^p > 0
            diff = torch.sum(diff_flat**self.p, dim=-1, keepdim=False)
            ynorm = torch.sum(y_flat**self.p, dim=-1, keepdim=False)
        else:
            diff = torch.sum(torch.abs(diff_flat) ** self.p, dim=-1, keepdim=False)
            ynorm = torch.sum(torch.abs(y_flat) ** self.p, dim=-1, keepdim=False)

        if take_root and self.p != 1:
            diff = (diff ** (1.0 / self.p)) / (ynorm ** (1.0 / self.p) + self.eps)
        else:
            diff = diff / (ynorm + self.eps)

        return self.reduce_all(diff).squeeze()

    def __call__(self, y_pred, y, **kwargs):
        """Return the relative Lp loss; extra keyword arguments are ignored with a warning."""
        if kwargs:
            warnings.warn(
                f"LpLoss.__call__() received unexpected keyword arguments: "
                f"{list(kwargs.keys())}. These arguments will be ignored.",
                UserWarning,
                stacklevel=2,
            )
        return self.rel(y_pred, y)


# H1Loss (vendored) _______


class H1Loss:
    """H1 Sobolev norm between two d-dimensional discretized functions.

    Parameters
    ----------
    d : int, optional
        dimension of input functions, by default 1
    measure : float or list, optional
        measure of the domain, by default 1.0
        either single scalar for each dim, or one per dim
    reduction : str, optional
        whether to reduce across the batch and channel dimension
        by summing ('sum') or averaging ('mean')
    eps : float, optional
        small number added to the denominator for numerical stability when using
        the relative loss
    periodic_in_x : bool, optional
        whether to use periodic boundary conditions in x-direction when computing
        finite differences (False: forward/backward differences at boundaries),
        by default True
    periodic_in_y : bool, optional
        same for the y-direction, by default True
    """

    # vendored: unused 3-D `periodic_in_z` parameter dropped with the 1-D/3-D branches
    def __init__(
        self,
        d: int = 1,
        measure: float | list[float] = 1.0,
        reduction: str = "sum",
        eps: float = 1e-8,
        *,
        periodic_in_x: bool = True,
        periodic_in_y: bool = True,
    ):
        super().__init__()

        assert d == SUPPORTED_DIM, f"only d={SUPPORTED_DIM} is supported, got {d}"

        self.d = d
        self.periodic_in_x = periodic_in_x
        self.periodic_in_y = periodic_in_y

        self.eps = eps

        allowed_reductions = ["sum", "mean"]
        assert reduction in allowed_reductions, (
            f"error: expected `reduction` to be one of {allowed_reductions}, got {reduction}"
        )
        self.reduction = reduction

        # vendored: also accept int (upstream keeps an int scalar and crashes uniform_quadrature)
        if isinstance(measure, (int, float)):
            self.measure = [float(measure)] * self.d
        else:
            self.measure = measure

    @property
    def name(self):
        """Loss name, ``H1_<d>DLoss``."""
        return f"H1_{self.d}DLoss"

    def compute_terms(self, x, y, quadrature):
        """Compute the finite-difference derivative terms of the H1 norm."""
        dict_x = {}
        dict_y = {}

        # vendored: only the 2-D branch of upstream's d in {1, 2, 3} is kept
        dict_x[0] = torch.flatten(x, start_dim=-2)
        dict_y[0] = torch.flatten(y, start_dim=-2)

        fd2d = FiniteDiff(
            dim=2,
            h=quadrature,
            periodic_in_x=self.periodic_in_x,
            periodic_in_y=self.periodic_in_y,
        )
        x_x, x_y = fd2d.dx(x), fd2d.dy(x)
        y_x, y_y = fd2d.dx(y), fd2d.dy(y)

        dict_x[1] = torch.flatten(x_x, start_dim=-2)
        dict_x[2] = torch.flatten(x_y, start_dim=-2)

        dict_y[1] = torch.flatten(y_x, start_dim=-2)
        dict_y[2] = torch.flatten(y_y, start_dim=-2)

        return dict_x, dict_y

    def uniform_quadrature(self, x):
        """Return quadrature weights ``measure / size`` per spatial dim of ``x``.

        The weights make the norm an average over the spatial dims.
        """
        quadrature = [0.0] * self.d
        for j in range(self.d, 0, -1):
            quadrature[-j] = self.measure[-j] / x.size(-j)

        return quadrature

    def reduce_all(self, x):
        """Reduce x across the batch according to `self.reduction`."""
        return torch.sum(x) if self.reduction == "sum" else torch.mean(x)

    def abs(self, x, y, quadrature=None, *, take_root=True):
        """Absolute H1 norm (quadrature: scalar or one weight per dimension)."""
        # Assume uniform mesh
        if quadrature is None:
            quadrature = self.uniform_quadrature(x)
        else:
            if isinstance(quadrature, float):
                quadrature = [quadrature] * self.d

        dict_x, dict_y = self.compute_terms(x, y, quadrature)

        const = math.prod(quadrature)
        diff = const * torch.sum((dict_x[0] - dict_y[0]) ** 2, dim=-1, keepdim=False)

        for j in range(1, self.d + 1):
            diff += const * torch.sum((dict_x[j] - dict_y[j]) ** 2, dim=-1, keepdim=False)

        if take_root:
            diff = diff**0.5

        return self.reduce_all(diff).squeeze()

    def rel(self, x, y, quadrature=None, *, take_root=True):
        """Relative H1 norm (quadrature: scalar or one weight per dimension)."""
        # Assume uniform mesh
        if quadrature is None:
            quadrature = self.uniform_quadrature(x)
        else:
            if isinstance(quadrature, float):
                quadrature = [quadrature] * self.d

        dict_x, dict_y = self.compute_terms(x, y, quadrature)

        diff = torch.sum((dict_x[0] - dict_y[0]) ** 2, dim=-1, keepdim=False)
        ynorm = torch.sum(dict_y[0] ** 2, dim=-1, keepdim=False)

        for j in range(1, self.d + 1):
            diff += torch.sum((dict_x[j] - dict_y[j]) ** 2, dim=-1, keepdim=False)
            ynorm += torch.sum(dict_y[j] ** 2, dim=-1, keepdim=False)

        diff = (diff**0.5) / (ynorm**0.5 + self.eps) if take_root else diff / (ynorm + self.eps)

        return self.reduce_all(diff).squeeze()

    def __call__(self, y_pred, y, quadrature=None, *, take_root=True, **kwargs):
        """Return the relative H1 loss; extra keyword arguments are ignored with a warning."""
        if kwargs:
            warnings.warn(
                f"H1Loss.__call__() received unexpected keyword arguments: "
                f"{list(kwargs.keys())}. These arguments will be ignored.",
                UserWarning,
                stacklevel=2,
            )
        return self.rel(y_pred, y, quadrature=quadrature)


# Registry losses _______


class RelativeL2Loss(nn.Module):
    """Relative L2 over the two spatial axes, mean-reduced over batch/channels.

    The FNO family's standard data loss (``LOSSES`` key ``l2rel``): per-sample
    ``||pred - target|| / ||target||`` on each (batch, channel) field.
    """

    def __init__(self) -> None:
        super().__init__()
        self._impl = LpLoss(d=2, p=2, reduction="mean")

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the scalar loss for ``(..., H, W)`` prediction and target."""
        return self._impl(prediction, target)


class NormalizedMSELoss(nn.Module):
    """Per-field MSE normalized by the target's mean square (``LOSSES`` key ``nmse``).

    AViT/MPP's published training loss (McCabe et al. 2023):
    ``mean((pred - target)^2) / (eps + mean(target^2))`` over each (sample, channel)
    field, then averaged. Their reported NRMSE is its square root;
    :class:`RelativeL2Loss` takes the per-field square root instead, which weights
    samples differently.
    """

    # Upstream's stabilizer value.
    EPS = 1e-7

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the scalar loss for ``(..., H, W)`` prediction and target."""
        spatial = (-2, -1)
        residual = ((prediction - target) ** 2).mean(dim=spatial)
        reference = (target**2).mean(dim=spatial)
        return (residual / (self.EPS + reference)).mean()


class RelativeL1Loss(nn.Module):
    """Relative L1 over the two spatial axes, mean-reduced over batch/channels.

    scOT's canonical training loss (``LOSSES`` key ``l1rel``): the Poseidon paper's
    eq. 70 normalized L1, applied per field.
    """

    def __init__(self) -> None:
        super().__init__()
        self._impl = LpLoss(d=2, p=1, reduction="mean")

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the scalar loss for ``(..., H, W)`` prediction and target."""
        return self._impl(prediction, target)


class RelativeH1Loss(nn.Module):
    """Relative H1 over the two spatial axes, mean-reduced over batch/channels.

    TFNO's canonical training loss (``LOSSES`` key ``h1``). Non-periodic finite
    differences on both axes: the aquifer domain has open flow boundaries.
    """

    def __init__(self) -> None:
        super().__init__()
        self._impl = H1Loss(d=2, reduction="mean", periodic_in_x=False, periodic_in_y=False)

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Return the scalar loss for ``(..., H, W)`` prediction and target."""
        return self._impl(prediction, target)
