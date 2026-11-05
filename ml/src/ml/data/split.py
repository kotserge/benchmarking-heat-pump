"""Seeded by-trajectory train/validation split.

Whole simulations go to exactly one side, so no window or sample of a validation
trajectory appears in training. The split is a seeded permutation: a given
(seed, fraction) reproduces it exactly, and both paradigm views share it for a step.
"""

from __future__ import annotations

import numpy as np

# Fewest trajectories that leave at least one on each side.
MIN_TRAJECTORIES = 2


def trajectory_split(
    n_trajectories: int, *, seed: int, val_fraction: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """Split trajectory indices into disjoint, exhaustive, sorted (train, val) sets.

    Parameters
    ----------
    n_trajectories
        Number of trajectories; must be at least :data:`MIN_TRAJECTORIES`.
    seed
        Seed of the permutation.
    val_fraction
        Fraction in (0, 1) assigned to validation, rounded and clamped so each side
        gets at least one trajectory.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Sorted train and validation indices.

    Raises
    ------
    ValueError
        If ``n_trajectories`` is too small or ``val_fraction`` is outside (0, 1).
    """
    if n_trajectories < MIN_TRAJECTORIES:
        raise ValueError(
            f"need at least {MIN_TRAJECTORIES} trajectories to split, got {n_trajectories}"
        )
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    # At least one trajectory on each side, whatever the rounding says
    n_val = min(max(1, round(n_trajectories * val_fraction)), n_trajectories - 1)

    # Permute with the seed; the leading n_val indices go to validation
    permutation = np.random.default_rng(seed).permutation(n_trajectories)
    val = np.sort(permutation[:n_val])
    train = np.sort(permutation[n_val:])
    return train, val
