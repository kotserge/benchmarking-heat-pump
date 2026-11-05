"""Shared figure style and presentation order for the analysis scripts.

Provides the neutral surface/ink palette and the mako ramp (pinned as anchor hexes,
so this module needs only matplotlib). Colors are assigned per *model* and per
figure: a figure's models spread evenly over the whole ramp, so a subset still uses
full contrast; the same model may get different hues in different figures, so the
legend names it.

References
----------
.. [1] icon-augmented (sibling repository), analysis/scripts/_style.py
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex

# Presentation order _______

# Campaign models in matrix order; figures iterate this, so legends share it.
MODEL_ORDER = ["tfno", "convnext", "ffno", "cno", "scot", "dpot", "avit"]

# Step columns in benchmark order, with display names.
STEP_LABELS = {
    "pdebench_swe_campaign": "SWE",
    "step1": "Step 1",
    "step2": "Step 2",
    "step3": "Step 3",
    "pdebench_darcy": "Darcy",
}
DEFAULT_STEPS = ["pdebench_swe_campaign", "step1", "step2", "step3"]

# Metric keys in drawing order -> short figure labels; all are lower-is-better errors.
METRIC_LABELS = {
    "MAE (normed) [-]": "MAE",
    "MAPE (normed) [%]": "MAPE",
    "MSE (normed) [-]": "MSE",
    "RMSE (normed) [-]": "RMSE",
    "Max Error (normed) [-]": "Max Error",
    "PAT 0.1degC (unnormed) [%]": "PAT 0.1 degC",
    "PAT 1.0degC (unnormed) [%]": "PAT 1.0 degC",
    "MaskedMAE (unnormed) [degC]": "MaskedMAE",
    "Shape mismatch (unnormed) [-]": "Shape mismatch",
    "nRMSE [-]": "nRMSE",
    "MSE (unnormed) [degC^2]": "MSE (degC)",
    "MAE (unnormed) [degC]": "MAE (degC)",
    "Max Error (unnormed) [degC]": "Max Error (degC)",
    "RMSE (unnormed) [degC]": "RMSE (degC)",
}

# Physical-unit twins of the normalized keys: in the CSV, excluded from the overview.
UNNORMED_KEYS = frozenset(key for key in METRIC_LABELS if "(unnormed)" in key)

# Neutrals and the ramp _______

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
SPINE = "#d6d5d1"
GRID = "#e6e5e2"

# Seaborn's `mako`, pinned as anchors and re-interpolated (matplotlib-only).
MAKO_ANCHORS = (
    "#0b0405",
    "#1c101c",
    "#2b1c35",
    "#37284f",
    "#3e356b",
    "#414387",
    "#3b5698",
    "#36699f",
    "#357ba3",
    "#348da7",
    "#359fab",
    "#3cb1ad",
    "#4bc2ad",
    "#6ad2ad",
    "#99ddb6",
    "#c0e9cc",
    "#def5e5",
)
MODEL_RAMP = LinearSegmentedColormap.from_list("mako", MAKO_ANCHORS)

# The pale end is clipped: mako's mint would wash out on the near-white surface.
MODEL_RAMP_RANGE = (0.10, 0.85)


def model_colors(models: Sequence[str]) -> dict[str, str]:
    """Assign colors to exactly the models one figure draws, spread evenly over the ramp.

    Models are sorted into ``MODEL_ORDER`` first, so the ramp encodes the matrix
    order regardless of the input order.

    Parameters
    ----------
    models
        Model names; each must be in ``MODEL_ORDER``.

    Returns
    -------
    dict[str, str]
        Model name -> hex color.

    Raises
    ------
    ValueError
        If ``models`` is empty or contains an unknown name.
    """
    if not models:
        raise ValueError("model_colors() needs at least one model")
    unknown = [m for m in models if m not in MODEL_ORDER]
    if unknown:
        raise ValueError(f"unknown model(s) {unknown}; expected members of {MODEL_ORDER}")

    present = [m for m in MODEL_ORDER if m in set(models)]

    # A lone model has no spread to show; it takes the dark end, not a mid tint.
    low, high = MODEL_RAMP_RANGE
    positions = np.linspace(low, high, len(present)) if len(present) > 1 else np.array([low])
    return {
        model: to_hex(MODEL_RAMP(position))
        for model, position in zip(present, positions, strict=True)
    }
