# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "matplotlib", "numpy"]
# ///
"""Per-problem bar charts: one figure per step, one panel per metric, bar = model.

The absolute-value companion to ``plot_metric_heatmap.py``'s ranked overview:
each step's figure shows its own metric set (the official heat-pump keys, the
PDEBench keys for SWE) on per-panel log axes, since the field spans decades on
most keys. Bars from a capped, unfinished run are hatched, with the epoch counts
in the footnote; a model never scored on the step is named there too.

Reads ``analysis/results/metrics.csv`` (run ``collect_metrics.py`` first);
writes ``analysis/figures/bars_<step>_<split>.png``, one file per problem.

    uv run analysis/scripts/plot_metric_bars.py                 # every step, test split
    uv run analysis/scripts/plot_metric_bars.py --split val
    uv run analysis/scripts/plot_metric_bars.py --steps step1
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _style import (
    DEFAULT_STEPS,
    GRID,
    INK,
    INK_MUTED,
    METRIC_LABELS,
    MODEL_ORDER,
    SPINE,
    STEP_LABELS,
    SURFACE,
    UNNORMED_KEYS,
    model_colors,
)
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[2]

MAX_PANEL_COLUMNS = 4


def _panel(
    ax: matplotlib.axes.Axes,
    models: list[str],
    values: list[float],
    colors: dict[str, str],
    capped: set[str],
    title: str,
) -> None:
    """Draw one metric panel on ``ax``: a bar per model, hatched when its run was capped."""
    # One bar per scored model
    for position, (model, value) in enumerate(zip(models, values, strict=True)):
        if math.isnan(value):
            continue
        ax.bar(
            position,
            value,
            width=0.72,
            color=colors[model],
            edgecolor="white" if model in capped else SURFACE,
            linewidth=0.8,
            hatch="///" if model in capped else None,
        )

    # Errors span decades across the field; log unless a zero forbids it.
    finite = [v for v in values if not math.isnan(v)]
    if finite and min(finite) > 0:
        ax.set_yscale("log")

    # Title and model tick labels
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_xticks(range(len(models)), models, fontsize=8, rotation=35, ha="right")

    # Muted grid, ticks and spines
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(SPINE)


def plot_step(frame: pd.DataFrame, step: str, split: str, out_dir: Path) -> Path | None:
    """Draw one step's bar figure and save it under ``out_dir``.

    Parameters
    ----------
    frame
        The collected metrics table.
    step
        Step to draw.
    split
        ``"test"`` or ``"val"``; selects the ``<split>/<metric>`` columns.
    out_dir
        Output directory; must exist.

    Returns
    -------
    Path | None
        The written ``bars_<step>_<split>.png``, or ``None`` when the step has no
        scored rows or no populated metric.
    """
    # Select the step's rows and color its models
    rows = frame[frame["step"] == step]
    if rows.empty:
        return None
    models = [m for m in MODEL_ORDER if m in set(rows["model"])]
    colors = model_colors(models)

    # The step's own metric set: the populated split columns, minus the physical-unit twins
    metrics = [
        key
        for key in METRIC_LABELS
        if key not in UNNORMED_KEYS
        and f"{split}/{key}" in rows.columns
        and rows[f"{split}/{key}"].notna().any()
    ]
    if not metrics:
        return None

    # Footnote: capped runs with their epoch counts, and models not scored on this step
    by_model = {m: rows[rows["model"] == m].iloc[0] for m in models}
    capped = {m for m in models if by_model[m]["state"] != "finished"}
    notes = ["all metrics are errors (lower is better)"]
    if capped:
        notes.append(
            "hatched = capped run: "
            + ", ".join(f"{m} at {int(by_model[m]['epochs_completed'])} ep" for m in sorted(capped))
        )
    missing = [m for m in MODEL_ORDER if m in set(frame["model"]) and m not in models]
    if missing:
        notes.append("not scored on this step: " + ", ".join(missing))

    # Lay out a grid of at most MAX_PANEL_COLUMNS columns
    n_cols = min(MAX_PANEL_COLUMNS, len(metrics))
    n_rows = math.ceil(len(metrics) / n_cols)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(2.6 * n_cols, 2.3 * n_rows + 0.9),
        constrained_layout=True,
    )
    fig.patch.set_facecolor(SURFACE)
    flat_axes = np.atleast_1d(axes).ravel()

    # One panel per metric; unused grid cells are hidden
    for ax, key in zip(flat_axes, metrics, strict=False):
        values = [float(by_model[m].get(f"{split}/{key}", np.nan)) for m in models]
        _panel(ax, models, values, colors, capped, f"{METRIC_LABELS[key]}  (log)")
    for ax in flat_axes[len(metrics) :]:
        ax.set_visible(False)

    # Title at the top left, legend at the top right, notes in the footnote line
    handles = [Patch(facecolor=colors[m], label=m) for m in models]
    if capped:
        handles.append(Patch(facecolor="white", edgecolor="0.35", hatch="///", label="capped"))
    fig.legend(
        handles=handles, loc="outside upper right", ncol=len(handles), frameon=False, fontsize=8
    )
    fig.suptitle(
        f"{STEP_LABELS.get(step, step)} — steady, seed 0, {split} split",
        fontsize=10,
        color=INK,
        x=0.01,
        ha="left",
        va="top",
    )
    fig.supxlabel(";  ".join(notes), fontsize=7, color=INK_MUTED)

    # Save under the step's display name
    file_step = STEP_LABELS.get(step, step).lower().replace(" ", "")
    out_path = out_dir / f"bars_{file_step}_{split}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    """Parse the CLI and write one bar figure per requested step.

    Raises
    ------
    SystemExit
        If no step yields a figure.
    """
    # Parse the command line
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--csv", default="analysis/results/metrics.csv")
    parser.add_argument("--steps", nargs="*", default=None, help="step names, in order")
    parser.add_argument("--out-dir", default="analysis/figures")
    args = parser.parse_args()

    # Load the steady runs and resolve the steps to draw
    frame = pd.read_csv(REPO_ROOT / args.csv)
    frame = frame[frame["paradigm"] == "steady"]
    steps = args.steps or [s for s in DEFAULT_STEPS if s in set(frame["step"])]
    out_dir = REPO_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Draw every step that has data
    written = [path for step in steps if (path := plot_step(frame, step, args.split, out_dir))]
    if not written:
        raise SystemExit("nothing to draw — is the CSV empty or over-filtered?")
    for path in written:
        print(f"-> {path}")


if __name__ == "__main__":
    main()
