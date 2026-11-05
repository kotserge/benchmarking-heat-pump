# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "matplotlib", "numpy"]
# ///
"""Per-model metric heatmap over the benchmark steps.

One panel per model; rows are the metrics (the official heat-pump keys, the SWE
validation problem's nRMSE, and the two size rows), columns the steps. Color is
the value normalized per (step, metric) across the models: 1 = best of the
field, 0 = worst; every metric here is lower-is-better, size rows included. A
blank cell means that metric is not defined for that step's metric set (SWE
scores nRMSE, the heat-pump steps the official plume keys), or the cell was never
scored. Cells from a capped, unfinished run are hatched, with the epoch count in
the footnote.

Reads ``analysis/results/metrics.csv`` (run ``collect_metrics.py`` first).

    uv run analysis/scripts/plot_metric_heatmap.py                  # test split
    uv run analysis/scripts/plot_metric_heatmap.py --split val
    uv run analysis/scripts/plot_metric_heatmap.py --steps step1 step2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from _style import DEFAULT_STEPS, METRIC_LABELS, MODEL_ORDER, STEP_LABELS, UNNORMED_KEYS

REPO_ROOT = Path(__file__).resolve().parents[2]

# Row order of every panel: the metric set minus the physical-unit twins, plus two size rows.
METRIC_ROWS = [
    ("nRMSE (SWE)" if key == "nRMSE [-]" else label, key)
    for key, label in METRIC_LABELS.items()
    if key not in UNNORMED_KEYS
] + [("model_size_MB", "model_size_MB"), ("n_params", "n_params")]


def _value_column(key: str, split: str) -> str:
    """Return the CSV column of ``key``: size keys are per run, metric keys per split."""
    return key if key in ("model_size_MB", "n_params") else f"{split}/{key}"


def _normalized(frame: pd.DataFrame, steps: list[str], models: list[str], split: str) -> np.ndarray:
    """Compute ``values[model, metric, step]`` in [0, 1], 1 = best across models.

    Normalized per (step, metric) over the models, lower values scoring higher; a
    single model or all-equal values score 1.0. Absent values are NaN.
    """
    # Gather the raw values[model, metric, step]
    values = np.full((len(models), len(METRIC_ROWS), len(steps)), np.nan)
    for m, model in enumerate(models):
        for s, step in enumerate(steps):
            row = frame[(frame["model"] == model) & (frame["step"] == step)]
            if row.empty:
                continue
            for k, (_, key) in enumerate(METRIC_ROWS):
                column = _value_column(key, split)
                if column in row.columns:
                    values[m, k, s] = row.iloc[0][column]

    # Min-max normalize each (metric, step) across the models
    normalized = np.full_like(values, np.nan)
    for k in range(len(METRIC_ROWS)):
        for s in range(len(steps)):
            field = values[:, k, s]
            present = ~np.isnan(field)
            if not present.any():
                continue
            low, high = np.nanmin(field), np.nanmax(field)
            normalized[present, k, s] = (
                1.0 if high == low else 1.0 - (field[present] - low) / (high - low)
            )
    return normalized


def main() -> None:
    """Parse the CLI and write the heatmap figure.

    Raises
    ------
    SystemExit
        If no step or model is left to draw.
    """
    # Parse the command line
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--csv", default="analysis/results/metrics.csv")
    parser.add_argument("--steps", nargs="*", default=None, help="step names to show, in order")
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--out", default=None, help="default: analysis/figures/heatmap_<split>.png")
    args = parser.parse_args()

    # Load the steady runs
    frame = pd.read_csv(REPO_ROOT / args.csv)
    frame = frame[frame["paradigm"] == "steady"]

    # Fixed presentation order, restricted to what the CSV actually holds
    steps = args.steps or [s for s in DEFAULT_STEPS if s in set(frame["step"])]
    models = args.models or [m for m in MODEL_ORDER if m in set(frame["model"])]
    if not steps or not models:
        raise SystemExit("nothing to draw — is the CSV empty or over-filtered?")
    normalized = _normalized(frame, steps, models, args.split)

    # One panel per model on a shared color scale
    fig, axes = plt.subplots(
        len(models),
        1,
        figsize=(1.15 * len(steps) + 3.6, 0.24 * len(METRIC_ROWS) * len(models) + 1.2),
        sharex=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    capped_notes: list[str] = []

    # Draw each model's normalized grid with its metric labels
    for m, (model, ax) in enumerate(zip(models, axes, strict=True)):
        image = ax.imshow(
            normalized[m], cmap="RdBu", vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest"
        )
        image.cmap.set_bad("white")
        ax.set_yticks(range(len(METRIC_ROWS)), [label for label, _ in METRIC_ROWS], fontsize=7)
        ax.set_ylabel(model, fontsize=10, fontweight="bold", rotation=0, ha="right", va="center")
        ax.tick_params(length=0)

        # Hatch a capped run's column and carry its epoch count to the footnote
        for s, step in enumerate(steps):
            row = frame[(frame["model"] == model) & (frame["step"] == step)]
            if row.empty or row.iloc[0]["state"] == "finished":
                continue
            for k in range(len(METRIC_ROWS)):
                if np.isnan(normalized[m, k, s]):
                    continue  # a blank cell must stay blank, not hatched
                ax.add_patch(
                    plt.Rectangle(
                        (s - 0.5, k - 0.5),
                        1,
                        1,
                        fill=False,
                        hatch="///",
                        edgecolor="0.35",
                        linewidth=0,
                    )
                )
            capped_notes.append(
                f"{model} {STEP_LABELS.get(step, step)}: {int(row.iloc[0]['epochs_completed'])} ep"
            )

    # Axis labels, colorbar and footnote
    axes[-1].set_xticks(range(len(steps)), [STEP_LABELS.get(s, s) for s in steps], fontsize=9)
    colorbar = fig.colorbar(image, ax=axes, fraction=0.04, pad=0.02)
    colorbar.set_label(
        f"Relative performance on {args.split}, normalized per metric (1 = best, 0 = worst)",
        fontsize=8,
    )
    if capped_notes:
        fig.supxlabel(
            "hatched = capped run, not the recipe horizon: " + "; ".join(capped_notes), fontsize=7
        )

    # Save the figure
    out_path = REPO_ROOT / (args.out or f"analysis/figures/heatmap_{args.split}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
