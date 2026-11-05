# /// script
# requires-python = ">=3.12"
# dependencies = ["pandas", "pyyaml"]
# ///
"""Collect every scored run into one flat CSV, the results table.

Walks ``ml/runs/<step>/<model>/<paradigm>/seed<k>/`` and joins each run's
``eval/<step>_metrics.yaml`` (complexity, the official keys per split, and the
``_provenance`` block with identity and the pooled/exclusion diagnostics) with its
``status.yaml`` (state, epochs trained). One row per scored run; the result is
``analysis/results/metrics.csv``, a single self-contained file.

    uv run analysis/scripts/collect_metrics.py
    uv run analysis/scripts/collect_metrics.py --runs-root ml/runs_probe --out /tmp/probe.csv

Debug models are excluded (they are outside the benchmark's budget check);
``--include-debug`` keeps them. Unscored runs do not appear.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

# Presentation order: benchmark steps, then validation problems; models in matrix order.
STEP_ORDER = ["step1", "step2", "step3", "pdebench_swe_campaign", "pdebench_swe", "pdebench_darcy"]
MODEL_ORDER = ["tfno", "convnext", "ffno", "cno", "scot", "dpot", "avit"]

# Metric column order: the reference eval's reporting order, then nRMSE (PDEBench only).
METRIC_ORDER = [
    "MSE (normed) [-]",
    "MSE (unnormed) [degC^2]",
    "MAE (normed) [-]",
    "MAE (unnormed) [degC]",
    "Max Error (normed) [-]",
    "Max Error (unnormed) [degC]",
    "MAPE (normed) [%]",
    "PAT 0.1degC (unnormed) [%]",
    "PAT 1.0degC (unnormed) [%]",
    "MaskedMAE (unnormed) [degC]",
    "Shape mismatch (unnormed) [-]",
    "RMSE (normed) [-]",
    "RMSE (unnormed) [degC]",
    "nRMSE [-]",
]

IDENTITY_COLUMNS = [
    "step",
    "model",
    "paradigm",
    "seed",
    "checkpoint",
    "state",
    "epochs_completed",
    "n_params",
    "model_size_MB",
    "label_range",
    "created",
]

SPLITS = ("val", "test")

# Results file the eval writes, named after the step; older evals wrote the legacy name.
RESULTS_GLOB = "*_metrics.yaml"
LEGACY_RESULTS_NAME = "metrics.yaml"


def _order_key(value: str, order: list[str]) -> tuple[int, str]:
    """Return a sort key: position in ``order`` when listed, alphabetical tail otherwise."""
    return (order.index(value), value) if value in order else (len(order), value)


def results_file(run_dir: Path) -> Path | None:
    """Return the run's results yaml, or ``None`` when it was never scored.

    Parameters
    ----------
    run_dir
        A ``ml/runs/<step>/<model>/<paradigm>/seed<k>/`` directory.

    Returns
    -------
    Path | None
        The first ``eval/*_metrics.yaml``, else ``eval/metrics.yaml`` if present.
    """
    eval_dir = run_dir / "eval"
    scored = sorted(
        path for path in eval_dir.glob(RESULTS_GLOB) if path.name != LEGACY_RESULTS_NAME
    )
    if scored:
        return scored[0]
    legacy = eval_dir / LEGACY_RESULTS_NAME
    return legacy if legacy.exists() else None


def collect_run(run_dir: Path) -> dict[str, Any] | None:
    """Build one CSV row from a run directory.

    Parameters
    ----------
    run_dir
        A ``ml/runs/<step>/<model>/<paradigm>/seed<k>/`` directory.

    Returns
    -------
    dict[str, Any] | None
        Identity columns, ``state``/``epochs_completed`` from ``status.yaml`` when
        present, and ``<split>/<metric>`` columns; ``None`` when the run was never
        scored.
    """
    metrics_path = results_file(run_dir)
    if metrics_path is None:
        return None
    results: dict[str, Any] = yaml.safe_load(metrics_path.read_text())

    # Identity from the `_provenance` block; top-level keys (older files) take precedence.
    provenance: dict[str, Any] = results.get("_provenance") or {}
    row: dict[str, Any] = {key: results.get(key, provenance.get(key)) for key in IDENTITY_COLUMNS}

    # Training state and epoch count come from status.yaml when it exists.
    status_path = run_dir / "status.yaml"
    if status_path.exists():
        status: dict[str, Any] = yaml.safe_load(status_path.read_text())
        row["state"] = status.get("state")
        row["epochs_completed"] = status.get("epochs_completed")

    # Per split: the official keys, the pooled metrics, and the empty-mask exclusion counts.
    diagnostics: dict[str, Any] = provenance.get("diagnostics") or results.get("diagnostics") or {}
    for split in SPLITS:
        for key, value in (results.get(split) or {}).items():
            row[f"{split}/{key}"] = value
        split_diag: dict[str, Any] = diagnostics.get(split) or {}
        for key, value in (split_diag.get("pooled") or {}).items():
            row[f"{split}/{key}"] = value
        for key, count in (split_diag.get("n_excluded_empty_mask") or {}).items():
            row[f"{split}/n_excluded {key}"] = count

    return row


def _metric_columns(frame: pd.DataFrame, split: str) -> list[str]:
    """Return the split's columns in ``METRIC_ORDER``, unknown keys in seen order after."""
    prefix = f"{split}/"
    seen = [column[len(prefix) :] for column in frame.columns if column.startswith(prefix)]
    ordered = [key for key in METRIC_ORDER if key in seen]
    ordered += [key for key in seen if key not in ordered]
    return [prefix + key for key in ordered]


def main() -> None:
    """Parse the CLI, collect all scored runs, and write the CSV.

    Raises
    ------
    SystemExit
        If the run tree is missing or holds no scored runs.
    """
    # Parse the command line
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", default="ml/runs", help="run tree, repo-root relative")
    parser.add_argument("--out", default="analysis/results/metrics.csv")
    parser.add_argument("--include-debug", action="store_true", help="keep debug_* models")
    args = parser.parse_args()

    # Check the run tree exists
    runs_root = REPO_ROOT / args.runs_root
    if not runs_root.is_dir():
        raise SystemExit(f"no run tree at {runs_root}; copy the cluster runs here first")

    # One row per scored run, debug models filtered by default.
    rows = []
    for run_dir in sorted(runs_root.glob("*/*/*/seed*")):
        if not args.include_debug and run_dir.parts[-3].startswith("debug"):
            continue
        row = collect_run(run_dir)
        if row is not None:
            rows.append(row)
    if not rows:
        raise SystemExit(
            f"no scored runs under {runs_root} (eval/*_metrics.yaml missing everywhere)"
        )

    # Order rows by step/model/paradigm/seed and columns by identity then metrics
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(
        by=["step", "model", "paradigm", "seed"],
        key=lambda column: column.map(
            lambda value: (
                _order_key(str(value), STEP_ORDER)
                if column.name == "step"
                else _order_key(str(value), MODEL_ORDER)
                if column.name == "model"
                else (0, str(value))
            )
        ),
    )
    columns = [column for column in IDENTITY_COLUMNS if column in frame.columns]
    for split in SPLITS:
        columns += _metric_columns(frame, split)
    frame = frame[columns]

    # Write the CSV and list the runs that did not finish
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    print(f"{len(frame)} scored runs -> {out_path}")
    capped = frame[frame["state"] != "finished"]
    if not capped.empty:
        print("capped (state != finished) — report epochs alongside their numbers:")
        for _, row in capped.iterrows():
            run = f"{row['step']}/{row['model']}/{row['paradigm']}"
            print(f"  {run}: {row['epochs_completed']} epochs, {row['state']}")


if __name__ == "__main__":
    main()
