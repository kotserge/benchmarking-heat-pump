# analysis

Standalone PEP 723 scripts that turn the evaluated runs under `ml/runs/` into
`analysis/results/metrics.csv` and the figures in `analysis/figures/`. The CSV is the only
interface between `collect_metrics.py` and the plot scripts.

## Installation

Only [uv](https://docs.astral.sh/uv/); each script declares its own dependencies.

## Usage

Run from the repository root:

```bash
uv run analysis/scripts/collect_metrics.py           # ml/runs/ -> results/metrics.csv
uv run analysis/scripts/plot_metric_heatmap.py       # -> figures/heatmap_test.png
uv run analysis/scripts/plot_metric_bars.py          # -> figures/bars_<step>_test.png
```

Every flag and what the figures show: `docs/runbook.md`. Run identity: `docs/conventions.md`.

## Structure

```
analysis/
  scripts/
    collect_metrics.py       # ml/runs/ -> results/metrics.csv, one row per evaluated run
    plot_metric_heatmap.py   # ranked per-model heatmap over the steps
    plot_metric_bars.py      # absolute-value bars per step and metric
    _style.py                # shared figure style and ordering
  results/metrics.csv        # identity, epochs, parameter count, val/ and test/ metric blocks
  figures/                   # heatmap_<split>.png, bars_<step>_<split>.png
```
