# Conventions

## Artifacts

| Directory | Written by | Holds |
|-----------|------------|-------|
| `datasets/heat-pumps/raw/`, `datasets/pdebench/raw/` | `data-fetch`, `data-labels` | downloaded files, verified against `data/manifests/` (gitignored) |
| `datasets/<family>/` | `data-convert` | `<step>_train.h5`, `<step>_test.h5`, `<step>_test_labeled.h5` (gitignored) |
| `ml/runs/` | `ml-train`, `ml-eval` | one directory per run (gitignored) |
| `analysis/results/metrics.csv` | `analysis/scripts/collect_metrics.py` | one row per scored run (committed) |
| `analysis/figures/` | `analysis/scripts/plot_*.py` | metric heatmaps and bar charts (committed) |
| `logs/` | `scripts/launch.sh` | nohup logs and pid files (gitignored) |

On a cluster `datasets/` and `ml/runs/` are symlinks into the scratch workspace
(`scripts/setup.sh`).

## Run identity

- **Cell:** `<step>/<model>/<paradigm>`; a run is a cell plus a seed.
- **Directory:** `ml/<runs_root>/<step>/<model>/<paradigm>/seed<k>/` (`runs_root` defaults to
  `runs`), holding the resolved config, TensorBoard logs, `best.ckpt`, `last.ckpt`,
  `status.yaml` and, once evaluated, `eval/<step>_metrics.yaml` with the predictions.
- **`status.yaml`:** `state` is `running`, `finished` (the epoch horizon was reached) or
  `aborted` (the fit raised, e.g. on divergence), plus `epochs_completed` and the error.
  `trainer.resume=auto` continues a `running` run; an `aborted` one is cleared by hand.
- **W&B:** one training run per cell, resumed across Slurm segments (`wandb_run_id` in the run
  directory); each evaluation is its own run with `job_type=eval`.

## Seeds

`seed=` (default `0`) seeds initialisation and shuffling; `split_seed=` (default `0`) alone draws
the validation carve-out, so runs with different seeds share one split (`data/splits.md`).

## Adding a model

1. Write the adapter under `ml/src/ml/models/<name>/`: an `nn.Module` that consumes the batch
   dictionary (`ml.data.batch`). Vendored code goes in `vendor/` with its provenance in the
   module docstring.
2. Add `ml/conf/model/<name>.yaml` with the registry `name`, the size knobs, the AR `window:`
   block and the paper's `training:` recipe; grid-dependent sizes go in
   `ml/conf/model_step/<name>_<step>.yaml`.
3. Register it in `ml.models.MODELS` with its supported paradigms.
