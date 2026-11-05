# Runbook

The commands of the three workspaces and their flags, then running on a bare GPU node and on a
Slurm cluster. `just fetch`, `just prep`, `just labels`, `just pipeline` (fetch then convert),
`just train` and `just eval` from the repository root wrap the `uv run` lines below and forward
every `key=value` override.

## Prepare data (`data/`)

```bash
uv run data-fetch   step=step1                    # -> datasets/heat-pumps/raw/step1/
uv run data-convert step=step1                    # -> datasets/heat-pumps/step1_{train,test}.h5
uv run data-fetch   step=pdebench_swe             # the PDEBench problems, same commands
uv run data-convert step=pdebench_swe
uv run data-manifest step=step1                   # re-pin a manifest after a dataset version bump
```

The test labels are access-restricted on DaRUS. Download the archive with an authorized
account, ingest it, then convert the labeled test split:

```bash
uv run data-labels  step=step1 labels.archive=~/Downloads/test_labels_hidden.zip
uv run data-convert step=step1 'convert.splits=[test_labeled]'
```

On a machine with little storage, pull only a few training datapoints:

```bash
uv run data-fetch   step=step1 fetch.subset=4 'fetch.files=[general.zip]'
uv run data-convert step=step1 'convert.splits=[train]' convert.limit=4
```

| Flag | Values (default first) | Meaning |
|------|------------------------|---------|
| `step=` | `step1`, `step2`, `step3`, `pdebench_darcy`, `pdebench_swe` | dataset to fetch or convert |
| `fetch.files=` | `null`, `[general.zip,...]` | download only the named files |
| `fetch.subset=` | `null`, `<n>` | download only n training datapoints (HTTP range requests) |
| `fetch.keep_archives=` | `false`, `true` | keep the archives after extraction |
| `labels.archive=` | `null`, `<path>` | the downloaded `test_labels_hidden.zip` |
| `convert.splits=` | `[train,test]`, `[test_labeled]` | splits to write |
| `convert.limit=` | `null`, `<n>` | convert only the first n datapoints |
| `convert.snapshots=` | `all`, `last4` | all 40 seasonal snapshots, or only the evaluated final year |
| `convert.compression=` | `gzip`, `null` | HDF5 compression filter |
| `convert.compression_level=` | `1` | gzip level |
| `convert.shuffle=` | `true`, `false` | HDF5 byte-shuffle filter |

## Train and evaluate (`ml/`)

```bash
uv run ml-train step=step1 model=convnext paradigm=steady seed=0
uv run ml-eval  step=step1 model=convnext paradigm=steady seed=0    # -> eval/<step>_metrics.yaml + predictions
uv run ml-eval  -m step=step1,step2 seed=0,1                        # Hydra multirun
uv run ml-baselines step=step1 paradigm=steady                      # persistence / constant reference scores
```

Evaluation always scores the validation split; the test split is scored once
`datasets/<family>/<step>_test_labeled.h5` exists.

A laptop can smoke-test a full architecture at reduced size:

```bash
uv run ml-train step=step1 model=tfno paradigm=steady \
  model.hidden_channels=32 'model.n_modes=[16,16]' +model.budget_check=false \
  model.training.epochs=1 model.training.batch_size=2
```

| Flag | Values (default first) | Meaning |
|------|------------------------|---------|
| `step=` | `step1`, `step2`, `step3`, `pdebench_swe_campaign`, `pdebench_darcy`, `pdebench_swe` | dataset and metric set |
| `model=` | `debug_cnn`, `tfno`, `convnext`, `cno`, `scot`, `dpot`, `ffno`, `avit` | architecture (`avit` is AR-only; `debug_cnn` is a tiny smoke-test model) |
| `paradigm=` | `steady`, `ar` | task view |
| `seed=` | `0` | initialization and shuffling seed |
| `split_seed=`, `val_fraction=` | `0`, `0.2` | validation carve-out, shared across seeds |
| `logger=` | `tb`, `wandb`, `tb_wandb` | TensorBoard and/or Weights & Biases |
| `normalization=` | `minmax`, `zscore`, `none` | input scaling; a model's config overrides it |
| `trainer.devices=` | `1`, `<n>`, `[0,1]` | GPUs per run (DDP); the global batch is split across them |
| `trainer.accumulate_grad_batches=` | `1` | gradient accumulation when the published batch does not fit |
| `trainer.resume=` | `off`, `auto`, `<ckpt path>` | continue from `last.ckpt`, or restart from a given checkpoint |
| `trainer.max_steps=` | `-1`, `<n>` | cap on optimizer steps, for timing probes |
| `trainer.precision=` | `32-true`, `bf16-mixed`, `16-mixed` | Lightning precision |
| `trainer.float32_matmul_precision=` | `high`, `highest`, `medium` | TF32 matmuls on A100 and newer |
| `model.training.*` | per model | the recipe: `optimizer.{name,lr,weight_decay}`, `scheduler.*`, `loss`, `batch_size`, `epochs` |
| `model.window.{t_in,t_out,stride}=` | per model | AR window shape |
| `+model.budget_check=false` | | skip the 44 M-parameter check (reduced-size smokes only) |
| `paradigm.eval_snapshots=` | `last4`, `all` | score the final year or every predicted snapshot |
| `paradigm.rollout_seed=` (ar) | `background`, `data` | start rollouts from the 10 °C state or from stored frames |
| `eval.checkpoint=` | `best`, `last` | checkpoint to evaluate |
| `eval.device=` | `cpu`, `cuda` | evaluation device |
| `eval.batch_size=` | `null`, `<n>` | forward batch during evaluation |
| `eval.predictions=` | `test`, `none`, `all` | which splits' predictions to write |
| `eval.limit=` | `null`, `<n>` | evaluate only the first n trajectories |

## Analyse results (`analysis/`)

Run from the repository root:

```bash
uv run analysis/scripts/collect_metrics.py           # ml/runs/ -> analysis/results/metrics.csv
uv run analysis/scripts/plot_metric_heatmap.py       # -> analysis/figures/heatmap_test.png
uv run analysis/scripts/plot_metric_bars.py          # -> analysis/figures/bars_<step>_test.png
```

The heatmap shows one panel per model with metrics as rows and steps as columns, colored by
rank across models (1 = best). The bar charts show absolute values per step on log axes.
Hatched cells and bars mark runs that hit the wall-time cap before their last epoch.

| Script | Flag | Values (default first) | Meaning |
|--------|------|------------------------|---------|
| `collect_metrics.py` | `--runs-root` | `ml/runs`, `<dir>` | run tree to walk |
| | `--out` | `analysis/results/metrics.csv`, `<csv>` | output table |
| | `--include-debug` | off | keep the `debug_*` models |
| both plot scripts | `--split` | `test`, `val` | split to draw |
| | `--csv` | `analysis/results/metrics.csv`, `<csv>` | input table |
| | `--steps` | all, `step1 step2 ...` | steps to draw, in this order |
| `plot_metric_heatmap.py` | `--models` | all, `tfno cno ...` | panels to draw |
| | `--out` | `analysis/figures/heatmap_<split>.png`, `<png>` | output file |
| `plot_metric_bars.py` | `--out-dir` | `analysis/figures`, `<dir>` | output directory |

## A GPU node without Slurm

```bash
bash scripts/setup.sh                       # uv in user space, datasets/ + ml/runs/ -> $SCRATCH_ROOT, both envs
just pipeline step=pdebench_swe             # or uv run data-fetch / data-convert in data/
just smoke pdebench_swe_campaign ar         # one epoch of debug_cnn, throwaway runs directory
bash scripts/launch.sh ml-train step=pdebench_swe model=tfno paradigm=ar
bash scripts/launch.sh ml-train -m step=pdebench_swe model=tfno,cno paradigm=ar   # serial sweep
bash scripts/launch.sh ml-eval step=pdebench_swe model=tfno paradigm=ar
```

`scripts/setup.sh` takes `TORCH_EXTRA=cpu|cu128` (default cu128) and `WANDB=0|1` (default 1).
`launch.sh` detaches one entry point with nohup and prints its log under `logs/`; export
`WANDB_API_KEY` (or `WANDB_MODE=offline`) before launching.

## A Slurm cluster

`scripts/slurm/site-env.sh` holds every site fact (partitions, node shape, walltimes, workspace);
the shipped values describe HoreKa. Porting to another site edits that file only.

```bash
bash scripts/slurm/setup.sh                               # login node: workspace, symlinks, environments
(cd data && uv run data-fetch step=step1)                 # login node: compute nodes have no network
bash scripts/slurm/submit.sh --convert step1              # CPU partition
bash scripts/slurm/submit.sh step1 tfno ar                # train one cell, self-chaining
bash scripts/slurm/submit.sh --evaluate step1 tfno ar     # score best.ckpt, then last.ckpt
```

- **Chaining.** A training job queues its successor before it trains and resumes `last.ckpt`;
  the chain ends when `status.yaml` says `finished`, after `CHAIN_MAX` segments (default 6), or
  when a segment fails for a reason other than the walltime limit.
- **Aborted cells.** A cell whose fit raised is `aborted` and is not resumed: inspect
  `status.yaml`, remove the run directory, resubmit.
- **Layout.** `DEVICES` (default 1) sets the GPUs of a training job; `ACCUM` defaults to the
  global batch / `DEVICES`. The global batch never changes.
- **Overrides.** Everything after `--` reaches every segment and must be repeated for
  `--evaluate`, or the evaluation builds a different model.
- **Inspect before submitting.** `--dry-run` prints the `sbatch` lines; `--dev` uses the dev
  partition (1 h); `SEEDS="0 1 2"` submits one chain per seed.
- **Logs.** `<workspace>/slurm/<job name>-<job id>.out`.

`bash scripts/slurm/submit.sh --help` and the script headers list every knob.
