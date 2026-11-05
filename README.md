# Stepwise groundwater heat-pump benchmark

Training and evaluation code for the general-architecture baselines of the
paper *Stepwise Benchmarking on Real-World, Data-Scarce Groundwater Problems*.
The benchmark asks a model to predict the 2D subsurface temperature field
around interacting open-loop groundwater heat pumps, in three steps of
increasing complexity and decreasing data: one pump on a 320 x 1280 grid
(Step 1), two pumps on 1280 x 1280 (Step 2), and up to thousands of pumps on
2560 x 2560 (Step 3). The shallow-water equation from PDEBench serves as a
reference problem to show that every model is set up correctly.

![All models evaluated on all Problems](docs/media/examples_allMo_allD_norm2.png)

This repository downloads the published datasets, converts them into one HDF5
format, trains seven architectures under their own papers' recipes at a common
budget of about 44 M parameters, and evaluates them in physical units.
[docs/overview.md](docs/overview.md) describes the benchmark, the task views,
the architectures and the metrics.

## Installation

Needs uv, just and the `sciml-data-schema` package checked out next to this
repository; [docs/setup.md](docs/setup.md) has the details, GPU nodes and the
checks.

```bash
just sync          # both environments, CPU torch (just sync cu128 on GPU nodes)
just test          # offline test suites
```

## Usage

Everything runs through the `justfile`; each recipe forwards Hydra
`key=value` overrides to the command-line tool behind it.

```bash
just fetch step=step1                                      # download the raw data
just prep  step=step1                                      # -> datasets/heat-pumps/step1_{train,test}.h5
just train step=step1 model=convnext paradigm=steady seed=0
just eval  step=step1 model=convnext paradigm=steady seed=0   # -> ml/runs/step1/convnext/steady/seed0/eval/
uv run analysis/scripts/collect_metrics.py                 # -> analysis/results/metrics.csv
```

For a quick check on a laptop, fetch a four-datapoint subset and train the
small debug model:

```bash
just fetch step=step1 fetch.subset=4 'fetch.files=[general.zip]'
just prep  step=step1 'convert.splits=[train]' convert.limit=4
just train step=step1 model=debug_cnn paradigm=steady
```

With a step staged, `just smoke` trains and evaluates `debug_cnn` for one epoch in a throwaway
runs directory; `just launch ml-train ...` detaches a run with nohup.

Every flag of the entries and the analysis scripts is in `docs/runbook.md`, together with a
bare GPU node and a Slurm cluster (`scripts/slurm/`, a self-chaining train job); the run
directories and artifact locations are in `docs/conventions.md`. Full-size training needs a GPU
(the paper used one A100 per run).

## Structure

```
data/        # dataprep: download, verification and conversion of the datasets (uv project)
datasets/    # dataset artifacts written by data/ and read by ml/ (gitignored)
ml/          # training and evaluation stack: data loading, models, metrics (uv project)
analysis/    # scripts turning ml/runs/ into the results table and figures
scripts/     # node setup and detached runs; scripts/slurm/ for Slurm clusters
docs/        # overview, setup, runbook, conventions, data provenance and splits
justfile     # entry points
```

`data/`, `ml/` and `analysis/` each have a README with their installation, usage and layout.

## Documentation

`docs/` holds everything beyond the READMEs: the overview, setup, runbook and conventions, the
data description and the experiments with the published results. `docs/README.md` maps what
goes where.

Our own code is MIT-licensed (`LICENSE`); vendored model code keeps its upstream license
(`THIRD_PARTY_LICENSES.md`).
