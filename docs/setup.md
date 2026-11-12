# Setup

## Requirements

- [uv](https://docs.astral.sh/uv/) and, on a workstation, [just](https://github.com/casey/just).
- Python 3.12 (both projects pin it in `.python-version`).
- git and network access to GitHub: `data/` and `ml/` depend on [`sciml-data-schema`](https://github.com/kotserge/sciml-data-schema), the shared HDF5 dataset format, pinned to tag `v0.3.0` in their `pyproject.toml`; `uv sync` fetches it.
  To bump it, change the `tag` in both `[tool.uv.sources]` entries and run `uv lock` in `data/` and `ml/`.

- For the heat-pump test metrics: a DaRUS account authorized for the restricted test labels
  ([data/sources.md](data/sources.md)).

## Environments

`data/`, `ml/` and `analysis/` are separate uv projects; `analysis/` scripts carry their own
inline dependencies and need no sync.

```bash
just sync                                    # both environments, CPU torch
just sync cu128                              # GPU nodes: CUDA 12.8 torch
cd ml && uv sync --extra cpu --extra wandb   # add Weights & Biases logging
```

The ml torch extras `cpu` and `cu128` are mutually exclusive; pick exactly one. The cu128 wheels
bundle the CUDA 12.8 runtime and run on any 12.x driver.

On a node without `just` or a preinstalled uv, `bash scripts/setup.sh` installs uv in user space,
links `datasets/` and `ml/runs/` into `$SCRATCH_ROOT` and syncs both environments with the cu128
and wandb extras (`TORCH_EXTRA=cpu`, `WANDB=0` to change). On a Slurm cluster,
`bash scripts/slurm/setup.sh` does the same into the site workspace
([runbook.md](runbook.md)).

## Checks

```bash
just test                     # offline pytest suites of data/ and ml/; real-data tests skip without data
just check                    # ruff, ruff format, basedpyright; bash -n and shellcheck on scripts/
just smoke                    # debug_cnn for one epoch on a staged step1, in a throwaway runs directory
```

`just smoke` needs a staged step; the smallest is a four-datapoint subset:

```bash
just fetch step=step1 fetch.subset=4 'fetch.files=[general.zip]'
just prep step=step1 'convert.splits=[train]' convert.limit=4
```

## Weights & Biases

TensorBoard is the default logger. `logger=wandb` or `logger=tb_wandb` needs the wandb extra and
a login (`wandb login`, `WANDB_API_KEY`, or `WANDB_MODE=offline` and a later `wandb sync`).

## Environment variables

| Variable | Default | Meaning |
|----------|---------|---------|
| `SCRATCH_ROOT` | the `ml/runs` symlink's parent, else `/scratch/$USER/<repository>` | where `scripts/setup.sh` links `datasets/` and `ml/runs/` |
| `OMP_NUM_THREADS` | `8` | BLAS/OMP threads per process (`scripts/env.sh`) |
| `HDF5_USE_FILE_LOCKING` | `FALSE` | set by `scripts/env.sh`; file locks deadlock read-only opens on parallel filesystems |
