# Orchestration across the sub-project envs: `data/` (DaRUS download + conversion to
# sciml-data-schema HDF5) and `ml/` (training stack). Each is its own uv project with its own
# lockfile; recipe arguments are forwarded as Hydra overrides. Needs `just` and uv.

# Recipe arguments reach the recipe as "$@", one word each, so quoting and brackets survive
set positional-arguments

# Show the available recipes.
default:
    @just --list

# Sync both environments from their lockfiles; `extra` selects ml's torch build (cpu or cu128).
sync extra="cpu":
    cd data && uv sync
    cd ml && uv sync --extra {{extra}}

# Run both offline test suites.
test:
    cd data && uv run pytest -q
    cd ml && uv run pytest -q

# Lint, format-check and type-check every project; syntax-check and shellcheck the scripts.
check:
    cd data && uv run ruff check . && uv run ruff format --check . && uvx basedpyright
    cd ml && uv run ruff check . && uv run ruff format --check . && uvx basedpyright
    uv run --with ruff ruff check analysis && uv run --with ruff ruff format --check analysis
    for f in scripts/*.sh scripts/slurm/*.sh scripts/slurm/*.sbatch; do bash -n "$f"; done
    uvx --from shellcheck-py shellcheck -x scripts/*.sh scripts/slurm/*.sh scripts/slurm/*.sbatch

# Download a step's raw files against its manifest (e.g. step=step2 fetch.subset=8).
fetch *args:
    cd data && uv run data-fetch "$@"

# Ingest a hand-downloaded hidden-labels archive (e.g. step=step1 labels.archive=<zip>).
labels *args:
    cd data && uv run data-labels "$@"

# Convert a fetched raw step into sciml-data-schema HDF5 (e.g. step=step2 convert.limit=4).
prep *args:
    cd data && uv run data-convert "$@"

# Fetch then convert a step end to end.
pipeline *args:
    just fetch "$@"
    just prep "$@"

# Train one benchmark run (e.g. step=step2 model=debug_cnn paradigm=ar seed=1).
train *args:
    cd ml && uv run ml-train "$@"

# Evaluate a trained run into runs/<...>/eval/ (e.g. step=step1 eval.checkpoint=last).
eval *args:
    cd ml && uv run ml-eval "$@"

# Detach an entry with nohup on a node without Slurm (e.g. `just launch ml-train step=step1`).
launch *args:
    bash scripts/launch.sh "$@"

# Train and evaluate debug_cnn on a staged step for one epoch, in a throwaway runs directory.
smoke step="step1" paradigm="steady":
    #!/usr/bin/env bash
    set -euo pipefail

    # Throwaway runs directory, removed on any exit; ml/runs/ is untouched
    runs_directory="$(mktemp -d)"
    trap 'rm -rf "$runs_directory"' EXIT
    cell=(step={{step}} model=debug_cnn paradigm={{paradigm}} runs_root="$runs_directory")

    # One epoch, then score the last checkpoint on two trajectories
    cd ml
    uv run ml-train "${cell[@]}" model.training.epochs=1 logger=tb
    uv run ml-eval "${cell[@]}" eval.checkpoint=last eval.limit=2

    echo "SMOKE OK"
