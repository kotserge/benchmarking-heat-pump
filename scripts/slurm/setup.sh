#!/usr/bin/env bash
# Slurm site setup, run on a LOGIN node (compute nodes have no network): allocate the workspace,
# then run scripts/setup.sh with it as SCRATCH_ROOT.
#
# Usage:
#   bash scripts/slurm/setup.sh
#   SITE_ACCOUNT=<project> bash scripts/slurm/setup.sh
#
# Knobs: those of scripts/setup.sh (TORCH_EXTRA, WANDB) and scripts/slurm/site-env.sh.
# Exits 1 inside a Slurm job, or when scripts/setup.sh fails.
#
# References: adapted from sciml-template (sibling repository), scripts/slurm/setup.sh.
set -euo pipefail

# shellcheck source=site-env.sh source-path=SCRIPTDIR
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/site-env.sh"
site_account_args

if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  echo "ERROR: run this on a login node, not inside a job (setup needs the network)." >&2
  exit 1
fi

# Workspace _______

WS="$(site_workspace)"
mkdir -p "$WS/slurm" "$WS/wandb"
echo "workspace: $WS"

# Node setup _______

SCRATCH_ROOT="$WS" bash "$REPOSITORY_ROOT/scripts/setup.sh"

# Next steps _______

cat <<NEXT

Slurm setup complete.

  workspace  $WS
  datasets   $REPOSITORY_ROOT/datasets -> $WS/datasets
  runs       $REPOSITORY_ROOT/ml/runs  -> $WS/runs
  job logs   $WS/slurm

1. Check the install on a GPU (offline suites, then torch against the node driver):

     salloc -p $SITE_GPU_DEV_PARTITION --gres=gpu:1 -N1 -t 00:30:00 ${site_account[*]}
     srun bash -c 'source scripts/slurm/site-env.sh && site_compute_env && (cd data && uv run pytest -q) && cd ml && uv run pytest -q && uv run python -c "import torch; print(torch.cuda.get_device_name(0))"'
     exit

2. Stage a step: fetch here (login node), convert on the CPU partition:

     (cd data && uv run data-fetch step=step1)
     bash scripts/slurm/submit.sh --convert step1

3. Train a cell (self-chaining across the walltime limit), then score it:

     bash scripts/slurm/submit.sh step1 tfno ar
     bash scripts/slurm/submit.sh --evaluate step1 tfno ar
NEXT
