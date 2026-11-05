#!/usr/bin/env bash
# Convert one fetched step into training-ready HDF5 under datasets/ on the CPU partition.
#
# Fetch on the login node first (compute nodes have no network), then submit through the helper:
#   (cd data && uv run data-fetch step=step1)
#   bash scripts/slurm/submit.sh --convert step1
#   bash scripts/slurm/submit.sh --convert step1 -- convert.limit=8
#
# Knobs (via --export from submit.sh): STEP, HYDRA_OVERRIDES.
#
# References: adapted from sciml-template (sibling repository), scripts/slurm/generate.sbatch.
#SBATCH --job-name=bench-convert
set -euo pipefail

# Slurm runs a spooled copy of this script; submit.sh exports the checkout as REPOSITORY_ROOT
source "${REPOSITORY_ROOT:?submit via scripts/slurm/submit.sh}/scripts/slurm/site-env.sh"
site_compute_env
require_project_env "$REPOSITORY_ROOT/data"

STEP="${STEP:?submit via scripts/slurm/submit.sh --convert}"
hydra_extra=()
eval "hydra_extra=(${HYDRA_OVERRIDES:-})"

echo "=== convert $STEP: job $SLURM_JOB_ID on $(hostname) ==="

# Convert _______

cd "$REPOSITORY_ROOT/data"
srun uv run data-convert "step=$STEP" ${hydra_extra[@]+"${hydra_extra[@]}"}

echo
echo "Done. Train with:  bash scripts/slurm/submit.sh $STEP <model> <paradigm>"
