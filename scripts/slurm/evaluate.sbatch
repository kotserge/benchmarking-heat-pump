#!/usr/bin/env bash
# Score one finished cell on one GPU at each of CHECKPOINTS in order; each ml-eval rewrites
# eval/<step>_metrics.yaml, so the file left holds the last checkpoint's numbers.
#
# Submit through the helper:
#   bash scripts/slurm/submit.sh --evaluate step1 tfno ar
#
# Knobs (via --export from submit.sh): STEP, MODEL, PARADIGM, SEED, RUNS_ROOT, CHECKPOINTS
# (default "best last"), WANDB, WANDB_PROJECT, WANDB_GROUP, WANDB_MODE, HYDRA_OVERRIDES (must
# match the training run's).
#
# Exits 1 when the cell's status.yaml state is not `finished`.
#
# References: adapted from sciml-template (sibling repository), scripts/slurm/evaluate.sbatch.
#SBATCH --job-name=bench-eval
set -euo pipefail

# Slurm runs a spooled copy of this script; submit.sh exports the checkout as REPOSITORY_ROOT
source "${REPOSITORY_ROOT:?submit via scripts/slurm/submit.sh}/scripts/slurm/site-env.sh"
site_compute_env
require_project_env "$REPOSITORY_ROOT/ml"

# Knobs _______

STEP="${STEP:?submit via scripts/slurm/submit.sh --evaluate}"
MODEL="${MODEL:?submit via scripts/slurm/submit.sh --evaluate}"
PARADIGM="${PARADIGM:?submit via scripts/slurm/submit.sh --evaluate}"
SEED="${SEED:?submit via scripts/slurm/submit.sh --evaluate}"
RUNS_ROOT="${RUNS_ROOT:-runs}"
CHECKPOINTS="${CHECKPOINTS:-best last}"

hydra_extra=()
eval "hydra_extra=(${HYDRA_OVERRIDES:-})"

cell="$STEP/$MODEL/$PARADIGM/seed$SEED"
run_dir="$(run_directory "$RUNS_ROOT" "$STEP" "$MODEL" "$PARADIGM" "$SEED")"
echo "=== evaluate $cell: job $SLURM_JOB_ID on $(hostname) ==="

state="$(run_field "$run_dir" state)"
if [[ "$state" != "finished" ]]; then
  echo "ERROR: cell $cell is ${state:-<never ran>}, not finished; nothing to score." >&2
  exit 1
fi

# Evaluate _______

# Each evaluation opens its own W&B run (job_type=eval), so the training run id is dropped
export WANDB_DIR="$SITE_WS/wandb"
unset WANDB_RUN_ID
mkdir -p "$WANDB_DIR"
logger_overrides=()
if [[ "${WANDB:-1}" == "1" ]]; then
  logger_overrides=("logger=wandb" "logger.wandb.project=$WANDB_PROJECT")
  [[ -n "${WANDB_GROUP:-}" ]] && logger_overrides+=("logger.wandb.group=$WANDB_GROUP")
fi

cd "$REPOSITORY_ROOT/ml"
for checkpoint in $CHECKPOINTS; do
  echo "=== evaluate $cell at $checkpoint.ckpt ==="
  srun uv run ml-eval \
    "step=$STEP" "model=$MODEL" "paradigm=$PARADIGM" "seed=$SEED" "runs_root=$RUNS_ROOT" \
    "eval.checkpoint=$checkpoint" "eval.device=cuda" \
    ${logger_overrides[@]+"${logger_overrides[@]}"} ${hydra_extra[@]+"${hydra_extra[@]}"}
done

echo
echo "metrics: $run_dir/eval/${STEP}_metrics.yaml (from ${CHECKPOINTS##* }.ckpt)"
