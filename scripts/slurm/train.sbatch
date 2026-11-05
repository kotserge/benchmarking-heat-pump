#!/usr/bin/env bash
# Train one cell as a self-chaining segment: each job resumes the cell's last.ckpt and queues its
# successor (`--dependency=afterany`) before training, until the run's status.yaml says finished.
#
# Submit through the helper, which sets every knob below:
#   bash scripts/slurm/submit.sh step1 tfno ar
#
# Knobs (via --export from submit.sh): STEP, MODEL, PARADIGM, SEED, RUNS_ROOT, DEVICES, ACCUM,
# RESUME, CHAIN_INDEX, CHAIN_MAX, QUEUE, WANDB, WANDB_PROJECT, WANDB_GROUP, WANDB_MODE,
# WANDB_RUN_ID, HYDRA_OVERRIDES.
#
# Exits 0 at once behind a finished segment; exits 2 without training or queueing when the cell
# is aborted. A non-zero training exit cancels the queued successor; a walltime kill keeps it.
#
# References: adapted from sciml-template (sibling repository), scripts/slurm/train.sbatch.
#SBATCH --job-name=bench-train
set -euo pipefail

# Slurm runs a spooled copy of this script; submit.sh exports the checkout as REPOSITORY_ROOT
source "${REPOSITORY_ROOT:?submit via scripts/slurm/submit.sh}/scripts/slurm/site-env.sh"
site_compute_env
require_project_env "$REPOSITORY_ROOT/ml"

# Knobs _______

STEP="${STEP:?submit via scripts/slurm/submit.sh}"
MODEL="${MODEL:?submit via scripts/slurm/submit.sh}"
PARADIGM="${PARADIGM:?submit via scripts/slurm/submit.sh}"
SEED="${SEED:?submit via scripts/slurm/submit.sh}"
RUNS_ROOT="${RUNS_ROOT:-runs}"
DEVICES="${DEVICES:-1}"
ACCUM="${ACCUM:-1}"
RESUME="${RESUME:-auto}"
CHAIN_INDEX="${CHAIN_INDEX:-1}"
CHAIN_MAX="${CHAIN_MAX:-6}"

hydra_extra=()
eval "hydra_extra=(${HYDRA_OVERRIDES:-})"

cell="$STEP/$MODEL/$PARADIGM/seed$SEED"
run_dir="$(run_directory "$RUNS_ROOT" "$STEP" "$MODEL" "$PARADIGM" "$SEED")"
echo "=== train $cell segment $CHAIN_INDEX/$CHAIN_MAX: job $SLURM_JOB_ID on $(hostname) ==="

# Stop condition _______

state="$(run_field "$run_dir" state)"
echo "state: ${state:-<never ran>}, epochs completed: $(run_field "$run_dir" epochs_completed)"
case "$state" in
  finished)
    echo "Cell $cell has reached its horizon; nothing to do."
    exit 0
    ;;
  aborted)
    echo "ERROR: cell $cell is aborted: $(run_field "$run_dir" error)" >&2
    echo "       Investigate, then clear it and resubmit:  rm -r $run_dir" >&2
    exit 2
    ;;
esac

# Successor _______

# Queued before training: a job killed at the walltime never reaches its last line
queue_flag=()
[[ "${QUEUE:-regular}" == "dev" ]] && queue_flag=(--dev)
successor=""
if ((CHAIN_INDEX < CHAIN_MAX)); then
  successor="$(CHAIN_INDEX=$((CHAIN_INDEX + 1)) RESUME=auto SEEDS="$SEED" \
    CHAIN_AFTER="afterany:$SLURM_JOB_ID" \
    bash "$REPOSITORY_ROOT/scripts/slurm/submit.sh" ${queue_flag[@]+"${queue_flag[@]}"} \
    "$STEP" "$MODEL" "$PARADIGM" -- ${hydra_extra[@]+"${hydra_extra[@]}"} || true)"
  if [[ -n "$successor" ]]; then
    echo "queued successor: $successor"
  else
    echo "WARN: could not queue the successor; this segment runs unchained, resubmit by hand."
  fi
else
  echo "WARN: CHAIN_MAX=$CHAIN_MAX reached; this is the last segment."
fi

# Cancel the successor on a failed exit; SIGTERM (walltime kill, scancel) leaves it queued
terminated=0
cancel_successor_on_failure() {
  local status=$?
  ((status == 0 || terminated)) && return 0
  [[ -n "$successor" ]] || return 0
  echo "segment failed (exit $status); cancelling the successor $successor"
  scancel "$successor" || echo "WARN: scancel $successor failed; it will start and stop at the aborted state."
}
trap cancel_successor_on_failure EXIT
trap 'terminated=1; exit 143' TERM

# Train _______

# One W&B run per cell: every segment resumes WANDB_RUN_ID
export WANDB_DIR="$SITE_WS/wandb" WANDB_RESUME=allow
mkdir -p "$WANDB_DIR"
logger_overrides=()
if [[ "${WANDB:-1}" == "1" ]]; then
  logger_overrides=("logger=tb_wandb" "logger.wandb.project=$WANDB_PROJECT")
  [[ -n "${WANDB_GROUP:-}" ]] && logger_overrides+=("logger.wandb.group=$WANDB_GROUP")
fi

# The caller's overrides go last, so an explicit `-- logger=tb` wins
overrides=(
  "step=$STEP" "model=$MODEL" "paradigm=$PARADIGM" "seed=$SEED" "runs_root=$RUNS_ROOT"
  "trainer.devices=$DEVICES" "trainer.accumulate_grad_batches=$ACCUM" "trainer.resume=$RESUME"
)
overrides+=(${logger_overrides[@]+"${logger_overrides[@]}"} ${hydra_extra[@]+"${hydra_extra[@]}"})

# One srun task per GPU: Lightning reads rank and device from the Slurm environment
cd "$REPOSITORY_ROOT/ml"
echo "uv run ml-train ${overrides[*]}"
srun --cpu-bind=cores uv run ml-train "${overrides[@]}"

# Report _______

state="$(run_field "$run_dir" state)"
echo
echo "segment $CHAIN_INDEX done: state $state, epochs $(run_field "$run_dir" epochs_completed)"
if [[ "$state" == "finished" ]]; then
  [[ -n "$successor" ]] && { scancel "$successor" || true; }
  echo "Cell $cell complete. Score it with:  bash scripts/slurm/submit.sh --evaluate $STEP $MODEL $PARADIGM"
fi
