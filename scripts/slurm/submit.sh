#!/usr/bin/env bash
# Submit Slurm jobs for one cell (train, evaluate; one job per seed) or one step's conversion,
# resolving the account, partition, walltime, log destination and protocol knobs in one place.
#
# Usage:
#   bash scripts/slurm/submit.sh step1 tfno ar                       # train, self-chaining
#   bash scripts/slurm/submit.sh --evaluate step1 tfno ar            # score best.ckpt then last.ckpt
#   bash scripts/slurm/submit.sh --convert step1                     # convert on the CPU partition
#   bash scripts/slurm/submit.sh step1 tfno ar -- trainer.precision=bf16-mixed
#   SEEDS="0 1 2" bash scripts/slurm/submit.sh step1 tfno ar         # one chain per seed
#   DEVICES=2 bash scripts/slurm/submit.sh --dev --dry-run step3 cno ar
#
# Flags: --dev submits into the site's dev partition with SITE_DEV_TIME_LIMIT (a chain's
# successors stay there); --dry-run prints the sbatch command lines and submits nothing.
# Everything after `--` is passed to the entry point as Hydra overrides, in every segment.
#
# Knobs (environment; passed through to the jobs):
#   SEEDS          space-separated run seeds, one job each (default 0)
#   RUNS_ROOT      runs directory under ml/ (default runs)
#   DEVICES        GPUs per training job, 1..SITE_GPUS_PER_NODE (default 1)
#   ACCUM          gradient accumulation (default: global batch / DEVICES, a per-device batch of 1)
#   RESUME         auto (default) continues the cell's last.ckpt | off
#   CHAIN_MAX      segments per training chain (default 6); CHAIN_INDEX is set by the chain
#   TIME_LIMIT     walltime per job (default: the mode's SITE_*_TIME_LIMIT)
#   CHECKPOINTS    checkpoints an evaluation scores, in order (default "best last")
#   WANDB          1 (default) logs to W&B; 0 leaves TensorBoard only
#   WANDB_PROJECT  default heat-pumps-benchmark; WANDB_GROUP optional
#   WANDB_MODE     default online; offline, then `wandb sync` from the login node
#
# Output: job ids on stdout, one per line; everything else on stderr. Exits 1 on an unknown
# step/model/paradigm, an invalid knob, or a missing training artifact.
#
# References: adapted from sciml-template (sibling repository), scripts/slurm/submit.sh.
set -euo pipefail

# shellcheck source=site-env.sh source-path=SCRIPTDIR
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/site-env.sh"
# shellcheck source=SCRIPTDIR/../env.sh
source "$REPOSITORY_ROOT/scripts/env.sh"

USAGE="usage: bash scripts/slurm/submit.sh [--evaluate] [--dev] [--dry-run] <step> <model> <paradigm> [-- <overrides>]
       bash scripts/slurm/submit.sh --convert [--dev] [--dry-run] <step> [-- <overrides>]"

# Knobs _______

SEEDS="${SEEDS:-0}"
RUNS_ROOT="${RUNS_ROOT:-runs}"
DEVICES="${DEVICES:-1}"
ACCUM="${ACCUM:-}"
RESUME="${RESUME:-auto}"
CHAIN_INDEX="${CHAIN_INDEX:-1}"
CHAIN_MAX="${CHAIN_MAX:-6}"
TIME_LIMIT="${TIME_LIMIT:-}"
CHECKPOINTS="${CHECKPOINTS:-best last}"
WANDB="${WANDB:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-heat-pumps-benchmark}"
WANDB_GROUP="${WANDB_GROUP:-}"
WANDB_MODE="${WANDB_MODE:-online}"

# Arguments _______

mode="train"
queue="regular"
dry_run=0
positionals=()
extra=()
seen_dashes=0
for argument in "$@"; do
  if ((seen_dashes)); then extra+=("$argument"); continue; fi
  case "$argument" in
    --) seen_dashes=1 ;;
    --evaluate) mode="evaluate" ;;
    --convert) mode="convert" ;;
    --dev) queue="dev" ;;
    --dry-run) dry_run=1 ;;
    -h | --help)
      echo "$USAGE" >&2
      exit 0
      ;;
    -*)
      echo "ERROR: unknown flag '$argument'" >&2
      echo "$USAGE" >&2
      exit 1
      ;;
    *) positionals+=("$argument") ;;
  esac
done

# Overrides travel as one shell-quoted string; a job body restores the words with eval
unset HYDRA_OVERRIDES
if ((${#extra[@]} > 0)); then
  HYDRA_OVERRIDES="$(printf '%q ' "${extra[@]}")"
  export HYDRA_OVERRIDES
fi

# Validation _______

# Return 0 when config group directory $1 has a file named $2.yaml; else explain on stderr.
require_config() {
  local directory="$1" name="$2"
  [[ -f "$directory/$name.yaml" ]] && return 0
  echo "ERROR: unknown $(basename "$directory") '$name' (known: $(basename -s .yaml "$directory"/*.yaml | xargs))" >&2
  return 1
}

case "$mode" in
  convert)
    ((${#positionals[@]} == 1)) || { echo "$USAGE" >&2; exit 1; }
    STEP="${positionals[0]}"
    require_config "$REPOSITORY_ROOT/data/conf/step" "$STEP" || exit 1
    ;;
  train | evaluate)
    ((${#positionals[@]} == 3)) || { echo "$USAGE" >&2; exit 1; }
    STEP="${positionals[0]}" MODEL="${positionals[1]}" PARADIGM="${positionals[2]}"
    require_config "$REPOSITORY_ROOT/ml/conf/step" "$STEP" || exit 1
    require_config "$REPOSITORY_ROOT/ml/conf/model" "$MODEL" || exit 1
    require_config "$REPOSITORY_ROOT/ml/conf/paradigm" "$PARADIGM" || exit 1
    ;;
  *)
    echo "ERROR: unsupported mode '$mode'" >&2
    exit 1
    ;;
esac

for knob in DEVICES CHAIN_INDEX CHAIN_MAX; do
  if [[ ! "${!knob}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: $knob=${!knob} is not a positive integer" >&2
    exit 1
  fi
done
if ((DEVICES > SITE_GPUS_PER_NODE)); then
  echo "ERROR: DEVICES=$DEVICES exceeds SITE_GPUS_PER_NODE=$SITE_GPUS_PER_NODE; a run occupies one node." >&2
  exit 1
fi
if [[ -n "$TIME_LIMIT" && -z "$(site_hours "$TIME_LIMIT")" ]]; then
  echo "ERROR: TIME_LIMIT=$TIME_LIMIT is not HH:MM:SS or D-HH:MM:SS" >&2
  exit 1
fi
read -r -a seeds <<<"$SEEDS"
for seed in "${seeds[@]}"; do
  [[ "$seed" =~ ^[0-9]+$ ]] || { echo "ERROR: invalid seed '$seed' in SEEDS" >&2; exit 1; }
done

# Training layout _______

# Compose the cell as ml-train will: the global batch sets the default ACCUM, the train file
# must be staged. Skipped on a dry run without an ml environment.
batch="?"
if [[ "$mode" == "train" ]] && { ((!dry_run)) || [[ -d "$REPOSITORY_ROOT/ml/.venv" ]]; }; then
  require_project_env "$REPOSITORY_ROOT/ml"
  composed="$(cd "$REPOSITORY_ROOT/ml" && uv run python - "$STEP" "$MODEL" "$PARADIGM" <<'PYTHON'
import sys

from hydra import compose, initialize_config_dir

from ml.paths import resolve_data_path
from ml.training.train import CONFIG_PATH

step, model, paradigm = sys.argv[1:]
with initialize_config_dir(version_base=None, config_dir=CONFIG_PATH):
    cfg = compose("config", overrides=[f"step={step}", f"model={model}", f"paradigm={paradigm}"])
print(int(cfg.model.training.batch_size), resolve_data_path(cfg.step.train_file))
PYTHON
  )"
  read -r batch train_file <<<"$composed"
  if ((!dry_run)) && [[ ! -f "$train_file" ]]; then
    echo "ERROR: $train_file missing; stage the step first (data-fetch, then submit.sh --convert $STEP)." >&2
    exit 1
  fi
  ACCUM="${ACCUM:-$((batch / DEVICES))}"
  if ((batch % (DEVICES * ACCUM) != 0)); then
    echo "ERROR: global batch $batch is not divisible by DEVICES=$DEVICES x ACCUM=$ACCUM." >&2
    exit 1
  fi
fi
ACCUM="${ACCUM:-?}"

# Queue _______

case "$mode:$queue" in
  train:regular) partition="$SITE_GPU_PARTITION" default_time_limit="$SITE_TRAIN_TIME_LIMIT" ;;
  evaluate:regular) partition="$SITE_GPU_PARTITION" default_time_limit="$SITE_EVALUATE_TIME_LIMIT" ;;
  convert:regular) partition="$SITE_CPU_PARTITION" default_time_limit="$SITE_CONVERT_TIME_LIMIT" ;;
  train:dev | evaluate:dev) partition="$SITE_GPU_DEV_PARTITION" default_time_limit="$SITE_DEV_TIME_LIMIT" ;;
  convert:dev) partition="$SITE_CPU_DEV_PARTITION" default_time_limit="$SITE_DEV_TIME_LIMIT" ;;
  *)
    echo "ERROR: unsupported mode/queue '$mode:$queue'" >&2
    exit 1
    ;;
esac
time_limit="${TIME_LIMIT:-$default_time_limit}"

# Job environment _______

# Resolved once and pinned into every job, so compute nodes need no ws_find
if ((dry_run)) && ! command -v ws_find >/dev/null 2>&1; then
  WS="${SITE_WS:-<workspace $SITE_WS_NAME>}"
else
  WS="$(site_workspace)"
fi
site_account_args

# CHAIN_AFTER is set only by a running segment queueing its successor
dependency=()
[[ -n "${CHAIN_AFTER:-}" ]] && dependency=(--dependency="$CHAIN_AFTER")

common_exports="REPOSITORY_ROOT=$REPOSITORY_ROOT,SITE_WS=$WS,QUEUE=$queue,RUNS_ROOT=$RUNS_ROOT"
common_exports+=",WANDB=$WANDB,WANDB_PROJECT=$WANDB_PROJECT,WANDB_MODE=$WANDB_MODE"
[[ -n "$WANDB_GROUP" ]] && common_exports+=",WANDB_GROUP=$WANDB_GROUP"

# Submit (or under --dry-run, print) one job from the globals script, name, shape, exports and
# summary; prints the job id on stdout when submitted.
submit_job() {
  local command=(sbatch --parsable
    ${site_account[@]+"${site_account[@]}"}
    --nodes=1 "${shape[@]}"
    --partition="$partition"
    --time="$time_limit"
    --job-name="$name"
    --chdir="$REPOSITORY_ROOT"
    --output="$WS/slurm/%x-%j.out"
    --export="ALL,$exports,$common_exports"
    ${dependency[@]+"${dependency[@]}"}
    "$REPOSITORY_ROOT/scripts/slurm/$script")

  if ((dry_run)); then
    echo "would submit $summary, $time_limit on $partition" >&2
    echo "  $(printf '%q ' "${command[@]}")" >&2
    echo "  overrides: ${HYDRA_OVERRIDES:-<none>}" >&2
    return 0
  fi

  mkdir -p "$WS/slurm"
  local jobid
  jobid="$("${command[@]}")"
  echo "submitted $summary: job $jobid, $time_limit on $partition" >&2
  echo "  log: $WS/slurm/$name-$jobid.out" >&2
  echo "$jobid"
}

# Submit _______

if [[ "$mode" == "convert" ]]; then
  script="convert.sbatch"
  name="bench-convert-$STEP"
  shape=(--ntasks=1 --cpus-per-task=16)
  exports="STEP=$STEP"
  summary="convert $STEP"
  submit_job
  exit 0
fi

for seed in "${seeds[@]}"; do
  cell="$STEP/$MODEL/$PARADIGM/seed$seed"
  run_dir="$(run_directory "$RUNS_ROOT" "$STEP" "$MODEL" "$PARADIGM" "$seed")"
  exports="STEP=$STEP,MODEL=$MODEL,PARADIGM=$PARADIGM,SEED=$seed"

  case "$mode" in
    train)
      # One W&B run per cell: the id persists in the run directory across segments
      id_file="$run_dir/wandb_run_id"
      wandb_run_id="$STEP-$MODEL-$PARADIGM-seed$seed-$(date +%Y%m%d%H%M%S)"
      [[ -f "$id_file" ]] && wandb_run_id="$(cat "$id_file")"
      if ((!dry_run)); then
        mkdir -p "$run_dir"
        echo "$wandb_run_id" >"$id_file"
      fi

      script="train.sbatch"
      name="bench-$STEP-$MODEL-$PARADIGM-seed$seed"
      shape=(--ntasks-per-node="$DEVICES" --gres=gpu:"$DEVICES" --cpus-per-task="$SITE_CPUS_PER_GPU")
      exports+=",DEVICES=$DEVICES,ACCUM=$ACCUM,RESUME=$RESUME,CHAIN_INDEX=$CHAIN_INDEX"
      exports+=",CHAIN_MAX=$CHAIN_MAX,TIME_LIMIT=$time_limit,WANDB_RUN_ID=$wandb_run_id"
      summary="train $cell: ${DEVICES}x gpu x $ACCUM accum, global batch $batch, segment $CHAIN_INDEX/$CHAIN_MAX"
      ;;
    evaluate)
      script="evaluate.sbatch"
      name="bench-eval-$STEP-$MODEL-$PARADIGM-seed$seed"
      shape=(--ntasks=1 --gres=gpu:1 --cpus-per-task="$SITE_CPUS_PER_GPU")
      # The space-separated list reaches the job through --export=ALL
      export CHECKPOINTS
      summary="evaluate $cell at ${CHECKPOINTS// /, then }"
      ;;
    *)
      echo "ERROR: unsupported mode '$mode'" >&2
      exit 1
      ;;
  esac
  submit_job
done
