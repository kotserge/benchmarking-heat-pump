# shellcheck shell=bash
# Slurm site profile: the cluster's knobs and helpers, sourced by everything under scripts/slurm/.
# Sourcing only defines knobs and functions; site_compute_env applies them and sources
# scripts/env.sh.
#
# The shipped values describe HoreKa (NHR@KIT): GPU partition `accelerated` (4x A100-40 per node,
# 38 CPUs per GPU), CPU partition `cpuonly`, workspaces via `ws_find` / `ws_allocate`. Porting to
# another site edits this file only.
#
# Usage: source "$(dirname "${BASH_SOURCE[0]}")/site-env.sh"
#
# Knobs (all env-overridable):
#   SITE_ACCOUNT             sbatch -A account (default empty: Slurm picks the single association)
#   SITE_GPU_PARTITION       default accelerated (accelerated-h100: 4x H100-94)
#   SITE_GPU_DEV_PARTITION   default dev_accelerated (1 h cap)
#   SITE_CPU_PARTITION       default cpuonly
#   SITE_CPU_DEV_PARTITION   default dev_cpuonly (4 h cap)
#   SITE_GPUS_PER_NODE       default 4
#   SITE_CPUS_PER_GPU        default 38
#   SITE_TRAIN_TIME_LIMIT    walltime per training segment (default 24:00:00)
#   SITE_EVALUATE_TIME_LIMIT default 04:00:00
#   SITE_CONVERT_TIME_LIMIT  default 12:00:00
#   SITE_DEV_TIME_LIMIT      walltime of every --dev job (default 01:00:00)
#   SITE_WS_NAME             workspace name (default bench); SITE_WS pins a fixed directory
#   SITE_WS_DAYS             workspace lifetime in days (default 60; not backed up)
#
# References: adapted from sciml-template (sibling repository), scripts/slurm/site-env.sh.

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPOSITORY_ROOT

# Site knobs _______

SITE_ACCOUNT="${SITE_ACCOUNT:-}"
SITE_GPU_PARTITION="${SITE_GPU_PARTITION:-accelerated}"
SITE_GPU_DEV_PARTITION="${SITE_GPU_DEV_PARTITION:-dev_accelerated}"
SITE_CPU_PARTITION="${SITE_CPU_PARTITION:-cpuonly}"
SITE_CPU_DEV_PARTITION="${SITE_CPU_DEV_PARTITION:-dev_cpuonly}"
SITE_GPUS_PER_NODE="${SITE_GPUS_PER_NODE:-4}"
SITE_CPUS_PER_GPU="${SITE_CPUS_PER_GPU:-38}"
SITE_TRAIN_TIME_LIMIT="${SITE_TRAIN_TIME_LIMIT:-24:00:00}"
SITE_EVALUATE_TIME_LIMIT="${SITE_EVALUATE_TIME_LIMIT:-04:00:00}"
SITE_CONVERT_TIME_LIMIT="${SITE_CONVERT_TIME_LIMIT:-12:00:00}"
SITE_DEV_TIME_LIMIT="${SITE_DEV_TIME_LIMIT:-01:00:00}"
SITE_WS_NAME="${SITE_WS_NAME:-bench}"
SITE_WS_DAYS="${SITE_WS_DAYS:-60}"

# Site helpers _______

# Set the array `site_account` to `-A <account>`, or empty when SITE_ACCOUNT is unset.
# Expand it as ${site_account[@]+"${site_account[@]}"}.
site_account_args() {
  site_account=()
  if [[ -n "$SITE_ACCOUNT" ]]; then
    # shellcheck disable=SC2034  # read by the caller
    site_account=(-A "$SITE_ACCOUNT")
  fi
}

# Print the workspace path for SITE_WS_NAME on stdout, allocating it on first use. An exported
# SITE_WS is printed as is. Returns 1 when ws_find is absent and SITE_WS is unset.
site_workspace() {
  if [[ -n "${SITE_WS:-}" ]]; then
    echo "$SITE_WS"
    return 0
  fi
  if ! command -v ws_find >/dev/null 2>&1; then
    echo "ERROR: ws_find not found and SITE_WS unset; export SITE_WS=<scratch directory>." >&2
    return 1
  fi

  # ws_find exits non-zero for a missing workspace
  local workspace
  workspace="$(ws_find "$SITE_WS_NAME" 2>/dev/null || true)"
  if [[ -z "$workspace" ]]; then
    echo "No workspace '$SITE_WS_NAME'; allocating for $SITE_WS_DAYS days." >&2
    ws_allocate "$SITE_WS_NAME" "$SITE_WS_DAYS" >&2
    workspace="$(ws_find "$SITE_WS_NAME")"
  fi
  echo "$workspace"
}

# Apply the compute-node environment: SCRATCH_ROOT is the workspace, scripts/env.sh is sourced,
# and uv runs frozen and offline (compute nodes have no route to the package indexes).
site_compute_env() {
  SCRATCH_ROOT="$(site_workspace)"
  export SCRATCH_ROOT

  # shellcheck source=../env.sh source-path=SCRIPTDIR
  source "$REPOSITORY_ROOT/scripts/env.sh"
  export UV_FROZEN=1 UV_OFFLINE=1
}

# Print Slurm walltime $1 (HH:MM:SS or D-HH:MM:SS) as whole hours; nothing for other spellings.
site_hours() {
  local spec="$1" days=0
  if [[ "$spec" == *-* ]]; then
    days="${spec%%-*}"
    spec="${spec#*-}"
  fi
  [[ "$spec" =~ ^([0-9]+):([0-9]{2}):([0-9]{2})$ ]] || return 0
  echo "$((10#$days * 24 + 10#${BASH_REMATCH[1]}))"
}

# Run helpers _______

# Print the run directory ml/<runs_root>/<step>/<model>/<paradigm>/seed<seed> of $1..$5.
run_directory() {
  local runs_root="$1" step="$2" model="$3" paradigm="$4" seed="$5"
  echo "$REPOSITORY_ROOT/ml/$runs_root/$step/$model/$paradigm/seed$seed"
}

# Print field $2 of run directory $1's status.yaml (flat `key: value` scalars); nothing when the
# run never started or the key is absent.
run_field() {
  local file="$1/status.yaml" key="$2"
  [[ -f "$file" ]] || return 0
  sed -n "s/^${key}: *//p" "$file" | head -1 | tr -d "'\""
}
