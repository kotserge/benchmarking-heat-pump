#!/usr/bin/env bash
# Detach one entry point with nohup on a node without Slurm, so it outlives the SSH session.
# scripts/slurm/ is the equivalent on a scheduled cluster.
#
# Usage:
#   bash scripts/launch.sh <entry> [hydra overrides...]
#   bash scripts/launch.sh data-convert step=pdebench_swe
#   bash scripts/launch.sh ml-train step=pdebench_darcy model=tfno paradigm=steady
#   bash scripts/launch.sh ml-train -m step=pdebench_swe model=tfno,cno paradigm=ar   # serial sweep
#   bash scripts/launch.sh ml-eval step=pdebench_darcy model=tfno paradigm=steady
#
# Entries: data-fetch, data-convert, data-labels (data/); ml-train, ml-eval, ml-baselines (ml/).
# Export W&B credentials (WANDB_API_KEY, or WANDB_MODE=offline) before launching: nohup keeps the
# environment as it is at launch.
#
# Output: the pid, the log file under logs/ and the commands to follow or stop the run.
# Exits 1 on an unknown entry.
#
# References: adapted from sciml-template (sibling repository), scripts/launch.sh.
set -euo pipefail

# shellcheck source=env.sh source-path=SCRIPTDIR
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

# Entry _______

entry_name="${1:-}"
case "$entry_name" in
  data-fetch | data-convert | data-labels) project_directory="$REPOSITORY_ROOT/data" ;;
  ml-train | ml-eval | ml-baselines) project_directory="$REPOSITORY_ROOT/ml" ;;
  *)
    echo "usage: bash scripts/launch.sh <data-fetch|data-convert|data-labels|ml-train|ml-eval|ml-baselines> [overrides...]" >&2
    exit 1
    ;;
esac
shift
require_project_env "$project_directory"

# Detach _______

# mktemp's suffix keeps two launches within one second apart
mkdir -p "$REPOSITORY_ROOT/logs"
log_file="$(mktemp "$REPOSITORY_ROOT/logs/${entry_name}-$(date +%Y-%m-%d_%H-%M-%S)-XXXX.log")"
pid_file="${log_file%.log}.pid"

cd "$project_directory"
nohup uv run "$entry_name" "$@" >"$log_file" 2>&1 &
echo "$!" >"$pid_file"

echo "launched $entry_name: pid=$!"
echo "  log:    $log_file"
echo "  follow: tail -f $log_file"
echo "  stop:   kill \$(cat $pid_file)"
