#!/usr/bin/env bash
# Node setup: bootstrap uv in user space, link datasets/ and ml/runs/ into the scratch root, and
# sync both project environments. Re-runnable: a second run re-links and re-syncs.
#
# Usage:
#   bash scripts/setup.sh                        # GPU node: cu128 torch, W&B extra
#   TORCH_EXTRA=cpu bash scripts/setup.sh        # a node without CUDA
#   SCRATCH_ROOT=/path/with/space bash scripts/setup.sh
#
# Knobs:
#   TORCH_EXTRA   ml torch extra, cpu | cu128 (default cu128)
#   WANDB         1 (default) also installs the ml wandb extra; 0 skips it
#   SCRATCH_ROOT  see scripts/env.sh
#
# Exits 1 when no Python >= 3.12 is found, the sciml-data-schema sibling is missing, or
# datasets/ or ml/runs/ is a non-empty real directory.
#
# References: adapted from sciml-template (sibling repository), scripts/setup.sh.
set -euo pipefail

# Knobs _______

TORCH_EXTRA="${TORCH_EXTRA:-cu128}"
WANDB="${WANDB:-1}"

# shellcheck source=env.sh source-path=SCRIPTDIR
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

# Interpreter and uv _______

locate_python
require_schema_sibling
bootstrap_uv "$PYTHON_BINARY"

# Scratch layout _______

# Point $REPOSITORY_ROOT/$1 at $SCRATCH_ROOT/$2: a symlink is repointed, an empty real directory
# replaced, and a non-empty real directory exits 1.
link_into_scratch() {
  local link_path="$REPOSITORY_ROOT/$1" target="$SCRATCH_ROOT/$2"

  mkdir -p "$target"
  if [[ -d "$link_path" && ! -L "$link_path" ]]; then
    if [[ -n "$(ls -A "$link_path")" ]]; then
      echo "ERROR: $link_path is a non-empty real directory; move it aside before linking." >&2
      exit 1
    fi
    rmdir "$link_path"
  fi
  ln -sfn "$target" "$link_path"
  echo "  $link_path -> $target"
}

link_into_scratch datasets datasets
link_into_scratch ml/runs runs

# Project environments _______

ml_extras=(--extra "$TORCH_EXTRA")
[[ "$WANDB" == "1" ]] && ml_extras+=(--extra wandb)

# --python pins each venv to the located interpreter rather than whatever PATH resolves
(cd "$REPOSITORY_ROOT/data" && uv sync --python "$PYTHON_BINARY")
(cd "$REPOSITORY_ROOT/ml" && uv sync --python "$PYTHON_BINARY" "${ml_extras[@]}")

echo
echo "Setup complete: datasets/ -> $SCRATCH_ROOT/datasets, ml/runs/ -> $SCRATCH_ROOT/runs"
echo "Next: stage a step (README, Usage), then  just smoke  or  bash scripts/launch.sh ml-train ..."
