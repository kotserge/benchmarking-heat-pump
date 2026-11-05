# shellcheck shell=bash
# Environment a run needs on any machine (a node without a scheduler, or a Slurm compute node).
# Sourced by setup.sh, launch.sh and scripts/slurm/; sourcing only sets exports and defines
# functions.
#
# Usage: source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
#
# Knobs (environment, set before sourcing):
#   SCRATCH_ROOT      where datasets/ and ml/runs/ point after setup.sh (default: the directory
#                     the ml/runs symlink points into, else /scratch/$USER/<repository name>)
#   OMP_NUM_THREADS   BLAS/OMP threads per process (default 8)
#
# References: adapted from sciml-template (sibling repository), scripts/env.sh.

# Paths _______

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPOSITORY_ROOT

# An existing ml/runs symlink names the scratch root, so a later shell needs no knob
if [[ -z "${SCRATCH_ROOT:-}" && -L "$REPOSITORY_ROOT/ml/runs" ]]; then
  SCRATCH_ROOT="$(dirname "$(readlink -f "$REPOSITORY_ROOT/ml/runs")")"
fi
SCRATCH_ROOT="${SCRATCH_ROOT:-/scratch/$USER/$(basename "$REPOSITORY_ROOT")}"
export SCRATCH_ROOT

# Runtime _______

# POSIX file locks deadlock read-only HDF5 opens on parallel filesystems once DDP ranks share a file
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# A run never re-syncs its environment or downloads a managed Python; setup.sh builds both
export UV_NO_SYNC=1
export UV_PYTHON_DOWNLOADS=never

# Both places bootstrap_uv may install uv
export PATH="$HOME/.uv-bootstrap/bin:$HOME/.local/bin:$PATH"

# Helpers _______

# Set PYTHON_BINARY to the first python3.12, python3 or python on PATH and print its version.
# Returns 1 when none is found or the one found is older than 3.12.
locate_python() {
  PYTHON_BINARY="$(command -v python3.12 || command -v python3 || command -v python || true)"
  if [[ -z "$PYTHON_BINARY" ]]; then
    echo "ERROR: no python3.12/python3/python on PATH." >&2
    return 1
  fi

  # The projects pin Python 3.12 (.python-version)
  if ! "$PYTHON_BINARY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)'; then
    echo "ERROR: $PYTHON_BINARY is $("$PYTHON_BINARY" --version 2>&1); the projects need Python >= 3.12." >&2
    return 1
  fi
  echo "Interpreter: $PYTHON_BINARY ($("$PYTHON_BINARY" --version))"
}

# Install uv in user space with interpreter $1 unless uv is on PATH: `pip --user`, falling back
# to a venv at $HOME/.uv-bootstrap on hosts that block user installs (PEP 668).
bootstrap_uv() {
  local python_binary="$1"
  if ! command -v uv >/dev/null 2>&1; then
    echo "Installing uv (user-space)..."
    "$python_binary" -m pip install --user -U uv \
      || { echo "--user pip blocked (PEP 668?); bootstrapping uv in a venv instead"; \
           "$python_binary" -m venv "$HOME/.uv-bootstrap"; \
           "$HOME/.uv-bootstrap/bin/pip" install -U uv; }
  fi
  echo "uv: $(command -v uv) ($(uv --version))"
}

# Return 1 with a message unless the editable sibling ../sciml-data-schema exists; without it
# `uv sync` fails with an unrelated resolver error.
require_schema_sibling() {
  local schema
  schema="$(dirname "$REPOSITORY_ROOT")/sciml-data-schema"
  if [[ ! -d "$schema" ]]; then
    echo "ERROR: sibling package missing: $schema (clone it next to this repository)." >&2
    return 1
  fi
  echo "schema sibling: $schema"
}

# Return 1 with a message unless project directory $1 has a .venv, so `uv run` never builds one.
require_project_env() {
  if [[ ! -d "$1/.venv" ]]; then
    echo "ERROR: no environment at $1/.venv; run scripts/setup.sh first." >&2
    return 1
  fi
}
