#!/usr/bin/env bash

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ADKIT_ENV_DIR="${ADKIT_ENV_DIR:-/scratch-shared/$USER/adkit-envs/grace}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch-shared/$USER/uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch-shared/$USER/cache}"
export HF_HOME="${HF_HOME:-/scratch-shared/$USER/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/scratch-shared/$USER/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/scratch-shared/$USER/matplotlib}"

if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not available on PATH." >&2
    echo "Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

mkdir -p \
    "$ADKIT_ENV_DIR" \
    "$UV_CACHE_DIR" \
    "$XDG_CACHE_HOME" \
    "$HF_HOME" \
    "$TORCH_HOME" \
    "$MPLCONFIGDIR"

echo "Project: $PROJECT_DIR"
echo "Environment: $ADKIT_ENV_DIR"
echo "Python: $PYTHON_VERSION"

uv python install "$PYTHON_VERSION"
UV_PROJECT_ENVIRONMENT="$ADKIT_ENV_DIR" \
    uv sync --project "$PROJECT_DIR" --extra grace --no-dev

"$ADKIT_ENV_DIR/bin/python" -c \
    "import atomdefectkit; print('AtomDefectKit:', atomdefectkit.__file__)"
"$ADKIT_ENV_DIR/bin/python" -c \
    "import tensorpotential; print('tensorpotential:', tensorpotential.__file__)"

echo "AtomDefectKit GRACE environment is ready."
