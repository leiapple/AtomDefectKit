#!/usr/bin/env bash
#SBATCH --job-name=adk-W-Ta-int
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=18

# W-Ta substitutional interaction map with GRACE-2L-OMAT (demo/interaction_W_Ta_grace.py).
# Uses its own development environment, .venv-intenergy-dev, so it does not touch
# the environments of the benchmark runs. Rerunning the job resumes finished sites.
#
#   cd AtomDefectKit && git switch intenergy
#   sbatch scripts/slurm_interaction_W_Ta.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$PWD}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${SCRATCH:-$HOME}/uv-cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SCRATCH:-$HOME}/matplotlib}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-.venv-intenergy-dev}"
export DEVICE="${DEVICE:-cuda}"
export WORKING_DIR="${WORKING_DIR:-W_Ta_grace2l}"

cd "$PROJECT_DIR"
echo "Branch: $(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)"
echo "Virtual environment: $UV_PROJECT_ENVIRONMENT"

uv python install 3.11
uv sync --extra grace
uv run --extra grace python -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
uv run --extra grace python demo/interaction_W_Ta_grace.py
