#!/usr/bin/env bash
#SBATCH --job-name=adk-monbtavw-grace
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=48:00:00
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ADKIT_ENV_DIR="${ADKIT_ENV_DIR:-/scratch-shared/$USER/adkit-envs/grace}"
RUN_ROOT="${RUN_ROOT:-/scratch-shared/$USER/adkit-runs/MoNbTaVW-grace}"
JOB_DIR="${RUN_ROOT}/${SLURM_JOB_ID:-manual}"
RESULTS_DIR="${JOB_DIR}/results"
PYTHON="${ADKIT_ENV_DIR}/bin/python"
WORKFLOW_SCRIPT="${PROJECT_DIR}/scripts/run_alloy_monbtavw_grace.py"

export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch-shared/$USER/uv-cache}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/scratch-shared/$USER/cache}"
export HF_HOME="${HF_HOME:-/scratch-shared/$USER/huggingface}"
export TORCH_HOME="${TORCH_HOME:-/scratch-shared/$USER/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/scratch-shared/$USER/matplotlib}"
export MPLBACKEND="Agg"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

mkdir -p "$RESULTS_DIR" "$UV_CACHE_DIR" "$XDG_CACHE_HOME"

if [[ ! -x "$PYTHON" ]]; then
    echo "AtomDefectKit GRACE environment not found: $ADKIT_ENV_DIR" >&2
    echo "Install it on the login node before submitting this job." >&2
    exit 1
fi

if [[ ! -f "$WORKFLOW_SCRIPT" ]]; then
    echo "Workflow script not found: $WORKFLOW_SCRIPT" >&2
    exit 1
fi

echo "Host: $(hostname)"
echo "Project: $PROJECT_DIR"
echo "Python: $PYTHON"
echo "Results: $RESULTS_DIR"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-not set}"

"$PYTHON" -c "import atomdefectkit; print('AtomDefectKit:', atomdefectkit.__file__)"
"$PYTHON" -c "import tensorpotential; print('tensorpotential:', tensorpotential.__file__)"
nvidia-smi || true

ARGS=(
    --working-dir "$RESULTS_DIR"
    --model-name "${GRACE_MODEL:-GRACE-1L-OMAT-medium-ft-AM}"
    --seed "${ALLOY_SEED:-42}"
    --neb-replicas "${NEB_REPLICAS:-11}"
)

if [[ "${QUICK:-0}" == "1" ]]; then
    ARGS+=(--skip-elastic --skip-vacancies --skip-stacking-fault --skip-peierls)
else
    [[ "${SKIP_VACANCIES:-0}" == "1" ]] && ARGS+=(--skip-vacancies)
    [[ "${SKIP_STACKING_FAULT:-0}" == "1" ]] && ARGS+=(--skip-stacking-fault)
    [[ "${SKIP_PEIERLS:-0}" == "1" ]] && ARGS+=(--skip-peierls)
    if [[ "${SKIP_ELASTIC:-0}" == "1" && "${SKIP_PEIERLS:-0}" == "1" ]]; then
        ARGS+=(--skip-elastic)
    fi
fi

cd "$JOB_DIR"
srun "$PYTHON" "$WORKFLOW_SCRIPT" "${ARGS[@]}"

echo "Workflow complete: $RESULTS_DIR"
