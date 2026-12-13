#!/bin/bash
#SBATCH --job-name=cybercti-scaleup-hf
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Phase 1 Step 1b (CPU + network): stage HF domain/CTI/log corpora and build
# zero-overlap general replay / RL pools from Nemotron-Cascade-2 + RL-Math.
set +u +x
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
source .env >/dev/null 2>&1
set -euo pipefail

mkdir -p slurm_logs outputs/scaleup data/raw/scaleup
export XDG_CACHE_HOME="$REPO/.cache"
export HF_HOME="$REPO/.cache/huggingface"
export TRITON_CACHE_DIR="$REPO/.cache/triton/autotune"
export TORCHINDUCTOR_CACHE_DIR="$REPO/.cache/torchinductor"
export TORCH_EXTENSIONS_DIR="$REPO/.cache/torch_extensions"
export HF_HUB_OFFLINE=0
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$REPO/src"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) start=$(date -u +%FT%TZ)"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/scaleup_fetch_hf.py --seed "${SEED:-42}"
echo "done end=$(date -u +%FT%TZ)"
