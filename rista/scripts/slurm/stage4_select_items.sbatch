#!/bin/bash
#SBATCH --job-name=cybercti-s4-select
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4: pick the frozen train items to sample and write the shards.
# Usage: RUN_DIR=outputs/stage4/sampling/<run> [CONFIG=configs/stage4_sampling_rN.yaml] \
#     sbatch scripts/slurm/stage4_select_items.sbatch
# REPO defaults to the folder sbatch was called from (the worktree whose code runs).
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage4}}
cd "$REPO"
: "${RUN_DIR:?set RUN_DIR}"
CONFIG=${CONFIG:-configs/stage4_sampling.yaml}
export PYTHONPATH="$PWD/src"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/stage4_select_items.py --config "$CONFIG" --out "$RUN_DIR"
