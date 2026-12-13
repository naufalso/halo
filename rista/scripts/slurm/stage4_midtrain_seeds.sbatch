#!/bin/bash
#SBATCH --job-name=cybercti-s4-mt-seeds
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4 mid-training (branch B), step 1: seed records from train-split sources,
# the exclusion counts and the seed-level 13-gram check. CPU only.
#   sbatch scripts/slurm/stage4_midtrain_seeds.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY_MAIN="$MAIN_REPO/.venv/bin/python"
OUT_DIR=${OUT_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain/seeds}
SEED=${SEED:-42}
DATE_FIELD=${DATE_FIELD:-created}

export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cybercti-$SLURM_JOB_ID"
export PYTHONPATH="$REPO/src"
export CYBERCTI_RAW_DIR=$PROJECT_DIR/workspace/CyberCTI/data/raw
mkdir -p "$XDG_CACHE_HOME" "$OUT_DIR"

echo "host=$(hostname) job=$SLURM_JOB_ID commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain | wc -l)"
"$PY_MAIN" -m py_compile scripts/stage4_midtrain_lib.py scripts/stage4_midtrain_seeds.py
"$PY_MAIN" scripts/stage4_midtrain_seeds.py --out-dir "$OUT_DIR" --seed "$SEED" \
    --catalog-date-field "$DATE_FIELD" --workers 8
rm -rf "$XDG_CACHE_HOME"
