#!/bin/bash
#SBATCH --job-name=cybercti-sft1-build
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Scale-up v2: build the SFT Stage 1 file (scripts/scaleup_build_sft_stage1.py). CPU only.
#   sbatch scripts/slurm/scaleup_build_sft_stage1.sbatch
#   smoke: OUT=<scratch dir> RLVR_OUT=<scratch dir>/reserved_items.jsonl \
#          EXTRA="--limit 200 --against <one small file>" sbatch scripts/slurm/scaleup_build_sft_stage1.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

OUT=${OUT:-$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/sft_stage1}
RLVR_OUT=${RLVR_OUT:-$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/rlvr_v2/reserved_items.jsonl}
EXTRA=${EXTRA:-}
PY_MAIN=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python

export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cybercti-$SLURM_JOB_ID"
export PYTHONPATH="$REPO/src"
export CYBERCTI_RAW_DIR=$PROJECT_DIR/workspace/CyberCTI/data/raw
mkdir -p "$XDG_CACHE_HOME" "$OUT"

echo "host=$(hostname) job=$SLURM_JOB_ID commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain | wc -l)"
# shellcheck disable=SC2086
"$PY_MAIN" -u scripts/scaleup_build_sft_stage1.py --out "$OUT" --rlvr-out "$RLVR_OUT" --seed 42 $EXTRA
rm -rf "$XDG_CACHE_HOME"
