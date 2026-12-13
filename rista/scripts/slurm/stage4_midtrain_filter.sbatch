#!/bin/bash
#SBATCH --job-name=cybercti-s4-mt-filter
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4 mid-training (branch B), step 3: format, ID check, 13-gram decontamination,
# exact and near-duplicate removal; writes the corpus shards and judge_queue.jsonl.
#   RUN_NAME=r1 sbatch scripts/slurm/stage4_midtrain_filter.sbatch
#   (pilot: RUN_NAME=pilot EXTRA=--keep-thinking)
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

OUT_ROOT=${OUT_ROOT:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain}
RUN_NAME=${RUN_NAME:?set RUN_NAME}
SEEDS=${SEEDS:-$OUT_ROOT/seeds/seeds.jsonl}
OUT_DIR=${OUT_DIR:-$OUT_ROOT/corpus/$RUN_NAME}
EXTRA=${EXTRA:-}
INPUT_RUNS=${INPUT_RUNS:-$RUN_NAME}   # e.g. "r1 r2" to build one corpus from several runs
PY_MAIN=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python

export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cybercti-$SLURM_JOB_ID"
export PYTHONPATH="$REPO/src"
mkdir -p "$XDG_CACHE_HOME" "$OUT_DIR"

echo "host=$(hostname) job=$SLURM_JOB_ID run=$RUN_NAME commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain | wc -l)"
"$PY_MAIN" scripts/stage4_midtrain_filter.py --raw $(for r in $INPUT_RUNS; do ls "$OUT_ROOT"/gen/$r/shard_*/raw.jsonl; done) \
    --seeds "$SEEDS" --out-dir "$OUT_DIR" --seed 42 --workers 8 $EXTRA
rm -rf "$XDG_CACHE_HOME"
