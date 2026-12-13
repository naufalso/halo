#!/bin/bash
#SBATCH --job-name=cybercti-s4-gen-build
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4 Task D, step 3 (CPU): filter Gemma's general replies, decontaminate, draw the
# mix, write general_sft.jsonl, chat_read_sample.jsonl, report.md, sources_fragment.yaml.
# Usage: GPU_JOB=<id> GPU_HOURS=<h> sbatch scripts/slurm/stage4_general_build.sbatch
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs
OUT_DIR=${OUT_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/general}
SEED=${SEED:-42}
MATH_FORMAT=${MATH_FORMAT:-boxed}
MIX=${MIX:-shares}
export PYTHONPATH="$REPO/src"
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cybercti-genb-${SLURM_JOB_ID:-local}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) start=$(date -u +%FT%TZ)"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/stage4_general_build.py \
    --out-dir "$OUT_DIR" --seed "$SEED" --math-format "$MATH_FORMAT" --workers 8 \
    --gpu-job "${GPU_JOB:-}" --gpu-hours "${GPU_HOURS:-}" --gpu-note "${GPU_NOTE:-}" --mix "$MIX"
echo "done end=$(date -u +%FT%TZ)"
