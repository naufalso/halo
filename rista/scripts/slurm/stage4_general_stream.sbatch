#!/bin/bash
#SBATCH --job-name=cybercti-s4-gen-stream
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4 Task D, step 1 (CPU, network): stream Nemotron prompts at pinned revisions.
# Reads a few hundred MB, never whole splits. Writes prompts_{math,stem,chat}.jsonl and
# stream_report.json to OUT_DIR/prompts.
# Usage: sbatch scripts/slurm/stage4_general_stream.sbatch
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs
OUT_DIR=${OUT_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/general}
SEED=${SEED:-42}
V1_REV=74e23eb6f830fef4a9e96a92f6f6262214cbb9a8
IFC_REV=53cb67a8ecb33dc445f9f3a2d23460d02ec7c3c6

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-gen-${SLURM_JOB_ID:-local}"
mkdir -p "$JOBCACHE"
trap 'rm -rf "$JOBCACHE"' EXIT
export XDG_CACHE_HOME="$JOBCACHE"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$REPO/src"

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) start=$(date -u +%FT%TZ)"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/stage4_general_stream.py \
    --out "$OUT_DIR/prompts" --seed "$SEED" \
    --v1-revision "$V1_REV" --ifc-revision "$IFC_REV"
echo "done end=$(date -u +%FT%TZ)"
