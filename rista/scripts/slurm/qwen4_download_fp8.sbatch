#!/bin/bash
#SBATCH --job-name=qwen4-dl
#SBATCH --partition=prod
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
# Download Qwen/Qwen4-35B-A3B-FP8 (Hub head) into the shared HF cache with the existing login and record the revision.
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI
source .env >/dev/null 2>&1
export HF_HOME=$PROJECT_DIR/hf_home HF_HUB_ENABLE_HF_TRANSFER=0
OUT=outputs/coordinator/qwen4_eval
t0=$(date +%s)
.venv/bin/hf download Qwen/Qwen4-35B-A3B-FP8 --max-workers 8 > /dev/null
M=$HF_HOME/hub/models--Qwen--Qwen4-35B-A3B-FP8
REV=$(cat "$M/refs/main")
echo "revision $REV, $(( $(date +%s) - t0 ))s, $(du -shL "$M/snapshots/$REV" | cut -f1)"
echo "{\"repo\": \"Qwen/Qwen4-35B-A3B-FP8\", \"revision\": \"$REV\", \"downloaded_at\": \"$(date -Is)\"}" > "$OUT/model_revision.json"
ls "$M/snapshots/$REV"
