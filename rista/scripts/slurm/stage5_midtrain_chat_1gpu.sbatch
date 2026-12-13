#!/bin/bash
#SBATCH --job-name=cybercti-s5-mtchat
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5: 25 LoRA steps on 1,000 random rows of Stage 4 mid-training v1-chat with the thinking-off template copy.
# Measures throughput of the chat-wrapped mid-training path and its step-1 loss, entropy and gradient norm.
# Usage: sbatch scripts/slurm/stage5_midtrain_chat_1gpu.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
DIAG=$REPO/outputs/stage5/diag
SRC=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain/corpus/v1-chat
SMI_PID=""
cleanup() { [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null; rm -rf "$JOBCACHE"; }
trap cleanup EXIT
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
cat "$SRC"/corpus-0000*.jsonl | shuf -n 1000 --random-source=<(yes 42) > "$DIAG/midtrain_chat_1k.jsonl"
wc -l "$DIAG/midtrain_chat_1k.jsonl"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 15 > "$DIAG/logs/gpu-util-mtchat-${SLURM_JOB_ID:-local}.csv" &
SMI_PID=$!
t0=$(date +%s)
halo_exec --nv python scripts/training/sft.py "$REPO/configs/train/halo/stage5_tput_midtrain_chat_lora.yaml" > "$DIAG/logs/tput_midtrain_chat_lora.log" 2>&1
rc=$?
echo "[tput_midtrain_chat_lora] exit=$rc wall=$(( $(date +%s) - t0 ))s"
grep -o "{'loss'[^}]*}" "$DIAG/logs/tput_midtrain_chat_lora.log" | sed -E "s/.*'loss': '([^']*)', 'grad_norm': '([^']*)'.*'num_attended_tokens_seen': '([^']*)', 'entropy': '([^']*)', 'mean_token_accuracy': '([^']*)'.*/  loss=\1 gn=\2 tok=\3 ent=\4 acc=\5/"
grep -o " 5/25 \[[0-9:]*\|25/25 \[[0-9:]*" "$DIAG/logs/tput_midtrain_chat_lora.log" | head -2
[ $rc -ne 0 ] && grep -E "Error|error" "$DIAG/logs/tput_midtrain_chat_lora.log" | tail -5
echo done
