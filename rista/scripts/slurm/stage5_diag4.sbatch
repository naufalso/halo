#!/bin/bash
#SBATCH --job-name=cybercti-s5-diag4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 diagnostic, fourth iteration: untrained-model loss of Stage 4 rewritten rows (32 of sample64_r1)
# as the reply in (a) their exact generation request, (b) a title-only request, (c) plain text, under vLLM.
# Usage: sbatch scripts/slurm/stage5_diag4.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
REPO=$PWD; DIAG=$REPO/outputs/stage5/diag; S4=$PROJECT_DIR/workspace/CyberCTI-stage4
MODEL=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PY=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm/bin/python
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5-${SLURM_JOB_ID:-local}"; mkdir -p "$JOBCACHE"
trap 'rm -rf "$JOBCACHE"' EXIT
export HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="$JOBCACHE/vllm" XDG_CACHE_HOME="$JOBCACHE"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
"$PY" scripts/stage5_gen_context_rows.py --sample "$DIAG/s4_sample64_r1.jsonl" --seeds "$S4/outputs/stage4/midtrain/seeds/seeds.jsonl" \
    --config "$S4/configs/stage4_midtrain.yaml" --out "$DIAG/s4_gen_context.jsonl" --rows 32 || exit 1
"$PY" scripts/stage5_tokenize_chat_rows.py --model "$MODEL" --rows "$DIAG/s4_gen_context.jsonl" \
    --sample "$DIAG/s4_sample64_r1.jsonl" --out "$DIAG/vllm_inputs_s4ctx.jsonl" || exit 1
"$PY" scripts/stage5_vllm_loss.py --model "$MODEL" --inputs "$DIAG/vllm_inputs_s4ctx.jsonl" \
    --out "$DIAG/vllm_loss_s4ctx.jsonl" > "$DIAG/logs/vllm_s4ctx.log" 2>&1
rc=$?; grep -A40 "^groups" "$DIAG/logs/vllm_s4ctx.log"; [ $rc -ne 0 ] && grep -B5 -A25 Traceback "$DIAG/logs/vllm_s4ctx.log" | tail -40
echo "[vllm] exit=$rc"
