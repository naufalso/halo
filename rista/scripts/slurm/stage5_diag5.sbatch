#!/bin/bash
#SBATCH --job-name=cybercti-s5-diag5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 diagnostic, fifth iteration: reply loss of 32 Stage 4 rows under three renderings of a title-only
# chat turn (hub thinking-off empty channel, no channel, thinking on with no channel), under vLLM.
# Needs outputs/stage5/diag/s4_gen_context.jsonl from stage5_diag4.sbatch.
# Usage: sbatch scripts/slurm/stage5_diag5.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
DIAG=$PWD/outputs/stage5/diag
MODEL=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PY=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm/bin/python
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5-${SLURM_JOB_ID:-local}"; mkdir -p "$JOBCACHE"
trap 'rm -rf "$JOBCACHE"' EXIT
export HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="$JOBCACHE/vllm" XDG_CACHE_HOME="$JOBCACHE"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
"$PY" scripts/stage5_tokenize_render_ab.py --model "$MODEL" --rows "$DIAG/s4_gen_context.jsonl" \
    --sample "$DIAG/s4_sample64_r1.jsonl" --out "$DIAG/vllm_inputs_render_ab.jsonl" || exit 1
"$PY" scripts/stage5_vllm_loss.py --model "$MODEL" --inputs "$DIAG/vllm_inputs_render_ab.jsonl" \
    --out "$DIAG/vllm_loss_render_ab.jsonl" > "$DIAG/logs/vllm_render_ab.log" 2>&1
rc=$?; grep -A20 "^groups" "$DIAG/logs/vllm_render_ab.log"; [ $rc -ne 0 ] && grep -B5 -A25 Traceback "$DIAG/logs/vllm_render_ab.log" | tail -40
echo "[vllm] exit=$rc"
