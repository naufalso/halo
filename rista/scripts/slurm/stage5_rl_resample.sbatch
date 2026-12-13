#!/bin/bash
#SBATCH --job-name=cybercti-s5rl-resample
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --array=0-7
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# Stage 5 RL hardness gate, step 1 of 2: re-sample the RL items on the start checkpoint.
# One H200 per array task, one shard per task (shards from `scripts/stage5_rl_gate.py shards`). The full
# checkpoint is served with vLLM as the Stage 5 eval serves it (base snapshot tokenizer, gemma4 reasoning parser,
# thinking on), and every item gets N_SAMPLES replies with the RL rollout sampling: temperature 1.0 and no
# top-p, top-k or min-p cut. The cuts are stated because vLLM fills an omitted one from the checkpoint's
# generation_config.json (top_k 64, top_p 0.95), and Halo's rollout client states them too. The completion
# cap is the run's (MAX_TOKENS, 8192), so a reply that training would truncate counts as a fail here.
# Rows are scored as they arrive (python -m cybercti.eval) and appended to a .partial file, so a timeout keeps
# finished work. Step 2: `scripts/stage5_rl_gate.py select` (scripts/slurm/stage5_rl_gate_select.sbatch).
#
# Usage (from this worktree's root):
#   CKPT=/path/to/checkpoint-N NAME=<start name> sbatch scripts/slurm/stage5_rl_resample.sbatch
# Variables: CKPT (full checkpoint dir, or a run folder with exactly one checkpoint-<N>), NAME (output folder
# under GATE_ROOT, default $RL_OUT/gate), SHARDS (shard folder, default $RL_OUT/gate/shards_v2_clean), N_SAMPLES (8),
# MAX_TOKENS (8192), CONCURRENCY (256).
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_rl_gate.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${CKPT:?set CKPT to a full checkpoint directory}"
: "${NAME:?set NAME}"
RL_OUT=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/rl
SHARDS=${SHARDS:-$RL_OUT/gate/shards_v2_clean}
N_SAMPLES=${N_SAMPLES:-8}
SEED=${SEED:-42}
MAX_TOKENS=${MAX_TOKENS:-8192}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}
TEMP=1.0
EXTRA_BODY='{"top_k": -1, "top_p": 1.0, "min_p": 0.0}'

REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV
PARSER=gemma4
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"

# CKPT may be a run folder with exactly one checkpoint-<N>, resolved at job start (as stage5_eval_checkpoint.sbatch).
if [ ! -f "$CKPT/config.json" ]; then
    mapfile -t SUBS < <(ls -d "$CKPT"/checkpoint-* 2>/dev/null)
    if [ "${#SUBS[@]}" -eq 1 ]; then CKPT="${SUBS[0]}"; echo "CKPT resolved to $CKPT"; fi
fi
[ -f "$CKPT/config.json" ] || { echo "ERROR: $CKPT has no config.json" >&2; exit 1; }
SHARD=$(printf "%02d" "${SLURM_ARRAY_TASK_ID:-0}")
JOB_TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SLURM_ARRAY_TASK_ID:-0}"
SHARD_FILE="$SHARDS/shard_${SHARD}.jsonl"
# GATE_ROOT: parent of the output folder (default $RL_OUT/gate).
RUN_DIR="${GATE_ROOT:-$RL_OUT/gate}/$NAME"
OUT_DIR="$RUN_DIR/shard_${SHARD}-${JOB_TAG}"
[ -s "$SHARD_FILE" ] || { echo "ERROR: missing $SHARD_FILE" >&2; exit 1; }
mkdir -p "$OUT_DIR"

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5rl-${JOB_TAG}"
export XDG_CACHE_HOME="$JOBCACHE/xdg"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$JOBCACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions"
export VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"
export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
export OPENAI_API_KEY=local

echo "host=$(hostname) job=$JOB_TAG shard=$SHARD items=$(wc -l < "$SHARD_FILE") commit=$(git rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"
echo "ckpt=$CKPT n_samples=$N_SAMPLES max_tokens=$MAX_TOKENS temp=$TEMP extra_body=$EXTRA_BODY"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

VLLM_PID=""
SMI_PID=""
cleanup() {
    if [ -n "$VLLM_PID" ]; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
    fi
    [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null || true
    rm -rf "$JOBCACHE"
}
trap cleanup EXIT

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
    > "slurm_logs/gpu-util-s5rl-resample-${JOB_TAG}.csv" &
SMI_PID=$!

PORT=$((20000 + (${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$$}} % 9000) + ${SLURM_ARRAY_TASK_ID:-0}))
LOG="slurm_logs/vllm-s5rl-resample-${JOB_TAG}.log"
setsid "$VENV_VLLM/bin/vllm" serve "$CKPT" --served-model-name ckpt --tokenizer "$BASE_SNAPSHOT" --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs "$CONCURRENCY" --seed "$SERVER_SEED" \
    --reasoning-parser "$PARSER" --language-model-only \
    --default-chat-template-kwargs '{"enable_thinking": true}' > "$LOG" 2>&1 &
VLLM_PID=$!

for i in $(seq 1 360); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
        echo "[$(date +%T)] server ready after ~$((i * 5))s"; break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "ERROR: vLLM exited early"; tail -n 60 "$LOG"; exit 1
    fi
    [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready after 30 min"; tail -n 60 "$LOG"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > "$OUT_DIR/served_models.json"
grep -q '"ckpt"' "$OUT_DIR/served_models.json" || { echo "ERROR: served list lacks ckpt"; exit 1; }

RC=0
"$PY_MAIN" -m cybercti.eval \
    --benchmark "$SHARD_FILE" \
    --catalog-dir "$CATALOG_DIR" \
    --model ckpt \
    --base-url "http://localhost:$PORT/v1" \
    --api-key-env OPENAI_API_KEY \
    --seeds "$SEED" \
    --n-samples "$N_SAMPLES" \
    --temperature "$TEMP" \
    --max-tokens "$MAX_TOKENS" \
    --concurrency "$CONCURRENCY" \
    --reasoning-parser "$PARSER" \
    --extra-body "$EXTRA_BODY" \
    --output-dir "$OUT_DIR" || RC=$?
echo "[$(date +%T)] shard $SHARD done (exit $RC)"
# Exit 3 means API or scorer errors, which stay in the rows as 0 scores and are counted by the select step.
[ "$RC" -eq 3 ] && RC=0
exit $RC
