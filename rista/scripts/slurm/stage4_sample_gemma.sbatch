#!/bin/bash
#SBATCH --job-name=cybercti-s4-sample
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --array=0-7
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# Stage 4 sampling: Gemma 4 26B-A4B on one H200 per array task, one shard per task.
# Each selected frozen train item gets N_SAMPLES replies at the model card sampling,
# scored as they arrive. Replies that pass become SFT traces; per-item solve rates pick
# Stage 5 RL prompts. Shards come from scripts/stage4_select_items.py (RUN_DIR).
# Rows are appended to predictions_seed42.jsonl.partial as they finish, so a timeout
# keeps finished work; each task writes to its own shard_XX-<jobid> folder.
# 4 CPUs and 80G: r2 (job 1853468) used about 16 CPU-minutes per 39-minute task and at most
# 57 GB RSS. REPO defaults to the folder sbatch was called from; RUN_DIR may be absolute.
#
# Usage (from the repository root, after the selection job):
#   RUN_DIR=outputs/stage4/sampling/<run> sbatch [--array=0-7%4] [--dependency=afterok:<id>] \
#       scripts/slurm/stage4_sample_gemma.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage4}}
cd "$REPO"
mkdir -p slurm_logs

: "${RUN_DIR:?set RUN_DIR to the selection output folder}"
N_SAMPLES=${N_SAMPLES:-8}
SEED=${SEED:-42}
MAX_TOKENS=${MAX_TOKENS:-16384}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}

# Gemma 4 26B-A4B as pinned in configs/models.yaml (D1).
HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PARSER=gemma4
TEMP=1.0
EXTRA_BODY='{"top_k": 64, "top_p": 0.95}'

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"

SHARD=$(printf "%02d" "${SLURM_ARRAY_TASK_ID:-0}")
JOB_TAG="${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"
SHARD_FILE="$RUN_DIR/shard_${SHARD}.jsonl"
OUT_DIR="$RUN_DIR/shard_${SHARD}-${JOB_TAG}"
[ -s "$SHARD_FILE" ] || { echo "ERROR: missing $SHARD_FILE" >&2; exit 1; }
[ -s "$RUN_DIR/selection.json" ] || { echo "ERROR: missing $RUN_DIR/selection.json" >&2; exit 1; }
mkdir -p "$OUT_DIR"

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-${JOB_TAG}"
export XDG_CACHE_HOME="$REPO/.cache"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$JOBCACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions"
export VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"
export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
export OPENAI_API_KEY=local

echo "host=$(hostname) job=$JOB_TAG shard=$SHARD items=$(wc -l < "$SHARD_FILE") commit=$(git rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs pyproject.toml | wc -l)"
echo "n_samples=$N_SAMPLES seed=$SEED max_tokens=$MAX_TOKENS concurrency=$CONCURRENCY"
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
    > "slurm_logs/gpu-util-${JOB_TAG}.csv" &
SMI_PID=$!

PORT=$((20000 + (${SLURM_ARRAY_JOB_ID:-$$} % 9000) + ${SLURM_ARRAY_TASK_ID:-0}))
LOG="slurm_logs/vllm-s4-${JOB_TAG}.log"
setsid "$VENV_VLLM/bin/vllm" serve "$HF_ID" \
    --revision "$REV" --served-model-name "$HF_ID" --port "$PORT" \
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

"$PY_MAIN" -m cybercti.eval \
    --benchmark "$SHARD_FILE" \
    --catalog-dir "$CATALOG_DIR" \
    --model "$HF_ID" \
    --base-url "http://localhost:$PORT/v1" \
    --api-key-env OPENAI_API_KEY \
    --seeds "$SEED" \
    --n-samples "$N_SAMPLES" \
    --temperature "$TEMP" \
    --max-tokens "$MAX_TOKENS" \
    --concurrency "$CONCURRENCY" \
    --reasoning-parser "$PARSER" \
    --extra-body "$EXTRA_BODY" \
    --output-dir "$OUT_DIR"
echo "[$(date +%T)] shard $SHARD done"
