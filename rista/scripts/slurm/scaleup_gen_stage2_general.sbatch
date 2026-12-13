#!/bin/bash
#SBATCH --job-name=cybercti-su-s2gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# Scale-Up SFT Stage 2: Gemma 4 26B-A4B thinking-on replies for 40k general prompts.
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

PROMPTS_JSONL=${PROMPTS_JSONL:-$REPO/data/raw/scaleup/general/sft_stage2_general_prompts.jsonl}
OUT_ROOT=${OUT_ROOT:-$REPO/outputs/scaleup/sft_stage2_general}
NUM_SHARDS=${NUM_SHARDS:-4}
SEED=${SEED:-42}
MAX_TOKENS=${MAX_TOKENS:-8192}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
CONCURRENCY=${CONCURRENCY:-256}
DEADLINE_MIN=${DEADLINE_MIN:-165}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}

HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PARSER=gemma4

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"

SHARD="${SLURM_ARRAY_TASK_ID:-0}"
JOB_TAG="${SLURM_ARRAY_JOB_ID:-local}_${SHARD}"
OUT_DIR="$OUT_ROOT/shard_${SHARD}"
[ -s "$PROMPTS_JSONL" ] || { echo "ERROR: missing $PROMPTS_JSONL" >&2; exit 1; }
mkdir -p "$OUT_DIR"

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s2gen-${JOB_TAG}"
export XDG_CACHE_HOME="$JOBCACHE/xdg"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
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

{
    echo "job=$JOB_TAG host=$(hostname) shard=$SHARD/$NUM_SHARDS start=$(date -u +%FT%TZ)"
    echo "commit=$(git --no-optional-locks rev-parse HEAD)"
    echo "dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | tr '\n' ' ')"
    sha256sum scripts/scaleup_gen_stage2_general.py scripts/slurm/scaleup_gen_stage2_general.sbatch
    echo "model=$HF_ID rev=$REV parser=$PARSER seed=$SEED max_tokens=$MAX_TOKENS max_model_len=$MAX_MODEL_LEN concurrency=$CONCURRENCY"
} | tee "$OUT_DIR/run_${JOB_TAG}.txt"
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
    > "slurm_logs/gpu-util-s2gen-${JOB_TAG}.csv" &
SMI_PID=$!

PORT=$((20000 + (${SLURM_ARRAY_JOB_ID:-$$} % 9000) + ${SHARD}))
LOG="slurm_logs/vllm-s2gen-${JOB_TAG}.log"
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

PREFLIGHT_COUNT=$( [ "${SLURM_ARRAY_TASK_ID:-0}" = "0" ] && echo 20 || echo 0 )
GEN_ARGS=(
    --prompts-jsonl "$PROMPTS_JSONL"
    --out-dir "$OUT_DIR"
    --base-url "http://localhost:$PORT/v1"
    --model "$HF_ID"
    --seed "$SEED"
    --shard-index "$SHARD"
    --num-shards "$NUM_SHARDS"
    --concurrency "$CONCURRENCY"
    --max-tokens "$MAX_TOKENS"
    --deadline-min "$DEADLINE_MIN"
)
if [ "$PREFLIGHT_COUNT" -gt 0 ]; then
    "$PY_MAIN" scripts/scaleup_gen_stage2_general.py "${GEN_ARGS[@]}" --preflight "$PREFLIGHT_COUNT"
fi
"$PY_MAIN" scripts/scaleup_gen_stage2_general.py "${GEN_ARGS[@]}"
echo "[$(date +%T)] shard $SHARD done end=$(date -u +%FT%TZ)"
