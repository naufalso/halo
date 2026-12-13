#!/bin/bash
#SBATCH --job-name=cybercti-s4-gen-gemma
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4 Task D, step 2: Gemma 4 26B-A4B replies (thinking on) to the general prompts,
# on one H200. vLLM serving copied from stage4_sample_gemma.sbatch. A preflight of about
# 30 requests runs first; the job stops if replies carry no reasoning. Rows are appended
# to generations.jsonl.partial, and a resubmit continues where a timeout stopped.
# Usage: sbatch scripts/slurm/stage4_general_generate.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

OUT_DIR=${OUT_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/general}
SEED=${SEED:-42}
N_MATH=${N_MATH:-2}
MATH_FORMAT=${MATH_FORMAT:-boxed}
CHAT_MODE=${CHAT_MODE:-first_turn}
MAX_TOKENS=${MAX_TOKENS:-16384}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}

HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PARSER=gemma4

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
GEN_DIR="$OUT_DIR/generations"
mkdir -p "$GEN_DIR"
[ -s "$OUT_DIR/prompts/prompts_math.jsonl" ] || { echo "ERROR: run the stream job first" >&2; exit 1; }

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-gen-${JOB_TAG}"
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

{
    echo "job=$JOB_TAG host=$(hostname) start=$(date -u +%FT%TZ)"
    echo "commit=$(git --no-optional-locks rev-parse HEAD)"
    echo "dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | tr '\n' ' ')"
    sha256sum scripts/stage4_general_*.py scripts/slurm/stage4_general_generate.sbatch
    echo "model=$HF_ID rev=$REV parser=$PARSER seed=$SEED n_math=$N_MATH math_format=$MATH_FORMAT chat_mode=$CHAT_MODE"
    echo "temperature=1.0 top_p=0.95 top_k=64 max_tokens=$MAX_TOKENS max_model_len=$MAX_MODEL_LEN concurrency=$CONCURRENCY"
} | tee "$GEN_DIR/run_${JOB_TAG}.txt"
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
    > "slurm_logs/gpu-util-gen-${JOB_TAG}.csv" &
SMI_PID=$!

PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
LOG="slurm_logs/vllm-s4-gen-${JOB_TAG}.log"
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

GEN_ARGS=(--prompt-dir "$OUT_DIR/prompts" --out-dir "$GEN_DIR" --base-url "http://localhost:$PORT/v1"
    --model "$HF_ID" --seed "$SEED" --n-math "$N_MATH" --math-format "$MATH_FORMAT"
    --chat-mode "$CHAT_MODE" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY")
"$PY_MAIN" scripts/stage4_general_generate.py "${GEN_ARGS[@]}" --preflight 30
"$PY_MAIN" scripts/stage4_general_generate.py "${GEN_ARGS[@]}"
echo "[$(date +%T)] generation done end=$(date -u +%FT%TZ)"
