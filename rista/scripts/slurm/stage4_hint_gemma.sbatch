#!/bin/bash
#SBATCH --job-name=cybercti-s4-hints
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4 work item B: hint rewrites (STaR rationalization) for never-solved SFT-pool items.
# One H200, one vLLM server for all steps:
#   1. prepare   hinted items from the never-solved list plus decoy-hint items (configs/stage4_hints.yaml)
#   2. generate  REPLIES hinted replies per item (cybercti.eval, sampling as in r1)
#   3. filter    rescore against the original item, decision 1 pass rules, leak filter, masking
#   4. recover   masked-answer recovery check (thinking off, RECOVERY_TRIES seeded tries) and
#                a no-notes control (cybercti.eval)
#   5. finalize  after the server stops: 13-gram decontamination, SFT rows, judge queue, report
#
# Usage (from the repository root):
#   OUT_DIR=<abs dir> [LIMIT_PER_TASK=3 DECOY_PER_TASK=3] sbatch [--time=01:00:00] scripts/slurm/stage4_hint_gemma.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs
export GIT_OPTIONAL_LOCKS=0

: "${OUT_DIR:?set OUT_DIR to the output folder}"
CONFIG=${CONFIG:-configs/stage4_hints.yaml}
LIMIT_PER_TASK=${LIMIT_PER_TASK:-0}
DECOY_PER_TASK=${DECOY_PER_TASK:-0}
SEED=${SEED:-42}
REPLIES=${REPLIES:-2}
RECOVERY_TRIES=${RECOVERY_TRIES:-3}
MAX_TOKENS=${MAX_TOKENS:-16384}
RECOVERY_MAX_TOKENS=${RECOVERY_MAX_TOKENS:-2048}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}

# Gemma 4 26B-A4B as pinned in configs/models.yaml (D1), served as in stage4_sample_gemma.sbatch.
HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PARSER=gemma4
TEMP=1.0
EXTRA_BODY='{"top_k": 64, "top_p": 0.95}'
RECOVERY_EXTRA_BODY='{"top_k": 64, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": false}}'

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"

JOB_TAG="${SLURM_JOB_ID:-local}"
mkdir -p "$OUT_DIR"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-hints-${JOB_TAG}"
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

T0=$(date +%s)
echo "host=$(hostname) job=$JOB_TAG out=$OUT_DIR commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"
echo "limit_per_task=$LIMIT_PER_TASK decoy_per_task=$DECOY_PER_TASK replies=$REPLIES recovery_tries=$RECOVERY_TRIES seed=$SEED max_tokens=$MAX_TOKENS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

"$PY_MAIN" scripts/stage4_hint_rewrites.py prepare --config "$CONFIG" --out-dir "$OUT_DIR" --seed "$SEED" \
    --limit-per-task "$LIMIT_PER_TASK" --decoy-per-task "$DECOY_PER_TASK"

VLLM_PID=""
SMI_PID=""
cleanup() {
    if [ -n "$VLLM_PID" ]; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
        VLLM_PID=""
    fi
    [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null || true
    SMI_PID=""
}
trap 'cleanup; rm -rf "$JOBCACHE"' EXIT

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
    > "slurm_logs/gpu-util-hints-${JOB_TAG}.csv" &
SMI_PID=$!

PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
BASE_URL="http://localhost:$PORT/v1"
LOG="slurm_logs/vllm-s4-hints-${JOB_TAG}.log"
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

echo "[$(date +%T)] generate"
"$PY_MAIN" -m cybercti.eval \
    --benchmark "$OUT_DIR/hinted_items.jsonl" \
    --catalog-dir "$CATALOG_DIR" \
    --model "$HF_ID" --base-url "$BASE_URL" --api-key-env OPENAI_API_KEY \
    --seeds "$SEED" --n-samples "$REPLIES" \
    --temperature "$TEMP" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
    --reasoning-parser "$PARSER" --extra-body "$EXTRA_BODY" \
    --output-dir "$OUT_DIR/gen"

echo "[$(date +%T)] filter"
"$PY_MAIN" scripts/stage4_hint_rewrites.py filter --config "$CONFIG" --out-dir "$OUT_DIR" --seed "$SEED" \
    --gen-dir "$OUT_DIR/gen" --base-url "$BASE_URL"

REC_ARGS=()
if [ -s "$OUT_DIR/recovery_items.jsonl" ]; then
    echo "[$(date +%T)] recover"
    "$PY_MAIN" -m cybercti.eval \
        --benchmark "$OUT_DIR/recovery_items.jsonl" \
        --catalog-dir "$CATALOG_DIR" \
        --model "$HF_ID" --base-url "$BASE_URL" --api-key-env OPENAI_API_KEY \
        --seeds "$SEED" --n-samples "$RECOVERY_TRIES" \
        --temperature "$TEMP" --max-tokens "$RECOVERY_MAX_TOKENS" --concurrency "$CONCURRENCY" \
        --reasoning-parser "$PARSER" --extra-body "$RECOVERY_EXTRA_BODY" \
        --output-dir "$OUT_DIR/recovery"
    REC_ARGS=(--rec-dir "$OUT_DIR/recovery")
fi

cleanup
GPU_HOURS=$(awk -v s="$(( $(date +%s) - T0 ))" 'BEGIN { printf "%.2f", s / 3600 }')
echo "[$(date +%T)] server stopped; GPU hours until now $GPU_HOURS; finalize"
"$PY_MAIN" scripts/stage4_hint_rewrites.py finalize --config "$CONFIG" --out-dir "$OUT_DIR" --seed "$SEED" \
    --gen-dir "$OUT_DIR/gen" ${REC_ARGS[@]+"${REC_ARGS[@]}"} --gpu-hours "$GPU_HOURS"
echo "[$(date +%T)] done; total job hours $(awk -v s="$(( $(date +%s) - T0 ))" 'BEGIN { printf "%.2f", s / 3600 }')"
