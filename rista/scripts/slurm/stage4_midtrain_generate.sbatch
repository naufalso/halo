#!/bin/bash
#SBATCH --job-name=cybercti-s4-mt-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# Stage 4 mid-training (branch B): Gemma 4 26B-A4B rewrites of train-split seed
# records, one H200 per array task, one shard per task. vLLM set up exactly as
# scripts/slurm/stage4_sample_gemma.sbatch (same model, revision, parser, flags).
#
# Pilot (1 GPU, thinking on and off):
#   PILOT=1 THINKING=both RUN_NAME=pilot sbatch --array=0 --time=01:00:00 \
#       scripts/slurm/stage4_midtrain_generate.sbatch
# Full run (4 GPUs):
#   RUN_NAME=r1 NUM_SHARDS=4 sbatch --array=0-3 scripts/slurm/stage4_midtrain_generate.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

OUT_ROOT=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain
SEEDS=${SEEDS:-$OUT_ROOT/seeds/seeds.jsonl}
RUN_NAME=${RUN_NAME:?set RUN_NAME}
NUM_SHARDS=${NUM_SHARDS:-1}
THINKING=${THINKING:-off}
PILOT=${PILOT:-0}
SEED=${SEED:-42}
CONCURRENCY=${CONCURRENCY:-256}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}
DEADLINE_MIN=${DEADLINE_MIN:-330}
CONFIG=${CONFIG:-configs/stage4_midtrain.yaml}
EXCLUDE_RUNS=${EXCLUDE_RUNS:-}   # e.g. "r1": do not reuse seeds generated in these runs

HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
PARSER=gemma4

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"

SHARD=$(printf "%02d" "${SLURM_ARRAY_TASK_ID:-0}")
JOB_TAG="${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}"
OUT_DIR="$OUT_ROOT/gen/$RUN_NAME/shard_${SHARD}"
[ -s "$SEEDS" ] || { echo "ERROR: missing $SEEDS" >&2; exit 1; }
mkdir -p "$OUT_DIR"

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-${JOB_TAG}"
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
export OPENAI_API_KEY=local

echo "host=$(hostname) job=$JOB_TAG shard=$SHARD/$NUM_SHARDS run=$RUN_NAME pilot=$PILOT thinking=$THINKING commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain | wc -l)"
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
    > "slurm_logs/gpu-util-mt-${JOB_TAG}.csv" &
SMI_PID=$!

PORT=$((20000 + (${SLURM_ARRAY_JOB_ID:-$$} % 9000) + ${SLURM_ARRAY_TASK_ID:-0}))
LOG="slurm_logs/vllm-s4mt-${JOB_TAG}.log"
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

PILOT_FLAG=""
[ "$PILOT" = "1" ] && PILOT_FLAG="--pilot"
"$PY_MAIN" scripts/stage4_midtrain_generate.py \
    --seeds "$SEEDS" --out-dir "$OUT_DIR" --base-url "http://localhost:$PORT/v1" \
    --shard-index "${SLURM_ARRAY_TASK_ID:-0}" --num-shards "$NUM_SHARDS" \
    --concurrency "$CONCURRENCY" --thinking "$THINKING" --seed "$SEED" \
    --deadline-min "$DEADLINE_MIN" --config "$CONFIG" $PILOT_FLAG \
    $( [ -n "$EXCLUDE_RUNS" ] && echo --exclude-raw $(for r in $EXCLUDE_RUNS; do ls "$OUT_ROOT"/gen/$r/shard_*/raw.jsonl; done) )
echo "[$(date +%T)] shard $SHARD done"
