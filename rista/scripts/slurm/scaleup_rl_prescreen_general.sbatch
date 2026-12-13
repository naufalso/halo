#!/bin/bash
#SBATCH --job-name=su-rl-prescreen-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --array=0-1
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# RLVR v2 hardness prescreen, general rows (general_math, general_mcq, general_if). The CTI rows go through the R9
# gate path (scripts/slurm/stage5_rl_resample.sbatch, cybercti.eval); general rows are not eval items, so this job
# serves the checkpoint exactly as that script does (same vLLM flags, thinking on, gemma4 reasoning parser) and
# sends the same requests (temperature 1.0, top_k -1, top_p 1.0, min_p 0.0, max_tokens 8192, seed 42*1000+k), then
# scores each reply with cybercti.rl_reward's general rule (scripts/scaleup_rl_smoke_v2.py general).
# One H200 per array task; rows i with i % N_SHARDS == task id.
#
# Usage (from the repo root):
#   CKPT=<checkpoint dir> ROWS=<prescreen_general.jsonl> OUT=<run dir> sbatch scripts/slurm/scaleup_rl_prescreen_general.sbatch
# CKPT may also be a run folder with exactly one checkpoint-<N>, resolved at job start.
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/scaleup_rl_smoke_v2.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${CKPT:?set CKPT}" "${ROWS:?set ROWS}" "${OUT:?set OUT}"
N_SHARDS=${N_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}
N_SAMPLES=${N_SAMPLES:-8}
SEED=${SEED:-42}
MAX_TOKENS=${MAX_TOKENS:-8192}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}

REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV
PARSER=gemma4
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"

# CKPT may be a run folder with exactly one checkpoint-<N>, resolved at job start (as stage5_eval_checkpoint.sbatch).
if [ ! -f "$CKPT/config.json" ]; then
    mapfile -t SUBS < <(ls -d "$CKPT"/checkpoint-* 2>/dev/null)
    if [ "${#SUBS[@]}" -eq 1 ]; then CKPT="${SUBS[0]}"; echo "CKPT resolved to $CKPT"; fi
fi
[ -f "$CKPT/config.json" ] || { echo "ERROR: $CKPT has no config.json" >&2; exit 1; }
[ -s "$ROWS" ] || { echo "ERROR: missing $ROWS" >&2; exit 1; }
SHARD=${SLURM_ARRAY_TASK_ID:-0}
JOB_TAG="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}_${SHARD}"
OUT_DIR="$OUT/shard_$(printf "%02d" "$SHARD")-${JOB_TAG}"
[ -e "$OUT_DIR" ] && { echo "ERROR: $OUT_DIR exists" >&2; exit 1; }

JOBCACHE="${SLURM_TMPDIR:-/tmp}/su-rl-prescreen-${JOB_TAG}"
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

echo "host=$(hostname) job=$JOB_TAG shard=$SHARD/$N_SHARDS rows=$(wc -l < "$ROWS") commit=$(git rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"
echo "ckpt=$CKPT n_samples=$N_SAMPLES max_tokens=$MAX_TOKENS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

VLLM_PID=""
cleanup() {
    if [ -n "$VLLM_PID" ]; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
    fi
    rm -rf "$JOBCACHE"
}
trap cleanup EXIT

# PORT_OFFSET (default 100) keeps these ports apart from a resample array submitted just before (its ports are
# 20000 + job id % 9000 + task id too, and the tasks can share a node).
PORT=$((20000 + (${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$$}} % 9000) + SHARD + ${PORT_OFFSET:-100}))
LOG="slurm_logs/vllm-su-rl-prescreen-gen-${JOB_TAG}.log"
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

"$PY_MAIN" scripts/scaleup_rl_smoke_v2.py general --rows "$ROWS" --out-dir "$OUT_DIR" \
    --base-url "http://localhost:$PORT/v1" --model ckpt --shard "$SHARD" --n-shards "$N_SHARDS" \
    --n-samples "$N_SAMPLES" --seed "$SEED" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY"
echo "[$(date +%T)] shard $SHARD done"
