#!/bin/bash
#SBATCH --job-name=cybercti-s5-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-route-%j.out
#SBATCH --error=slurm_logs/%x-route-%j.err

# Which way of serving a LoRA adapter matches transformers? Prompt logprobs of fixed dev
# texts (dev items' prompt turns plus gold answer, no generation) from:
#   server A: base weights with vLLM LoRA modules raw (as trained), patched (v_proj copied
#             from k_proj on the K=V layers), raw_amp and patched_amp (lora_B scaled by AMP);
#   server B: the base weights with the adapter merged in at the same AMP (merged_amp),
#             served through the KIND=full path.
# merged_amp is the reference: merging is right by construction. Pass: patched_amp is
# within bf16 noise of merged_amp and clearly closer than raw_amp, and the merged weights
# move the logprobs away from the base model.
#
# Usage: CKPT=/path/to/checkpoint OUT=<dir> sbatch scripts/slurm/stage5_lora_route_check.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${CKPT:?set CKPT to a LoRA adapter directory}"
: "${OUT:?set OUT}"
AMP=${AMP:-16}
PER_TASK=${PER_TASK:-1}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.85}

HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
PY_VLLM="$VENV_VLLM/bin/python"
TOOL="$REPO/scripts/stage5_eval_checkpoint.py"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5route-${JOB_TAG}"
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

T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
mkdir -p "$OUT"
echo "host=$(hostname) job=$JOB_TAG ckpt=$CKPT amp=$AMP commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs pyproject.toml | wc -l)" | tee "$OUT/job.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
df -h "${SLURM_TMPDIR:-/tmp}" | tail -n 1

VLLM_PID=""
stop_server() {
    if [ -n "$VLLM_PID" ]; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
        VLLM_PID=""
        sleep 5
    fi
}
cleanup() { stop_server; rm -rf "$JOBCACHE"; }
trap cleanup EXIT

PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
start_server() {  # $1 log name, rest: vllm serve args
    local log="$OUT/vllm-$1.log"; shift
    setsid "$VENV_VLLM/bin/vllm" serve "$@" --port "$PORT" \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
        --max-num-seqs 16 --seed 0 --reasoning-parser gemma4 --language-model-only \
        > "$log" 2>&1 &
    VLLM_PID=$!
    for i in $(seq 1 360); do
        if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then stamp "server up"; return 0; fi
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM exited"; tail -n 80 "$log"; return 1; fi
        sleep 5
    done
    echo "ERROR: vLLM not ready"; tail -n 80 "$log"; return 1
}

# Adapters for server A.
"$PY_VLLM" "$TOOL" patch-lora --adapter "$CKPT" --out "$JOBCACHE/patched"
"$PY_VLLM" "$TOOL" patch-lora --adapter "$CKPT" --out "$JOBCACHE/raw_amp" --scale-b "$AMP" --no-kv-patch
"$PY_VLLM" "$TOOL" patch-lora --adapter "$CKPT" --out "$JOBCACHE/patched_amp" --scale-b "$AMP"
for a in patched raw_amp patched_amp; do cp "$JOBCACHE/$a/patch_info.json" "$OUT/patch_info_$a.json"; done
stamp "adapters ready"

start_server base_lora "$HF_ID" --revision "$REV" --served-model-name "$HF_ID" \
    --enable-lora --max-loras 4 --max-cpu-loras 4 --max-lora-rank 64 \
    --lora-modules "raw=$CKPT" "patched=$JOBCACHE/patched" "raw_amp=$JOBCACHE/raw_amp" \
                   "patched_amp=$JOBCACHE/patched_amp"
"$PY_MAIN" "$TOOL" logprobs --base-url "http://localhost:$PORT" --per-task "$PER_TASK" \
    --models "$HF_ID,raw,patched,raw_amp,patched_amp" --out "$OUT/logprobs_A.json"
stop_server
stamp "server A done"

"$PY_VLLM" "$TOOL" merge --adapter "$CKPT" --out "$JOBCACHE/merged_amp" --scale-b "$AMP"
cp "$JOBCACHE/merged_amp/merge_info.json" "$OUT/merge_info_amp.json"
stamp "merged"
start_server merged "$JOBCACHE/merged_amp" --served-model-name merged_amp --tokenizer "$BASE_SNAPSHOT"
"$PY_MAIN" "$TOOL" logprobs --base-url "http://localhost:$PORT" --per-task "$PER_TASK" \
    --models merged_amp --out "$OUT/logprobs_B.json"
stop_server
stamp "server B done"

"$PY_MAIN" "$TOOL" compare-logprobs "$OUT/logprobs_A.json" "$OUT/logprobs_B.json" \
    --ref merged_amp --out "$OUT/route_check_vs_merged_amp.md"
"$PY_MAIN" "$TOOL" compare-logprobs "$OUT/logprobs_A.json" \
    --ref patched --out "$OUT/route_check_vs_patched.md"
stamp "done"
