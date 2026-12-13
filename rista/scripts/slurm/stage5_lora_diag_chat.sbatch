#!/bin/bash
#SBATCH --job-name=cybercti-s5-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-chat-%j.out
#SBATCH --error=slurm_logs/%x-chat-%j.err

# In-format version of stage5_lora_diag.sbatch. Raw dev text puts this instruction-tuned
# model in a badly calibrated regime (about 5.5 nats per token) where kernel noise alone
# moves logprobs by about 0.9 nats, so routes cannot be told apart there. Here: SFT rows
# rendered with the hub chat template (thinking on, reasoning in the thought channel),
# scoring only the assistant span. Servers, in turn:
#   P    plain base, queried twice (floor)                     -> base_P, base_P2
#   L    base + --enable-lora: base, raw, patched, raw_amp, patched_amp (lora_B x16)
#   E    plain base with --enforce-eager (kernel sensitivity)  -> base_E
#   M    adapter merged at scale 1                             -> merged_M
#   M16  adapter merged with lora_B x16                        -> merged_amp_M16
# Then transformers (adapter by forward hooks) on 3 rows against all of them.
# Patched counts as right if patched_L vs merged_M is within 2x base_E vs base_P, and at x16
# patched_amp_L vs merged_amp_M16 is clearly below raw_amp_L vs merged_amp_M16.
#
# Usage: CKPT=<adapter> SFT=<sft jsonl, read only> OUT=<dir> \
#     sbatch scripts/slurm/stage5_lora_diag_chat.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${CKPT:?set CKPT to a LoRA adapter directory}"
: "${OUT:?set OUT}"
: "${SFT:?set SFT to an SFT jsonl with messages (assistant turn last, reasoning field)}"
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
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5chat-${JOB_TAG}"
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
echo "host=$(hostname) job=$JOB_TAG ckpt=$CKPT commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs pyproject.toml | wc -l)" | tee "$OUT/job.txt"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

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
lp() {  # $1 out name, $2 suffix, $3 models
    "$PY_MAIN" "$TOOL" logprobs --base-url "http://localhost:$PORT" --tokens-file "$OUT/chat_tokens.json" \
        --models "$3" --suffix "$2" --out "$OUT/logprobs_$1.json"
}

"$PY_VLLM" "$TOOL" render-sft --sft "$SFT" --n 17 --out "$OUT/chat_tokens.json"
"$PY_VLLM" "$TOOL" patch-lora --adapter "$CKPT" --out "$JOBCACHE/patched"
"$PY_VLLM" "$TOOL" patch-lora --adapter "$CKPT" --out "$JOBCACHE/raw_amp" --scale-b 16 --no-kv-patch
"$PY_VLLM" "$TOOL" patch-lora --adapter "$CKPT" --out "$JOBCACHE/patched_amp" --scale-b 16
for a in patched raw_amp patched_amp; do cp "$JOBCACHE/$a/patch_info.json" "$OUT/patch_info_$a.json"; done
LORA=(--enable-lora --max-loras 4 --max-cpu-loras 4 --max-lora-rank 64
      --lora-modules "raw=$CKPT" "patched=$JOBCACHE/patched" "raw_amp=$JOBCACHE/raw_amp"
                     "patched_amp=$JOBCACHE/patched_amp")
stamp "inputs ready"

start_server P "$HF_ID" --revision "$REV" --served-model-name base
lp P _P base
lp P2 _P2 base
stop_server; stamp "P done"

start_server L "$HF_ID" --revision "$REV" --served-model-name base "${LORA[@]}"
lp L _L base,raw,patched,raw_amp,patched_amp
stop_server; stamp "L done"

start_server E "$HF_ID" --revision "$REV" --served-model-name base --enforce-eager
lp E _E base
stop_server; stamp "E done"

"$PY_VLLM" "$TOOL" merge --adapter "$CKPT" --out "$JOBCACHE/merged"
start_server M "$JOBCACHE/merged" --served-model-name merged --tokenizer "$BASE_SNAPSHOT"
lp M _M merged
stop_server; rm -rf "$JOBCACHE/merged"; stamp "M done"

"$PY_VLLM" "$TOOL" merge --adapter "$CKPT" --out "$JOBCACHE/merged_amp" --scale-b 16
start_server M16 "$JOBCACHE/merged_amp" --served-model-name merged_amp --tokenizer "$BASE_SNAPSHOT"
lp M16 _M16 merged_amp
stop_server; stamp "M16 done"

F=("$OUT/logprobs_P.json" "$OUT/logprobs_P2.json" "$OUT/logprobs_L.json" "$OUT/logprobs_E.json"
   "$OUT/logprobs_M.json" "$OUT/logprobs_M16.json")
"$PY_MAIN" "$TOOL" compare-logprobs "${F[@]}" --ref base_P --out "$OUT/chat_vs_base_P.md"
"$PY_MAIN" "$TOOL" compare-logprobs "${F[@]}" --ref merged_M --out "$OUT/chat_vs_merged_M.md"
"$PY_MAIN" "$TOOL" compare-logprobs "${F[@]}" --ref merged_amp_M16 --out "$OUT/chat_vs_merged_amp_M16.md"
stamp "vLLM comparisons done"

"$PY_VLLM" "$TOOL" hf-logprobs --adapter "$CKPT" --against "${F[@]}" --n-texts 3 \
    --out "$OUT/chat_hf_vs_vllm.md" || echo "WARNING: transformers check failed (exit $?)"
stamp "done"
