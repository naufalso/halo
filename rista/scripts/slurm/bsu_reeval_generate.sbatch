#!/bin/bash
#SBATCH --job-name=bsu-reeval-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=04:00:00

# Task R (benchmark scale-up re-evaluation): generate replies of ONE registered model on the
# pending items of one tag (scripts/bsu_reeval.py pending), then store them (ingest).
# Serving and requests follow scripts/slurm/stage5_eval_checkpoint.sbatch (Gemma: vLLM 0.32.0,
# --reasoning-parser gemma4 --language-model-only, thinking on, base tokenizer and template,
# temperature 1.0, top-p 0.95, top-k 64, 16,384 new tokens, sampling seed SEED, default 42) and, for open models, the
# settings recorded in their earlier run (stage5_eval_open_model.sbatch). No prepare step, no
# old test ledger: outputs go to $ROOT/gen/<model>/<tag>/out only.
#
# Usage (submit from the worktree root, logs under $ROOT/logs):
#   MODEL=r9 TAG=<tag> [SEED=43] sbatch -o $ROOT/logs/%x-%j.out -e $ROOT/logs/%x-%j.err \
#       [--dependency=afterany:<a running job>] scripts/slurm/bsu_reeval_generate.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/bsu_reeval.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
: "${MODEL:?set MODEL}"
: "${TAG:?set TAG}"
ROOT=${ROOT:-$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/reeval}
# Sampling seed: passed to python -m cybercti.eval --seeds as in stage5_eval_checkpoint.sbatch (SEEDS; the
# vLLM server seed stays SERVER_SEED). Seed 42 keeps gen/; seed N uses gen_seedN/ (bsu_reeval.py --seed).
SEED=${SEED:-42}
GEN=gen; [ "$SEED" = 42 ] || GEN=gen_seed$SEED
GDIR="$ROOT/$GEN/$MODEL/$TAG"
[ -f "$GDIR/benchmarks.txt" ] || { echo "ERROR: no pending items in $GDIR" >&2; exit 1; }
[ -e "$GDIR/out" ] && { echo "ERROR: $GDIR/out exists" >&2; exit 1; }

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"

eval "$("$PY_MAIN" scripts/bsu_reeval.py --root "$ROOT" serve-env --model "$MODEL")"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/bsu-reeval-${JOB_TAG}"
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
export OPENAI_API_KEY=local

T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=$JOB_TAG model=$MODEL tag=$TAG seed=$SEED serve=$SERVE_MODEL commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"
echo "temp=$TEMP extra=$EXTRA_BODY parser=${PARSER:-none} chat_kwargs=${CHAT_KWARGS:-none} max_tokens=$MAX_TOKENS items=$(cat $(tr ',' ' ' < "$GDIR/benchmarks.txt") | wc -l)"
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

SERVE_ARGS=(--served-model-name ckpt)
[ -n "$SERVE_REVISION" ] && SERVE_ARGS+=(--revision "$SERVE_REVISION")
[ -n "$TOKENIZER" ] && SERVE_ARGS+=(--tokenizer "$TOKENIZER")
[ -n "$DTYPE" ] && SERVE_ARGS+=(--dtype "$DTYPE")
[ -n "$PARSER" ] && SERVE_ARGS+=(--reasoning-parser "$PARSER")
[ "$LM_ONLY" = 1 ] && SERVE_ARGS+=(--language-model-only)
[ -n "$CHAT_KWARGS" ] && SERVE_ARGS+=(--default-chat-template-kwargs "$CHAT_KWARGS")
PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
mkdir -p "$GDIR/log"
LOG="$GDIR/log/vllm-${JOB_TAG}.log"
setsid "$VENV_VLLM/bin/vllm" serve "$SERVE_MODEL" "${SERVE_ARGS[@]}" --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 \
    --max-num-seqs "$CONCURRENCY" --seed "$SERVER_SEED" > "$LOG" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 360); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then stamp "server ready"; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM exited early"; tail -n 80 "$LOG"; exit 1; fi
    [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready after 30 min"; tail -n 80 "$LOG"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > "$GDIR/log/served_models-${JOB_TAG}.json"

RC=0
"$PY_MAIN" -m cybercti.eval --benchmark "$(cat "$GDIR/benchmarks.txt")" --catalog-dir "$CATALOG_DIR" \
    --model ckpt --base-url "http://localhost:$PORT/v1" --api-key-env OPENAI_API_KEY --seeds "$SEED" \
    --temperature "$TEMP" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
    ${PARSER:+--reasoning-parser "$PARSER"} ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"} \
    --output-dir "$GDIR/out" || RC=$?
stamp "generation done (exit $RC)"
if [ -f "$GDIR/out/predictions_seed$SEED.jsonl" ]; then
    "$PY_MAIN" scripts/bsu_reeval.py --root "$ROOT" --seed "$SEED" ingest --model "$MODEL" --tag "$TAG" --job-id "$JOB_TAG" || RC=$?
fi
SECS=$(( $(date +%s) - T0 ))
printf '%s\t%s\t%s\t%s\tend\t%s\t%.3f\texit=%s host=%s%s\n' "$(date -u +%FT%TZ)" "$JOB_TAG" "$MODEL" "$TAG" \
    "$SECS" "$(awk -v s="$SECS" 'BEGIN{print s/3600}')" "$RC" "$(hostname)" "$([ "$SEED" = 42 ] || echo " seed=$SEED")" >> "$ROOT/gpu_ledger.tsv"
stamp "finished with exit $RC"
exit $RC
