#!/bin/bash
#SBATCH --job-name=rista-release-check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Release check: serve a release-layout folder (checkpoint weights, release chat_template.jinja)
# with the eval's vLLM flags minus --tokenizer and --default-chat-template-kwargs, so the
# server uses the folder's own template with its defaults. Then (1) score a capped dev
# subset (seed 42 pick, SEEDS sampling seed) with python -m cybercti.eval and the eval's
# sampling, without chat_template_kwargs, (2) ask /tokenize for every prompt of the REF
# runs and compare with the eval render, (3) pair the scores with REF seed 42.
#
# Usage (repo root):
#   RELEASE_DIR=outputs/coordinator/release_check/rista_release \
#   OUT=outputs/coordinator/release_check/eval_dev_k16 \
#   REF=outputs/stage5/eval/su_v5_rl_ck200 TOK_RUNS="... ..." K=16 \
#       sbatch --nice=100 scripts/slurm/release_check_eval.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
: "${RELEASE_DIR:?set RELEASE_DIR}" "${OUT:?set OUT}" "${REF:?set REF}"
K=${K:-16}
SEED=${SEED:-42}
TOK_RUNS=${TOK_RUNS:-$REF}
MAX_TOKENS=16384
MAX_MODEL_LEN=32768
CONCURRENCY=256
EXTRA_BODY='{"top_k": 64, "top_p": 0.95}'
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
PY_VLLM="$VENV_VLLM/bin/python"
TOOL="$REPO/scripts/release_check.py"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-relcheck-${JOB_TAG}"
export XDG_CACHE_HOME="$REPO/.cache"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$JOBCACHE/triton" TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions" VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"
export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$REPO/src" CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml" OPENAI_API_KEY=local

T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
[ -e "$OUT/dev" ] && { echo "ERROR: $OUT/dev exists" >&2; exit 1; }
mkdir -p "$OUT"
echo "host=$(hostname) job=$JOB_TAG release=$RELEASE_DIR ref=$REF k=$K commit=$(git --no-optional-locks rev-parse --short HEAD)" | tee "$OUT/job_start.txt"
sha256sum "$RELEASE_DIR/chat_template.jinja" | tee -a "$OUT/job_start.txt"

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

# Capped subset: first K per task by the harness rank, from REF's seed 42 dev pick.
if [ ! -d "$OUT/subset" ]; then
    "$PY_VLLM" "$TOOL" subset --src "$REF/inputs/dev/subset" --k "$K" --seed "$SEED" --out "$OUT/subset"
fi
BENCH=$(ls "$OUT"/subset/*.jsonl | paste -sd,)

PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
LOG="$OUT/vllm.log"
setsid "$VENV_VLLM/bin/vllm" serve "$RELEASE_DIR" --served-model-name ckpt --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 \
    --max-num-seqs "$CONCURRENCY" --seed 0 \
    --reasoning-parser gemma4 --language-model-only > "$LOG" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 360); do
    curl -sf "http://localhost:$PORT/v1/models" >/dev/null && { stamp "server ready"; break; }
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "ERROR: vLLM exited early"; tail -n 80 "$LOG"; exit 1; }
    [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > "$OUT/served_models.json"
grep -m1 "non-default args" "$LOG" || true

RC=0
"$PY_MAIN" -m cybercti.eval --benchmark "$BENCH" --catalog-dir "$MAIN_REPO/data/raw/catalogs" \
    --model ckpt --base-url "http://localhost:$PORT/v1" --api-key-env OPENAI_API_KEY \
    --seeds "$SEED" --temperature 1.0 --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
    --reasoning-parser gemma4 --extra-body "$EXTRA_BODY" --output-dir "$OUT/dev" || RC=$?
stamp "eval done (exit $RC)"


"$PY_MAIN" "$TOOL" compare --new "$OUT/dev/predictions_seed${SEED}.jsonl" \
    --ref "$REF/dev/predictions_seed${SEED}.jsonl" --yardstick "$REF/dev/predictions_seed43.jsonl" \
    --out "$OUT/compare.json" || RC=$?
# shellcheck disable=SC2086
"$PY_VLLM" "$TOOL" tokenize --base-url "http://localhost:$PORT/v1" --model ckpt \
    --eval-tokenizer "$BASE_SNAPSHOT" --runs $TOK_RUNS --workers 8 --out "$OUT/tokenize.json" || RC=$?
stamp "tokenize done"
echo "{\"slurm_job_id\": \"$JOB_TAG\", \"seconds\": $(( $(date +%s) - T0 )), \"exit\": $RC}" > "$OUT/job.json"
stamp "finished with exit $RC"
exit $RC
