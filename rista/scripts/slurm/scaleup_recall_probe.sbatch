#!/bin/bash
#SBATCH --job-name=su-recall-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Knowledge recall probe of one Gemma 4 26B-A4B checkpoint before SFT, on one H200.
# Serves the checkpoint with vLLM and the mid-training chat template copy
# (gemma4-reasoning-effort-thinkoff.jinja), thinking off, greedy, one pass (seed 42), and scores:
#   dev      t12, t13, t14 Stage 3 dev (*_dev.clean.jsonl), CAP items each, python -m cybercti.eval
#   general  GENERAL (mmlu_pro) GENERAL_CAP items, seed 42, inside the Stage 2 slice
#   recall   configs/eval/recall_probe_v1.jsonl (ATT&CK 17.1 catalog facts), scaleup_recall_probe.py
# then appends one row to $OUT_ROOT/results.md (under flock).
#
# Usage (from this worktree's root):
#   RUN_NAME=base_gemma sbatch scripts/slurm/scaleup_recall_probe.sbatch
#   RUN_NAME=mt1ep_final EXPECT_STEP=5077 \
#       CKPT=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/scaleup_midtrain_v2d_g30_full_wb \
#       sbatch --dependency=afterok:1893317 scripts/slurm/scaleup_recall_probe.sbatch
# CKPT: empty or "base" serves the hub model; a folder with config.json is served as is; a training
# output folder resolves to its highest checkpoint-* (EXPECT_STEP, when set, must match that step;
# EXPECT_STEP=final requires the max_steps recorded in that checkpoint's trainer_state.json).
# Variables: CAP (300), GENERAL (mmlu_pro), GENERAL_CAP (200), MAX_TOKENS (4096, dev and general),
# RECALL_MAX_TOKENS (1024), RECALL_LIMIT (0 = all; per recall kind, smoke runs only),
# CONCURRENCY (256), OUT_ROOT, RESULTS (OUT_ROOT/results.md; a smoke run should point elsewhere).
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/scaleup_recall_probe.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${RUN_NAME:?set RUN_NAME}"
CKPT=${CKPT:-}
EXPECT_STEP=${EXPECT_STEP:-}
CAP=${CAP:-300}
GENERAL=${GENERAL:-mmlu_pro}
GENERAL_CAP=${GENERAL_CAP:-200}
MAX_TOKENS=${MAX_TOKENS:-4096}
RECALL_MAX_TOKENS=${RECALL_MAX_TOKENS:-1024}
RECALL_LIMIT=${RECALL_LIMIT:-0}
CONCURRENCY=${CONCURRENCY:-256}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
OUT_ROOT=${OUT_ROOT:-$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/recall_probe}
RESULTS=${RESULTS:-$OUT_ROOT/results.md}
RUN_DIR="$OUT_ROOT/$RUN_NAME"
ITEMS="$REPO/configs/eval/recall_probe_v1.jsonl"
ITEMS_SHA=$(cut -d' ' -f1 "$REPO/configs/eval/recall_probe_v1.sha256")
TEMPLATE=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/templates/gemma4-reasoning-effort-thinkoff.jinja

HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV
PARSER=gemma4
EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'

[ -e "$RUN_DIR" ] && { echo "ERROR: $RUN_DIR exists; pick a new RUN_NAME" >&2; exit 1; }
[ -f "$TEMPLATE" ] || { echo "ERROR: missing $TEMPLATE" >&2; exit 1; }

# Checkpoint: base, a model folder, or a training output folder (highest checkpoint-*).
if [ -z "$CKPT" ] || [ "$CKPT" = base ]; then
    CKPT=""
elif [ ! -f "$CKPT/config.json" ]; then
    LAST=$(ls -d "$CKPT"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | tail -n 1)
    [ -n "$LAST" ] || { echo "ERROR: no config.json and no checkpoint-* in $CKPT" >&2; exit 1; }
    CKPT="$CKPT/checkpoint-$LAST"
    echo "CKPT resolved to $CKPT"
fi
if [ -n "$CKPT" ]; then
    [ -f "$CKPT/config.json" ] && [ -f "$CKPT/model.safetensors.index.json" ] || {
        echo "ERROR: $CKPT has no config.json or model.safetensors.index.json" >&2; exit 1; }
    STEP=$(basename "$CKPT" | sed -n 's/^checkpoint-\([0-9]*\)$/\1/p')
    if [ "$EXPECT_STEP" = final ]; then  # the run's last step, from the checkpoint's trainer_state.json
        EXPECT_STEP=$(grep -o '"max_steps": *[0-9]*' "$CKPT/trainer_state.json" | grep -o '[0-9]*$' || true)
        echo "EXPECT_STEP=final: max_steps ${EXPECT_STEP:-unknown}"
    fi
    if [ -n "$EXPECT_STEP" ] && [ "$STEP" != "$EXPECT_STEP" ]; then
        echo "ERROR: resolved step '$STEP' is not EXPECT_STEP=$EXPECT_STEP" >&2; exit 1
    fi
fi

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
TOOL="$REPO/scripts/scaleup_recall_probe.py"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-recall-${JOB_TAG}"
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
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=$JOB_TAG run=$RUN_NAME ckpt=${CKPT:-base} commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs pyproject.toml | wc -l)"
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

# 1. Inputs and provenance.
VLLM_VERSION=$("$VENV_VLLM/bin/python" -c 'import vllm; print(vllm.__version__)')
SETTINGS="{\"sampling\": \"greedy\", \"temperature\": 0.0, \"seed\": 42, \"thinking\": \"off\", \"extra_body\": $EXTRA_BODY, \"chat_template\": \"$TEMPLATE\", \"max_tokens\": $MAX_TOKENS, \"recall_max_tokens\": $RECALL_MAX_TOKENS, \"max_model_len\": $MAX_MODEL_LEN, \"concurrency\": $CONCURRENCY, \"vllm_version\": \"$VLLM_VERSION\", \"reasoning_parser\": \"$PARSER\", \"slurm_job_id\": \"$JOB_TAG\"}"
"$PY_MAIN" "$TOOL" prepare --out "$RUN_DIR" ${CKPT:+--ckpt "$CKPT"} --cap "$CAP" --seed 42 \
    --general "$GENERAL" --general-cap "$GENERAL_CAP" --items "$ITEMS" --items-sha256 "$ITEMS_SHA" \
    --recall-limit "$RECALL_LIMIT" --settings "$SETTINGS"
cp "$TEMPLATE" "$RUN_DIR/inputs/chat_template.jinja"
stamp "inputs ready in $RUN_DIR"

# 2. Serve.
if [ -z "$CKPT" ]; then
    SERVE_MODEL="$HF_ID"; SERVE_ARGS=(--revision "$REV" --served-model-name "$HF_ID"); CLIENT_MODEL="$HF_ID"
else
    SERVE_MODEL="$CKPT"; SERVE_ARGS=(--served-model-name ckpt --tokenizer "$BASE_SNAPSHOT"); CLIENT_MODEL=ckpt
fi
PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
LOG="slurm_logs/vllm-recall-${JOB_TAG}.log"
setsid "$VENV_VLLM/bin/vllm" serve "$SERVE_MODEL" "${SERVE_ARGS[@]}" --port "$PORT" \
    --chat-template "$TEMPLATE" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs "$CONCURRENCY" --seed 0 \
    --reasoning-parser "$PARSER" --language-model-only \
    --default-chat-template-kwargs '{"enable_thinking": false}' > "$LOG" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 360); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then stamp "server ready"; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM exited early"; tail -n 80 "$LOG"; exit 1; fi
    [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready after 30 min"; tail -n 80 "$LOG"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > "$RUN_DIR/served_models.json"
"$PY_MAIN" -c 'import json,sys; ids=[m["id"] for m in json.load(open(sys.argv[1]))["data"]]; print("served:", ids); sys.exit(sys.argv[2] not in ids)' \
    "$RUN_DIR/served_models.json" "$CLIENT_MODEL"

# 3. Score. Errors are recorded and the remaining parts still run.
RC=0
run_eval() {  # $1 part
    local rc=0
    "$PY_MAIN" -m cybercti.eval --benchmark "$(cat "$RUN_DIR/inputs/$1_benchmarks.txt")" \
        --catalog-dir "$CATALOG_DIR" --model "$CLIENT_MODEL" --base-url "http://localhost:$PORT/v1" \
        --api-key-env OPENAI_API_KEY --seeds 42 --temperature 0 --max-tokens "$MAX_TOKENS" \
        --concurrency "$CONCURRENCY" --reasoning-parser "$PARSER" --extra-body "$EXTRA_BODY" \
        --output-dir "$RUN_DIR/$1" || rc=$?
    stamp "$1 done (exit $rc)"
    return $rc
}
run_eval dev || RC=$?
run_eval general || RC=$?
"$PY_MAIN" "$REPO/scripts/stage5_minerva_eval.py" generate --items "$RUN_DIR/inputs/recall_items.jsonl" \
    --base-url "http://localhost:$PORT/v1" --model "$CLIENT_MODEL" --seed 42 --temperature 0 \
    --extra-body "$EXTRA_BODY" --max-tokens "$RECALL_MAX_TOKENS" --concurrency "$CONCURRENCY" \
    --out "$RUN_DIR/recall" || RC=$?
stamp "recall generate done (rc $RC)"
if [ -f "$RUN_DIR/recall/predictions_seed42.jsonl" ]; then
    "$PY_MAIN" "$TOOL" score --items "$RUN_DIR/inputs/recall_items.jsonl" \
        --preds "$RUN_DIR/recall/predictions_seed42.jsonl" --out "$RUN_DIR/recall/scored" || RC=$?
fi

# 4. Results row (also on partial failure, so the numbers are visible).
cp "$LOG" "$RUN_DIR/vllm.log"
echo "{\"slurm_job_id\": \"$JOB_TAG\", \"host\": \"$(hostname)\", \"seconds\": $(( $(date +%s) - T0 )), \"exit\": $RC}" \
    > "$RUN_DIR/job.json"
mkdir -p "$(dirname "$RESULTS")"
( flock -w 120 9 && "$PY_MAIN" "$TOOL" append --run "$RUN_DIR" --results "$RESULTS" --general "$GENERAL" \
    && "$PY_MAIN" "$TOOL" lenient --run "$RUN_DIR" --results "${RESULTS%.md}_lenient.md" \
       --general "$GENERAL" --catalog-dir "$CATALOG_DIR" ) 9>"$RESULTS.lock" || RC=$?
stamp "finished with exit $RC"
exit $RC
