#!/bin/bash
#SBATCH --job-name=qwen4-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Qwen/Qwen4-35B-A3B-FP8 (comparison only, never training data) served from the vLLM recipe
# image vllm/vllm-openai:qwen4 (Apptainer .sif, pinned by digest) on one H200, scored with the
# same runner, prompts and scorers as stage5_eval_checkpoint.sbatch PARTS=final (every item of the
# 20 external benchmarks plus Sigma t10 and t11, seed 42). Serve flags follow the recipe's H200
# configuration (https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B?hardware=h200) except: KV cache fp8
# instead of nvfp4 (no native FP4 on Hopper), max-model-len 32768 instead of auto, and our
# gpu-memory-utilization, max-num-seqs and seed, as in every other open-model run.
# Usage (repo root):
#   RUN_NAME=qwen4_smoke SMOKE=110 sbatch scripts/slurm/qwen4_eval_sif.sbatch
#   RUN_NAME=qwen4_35b_fp8_final SMOKE_FIRST=110 sbatch scripts/slurm/qwen4_eval_sif.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${RUN_NAME:?set RUN_NAME}"
SIF=${SIF:-$PROJECT_DIR/containers/vllm-qwen4.sif}
PARTS=${PARTS:-final}
SEEDS=${SEEDS:-42}
SMOKE=${SMOKE:-0}
MAX_TOKENS=${MAX_TOKENS:-16384}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}
KV_DTYPE=${KV_DTYPE:-fp8}
RUST_FRONTEND=${RUST_FRONTEND:-1}
SPEC=${SPEC-'{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'}   # SPEC= (empty) turns MTP off
SET=${SET:-full}   # full: PARTS=final, every item; compare_v1: the 4,118-item selection set (300 per benchmark, 100 general)
OUT_ROOT=${OUT_ROOT:-$REPO/outputs/coordinator/qwen4_eval/runs}
RUN_DIR="$OUT_ROOT/$RUN_NAME"
[ -e "$RUN_DIR" ] && { echo "ERROR: $RUN_DIR exists" >&2; exit 1; }

MODEL=qwen4_35b_fp8_recipe
HF_ID=Qwen/Qwen4-35B-A3B-FP8
PARSER=qwen4
TEMP=1.0
REASONING_EFFORT=${REASONING_EFFORT:-high}
EXTRA_BODY="{\"top_k\": 20, \"top_p\": 0.95, \"min_p\": 0.0, \"presence_penalty\": 0.0, \"repetition_penalty\": 1.0, \"reasoning_effort\": \"$REASONING_EFFORT\"}"
CHAT_KWARGS=''; LM_ONLY=0
THINKING_NOTE="reasoning_effort $REASONING_EFFORT per request (recipe); card thinking-mode sampling"

export HF_HOME=$PROJECT_DIR/hf_home
MDIR="$HF_HOME/hub/models--${HF_ID//\//--}"
REV=$(cat "$MDIR/refs/main")
CKPT="$MDIR/snapshots/$REV"
[ -f "$CKPT/config.json" ] || { echo "ERROR: $CKPT has no config.json" >&2; exit 1; }

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
TOOL="$REPO/scripts/stage5_eval_checkpoint.py"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-qwen4-${JOB_TAG}"
mkdir -p "$JOBCACHE"/{triton,torchinductor,vllm,flashinfer,home}
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
export OPENAI_API_KEY=local
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=$JOB_TAG run=$RUN_NAME hf=$HF_ID rev=$REV sif=$SIF commit=$(git --no-optional-locks rev-parse --short HEAD)"
echo "parts=$PARTS smoke=$SMOKE temp=$TEMP extra=$EXTRA_BODY parser=$PARSER kv=$KV_DTYPE spec=$SPEC rust=$RUST_FRONTEND max_tokens=$MAX_TOKENS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

VLLM_PID=""; SMI_PID=""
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

# Container command. --cleanenv keeps the host venv and module paths out; the job's GPU is passed
# explicitly and checked below.
APPT=(apptainer exec --nv --cleanenv --home "$JOBCACHE/home"
    --bind $PROJECT_DIR:$PROJECT_DIR --bind "$JOBCACHE":"$JOBCACHE"
    --env CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:?no GPU allocated}"
    --env HF_HOME="$HF_HOME",HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1,OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
    --env XDG_CACHE_HOME="$JOBCACHE",TRITON_CACHE_DIR="$JOBCACHE/triton",TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
    --env VLLM_CACHE_ROOT="$JOBCACHE/vllm",FLASHINFER_WORKSPACE_BASE="$JOBCACHE/flashinfer"
    --env VLLM_ENGINE_READY_TIMEOUT_S=3600)
[ "$RUST_FRONTEND" = 1 ] && APPT+=(--env VLLM_USE_RUST_FRONTEND=1)
APPT+=("$SIF")
NG=$("${APPT[@]}" python3 -c 'import torch; print(torch.cuda.device_count())')
echo "GPUs visible in the container: $NG (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
[ "$NG" = 1 ] || { echo "ERROR: expected exactly 1 GPU in the container" >&2; exit 1; }
"${APPT[@]}" nvidia-smi -L

# 1. Inputs and provenance.
VLLM_VERSION=$("${APPT[@]}" python3 -c 'import vllm; print(vllm.__version__)')
IMAGE_DIGEST=$(sed -E 's/.*"digest": "([^"]+)".*/\1/' "$MAIN_REPO/outputs/coordinator/qwen4_eval/image_digest.json")
SERVE_NOTE="vllm/vllm-openai@$IMAGE_DIGEST; kv $KV_DTYPE; spec $SPEC; rust_frontend $RUST_FRONTEND; recipe H200 flags"
SETTINGS=$(MODEL=$MODEL HF_ID=$HF_ID REV=$REV TEMP=$TEMP EXTRA_BODY="$EXTRA_BODY" PARSER="$PARSER" \
    CHAT_KWARGS="$CHAT_KWARGS" THINKING_NOTE="$THINKING_NOTE" MAX_TOKENS=$MAX_TOKENS \
    MAX_MODEL_LEN=$MAX_MODEL_LEN SEEDS=$SEEDS CONCURRENCY=$CONCURRENCY SERVER_SEED=$SERVER_SEED \
    VLLM_VERSION=$VLLM_VERSION SMOKE=$SMOKE LM_ONLY=$LM_ONLY SLURM_JOB_ID=$JOB_TAG SERVE_NOTE="$SERVE_NOTE" "$PY_MAIN" -c '
import json, os
keys = ["MODEL", "HF_ID", "REV", "TEMP", "EXTRA_BODY", "PARSER", "CHAT_KWARGS", "THINKING_NOTE", "MAX_TOKENS",
        "MAX_MODEL_LEN", "SEEDS", "CONCURRENCY", "SERVER_SEED", "VLLM_VERSION", "SMOKE", "LM_ONLY", "SLURM_JOB_ID", "SERVE_NOTE"]
print(json.dumps({k.lower(): os.environ[k] for k in keys}))')
if [ "$SET" = compare_v1 ]; then PARTS=${PARTS_CMP:-t1,cti,general}; SETARGS=(--ext-cap 300 --general-cap 100); else SETARGS=(); fi
"$PY_MAIN" "$TOOL" prepare --out "$RUN_DIR" --kind full --ckpt "$CKPT" --settings "$SETTINGS" --parts "$PARTS" "${SETARGS[@]}"
. "$REPO/scripts/slurm/_s5oss_thin.sh"
[ "$SMOKE" -gt 0 ] && thin_parts "$RUN_DIR" smoke "$SMOKE"
# SMOKE_FIRST=N: score a thinned copy (about N items per part) on the same server first and stop
# unless it passes the gate below, so the smoke test costs no second queue wait.
SMOKE_FIRST=${SMOKE_FIRST:-0}
SMOKE_DIR="${RUN_DIR}_smoke"
if [ "$SMOKE_FIRST" -gt 0 ]; then
    [ -e "$SMOKE_DIR" ] && { echo "ERROR: $SMOKE_DIR exists" >&2; exit 1; }
    "$PY_MAIN" "$TOOL" prepare --out "$SMOKE_DIR" --kind full --ckpt "$CKPT" --settings "$SETTINGS" --parts "$PARTS" "${SETARGS[@]}"
    thin_parts "$SMOKE_DIR" smoke "$SMOKE_FIRST"
fi
stamp "inputs ready in $RUN_DIR (vllm $VLLM_VERSION)"

# 2. Serve.
PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
LOG="slurm_logs/vllm-qwen4-${JOB_TAG}.log"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
    > "slurm_logs/gpu-util-qwen4-${JOB_TAG}.csv" &
SMI_PID=$!
SERVE=(vllm serve "$CKPT" --served-model-name ckpt --port "$PORT"
    --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL"
    --max-num-seqs "$CONCURRENCY" --seed "$SERVER_SEED"
    --disable-flashinfer-autotune --kv-cache-dtype "$KV_DTYPE" --attention-config.indexer_kv_dtype fp8
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser "$PARSER")
[ -n "$SPEC" ] && SERVE+=(--speculative-config "$SPEC")
echo "serve: ${SERVE[*]}"
setsid "${APPT[@]}" "${SERVE[@]}" > "$LOG" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 720); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then stamp "server ready"; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM exited early"; tail -n 120 "$LOG"; cp "$LOG" "$RUN_DIR/vllm.log"; exit 1; fi
    [ "$i" -eq 720 ] && { echo "ERROR: vLLM not ready after 60 min"; tail -n 80 "$LOG"; cp "$LOG" "$RUN_DIR/vllm.log"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > "$RUN_DIR/served_models.json"

# 3. Score.
run_eval() {  # $1 part, $2 benchmark list, $3 seeds
    local rc=0
    "$PY_MAIN" -m cybercti.eval --benchmark "$2" --catalog-dir "$CATALOG_DIR" --model ckpt \
        --base-url "http://localhost:$PORT/v1" --api-key-env OPENAI_API_KEY --seeds "$3" \
        --temperature "$TEMP" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
        --reasoning-parser "$PARSER" --extra-body "$EXTRA_BODY" \
        --output-dir "$RUN_DIR/$1" || rc=$?
    stamp "$1 done (exit $rc)"
    return $rc
}
has_part() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
if [ "$SMOKE_FIRST" -gt 0 ]; then
    for part in final general t1 cti; do
        if has_part "$part"; then
            "$PY_MAIN" -m cybercti.eval --benchmark "$(cat "$SMOKE_DIR/inputs/${part}_benchmarks.txt")" --catalog-dir "$CATALOG_DIR" \
                --model ckpt --base-url "http://localhost:$PORT/v1" --api-key-env OPENAI_API_KEY --seeds "$SEEDS" \
                --temperature "$TEMP" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
                --reasoning-parser "$PARSER" --extra-body "$EXTRA_BODY" --output-dir "$SMOKE_DIR/$part" || true
        fi
    done
    "$PY_MAIN" "$TOOL" report --run "$SMOKE_DIR" > /dev/null || true
    stamp "smoke scored"
    # Gate: no API errors, reasoning separated on most rows, few empty answers.
    "$PY_MAIN" - "$SMOKE_DIR" <<'PYEOF' || { echo "ERROR: smoke gate failed"; cp "$LOG" "$SMOKE_DIR/vllm.log"; exit 1; }
import json, sys
from pathlib import Path
rows = [json.loads(l) for p in Path(sys.argv[1]).glob("*/predictions_seed*.jsonl") for l in p.open()]
n = len(rows)
api = sum(1 for r in rows if r.get("api_error"))
reas = sum(1 for r in rows if r.get("reasoning"))
empty = sum(1 for r in rows if not str(r.get("completion") or "").strip())
think = sum(1 for r in rows if "<think>" in str(r.get("completion")) or "</think>" in str(r.get("completion")))
trunc = sum(1 for r in rows if r.get("finish_reason") == "length")
pf = sum(1 for r in rows if r.get("parse_failed"))
mean = sum(float(r.get("score") or 0) for r in rows) / max(n, 1)
print(f"smoke gate: rows {n}, api errors {api}, reasoning {reas}, empty {empty}, think tags in answer {think}, "
      f"truncated {trunc}, parse failed {pf}, mean score {mean:.3f}")
sys.exit(0 if n >= 20 and api == 0 and reas >= 0.8 * n and empty <= 0.1 * n and think <= 0.05 * n else 1)
PYEOF
fi
RC=0
for part in final general t1 cti; do
    if has_part "$part"; then run_eval "$part" "$(cat "$RUN_DIR/inputs/${part}_benchmarks.txt")" "$SEEDS" || RC=$?; fi
done

# 4. Report and bookkeeping.
"$PY_MAIN" "$TOOL" report --run "$RUN_DIR" || RC=$?
cp "$LOG" "$RUN_DIR/vllm.log"
grep -E "SpecDecoding|Avg Draft acceptance|Mean acceptance" "$LOG" | tail -n 3 || true
echo "{\"slurm_job_id\": \"$JOB_TAG\", \"host\": \"$(hostname)\", \"seconds\": $(( $(date +%s) - T0 )), \"exit\": $RC, \"model\": \"$HF_ID\", \"revision\": \"$REV\", \"image_digest\": \"$IMAGE_DIGEST\", \"vllm\": \"$VLLM_VERSION\"}" \
    > "$RUN_DIR/job.json"
stamp "finished with exit $RC"
exit $RC
