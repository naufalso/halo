#!/bin/bash
#SBATCH --job-name=s5oss-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 5 open-weight comparison: serve ONE locally cached open-weight model with vLLM on one
# H200 and score it on the confirmation sample (3,500 items: t1, cti, general) with the same
# runner, prompts and scorers as the R9 confirmation run (scripts/slurm/stage5_eval_checkpoint.sbatch).
# Only the model-specific serving flags and each vendor's recommended sampling differ; both are
# written into run_meta.json settings and the table.
#
# Usage (from the worktree root, after `source .env` is NOT needed: no keys are used):
#   MODEL=qwen38_27b RUN_NAME=oss_qwen38_27b_conf sbatch scripts/slurm/stage5_eval_open_model.sbatch
#   MODEL=qwen38_27b RUN_NAME=oss_smoke_qwen38 SMOKE=20 sbatch ...      (20 items per part)
# MODEL: mist8b | mist30b | nemotron35_lightning | qwen35_9b | qwen38_27b | redsage8b | foundationsec8b | muse_glimmer30b | qwen4_35b_fp8
# Chain every submission with --dependency=afterany:<a running job of yours>; at most 4 at once.
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${RUN_NAME:?set RUN_NAME}"
: "${MODEL:?set MODEL}"
PARTS=${PARTS:-t1,cti,general}
SEEDS=${SEEDS:-42}
SMOKE=${SMOKE:-0}                 # N > 0: about N items per part (smoke run)
MAX_TOKENS=${MAX_TOKENS:-16384}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}
OUT_ROOT=${OUT_ROOT:-$REPO/outputs/stage5/open_models/runs}
EXCLUDE_FILE=${EXCLUDE_FILE:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval/_validate/conf_exclude.txt}
RUN_DIR="$OUT_ROOT/$RUN_NAME"

# Model registry. TEMP and EXTRA_BODY are the vendor's recommended sampling for thinking mode
# (model card or generation_config.json); PARSER is the vLLM reasoning parser ("" for none);
# CHAT_KWARGS goes to --default-chat-template-kwargs; LM_ONLY=1 serves only the language model of
# a multimodal checkpoint.
CHAT_KWARGS=''; LM_ONLY=0; PARSER=''; TP=1; THINKING_NOTE='thinking on (default template)'
case "$MODEL" in
    qwen35_9b)   HF_ID=Qwen/Qwen3.5-9B; PARSER=qwen3; LM_ONLY=1; CHAT_KWARGS='{"enable_thinking": true}'
                 TEMP=1.0; EXTRA_BODY='{"top_k": 20, "top_p": 0.95, "presence_penalty": 1.5}' ;;
    qwen38_27b)  HF_ID=Qwen/Qwen3.8-27B; PARSER=qwen3; LM_ONLY=1; CHAT_KWARGS='{"enable_thinking": true}'
                 TEMP=1.0; EXTRA_BODY='{"top_k": 20, "top_p": 0.95, "presence_penalty": 0.0}' ;;
    qwen4_35b_fp8) HF_ID=Qwen/Qwen4-35B-A3B-FP8; PARSER=qwen3; LM_ONLY=1; CHAT_KWARGS='{"enable_thinking": true}'
                 TEMP=1.0; EXTRA_BODY='{"top_k": 20, "top_p": 0.95}' ;;
    muse_glimmer30b) HF_ID=meta-models/Muse-Glimmer-30B; PARSER=muse_glimmer; LM_ONLY=1
                 TEMP=1.0; EXTRA_BODY='{"top_k": 64, "top_p": 0.95}'; THINKING_NOTE='reasoning_strength high (template default)' ;;
    nemotron35_lightning) HF_ID=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16; PARSER=nemotron_v3; CHAT_KWARGS='{"enable_thinking": true}'
                 TEMP=1.0; EXTRA_BODY='{"top_p": 0.95}' ;;
    mist8b)      HF_ID=dreamgroup/MiST-8B; CHAT_KWARGS='{"enable_thinking": false}'
                 TEMP=0.7; EXTRA_BODY='{"top_k": 20, "top_p": 0.8}'; THINKING_NOTE='non-reasoning inference as the model card states; Qwen3-8B settings' ;;
    mist30b)     HF_ID=dreamgroup/MiST-30B-A3B; CHAT_KWARGS='{"enable_thinking": false}'
                 TEMP=1.0; EXTRA_BODY='{"top_p": 0.95}'; THINKING_NOTE='non-reasoning inference as the model card states; settings of the NVIDIA base' ;;
    sevenllm14b) HF_ID=Multilingual-Multimodal-NLP/SEVENLLM-Qwen1.5-14B
                 TEMP=0.0; EXTRA_BODY='{"stop_token_ids": [151645]}'; THINKING_NOTE='greedy (the card gives no sampling), no thinking mode, repo ChatML template, im_end added as stop token' ;;
    qwen3_8b_nothink) HF_ID=Qwen/Qwen3-8B; CHAT_KWARGS='{"enable_thinking": false}'
                 TEMP=0.7; EXTRA_BODY='{"top_k": 20, "top_p": 0.8}'; THINKING_NOTE='thinking off (Qwen3 non-thinking settings), matches MiST-8B' ;;
    qwen3_8b_think) HF_ID=Qwen/Qwen3-8B; PARSER=qwen3; CHAT_KWARGS='{"enable_thinking": true}'
                 TEMP=0.6; EXTRA_BODY='{"top_k": 20, "top_p": 0.95}'; THINKING_NOTE='thinking on (Qwen3 thinking settings)' ;;
    llama31_8b)  HF_ID=meta-llama/Llama-3.1-8B-Instruct
                 TEMP=0.6; EXTRA_BODY='{"top_p": 0.9}'; THINKING_NOTE='no thinking mode (generation_config sampling)' ;;
    primus_merged) HF_ID=trendmicro-ailab/Llama-Primus-Merged
                 TEMP=0.6; EXTRA_BODY='{"top_p": 0.9}'; THINKING_NOTE='no thinking mode (generation_config sampling)' ;;
    primus_reasoning) HF_ID=trendmicro-ailab/Llama-Primus-Reasoning
                 TEMP=0.6; EXTRA_BODY='{"top_p": 0.9}'; THINKING_NOTE='reasoning model, no server parser: reasoning removed by the scorer fallback (generation_config sampling)' ;;
    foundationsec11) HF_ID=fdtn-ai/Foundation-Sec-1.1-8B-Instruct
                 TEMP=0.3; EXTRA_BODY='{"top_p": 0.9}'; THINKING_NOTE='no thinking mode (model card evaluates at temperature 0.3)' ;;
    foundationsec8b_reasoning) HF_ID=fdtn-ai/Foundation-Sec-8B-Reasoning; PARSER=minimax_m2
                 TEMP=0.6; EXTRA_BODY='{"top_p": 0.95, "repetition_penalty": 1.1}'; THINKING_NOTE='reasoning on (template default), minimax_m2 parser as the card; sampling of the repo generation_config; 32k context, 16,384 new tokens' ;;
    redsage8b)   HF_ID=RISys-Lab/RedSage-Qwen3-8B-Ins
                 TEMP=0.7; EXTRA_BODY='{"top_k": 20, "top_p": 0.8}'; THINKING_NOTE='no thinking mode (non-thinking Qwen3 recommendation)' ;;
    foundationsec8b) HF_ID=fdtn-ai/Foundation-Sec-8B-Instruct
                 TEMP=0.3; EXTRA_BODY='{"top_p": 0.9}'; THINKING_NOTE='no thinking mode (model card evaluates at temperature 0.3)' ;;
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac

# Resolve the cached snapshot (refs/main), never the network.
export HF_HOME=$PROJECT_DIR/hf_home
MDIR="$HF_HOME/hub/models--${HF_ID//\//--}"
if [ -f "$MDIR/refs/main" ]; then REV=$(cat "$MDIR/refs/main"); else REV=$(ls -t "$MDIR/snapshots" | head -1); fi
CKPT="$MDIR/snapshots/$REV"
[ -f "$CKPT/config.json" ] || { echo "ERROR: $CKPT has no config.json (not downloaded?)" >&2; exit 1; }

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
PY_VLLM="$VENV_VLLM/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
TOOL="$REPO/scripts/stage5_eval_checkpoint.py"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5oss-${JOB_TAG}"
export XDG_CACHE_HOME="$REPO/.cache"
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
echo "host=$(hostname) job=$JOB_TAG run=$RUN_NAME model=$MODEL hf=$HF_ID rev=$REV commit=$(git --no-optional-locks rev-parse --short HEAD)"
echo "parts=$PARTS seeds=$SEEDS smoke=$SMOKE temp=$TEMP extra=$EXTRA_BODY parser=${PARSER:-none} max_tokens=$MAX_TOKENS"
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

# 1. Inputs and provenance. Same selection as the R9 confirmation run (EXT_SKIP=300,
# GENERAL_SKIP=100 and the recorded exclude lists); a smoke run uses the cap alone.
VLLM_VERSION=$("$PY_VLLM" -c 'import vllm; print(vllm.__version__)')
SETTINGS=$(MODEL=$MODEL HF_ID=$HF_ID REV=$REV TEMP=$TEMP EXTRA_BODY="$EXTRA_BODY" PARSER="$PARSER" \
    CHAT_KWARGS="$CHAT_KWARGS" THINKING_NOTE="$THINKING_NOTE" MAX_TOKENS=$MAX_TOKENS \
    MAX_MODEL_LEN=$MAX_MODEL_LEN SEEDS=$SEEDS CONCURRENCY=$CONCURRENCY SERVER_SEED=$SERVER_SEED \
    VLLM_VERSION=$VLLM_VERSION SMOKE=$SMOKE LM_ONLY=$LM_ONLY SLURM_JOB_ID=$JOB_TAG "$PY_MAIN" -c '
import json, os
keys = ["MODEL", "HF_ID", "REV", "TEMP", "EXTRA_BODY", "PARSER", "CHAT_KWARGS", "THINKING_NOTE", "MAX_TOKENS",
        "MAX_MODEL_LEN", "SEEDS", "CONCURRENCY", "SERVER_SEED", "VLLM_VERSION", "SMOKE", "LM_ONLY", "SLURM_JOB_ID"]
print(json.dumps({k.lower(): os.environ[k] for k in keys}))')
SET=${SET:-compare_v1}   # compare_v1: 4,118-item selection set; conf: 3,500-item confirmation sample; full: every item of the 20 external benchmarks (the final part, Sigma t10 and t11 dropped)
if [ "$SET" = conf ]; then EXCLUDE_LIST=$(cat "$EXCLUDE_FILE"); SETARGS=(--ext-cap 300 --ext-skip 300 --general-cap 100 --general-skip 100 --exclude ${EXCLUDE_LIST//,/ }); else SETARGS=(--ext-cap 300 --general-cap 100); fi
[ "$SET" = full ] && { PARTS=final; SETARGS=(); }
PREP_ARGS=("${SETARGS[@]}")
"$PY_MAIN" "$TOOL" prepare --out "$RUN_DIR" --kind full --ckpt "$CKPT" --settings "$SETTINGS" \
    --parts "$PARTS" "${PREP_ARGS[@]}"
. "$REPO/scripts/slurm/_s5oss_thin.sh"
if [ "$SET" = full ]; then sed -i -E "s#,?[^,]*sigmahq_t1[01]_test[^,]*##g" "$RUN_DIR/inputs/final_benchmarks.txt"; fi
[ "$SMOKE" -gt 0 ] && thin_parts "$RUN_DIR" smoke "$SMOKE"
[ "${EVERY:-0}" -gt 0 ] && thin_parts "$RUN_DIR" every "$EVERY"
[ -n "${RETRY_IDS:-}" ] && thin_parts "$RUN_DIR" retry "$RETRY_IDS"
stamp "inputs ready in $RUN_DIR"

# 2. Serve the model with its own tokenizer and chat template.
SERVE_ARGS=(--served-model-name ckpt --dtype bfloat16)   # bf16 for every model (SEVENLLM is stored as float32)
[ -n "$PARSER" ] && SERVE_ARGS+=(--reasoning-parser "$PARSER")
[ "$LM_ONLY" = 1 ] && SERVE_ARGS+=(--language-model-only)
[ -n "$CHAT_KWARGS" ] && SERVE_ARGS+=(--default-chat-template-kwargs "$CHAT_KWARGS")
PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
LOG="slurm_logs/vllm-s5oss-${JOB_TAG}.log"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
    > "slurm_logs/gpu-util-s5oss-${JOB_TAG}.csv" &
SMI_PID=$!
setsid "$VENV_VLLM/bin/vllm" serve "$CKPT" "${SERVE_ARGS[@]}" --port "$PORT" \
    --tensor-parallel-size "$TP" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs "$CONCURRENCY" --seed "$SERVER_SEED" > "$LOG" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 360); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then stamp "server ready"; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM exited early"; tail -n 80 "$LOG"; exit 1; fi
    [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready after 30 min"; tail -n 80 "$LOG"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" > "$RUN_DIR/served_models.json"

# 3. Score (same runner, scorers and prompts as the R9 confirmation run).
run_eval() {  # $1 part, $2 benchmark list, $3 seeds
    local rc=0
    "$PY_MAIN" -m cybercti.eval --benchmark "$2" --catalog-dir "$CATALOG_DIR" --model ckpt \
        --base-url "http://localhost:$PORT/v1" --api-key-env OPENAI_API_KEY --seeds "$3" \
        --temperature "$TEMP" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
        ${PARSER:+--reasoning-parser "$PARSER"} ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"} \
        --output-dir "$RUN_DIR/$1" || rc=$?
    stamp "$1 done (exit $rc)"
    return $rc
}
has_part() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
RC=0
if has_part general; then run_eval general "$(cat "$RUN_DIR/inputs/general_benchmarks.txt")" 42 || RC=$?; fi
if has_part test19; then run_eval test19 "$(cat "$RUN_DIR/inputs/test19_benchmarks.txt")" 42 || RC=$?; fi
if has_part final; then run_eval final "$(cat "$RUN_DIR/inputs/final_benchmarks.txt")" 42 || RC=$?; fi
for part in t1 cti; do
    if has_part "$part"; then run_eval "$part" "$(cat "$RUN_DIR/inputs/${part}_benchmarks.txt")" 42 || RC=$?; fi
done

# 4. Report and bookkeeping.
"$PY_MAIN" "$TOOL" report --run "$RUN_DIR" || RC=$?
cp "$LOG" "$RUN_DIR/vllm.log"
echo "{\"slurm_job_id\": \"$JOB_TAG\", \"host\": \"$(hostname)\", \"seconds\": $(( $(date +%s) - T0 )), \"exit\": $RC, \"model\": \"$HF_ID\", \"revision\": \"$REV\"}" \
    > "$RUN_DIR/job.json"
stamp "finished with exit $RC"
exit $RC
