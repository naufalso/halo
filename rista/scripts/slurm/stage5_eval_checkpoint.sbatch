#!/bin/bash
#SBATCH --job-name=cybercti-s5-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 5 dev-set eval of one Gemma 4 26B-A4B checkpoint on one H200.
# Serves the checkpoint with vLLM (Stage 4 sampling flags), scores a seeded per-task cap of
# the Stage 3 dev sets with python -m cybercti.eval (all SEEDS), optionally a fixed slice of
# the Stage 2 general and safety benchmarks (seed 42 only), and writes report.md comparing
# against REF, a base-model run made with the same settings.
#
# Usage (from this worktree's root):
#   RUN_NAME=base_rec_cap300 KIND=base sbatch scripts/slurm/stage5_eval_checkpoint.sbatch
#   RUN_NAME=smoke12_rec_cap300 KIND=lora CKPT=/path/to/checkpoint-12 REF=base_rec_cap300 \
#       sbatch scripts/slurm/stage5_eval_checkpoint.sbatch
# KIND=lora serves the adapter through vLLM LoRA after patch-lora (LORA_ROUTE=patched, the
# default) or merges it into node-local storage and serves the merged weights
# (LORA_ROUTE=merge; give the job --mem=192G, the merged copy lives in node-local memory).
# Variables: CKPT, KIND=base|lora|full, CAP (300), SEED (42, subset pick), SEEDS
# (42,43,44, sampling seeds), SAMPLING=recommended|greedy, GENERAL_CAP (100; 0 skips),
# REF (run name or path), MAX_TOKENS (16384), CONCURRENCY (256).
# PARTS (dev,general): any of dev, general, t1 (MINERVA Table 1 suite, processed part), cti
# (CTIBench and AthenaBench TAA), minerva (MINERVA dev, their prompts and reward code);
# EXT_CAP (300) caps each t1 and cti benchmark, seed 42, inside the Stage 2 cap500 slice.
# PARTS=mmlu_full (alone): every item of the full MMLU-Pro test split (12,032; scripts/build_mmlu_pro_full.py,
# sha256 checked against configs/eval/mmlu_pro_full.manifest.json), SEEDS sampling seeds, mmlu_pro scorer.
# PARTS=test (alone): the one-shot Stage 3 TEST split, 17 tasks (t13 and t14 every item, others CAP), SEEDS sampling
# seeds. Name the run <model>_test; prepare refuses a model that is already in
# <OUT_ROOT>/_test_ledger.jsonl. Not for tuning.
# EXT_SKIP and GENERAL_SKIP (0): confirmation sample; drop the first N items of the same rank
# (the selection set) and the ids in EXCLUDE (comma list of overlap list files), keep the next
# EXT_CAP or GENERAL_CAP items of the same rank.
# CPUs: 4. Earlier eval jobs used 0.38 CPU on average (sacct TotalCPU 14 min over 37 min).
# Memory: base peaks near 56 GB, the merge route near 108 GB (sacct MaxRSS).
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

: "${RUN_NAME:?set RUN_NAME}"
KIND=${KIND:-lora}
CKPT=${CKPT:-}
CAP=${CAP:-300}
SEED=${SEED:-42}
SEEDS=${SEEDS:-42,43,44}
SAMPLING=${SAMPLING:-recommended}
GENERAL_CAP=${GENERAL_CAP:-100}
PARTS=${PARTS:-dev,general}
EXT_CAP=${EXT_CAP:-300}
EXT_SKIP=${EXT_SKIP:-0}
GENERAL_SKIP=${GENERAL_SKIP:-0}
LORA_ROUTE=${LORA_ROUTE:-merge}
MAX_LORA_RANK=${MAX_LORA_RANK:-64}
MAX_TOKENS=${MAX_TOKENS:-16384}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}
OUT_ROOT=${OUT_ROOT:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval}
RUN_DIR="$OUT_ROOT/$RUN_NAME"
REF=${REF:-}
if [ -n "$REF" ] && [ "${REF#/}" = "$REF" ]; then REF="$OUT_ROOT/$REF"; fi

# Gemma 4 26B-A4B as pinned in configs/models.yaml (D1).
HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV
PARSER=gemma4
case "$SAMPLING" in
    recommended) TEMP=1.0; EXTRA_BODY='{"top_k": 64, "top_p": 0.95}' ;;
    greedy) TEMP=0.0; EXTRA_BODY='' ;;
    *) echo "ERROR: SAMPLING must be recommended or greedy" >&2; exit 1 ;;
esac
# THINKING=off sends enable_thinking=false per request (the server default stays on), for the
# trained thinking-off mode of label rows. ONLY (comma list) keeps just those benchmarks:
# dev task ids (t14), t1/cti benchmark names (athenabench_rms), MINERVA dev task names
# (scenario_to_attack_mitigations); a part with nothing left is skipped.
THINKING=${THINKING:-on}
ONLY=${ONLY:-}
case "$THINKING" in
    on) ;;
    off) EXTRA_BODY="${EXTRA_BODY%\}}${EXTRA_BODY:+, }\"chat_template_kwargs\": {\"enable_thinking\": false}}"
         EXTRA_BODY="{${EXTRA_BODY#\{}" ;;
    *) echo "ERROR: THINKING must be on or off" >&2; exit 1 ;;
esac
# A training output folder with exactly one checkpoint-* subfolder resolves to it, so an
# eval can be queued before the step count is known.
if [ -n "$CKPT" ] && [ ! -f "$CKPT/adapter_config.json" ] && [ ! -f "$CKPT/config.json" ]; then
    mapfile -t SUBS < <(ls -d "$CKPT"/checkpoint-* 2>/dev/null)
    if [ "${#SUBS[@]}" -eq 1 ]; then CKPT="${SUBS[0]}"; echo "CKPT resolved to $CKPT"; fi
fi
case "$KIND" in
    base) CKPT="" ;;
    lora|full) [ -d "$CKPT" ] || { echo "ERROR: CKPT=$CKPT is not a directory" >&2; exit 1; } ;;
    *) echo "ERROR: KIND must be base, lora or full" >&2; exit 1 ;;
esac
case "$LORA_ROUTE" in patched|merge) ;; *) echo "ERROR: LORA_ROUTE=patched|merge" >&2; exit 1 ;; esac
if [ -n "$REF" ] && [ ! -f "$REF/run_meta.json" ]; then
    echo "ERROR: REF $REF has no run" >&2; exit 1
fi

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
PY_VLLM="$VENV_VLLM/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
TOOL="$REPO/scripts/stage5_eval_checkpoint.py"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5eval-${JOB_TAG}"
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
echo "host=$(hostname) job=$JOB_TAG run=$RUN_NAME kind=$KIND route=$LORA_ROUTE ckpt=$CKPT commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs pyproject.toml | wc -l)"
echo "cap=$CAP seed=$SEED seeds=$SEEDS sampling=$SAMPLING general_cap=$GENERAL_CAP ext_skip=$EXT_SKIP general_skip=$GENERAL_SKIP max_tokens=$MAX_TOKENS ref=$REF"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
df -h "${SLURM_TMPDIR:-/tmp}" | tail -n 1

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

# 1. Inputs and provenance (refuses an existing RUN_DIR).
VLLM_VERSION=$("$PY_VLLM" -c 'import vllm; print(vllm.__version__)')
SETTINGS=$(KIND=$KIND LORA_ROUTE=$LORA_ROUTE SAMPLING=$SAMPLING TEMP=$TEMP EXTRA_BODY="$EXTRA_BODY" THINKING=$THINKING ONLY="$ONLY" \
    MAX_TOKENS=$MAX_TOKENS MAX_MODEL_LEN=$MAX_MODEL_LEN SEEDS=$SEEDS CONCURRENCY=$CONCURRENCY \
    SERVER_SEED=$SERVER_SEED VLLM_VERSION=$VLLM_VERSION MAX_LORA_RANK=$MAX_LORA_RANK \
    SLURM_JOB_ID=$JOB_TAG "$PY_MAIN" -c '
import json, os
keys = ["KIND", "LORA_ROUTE", "SAMPLING", "TEMP", "EXTRA_BODY", "MAX_TOKENS", "MAX_MODEL_LEN",
        "SEEDS", "CONCURRENCY", "SERVER_SEED", "VLLM_VERSION", "MAX_LORA_RANK", "SLURM_JOB_ID",
        "THINKING", "ONLY"]
s = {k.lower(): os.environ[k] for k in keys}
s["flags"] = ("--reasoning-parser gemma4 --language-model-only enable_thinking="
              + ("false (per request)" if os.environ["THINKING"] == "off" else "true"))
print(json.dumps(s))')
"$PY_MAIN" "$TOOL" prepare --out "$RUN_DIR" --cap "$CAP" --seed "$SEED" \
    --general-cap "$GENERAL_CAP" --kind "$KIND" ${CKPT:+--ckpt "$CKPT"} --settings "$SETTINGS" \
    --parts "$PARTS" --ext-cap "$EXT_CAP" --ext-skip "$EXT_SKIP" --general-skip "$GENERAL_SKIP" \
    ${EXCLUDE:+--exclude ${EXCLUDE//,/ }}
stamp "inputs ready in $RUN_DIR"

# 2. What to serve.
SERVE_MODEL="$HF_ID"; SERVE_ARGS=(--revision "$REV" --served-model-name "$HF_ID"); CLIENT_MODEL="$HF_ID"
if [ "$KIND" = lora ] && [ "$LORA_ROUTE" = patched ]; then
    "$PY_VLLM" "$TOOL" patch-lora --adapter "$CKPT" --out "$JOBCACHE/adapter"
    cp "$JOBCACHE/adapter/patch_info.json" "$RUN_DIR/patch_info.json"
    SERVE_ARGS+=(--enable-lora --max-loras 1 --max-cpu-loras 1 --max-lora-rank "$MAX_LORA_RANK"
                 --lora-modules "ckpt=$JOBCACHE/adapter")
    CLIENT_MODEL=ckpt
elif [ "$KIND" = lora ]; then
    "$PY_VLLM" "$TOOL" merge --adapter "$CKPT" --out "$JOBCACHE/merged"
    cp "$JOBCACHE/merged/merge_info.json" "$RUN_DIR/merge_info.json"
    SERVE_MODEL="$JOBCACHE/merged"; SERVE_ARGS=(--served-model-name ckpt --tokenizer "$BASE_SNAPSHOT")
    CLIENT_MODEL=ckpt
elif [ "$KIND" = full ]; then
    SERVE_MODEL="$CKPT"; SERVE_ARGS=(--served-model-name ckpt --tokenizer "$BASE_SNAPSHOT")
    CLIENT_MODEL=ckpt
fi
stamp "serving $SERVE_MODEL as $CLIENT_MODEL"

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 \
    > "slurm_logs/gpu-util-s5eval-${JOB_TAG}.csv" &
SMI_PID=$!

PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
LOG="slurm_logs/vllm-s5eval-${JOB_TAG}.log"
setsid "$VENV_VLLM/bin/vllm" serve "$SERVE_MODEL" "${SERVE_ARGS[@]}" --port "$PORT" \
    --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    --max-num-seqs "$CONCURRENCY" --seed "$SERVER_SEED" \
    --reasoning-parser "$PARSER" --language-model-only \
    --default-chat-template-kwargs '{"enable_thinking": true}' > "$LOG" 2>&1 &
VLLM_PID=$!

for i in $(seq 1 360); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
        stamp "server ready"; break
    fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "ERROR: vLLM exited early"; tail -n 80 "$LOG"; exit 1
    fi
    [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready after 30 min"; tail -n 80 "$LOG"; exit 1; }
    sleep 5
done
# A wrong --model would silently score the base model; the served list must name it.
curl -sf "http://localhost:$PORT/v1/models" > "$RUN_DIR/served_models.json"
"$PY_MAIN" -c 'import json,sys; ids=[m["id"] for m in json.load(open(sys.argv[1]))["data"]]; print("served:", ids); sys.exit(sys.argv[2] not in ids)' \
    "$RUN_DIR/served_models.json" "$CLIENT_MODEL"
grep -iE "lora|warn" "$LOG" | grep -viE "^$" | head -n 40 > "$RUN_DIR/vllm_lora_warnings.txt" || true

# 3. Score. The runner exits 3 on API or scorer errors; keep going and report them.
run_eval() {  # $1 part, $2 benchmark list, $3 seeds
    local rc=0
    "$PY_MAIN" -m cybercti.eval \
        --benchmark "$2" \
        --catalog-dir "$CATALOG_DIR" \
        --model "$CLIENT_MODEL" \
        --base-url "http://localhost:$PORT/v1" \
        --api-key-env OPENAI_API_KEY \
        --seeds "$3" \
        --temperature "$TEMP" \
        --max-tokens "$MAX_TOKENS" \
        --concurrency "$CONCURRENCY" \
        --reasoning-parser "$PARSER" \
        ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"} \
        --output-dir "$RUN_DIR/$1" || rc=$?
    stamp "$1 done (exit $rc)"
    return $rc
}
has_part() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
benches() {  # $1 part: its benchmark list, kept to ONLY when set (empty if nothing is left)
    local list; list=$(cat "$RUN_DIR/inputs/$1_benchmarks.txt")
    [ -z "$ONLY" ] && { echo "$list"; return; }
    local out="" b name
    IFS=, read -ra arr <<< "$list"
    for b in "${arr[@]}"; do
        name=$(basename "$b" .jsonl); name=${name%_dev.clean}
        case ",$ONLY," in *",$name,"*) out="${out:+$out,}$b" ;; esac
    done
    echo "$out"
}
RC=0
MTOOL_STIX_GEN="$REPO/scripts/stage5_minerva_eval.py"  # its generate step is generic (id, index, task, messages)
if has_part dev && [ -n "$(benches dev)" ]; then
    run_eval dev "$(benches dev)" "$SEEDS" || RC=$?
fi
if has_part final && [ -n "$(benches final)" ]; then  # final full-set suite, one seed (SEEDS=42)
    run_eval final "$(benches final)" "$SEEDS" || RC=$?
fi
if has_part mmlu_full && [ -n "$(benches mmlu_full)" ]; then  # full MMLU-Pro test split, every item (alone)
    run_eval mmlu_full "$(benches mmlu_full)" "$SEEDS" || RC=$?
fi
if has_part test && [ -n "$(benches test)" ]; then  # one-shot Stage 3 test split, 17 tasks
    run_eval test "$(benches test)" "$SEEDS" || RC=$?
fi
if has_part general && [ "$GENERAL_CAP" -gt 0 ] && [ -n "$(benches general)" ]; then
    run_eval general "$(benches general)" 42 || RC=$?
fi
for part in t1 cti; do
    if has_part "$part" && [ -n "$(benches "$part")" ]; then
        run_eval "$part" "$(benches "$part")" 42 || RC=$?
    fi
done
if has_part minerva; then
    MTOOL="$REPO/scripts/stage5_minerva_eval.py"
    MITEMS=$("$PY_MAIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["minerva"]["items"])' \
        "$RUN_DIR/run_meta.json")
    "$PY_MAIN" "$MTOOL" generate --items "$MITEMS" --base-url "http://localhost:$PORT/v1" \
        --model "$CLIENT_MODEL" --seed 42 --temperature "$TEMP" --extra-body "$EXTRA_BODY" \
        --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" ${ONLY:+--tasks "$ONLY"} \
        --out "$RUN_DIR/minerva" || RC=$?
    stamp "minerva generate done (rc $RC)"
    if [ -f "$RUN_DIR/minerva/predictions_seed42.jsonl" ]; then
        "$PY_MAIN" "$MTOOL" score --items "$MITEMS" --preds "$RUN_DIR/minerva/predictions_seed42.jsonl" \
            ${ONLY:+--allow-missing} \
            --catalog-dir "$CATALOG_DIR" --out "$RUN_DIR/minerva/scored" > /dev/null || RC=$?
        stamp "minerva scored (rc $RC)"
    fi
fi

if has_part stix; then
    SITEMS=$("$PY_MAIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stix"]["items"])' \
        "$RUN_DIR/run_meta.json")
    "$PY_MAIN" "$MTOOL_STIX_GEN" generate --items "$SITEMS" --base-url "http://localhost:$PORT/v1" \
        --model "$CLIENT_MODEL" --seed 42 --temperature "$TEMP" --extra-body "$EXTRA_BODY" \
        --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" --out "$RUN_DIR/stix" || RC=$?
    stamp "stix generate done (rc $RC)"
    if [ -f "$RUN_DIR/stix/predictions_seed42.jsonl" ]; then
        "$PY_MAIN" "$REPO/scripts/stage5_stix_score.py" score --items "$SITEMS" \
            --preds "$RUN_DIR/stix/predictions_seed42.jsonl" --out "$RUN_DIR/stix/scored" || RC=$?
        stamp "stix scored (rc $RC)"
    fi
fi

# 4. Report (also on partial failure, so the numbers are visible).
"$PY_MAIN" "$TOOL" report --run "$RUN_DIR" ${REF:+--ref "$REF"} || RC=$?
# Mitigation error split (AthenaBench RMS seed 42, t14 seed 42), CPU only, from saved replies.
ERRS="$REPO/scripts/stage5_rms_errors.py"
if [ -f "$RUN_DIR/t1/predictions_seed42.jsonl" ]; then
    "$PY_MAIN" "$ERRS" --preds "$RUN_DIR/t1/predictions_seed42.jsonl" \
        --subset "$RUN_DIR/inputs/t1/subset/athenabench_rms.jsonl" --task athenabench_rms \
        --catalog-dir "$CATALOG_DIR" --out "$RUN_DIR/rms_errors_athenabench_rms.json" > /dev/null || true
fi
if [ -f "$RUN_DIR/dev/predictions_seed42.jsonl" ]; then
    "$PY_MAIN" "$ERRS" --preds "$RUN_DIR/dev/predictions_seed42.jsonl" \
        --subset "$RUN_DIR/inputs/dev/subset/t14_dev.clean.jsonl" --task t14 \
        --catalog-dir "$CATALOG_DIR" --out "$RUN_DIR/rms_errors_t14.json" > /dev/null || true
fi
cp "$LOG" "$RUN_DIR/vllm.log"
echo "{\"slurm_job_id\": \"$JOB_TAG\", \"host\": \"$(hostname)\", \"seconds\": $(( $(date +%s) - T0 )), \"exit\": $RC}" \
    > "$RUN_DIR/job.json"
stamp "finished with exit $RC"
exit $RC
