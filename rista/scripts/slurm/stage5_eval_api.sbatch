#!/bin/bash
#SBATCH --job-name=s5oss-api
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 5 open-weight comparison through a hosted API (CPU only, no GPU): same items, runner,
# prompts and scorers as the R9 confirmation run, against Nebius Token Factory or the Meta API.
# A cost guard (scripts/stage5_api_guard.py) prices every finished call from the tokens it reports,
# writes api_cost_log.jsonl while running and api_calls.tsv (one line per call with cost) at the
# end, appends the run to a ledger shared by all runs of the provider, and stops the runner at
# the provider cap (minus a margin for calls in flight) or at RUN_CAP for this run alone.
# Usage (from the worktree root):
#   MODEL=gptoss120b RUN_NAME=oss_gptoss120b_conf sbatch scripts/slurm/stage5_eval_api.sbatch
#   MODEL=kimik31pro RUN_NAME=oss_kimik31pro_sub700 EVERY=5 RUN_CAP=15 sbatch ...   (every 5th item = 700)
#   SMOKE=20 for a 20-items-per-part smoke run. SET=full (with OUT_ROOT, LEDGER) runs every item of the 20 external benchmarks.
# MODEL: nemotron35super | museopen | gptoss120b | nemotron3super | dsv41flash | glm53flash | kimik31pro
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs
: "${RUN_NAME:?set RUN_NAME}"
: "${MODEL:?set MODEL}"
PARTS=${PARTS:-t1,cti,general}
SMOKE=${SMOKE:-0}
EVERY=${EVERY:-0}
RUN_CAP=${RUN_CAP:-0}
MAX_TOKENS=${MAX_TOKENS:-16384}
CONCURRENCY=${CONCURRENCY:-16}
OUT_ROOT=${OUT_ROOT:-$REPO/outputs/stage5/open_models/runs}
LEDGER=${LEDGER:-$REPO/outputs/stage5/open_models/api_ledger.jsonl}
EXCLUDE_FILE=${EXCLUDE_FILE:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval/_validate/conf_exclude.txt}
RUN_DIR="$OUT_ROOT/$RUN_NAME"
mkdir -p "$(dirname "$LEDGER")"

# Registry: provider, hosted model id, USD per million input and output tokens (Nebius public
# catalog, read Dec 6), vendor-recommended sampling (model cards), thinking settings.
case "$MODEL" in
    gptoss120b)     PROVIDER=nebius; API_ID=openai/gpt-oss-120b; P_IN=0.15; P_OUT=0.60
                    TEMP=1.0; EXTRA_BODY='{"top_p": 1.0, "reasoning_effort": "medium"}' ;;
    nemotron35super) PROVIDER=nebius; API_ID=nvidia/Nemotron-3.5-Super-VL; P_IN=0.30; P_OUT=0.90
                    TEMP=1.0; EXTRA_BODY='{"top_p": 0.95}' ;;
    nemotron3super) PROVIDER=nebius; API_ID=nvidia/nemotron-3-super-120b-a12b; P_IN=0.30; P_OUT=0.90
                    TEMP=1.0; EXTRA_BODY='{"top_p": 0.95}' ;;
    dsv41flash)     PROVIDER=nebius; API_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017; P_IN=0.30; P_OUT=1.20
                    TEMP=1.0; EXTRA_BODY='{"top_p": 1.0}' ;;
    glm53flash)     PROVIDER=nebius; API_ID=zai-org/GLM-5.3-Flash; P_IN=0.15; P_OUT=0.50
                    TEMP=1.0; EXTRA_BODY='{"top_p": 0.95}' ;;  # reasoning_effort left at the vendor default (max)
    kimik31pro)     PROVIDER=nebius; API_ID=moonshotai/Kimi-K3.1-Pro; P_IN=2.0; P_OUT=10.0
                    TEMP=1.0; EXTRA_BODY='{"top_p": 0.95}' ;;  # reasoning_effort left at the vendor default (max)
    museopen)       PROVIDER=nebius; API_ID=meta-models/muse-spark-open; P_IN=1.25; P_OUT=4.25
                    TEMP=1.0; EXTRA_BODY='{"top_p": 0.95}' ;;  # sampling as Muse-Glimmer generation_config (card is gated)
    *) echo "ERROR: unknown MODEL=$MODEL" >&2; exit 1 ;;
esac
case "$PROVIDER" in
    nebius) BASE_URL=https://api.tokenfactory.nebius.com/v1/; KEY_ENV=NEBIUS_API_KEY; CAP=${CAP:-70} ;;
    meta)   BASE_URL=https://api.meta.ai/v1; KEY_ENV=META_API_KEY; CAP=${CAP:-25} ;;
esac
# API key: read the one line from the main checkout's .env; never printed or logged.
ENVFILE=$PROJECT_DIR/workspace/CyberCTI/.env
KEYVAL=$(grep -E "^(export )?${KEY_ENV}=" "$ENVFILE" | head -1 | sed -E "s/^export //;s/^${KEY_ENV}=//;s/^[\"']//;s/[\"']\$//")
[ -n "$KEYVAL" ] || { echo "ERROR: $KEY_ENV not found in .env" >&2; exit 1; }
export "$KEY_ENV=$KEYVAL"; unset KEYVAL

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
TOOL="$REPO/scripts/stage5_eval_checkpoint.py"
JOB_TAG="${SLURM_JOB_ID:-local}"
export XDG_CACHE_HOME="$REPO/.cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$REPO/src" CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
T0=$(date +%s); stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=$JOB_TAG run=$RUN_NAME model=$MODEL api=$API_ID provider=$PROVIDER cap=$CAP run_cap=$RUN_CAP"
echo "smoke=$SMOKE every=$EVERY temp=$TEMP extra=$EXTRA_BODY concurrency=$CONCURRENCY max_tokens=$MAX_TOKENS prices=$P_IN/$P_OUT"

SETTINGS=$(MODEL=$MODEL API_ID=$API_ID PROVIDER=$PROVIDER BASE_URL=$BASE_URL TEMP=$TEMP EXTRA_BODY="$EXTRA_BODY" \
    MAX_TOKENS=$MAX_TOKENS CONCURRENCY=$CONCURRENCY SMOKE=$SMOKE EVERY=$EVERY P_IN=$P_IN P_OUT=$P_OUT \
    SLURM_JOB_ID=$JOB_TAG "$PY_MAIN" -c '
import json, os
keys = ["MODEL", "API_ID", "PROVIDER", "BASE_URL", "TEMP", "EXTRA_BODY", "MAX_TOKENS", "CONCURRENCY", "SMOKE", "EVERY", "P_IN", "P_OUT", "SLURM_JOB_ID"]
print(json.dumps({k.lower(): os.environ[k] for k in keys}))')
SET=${SET:-compare_v1}   # compare_v1: the 4,118-item selection set (cap 300 per benchmark, 100 general); conf: the 3,500-item confirmation sample; full: every item of the 20 external benchmarks (the final part, Sigma t10 and t11 dropped), as stage5_eval_open_model.sbatch
if [ "$SET" = conf ]; then EXCLUDE_LIST=$(cat "$EXCLUDE_FILE"); SETARGS=(--ext-cap 300 --ext-skip 300 --general-cap 100 --general-skip 100 --exclude ${EXCLUDE_LIST//,/ }); else SETARGS=(--ext-cap 300 --general-cap 100); fi
[ "$SET" = full ] && { PARTS=final; SETARGS=(); }
"$PY_MAIN" "$TOOL" prepare --out "$RUN_DIR" --kind base --model-id "$API_ID" --settings "$SETTINGS" \
    --parts "$PARTS" "${SETARGS[@]}"
. "$REPO/scripts/slurm/_s5oss_thin.sh"
if [ "$SET" = full ]; then sed -i -E "s#,?[^,]*sigmahq_t1[01]_test[^,]*##g" "$RUN_DIR/inputs/final_benchmarks.txt"; fi
[ "$SMOKE" -gt 0 ] && thin_parts "$RUN_DIR" smoke "$SMOKE"
[ "$EVERY" -gt 0 ] && thin_parts "$RUN_DIR" every "$EVERY"
[ -n "${RETRY_IDS:-}" ] && thin_parts "$RUN_DIR" retry "$RETRY_IDS"
stamp "inputs ready in $RUN_DIR"

# Margin for calls still in flight when the guard fires: concurrency x max_tokens at the output price.
MARGIN=$(awk -v c="$CONCURRENCY" -v m="$MAX_TOKENS" -v p="$P_OUT" 'BEGIN{printf "%.2f", c*m*p/1e6}')
GUARD_PID=""
"$PY_MAIN" "$REPO/scripts/stage5_api_guard.py" watch --run "$RUN_DIR" --provider "$PROVIDER" --model "$API_ID" \
    --price-in "$P_IN" --price-out "$P_OUT" --ledger "$LEDGER" --cap "$CAP" --margin "$MARGIN" \
    --run-cap "$RUN_CAP" > "$RUN_DIR/cost_guard.log" 2>&1 &
GUARD_PID=$!
trap '[ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null || true' EXIT

run_eval() {  # $1 part, $2 benchmark list
    local rc=0
    [ -f "$RUN_DIR/STOPPED_BY_COST_GUARD" ] && { stamp "skip $1: cost guard fired"; return 1; }
    "$PY_MAIN" -m cybercti.eval --benchmark "$2" --catalog-dir "$CATALOG_DIR" --model "$API_ID" \
        --base-url "$BASE_URL" --api-key-env "$KEY_ENV" --seeds 42 \
        --temperature "$TEMP" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
        ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"} --output-dir "$RUN_DIR/$1" || rc=$?
    stamp "$1 done (exit $rc)"
    return $rc
}
has_part() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
RC=0
for part in general t1 cti test19 final; do
    if has_part "$part"; then run_eval "$part" "$(cat "$RUN_DIR/inputs/${part}_benchmarks.txt")" || RC=$?; fi
done
touch "$RUN_DIR/ALL_PARTS_DONE"; sleep 2
"$PY_MAIN" "$REPO/scripts/stage5_api_guard.py" final --run "$RUN_DIR" --provider "$PROVIDER" --model "$API_ID" \
    --price-in "$P_IN" --price-out "$P_OUT" --ledger "$LEDGER"
"$PY_MAIN" "$TOOL" report --run "$RUN_DIR" || RC=$?
echo "{\"slurm_job_id\": \"$JOB_TAG\", \"seconds\": $(( $(date +%s) - T0 )), \"exit\": $RC, \"model\": \"$API_ID\"}" > "$RUN_DIR/job.json"
stamp "finished with exit $RC"
exit $RC
