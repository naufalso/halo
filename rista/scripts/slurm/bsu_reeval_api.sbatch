#!/bin/bash
#SBATCH --job-name=bsu-reeval-api
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00

# Task R: replies of ONE registered API model (Nebius) on the pending items of one tag, with the
# request settings recorded in its earlier run (scripts/slurm/stage5_eval_api.sbatch) and the same
# cost guard (scripts/stage5_api_guard.py, shared ledger, provider cap and RUN_CAP for this run).
# Paid: refuses to start unless APPROVED=1 (the orchestrator's approval for this model and tag).
# Usage: APPROVED=1 MODEL=gptoss120b TAG=<tag> RUN_CAP=<usd> [SEED=43] sbatch -o $ROOT/logs/%x-%j.out \
#            -e $ROOT/logs/%x-%j.err scripts/slurm/bsu_reeval_api.sbatch
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ "${APPROVED:-0}" = 1 ] || { echo "ERROR: paid API run without APPROVED=1" >&2; exit 1; }
: "${MODEL:?set MODEL}"
: "${TAG:?set TAG}"
: "${RUN_CAP:?set RUN_CAP (USD for this run)}"
ROOT=${ROOT:-$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/reeval}
# Sampling seed (default 42): python -m cybercti.eval --seeds; seed N uses gen_seedN/ (bsu_reeval.py --seed).
SEED=${SEED:-42}
GEN=gen; [ "$SEED" = 42 ] || GEN=gen_seed$SEED
GDIR="$ROOT/$GEN/$MODEL/$TAG"
[ -f "$GDIR/benchmarks.txt" ] || { echo "ERROR: no pending items in $GDIR" >&2; exit 1; }
[ -e "$GDIR/out" ] || [ -e "$GDIR/test19" ] && { echo "ERROR: $GDIR has replies already" >&2; exit 1; }
# Replies go to $GDIR/test19: the cost guard reads only folders with a Stage 5 part name
# (t1, cti, general, dev, test19, final). A folder named out/ was invisible to it (first run, Dec 10).
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY_MAIN="$MAIN_REPO/.venv/bin/python"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
LEDGER=${LEDGER:-$PROJECT_DIR/workspace/CyberCTI-s5-eval/outputs/stage5/open_models/api_ledger.jsonl}
CAP=${CAP:-70}
CONCURRENCY=${CONCURRENCY:-16}
export PYTHONPATH="$REPO/src" CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml" HF_HUB_OFFLINE=1
REC="$ROOT/models/$MODEL.json"
field() { "$PY_MAIN" -c 'import json,sys; r=json.load(open(sys.argv[1])); s=r["serve"]; v=r.get(sys.argv[2]) if sys.argv[2] in ("kind","hf_id") else s.get(sys.argv[2]); print("" if v is None else v)' "$REC" "$1"; }
[ "$(field kind)" = api ] || { echo "ERROR: $MODEL is not an API model" >&2; exit 1; }
API_ID=$(field hf_id); PROVIDER=$(field provider); BASE_URL=$(field base_url); TEMP=$(field temp)
EXTRA_BODY=$(field extra_body); MAX_TOKENS=$(field max_tokens); P_IN=$(field p_in_usd_per_mtok); P_OUT=$(field p_out_usd_per_mtok)
[ "$PROVIDER" = nebius ] || { echo "ERROR: provider $PROVIDER" >&2; exit 1; }
KEY_ENV=NEBIUS_API_KEY
# The key is read from the main checkout's .env, one line, never printed or logged.
KEYVAL=$(grep -E "^(export )?${KEY_ENV}=" "$MAIN_REPO/.env" | head -1 | sed -E "s/^export //;s/^${KEY_ENV}=//;s/^[\"']//;s/[\"']\$//")
[ -n "$KEYVAL" ] || { echo "ERROR: $KEY_ENV not found in .env" >&2; exit 1; }
export "$KEY_ENV=$KEYVAL"; unset KEYVAL
T0=$(date +%s)
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} model=$MODEL api=$API_ID tag=$TAG seed=$SEED temp=$TEMP extra=$EXTRA_BODY max_tokens=$MAX_TOKENS run_cap=$RUN_CAP"
MARGIN=$(awk -v c="$CONCURRENCY" -v m="$MAX_TOKENS" -v p="$P_OUT" 'BEGIN{printf "%.2f", c*m*p/1e6}')
"$PY_MAIN" scripts/stage5_api_guard.py watch --run "$GDIR" --provider "$PROVIDER" --model "$API_ID" \
    --price-in "$P_IN" --price-out "$P_OUT" --ledger "$LEDGER" --cap "$CAP" --margin "$MARGIN" \
    --run-cap "$RUN_CAP" > "$GDIR/cost_guard.log" 2>&1 &
GUARD_PID=$!
trap 'kill "$GUARD_PID" 2>/dev/null || true' EXIT
RC=0
"$PY_MAIN" -m cybercti.eval --benchmark "$(cat "$GDIR/benchmarks.txt")" --catalog-dir "$CATALOG_DIR" \
    --model "$API_ID" --base-url "$BASE_URL" --api-key-env "$KEY_ENV" --seeds "$SEED" --temperature "$TEMP" \
    --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" ${EXTRA_BODY:+--extra-body "$EXTRA_BODY"} \
    --output-dir "$GDIR/test19" || RC=$?
touch "$GDIR/ALL_PARTS_DONE"; sleep 2
"$PY_MAIN" scripts/stage5_api_guard.py final --run "$GDIR" --provider "$PROVIDER" --model "$API_ID" \
    --price-in "$P_IN" --price-out "$P_OUT" --ledger "$LEDGER" || RC=$?
if [ -f "$GDIR/test19/predictions_seed$SEED.jsonl" ]; then
    "$PY_MAIN" scripts/bsu_reeval.py --root "$ROOT" --seed "$SEED" ingest --model "$MODEL" --tag "$TAG" --out-subdir test19 --job-id "${SLURM_JOB_ID:-local}" || RC=$?
fi
echo "finished in $(( $(date +%s) - T0 )) s, exit $RC"
exit $RC
