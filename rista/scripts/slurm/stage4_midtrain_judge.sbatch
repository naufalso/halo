#!/bin/bash
#SBATCH --job-name=cybercti-s4-mt-judge
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 4 mid-training (branch B): rewrite judge on a paid API (Mistral by default).
# Calibration (build 40 known cases from the pilot, dry run, then the paid calls only
# with CONFIRM=1, capped at MAX_COST_USD):
#   MODE=calib CONFIRM=1 MAX_COST_USD=3 sbatch scripts/slurm/stage4_midtrain_judge.sbatch
# Full queue (only after the coordinator approves the count and cost):
#   MODE=full RUN_NAME=r1 CONFIRM=1 MAX_COST_USD=<cap> sbatch --time=08:00:00 \
#       scripts/slurm/stage4_midtrain_judge.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

OUT_ROOT=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain
MODE=${MODE:?set MODE=calib or full}
CONFIRM=${CONFIRM:-0}
MAX_COST_USD=${MAX_COST_USD:?set MAX_COST_USD}
MODEL=${MODEL:-deepseek-v4-1-flash-1017}
BASE_URL=${BASE_URL:-https://api.mistral.ai/v1}
KEY_ENV=${KEY_ENV:-MISTRAL_API_KEY}
CONCURRENCY=${CONCURRENCY:-8}
PY_MAIN=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python

# Keys only from .env, never printed.
set +u +x
set -a
# shellcheck disable=SC1091
source $PROJECT_DIR/workspace/CyberCTI/.env >/dev/null 2>&1
set +a
set -u
cd "$REPO"
export PYTHONPATH="$REPO/src"

echo "host=$(hostname) job=$SLURM_JOB_ID mode=$MODE model=$MODEL base_url=$BASE_URL cap_usd=$MAX_COST_USD commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain | wc -l)"

CONFIRM_FLAG="--dry-run"
[ "$CONFIRM" = "1" ] && CONFIRM_FLAG="--confirm-paid-api"

if [ "$MODE" = "calib" ]; then
    D="$OUT_ROOT/judge/calib"
    mkdir -p "$D"
    "$PY_MAIN" scripts/stage4_midtrain_judge_calib.py --raw "$OUT_ROOT/gen/pilot/shard_00/raw.jsonl" \
        --seeds "$OUT_ROOT/seeds/seeds.jsonl" --out "$D/calib_queue.jsonl" --n 20 --seed 42
    "$PY_MAIN" scripts/stage4_midtrain_judge.py --model "$MODEL" --base-url "$BASE_URL" --api-key-env "$KEY_ENV" \
        --queue "$D/calib_queue.jsonl" --out "$D/judged.jsonl" --max-cost-usd "$MAX_COST_USD" \
        --concurrency "$CONCURRENCY" --seed 42 $CONFIRM_FLAG
    [ -s "$D/judged.jsonl" ] && "$PY_MAIN" scripts/stage4_midtrain_judge_calib.py --score "$D/judged.jsonl" | tee "$D/score.json"
else
    RUN_NAME=${RUN_NAME:?set RUN_NAME}
    D="$OUT_ROOT/judge/$RUN_NAME"
    mkdir -p "$D"
    "$PY_MAIN" scripts/stage4_midtrain_judge.py --model "$MODEL" --base-url "$BASE_URL" --api-key-env "$KEY_ENV" \
        --queue "$OUT_ROOT/corpus/$RUN_NAME/judge_queue.jsonl" --out "$D/judged.jsonl" \
        --max-cost-usd "$MAX_COST_USD" --concurrency "$CONCURRENCY" --seed 42 ${LIMIT:+--limit $LIMIT} ${ONLY_FORMS:+--only-forms $ONLY_FORMS} ${ONLY_KINDS:+--only-kinds $ONLY_KINDS} ${REUSE:+--reuse $REUSE} $CONFIRM_FLAG
    if [ -s "$D/judged.jsonl" ]; then
        "$PY_MAIN" scripts/stage4_midtrain_judge_report.py --judged "$D/judged.jsonl" \
            --queue "$OUT_ROOT/corpus/$RUN_NAME/judge_queue.jsonl" --seed 42
    fi
    # APPLY=1: drop rows of the judged forms flagged unsupported (seeds over 8k chars kept)
    # and write corpus/${RUN_NAME}_judged. INPUT_RUNS lists the generation runs in the corpus.
    if [ "${APPLY:-0}" = "1" ] && [ "$CONFIRM" = "1" ]; then
        "$PY_MAIN" scripts/stage4_midtrain_apply_judge.py --corpus-dir "$OUT_ROOT/corpus/$RUN_NAME" \
            --judged "$D/judged.jsonl" --raw-root "$OUT_ROOT/gen" --runs ${INPUT_RUNS:?set INPUT_RUNS} \
            --split-runs ${SPLIT_RUNS:-} --forms "${ONLY_FORMS:-analysis,lesson}" --long-chars 8000 \
            --out-dir "$OUT_ROOT/corpus/${RUN_NAME}_judged" --seed 42
    fi
fi
