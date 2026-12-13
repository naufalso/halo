#!/bin/bash
#SBATCH --job-name=cybercti-s4-judgecal
#SBATCH --partition=prod
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# Judge calibration for the Stage 4 hint rewrites (work item B): about 40 known cases
# (unhinted r1 passes, passed decoy-hint replies, leak-flagged gold-hint replies) judged by
# Kimi-K3.1-Pro on Nebius Token Factory, with a hard USD cap. The API key comes from the
# project .env, which is sourced silently and never printed.
#
#   HINTS_DIR=<smoke dir> OUT=<cal dir> sbatch scripts/slurm/stage4_hint_judge_cal.sbatch
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY="$MAIN_REPO/.venv/bin/python"
: "${HINTS_DIR:?set HINTS_DIR to the smoke folder}"
: "${OUT:?set OUT to the calibration folder}"
R1_TRACES=${R1_TRACES:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/sft/v2/cti_traces.jsonl}
MODEL=${MODEL:-moonshotai/Kimi-K3.1-Pro}
BASE_URL=${BASE_URL:-https://api.tokenfactory.nebius.com/v1}
KEY_ENV=${KEY_ENV:-NEBIUS_API_KEY}
CAP=${CAP:-3}
PRICE_IN=${PRICE_IN:-2}
PRICE_OUT=${PRICE_OUT:-10}
MAX_TOKENS=${MAX_TOKENS:-8192}
SEED=${SEED:-42}
EXTRA=${EXTRA:-'{"reasoning_effort": "low"}'}

cd "$REPO"
mkdir -p "$OUT" slurm_logs
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
set +u +x
set -a
# shellcheck disable=SC1091
source "$MAIN_REPO/.env" >/dev/null 2>&1
set +a
set -u
[ -n "${!KEY_ENV:-}" ] || { echo "$KEY_ENV is not set"; exit 1; }

echo "job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) model=$MODEL cap=$CAP max_tokens=$MAX_TOKENS"
"$PY" scripts/stage4_hint_judge.py build-cal --hints-dir "$HINTS_DIR" --r1-traces "$R1_TRACES" \
    --out "$OUT/cal_cases.jsonl" --seed "$SEED"

run() {  # extra args are passed through
    "$PY" scripts/stage4_hint_judge.py run --queue "$OUT/cal_cases.jsonl" --out "$OUT" --model "$MODEL" \
        --base-url "$BASE_URL" --api-key-env "$KEY_ENV" --cost-cap "$CAP" --price-in "$PRICE_IN" \
        --price-out "$PRICE_OUT" --max-tokens "$MAX_TOKENS" --concurrency 4 --seed "$SEED" "$@"
}

# One probe call with the reasoning setting; if the provider rejects it, probe again without.
run --limit 1 --extra-body "$EXTRA"
if grep -q '"error": "' "$OUT/judge_results.jsonl"; then
    echo "probe with $EXTRA failed; retrying the probe without extra body"
    mv "$OUT/judge_results.jsonl" "$OUT/judge_results.probe_failed.jsonl"
    EXTRA=""
    run --limit 1
    if grep -q '"error": "' "$OUT/judge_results.jsonl"; then
        echo "probe failed again; stopping"; exit 1
    fi
fi
if [ -n "$EXTRA" ]; then run --extra-body "$EXTRA"; else run; fi
"$PY" scripts/stage4_hint_judge.py score-cal --queue "$OUT/cal_cases.jsonl" --out "$OUT"
echo "done"
