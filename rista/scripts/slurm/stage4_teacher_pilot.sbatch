#!/bin/bash
#SBATCH --job-name=cybercti-s4-teacher
#SBATCH --partition=prod
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# Stage 4 teacher pilot: about 200 never-solved items, one unhinted reply each from two
# DeepSeek models on Nebius Token Factory, hard USD cap shared by both. The API key comes
# from the project .env, sourced silently and never printed. Nothing enters the SFT data.
#
#   OUT_DIR=<abs dir> sbatch scripts/slurm/stage4_teacher_pilot.sbatch
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY="$MAIN_REPO/.venv/bin/python"
: "${OUT_DIR:?set OUT_DIR}"
N=${N:-200}
SEED=${SEED:-42}
MODELS=${MODELS:-deepseek-ai/DeepSeek-V4-Pro-0813,deepseek-ai/DeepSeek-V4.1-Flash-1017}
PRICES=${PRICES:-deepseek-ai/DeepSeek-V4-Pro-0813=1.32/3.96,deepseek-ai/DeepSeek-V4.1-Flash-1017=0.3/1.2}
BASE_URL=${BASE_URL:-https://api.tokenfactory.nebius.com/v1}
KEY_ENV=${KEY_ENV:-NEBIUS_API_KEY}
CAP=${CAP:-10}
MAX_TOKENS=${MAX_TOKENS:-32768}
CONCURRENCY=${CONCURRENCY:-16}
THINK_EXTRA=${THINK_EXTRA:-'{"chat_template_kwargs": {"thinking": true}}'}

cd "$REPO"
mkdir -p "$OUT_DIR" slurm_logs
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
set +u +x
set -a
# shellcheck disable=SC1091
source "$MAIN_REPO/.env" >/dev/null 2>&1
set +a
set -u
[ -n "${!KEY_ENV:-}" ] || { echo "$KEY_ENV is not set"; exit 1; }

echo "job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) models=$MODELS cap=$CAP max_tokens=$MAX_TOKENS"
"$PY" scripts/stage4_teacher_pilot.py select --out-dir "$OUT_DIR" --n "$N" --seed "$SEED"

run() {
    "$PY" scripts/stage4_teacher_pilot.py run --out-dir "$OUT_DIR" --models "$MODELS" --prices "$PRICES" \
        --base-url "$BASE_URL" --api-key-env "$KEY_ENV" --cost-cap "$CAP" --max-tokens "$MAX_TOKENS" \
        --concurrency "$CONCURRENCY" --seed "$SEED" "$@"
}

# Probe: first item on both models with the provider defaults. If a reply has an error or no
# reasoning text, set that probe aside and probe again with the explicit thinking flag.
EXTRA=""
run --limit 2
if grep -q '"api_error": "' "$OUT_DIR/pilot_raw.jsonl" || grep -q '"reasoning": null\|"reasoning": ""' "$OUT_DIR/pilot_raw.jsonl"; then
    echo "probe without extra body gave an error or no reasoning; retrying with $THINK_EXTRA"
    mv "$OUT_DIR/pilot_raw.jsonl" "$OUT_DIR/pilot_raw.probe_default.jsonl"
    EXTRA="$THINK_EXTRA"
    run --limit 2 --extra-body "$EXTRA"
    if grep -q '"api_error": "' "$OUT_DIR/pilot_raw.jsonl"; then
        echo "probe with the thinking flag failed too; stopping"; exit 1
    fi
fi
if [ -n "$EXTRA" ]; then run --extra-body "$EXTRA"; else run; fi
"$PY" scripts/stage4_teacher_pilot.py report --out-dir "$OUT_DIR"
echo "done"
