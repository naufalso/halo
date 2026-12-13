#!/bin/bash
#SBATCH --job-name=cybercti-s2-smoke-or
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 2 Step 1 smoke test through OpenRouter (CPU only; the model runs at the provider).
# The eval client runs the actor suite twice (run_a, run_b), 3 seeds each, against one pinned
# provider, then applies the rerun check from scripts/slurm/stage2_smoke_vllm.sbatch verbatim.
# Needs OPENROUTER_API_KEY in .env (never printed). Paid API: about $2 for gpt-oss-20b.
# Usage: sbatch scripts/slurm/stage2_smoke_openrouter.sbatch  (env overrides: MODEL, PROVIDER, RUNS,
#        MAX_TOKENS, CONCURRENCY, SEEDS, BASE_URL, KEY_ENV, TEMPERATURE, EXTRA_BODY, OUT_ROOT,
#        BENCHMARK: suite, names or JSONL paths, comma separated; default actor)
# HF Inference example: BASE_URL=https://router.huggingface.co/v1 KEY_ENV=HF_TOKEN
#        MODEL=openai/gpt-oss-20b:coreweave EXTRA_BODY='{"top_p": 1.0, "reasoning_effort": "medium"}'
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI
mkdir -p slurm_logs

MODEL=${MODEL:-openai/gpt-oss-20b}
PROVIDER=${PROVIDER:-coreweave}
BASE_URL=${BASE_URL:-https://openrouter.ai/api/v1}
KEY_ENV=${KEY_ENV:-OPENROUTER_API_KEY}
TEMPERATURE=${TEMPERATURE:-0.0}
MAX_TOKENS=${MAX_TOKENS:-8192}
CONCURRENCY=${CONCURRENCY:-32}
SEEDS=${SEEDS:-42,43,44}
EXTRA_BODY=${EXTRA_BODY:-"{\"provider\": {\"only\": [\"$PROVIDER\"], \"allow_fallbacks\": false}, \"reasoning\": {\"effort\": \"medium\"}}"}
OUT_ROOT=${OUT_ROOT:-outputs/stage2/smoke}
BENCHMARK=${BENCHMARK:-actor}
OUT=$OUT_ROOT/$(echo "$BASE_URL" | sed -E 's#https?://([^/]+).*#\1#' | cut -d. -f1-2 | tr . -)-$(echo "$MODEL" | tr '/:' '__')-${SLURM_JOB_ID}
mkdir -p "$OUT"

# The key comes from .env; check it is set without printing it.
[ -f .env ] || { echo ".env missing"; exit 2; }
set -a
# shellcheck disable=SC1091
source .env >/dev/null 2>&1
set +a
[ -n "${!KEY_ENV:-}" ] || { echo "$KEY_ENV is not set in .env"; exit 2; }

export XDG_CACHE_HOME=$PWD/.cache PYTHONPATH=$PWD/src
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain -- src scripts configs | wc -l)"
echo "base_url=$BASE_URL key_env=$KEY_ENV temperature=$TEMPERATURE extra_body=$EXTRA_BODY"
echo "benchmark=$BENCHMARK"
echo "model=$MODEL provider=$PROVIDER max_tokens=$MAX_TOKENS concurrency=$CONCURRENCY seeds=$SEEDS"

RUNS=${RUNS:-run_a run_b}   # RUNS=run_a for a single pilot run (no rerun check)
echo "runs=$RUNS"
rc=0
for RUN in $RUNS; do
    echo "[$(date +%T)] start $RUN"
    .venv/bin/python -m cybercti.eval --benchmark "$BENCHMARK" --model "$MODEL" \
        --base-url "$BASE_URL" --api-key-env "$KEY_ENV" \
        --seeds "$SEEDS" --temperature "$TEMPERATURE" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
        --extra-body "$EXTRA_BODY" --output-dir "$OUT/$RUN" || rc=$?
    echo "[$(date +%T)] done $RUN rc=$rc"
done

if [ ! -d "$OUT/run_a" ] || [ ! -d "$OUT/run_b" ]; then
    echo "single run: no rerun check"
    [ -f "$OUT/run_a/summary.md" ] && cat "$OUT/run_a/summary.md"
    exit $rc
fi

# The agreed rerun check, taken verbatim from the vLLM smoke script.
CHECK=$(mktemp)
sed -n "/^\.venv\/bin\/python - \"\$OUT\" <<'PY'$/,/^PY$/p" scripts/slurm/stage2_smoke_vllm.sbatch | sed '1d;$d' > "$CHECK"
test -s "$CHECK"
check_rc=0
.venv/bin/python "$CHECK" "$OUT" | tee "$OUT/rerun_check.txt" || check_rc=$?
rm -f "$CHECK"
exit $(( rc != 0 ? rc : check_rc ))
