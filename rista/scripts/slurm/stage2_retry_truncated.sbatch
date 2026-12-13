#!/bin/bash
#SBATCH --job-name=cybercti-s2-retry-trunc
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Rerun only the rows of an API eval run that hit the token limit (or another finish reason),
# with a larger or the same limit, then
# merge them into the run and rescore it offline. The other rows are kept as they were.
# Env (required): SRC (run dir holding predictions_seed<SEED>.jsonl), MODEL, TEMPERATURE,
#   EXTRA_BODY. Optional: SEED (42), MAX_TOKENS (16384), CONCURRENCY (16),
#   BASE_URL (HF router), KEY_ENV (HF_TOKEN), BENCHMARK (actor),
#   REASONS (comma-separated finish reasons to retry; default length), TAG (MAX_TOKENS).
# Writes $SRC/../<run>_retry<MAX_TOKENS>/ (the retried rows) and
#   $SRC/../<run>_merged<MAX_TOKENS>/ (merged predictions, rescored summary).
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI
mkdir -p slurm_logs

: "${SRC:?}" "${MODEL:?}" "${TEMPERATURE:?}" "${EXTRA_BODY:?}"
SEED=${SEED:-42}
MAX_TOKENS=${MAX_TOKENS:-16384}
CONCURRENCY=${CONCURRENCY:-16}
BASE_URL=${BASE_URL:-https://router.huggingface.co/v1}
KEY_ENV=${KEY_ENV:-HF_TOKEN}
BENCHMARK=${BENCHMARK:-actor}
REASONS=${REASONS:-length}
TAG=${TAG:-$MAX_TOKENS}
export REASONS
PRED=$SRC/predictions_seed$SEED.jsonl
RETRY=${SRC%/}_retry$TAG
MERGED=${SRC%/}_merged$TAG
mkdir -p "$RETRY" "$MERGED"

set -a
# shellcheck disable=SC1091
source .env >/dev/null 2>&1
set +a
[ -n "${!KEY_ENV:-}" ] || { echo "$KEY_ENV is not set in .env"; exit 2; }
export XDG_CACHE_HOME=$PWD/.cache PYTHONPATH=$PWD/src
PY=.venv/bin/python
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain -- src scripts configs | wc -l)"
echo "src=$SRC reasons=$REASONS model=$MODEL max_tokens=$MAX_TOKENS temperature=$TEMPERATURE extra_body=$EXTRA_BODY"

# 1. The truncated items, taken from the frozen benchmark files.
$PY - "$PRED" "$RETRY/items.jsonl" <<'PY'
import json, os, sys
from pathlib import Path
pred, out = Path(sys.argv[1]), Path(sys.argv[2])
reasons = set(os.environ["REASONS"].split(","))
src = [json.loads(line) for line in pred.open() if line.strip()]
# Retries are keyed by (id, task) and come back as sample 0, so a file with several samples
# per item would end up with duplicate rows. Refuse it before any paid request.
if any(r.get("sample_idx", 0) != 0 for r in src) or len({(r["id"], r["task"]) for r in src}) != len(src):
    raise SystemExit("source has several samples per item; this retry supports one sample per item")
keys = {(r["id"], r["task"]) for r in src if r["finish_reason"] in reasons}
bench = Path("data/processed/benchmarks")
rows = []
for path in sorted(bench.glob("*.jsonl")):
    for line in path.open():
        item = json.loads(line)
        if (item["id"], item["task"]) in keys:
            rows.append(line if line.endswith("\n") else line + "\n")
if len(rows) != len(keys):
    raise SystemExit(f"found {len(rows)} of {len(keys)} items to retry")
out.write_text("".join(rows), encoding="utf-8")
print(f"items to retry ({sorted(reasons)}): {len(rows)}")
PY

# 2. Rerun them with the larger limit.
$PY -m cybercti.eval --benchmark "$RETRY/items.jsonl" --model "$MODEL" \
    --base-url "$BASE_URL" --api-key-env "$KEY_ENV" --seeds "$SEED" \
    --temperature "$TEMPERATURE" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
    --extra-body "$EXTRA_BODY" --output-dir "$RETRY"

# 3. Replace the truncated rows and rescore the whole run offline.
$PY - "$PRED" "$RETRY/predictions_seed$SEED.jsonl" "$MERGED/predictions_seed$SEED.jsonl" <<'PY'
import json, os, sys
orig, retry, out = sys.argv[1:4]
reasons = set(os.environ["REASONS"].split(","))
new = {(r["id"], r["task"]): r for r in map(json.loads, open(retry))}
rows, replaced = [], 0
for r in map(json.loads, open(orig)):
    key = (r["id"], r["task"])
    if r["finish_reason"] in reasons and key in new:
        r = new[key]
        replaced += 1
    rows.append(r)
with open(out, "w", encoding="utf-8") as fh:
    for r in rows:
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
still = sum(1 for r in rows if r["finish_reason"] in reasons)
print(f"replaced {replaced} rows; still {sorted(reasons)} after the retry: {still}")
PY
$PY -m cybercti.eval --benchmark "$BENCHMARK" --model "$MODEL" --seeds "$SEED" \
    --score-only "$MERGED/predictions_seed$SEED.jsonl" --output-dir "$MERGED/rescored"
cat "$MERGED/rescored/summary.md"
