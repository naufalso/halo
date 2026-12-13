#!/bin/bash
#SBATCH --job-name=cybercti-su-web
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Scale-up v2, Track 3: web CTI collection.
#
# Pilot gate (default mode):
#   PILOT=1 FIRECRAWL_CAP=50 TAVILY_CAP=100 LINKUP_USD_CAP=1.50 sbatch scripts/slurm/scaleup_web_collect.sbatch
#
# Full mode, one capped tranche (rerun with the same OUT_DIR to resume; the ledger persists).
# FC_CAP, TV_CAP and LU_CAP_USD are the spend limits of this run and are required.
# FIRECRAWL_CAP, TAVILY_CAP and LINKUP_USD_CAP are the lifetime caps of OUT_DIR (defaults 9500,
# 65000, 75). DRY_RUN=1 prints the planned calls and cost without any network call.
#   MODE=full DRY_RUN=1 FC_CAP=475 TV_CAP=3250 LU_CAP_USD=3.75 sbatch scripts/slurm/scaleup_web_collect.sbatch
#   MODE=full FC_CAP=475 TV_CAP=3250 LU_CAP_USD=3.75 EXTRA_ARGS="--max-queries 2000" \
#       sbatch scripts/slurm/scaleup_web_collect.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY_MAIN="$MAIN_REPO/.venv/bin/python"
MODE=${MODE:-pilot}
PILOT=${PILOT:-1}
DRY_RUN=${DRY_RUN:-0}
EXTRA_ARGS=${EXTRA_ARGS:-}

if [ "$MODE" = "pilot" ]; then
    [ "$PILOT" = "1" ] || { echo "ERROR: MODE=pilot needs PILOT=1 (use MODE=full for the collection)" >&2; exit 1; }
    OUT_DIR=${OUT_DIR:-$MAIN_REPO/outputs/scaleup/web/pilot}
elif [ "$MODE" = "full" ]; then
    OUT_DIR=${OUT_DIR:-$MAIN_REPO/outputs/scaleup/web/full}
    for v in FC_CAP TV_CAP LU_CAP_USD; do
        [ -n "${!v:-}" ] || { echo "ERROR: MODE=full needs $v (tranche cap for this run)" >&2; exit 1; }
    done
else
    echo "ERROR: MODE must be pilot or full" >&2
    exit 1
fi

# Keys are needed only for real calls. A dry run never reads them.
if [ "$DRY_RUN" != "1" ]; then
    set +u +x
    source .env >/dev/null
    set -euo pipefail
fi

export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cybercti-$SLURM_JOB_ID"
export PYTHONPATH="$REPO/src"
export CYBERCTI_RAW_DIR=$MAIN_REPO/data/raw
mkdir -p "$XDG_CACHE_HOME" "$OUT_DIR"

echo "host=$(hostname) job=$SLURM_JOB_ID mode=$MODE dry_run=$DRY_RUN commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain | wc -l) out=$OUT_DIR"
"$PY_MAIN" -m py_compile scripts/scaleup_web_collect.py
if [ "$MODE" = "pilot" ]; then
    "$PY_MAIN" scripts/scaleup_web_collect.py --mode pilot --out-dir "$OUT_DIR" \
        --firecrawl-cap "${FIRECRAWL_CAP:-50}" --tavily-cap "${TAVILY_CAP:-100}" \
        --linkup-usd-cap "${LINKUP_USD_CAP:-1.50}" --workers 4
else
    DRY_FLAG=()
    [ "$DRY_RUN" = "1" ] && DRY_FLAG=(--dry-run)
    # shellcheck disable=SC2086
    "$PY_MAIN" scripts/scaleup_web_collect.py --mode full --out-dir "$OUT_DIR" \
        --firecrawl-cap "${FIRECRAWL_CAP:-9500}" --tavily-cap "${TAVILY_CAP:-65000}" \
        --linkup-usd-cap "${LINKUP_USD_CAP:-75}" \
        --fc-cap "$FC_CAP" --tv-cap "$TV_CAP" --lu-cap-usd "$LU_CAP_USD" \
        --workers 4 --concurrency "${CONCURRENCY:-4}" "${DRY_FLAG[@]}" $EXTRA_ARGS
fi
rm -rf "$XDG_CACHE_HOME"
