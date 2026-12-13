#!/bin/bash
#SBATCH --job-name=cybercti-su-opencti
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Scale-up v2, Track 2: clone open-license CTI repos at their last commit before the
# cutoff (2025-07-01), then build the domain seeds for GPU Job C. CPU only.
#   sbatch scripts/slurm/scaleup_fetch_open_cti.sbatch
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY_MAIN="$MAIN_REPO/.venv/bin/python"
OPEN_CTI=${OPEN_CTI:-$MAIN_REPO/data/raw/scaleup/open_cti}
OUT_DIR=${OUT_DIR:-$MAIN_REPO/outputs/scaleup/midtrain_v2/seeds_domain}
SEED=${SEED:-42}
CUTOFF_TS=2025-07-01T00:00:00Z
SKIP_CLONE=${SKIP_CLONE:-0}

export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp}/cybercti-$SLURM_JOB_ID"
export PYTHONPATH="$REPO/src"
export CYBERCTI_RAW_DIR=$MAIN_REPO/data/raw
export GIT_TERMINAL_PROMPT=0
mkdir -p "$XDG_CACHE_HOME" "$OUT_DIR" "$OPEN_CTI"

echo "host=$(hostname) job=$SLURM_JOB_ID commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain | wc -l)"

# clone_pre_cutoff <name> <url> <extra clone args...>: clone once, then check out the last
# commit before the cutoff and record it in <name>.commit.
clone_pre_cutoff() {
    local name=$1 url=$2
    shift 2
    local dir="$OPEN_CTI/$name"
    if [ ! -d "$dir/.git" ]; then
        git clone -q "$@" "$url" "$dir"
    fi
    local c
    c=$(git -C "$dir" rev-list -1 --before="$CUTOFF_TS" HEAD || true)
    if [ -z "$c" ]; then
        echo "ERROR: no commit before $CUTOFF_TS in $name" >&2
        return 1
    fi
    git -C "$dir" checkout -q "$c"
    echo "$c $(git -C "$dir" log -1 --format=%cI "$c")" > "$OPEN_CTI/$name.commit"
    echo "$name at $(cat "$OPEN_CTI/$name.commit")"
}

if [ "$SKIP_CLONE" != "1" ]; then
    # GitHub Advisory Database: shallow, blob-less and sparse (reviewed advisories only).
    if [ ! -d "$OPEN_CTI/advisory-database/.git" ]; then
        git clone -q --filter=blob:none --no-checkout --shallow-since=2025-05-01 \
            https://github.com/github/advisory-database.git "$OPEN_CTI/advisory-database"
        git -C "$OPEN_CTI/advisory-database" sparse-checkout set advisories/github-reviewed
    fi
    clone_pre_cutoff advisory-database https://github.com/github/advisory-database.git || true
    clone_pre_cutoff misp-galaxy https://github.com/MISP/misp-galaxy.git --filter=blob:none || true
    clone_pre_cutoff atlas-data https://github.com/mitre-atlas/atlas-data.git || true
    clone_pre_cutoff OSSEM-DD https://github.com/OTRF/OSSEM-DD.git || true
    du -sh "$OPEN_CTI"/* 2>/dev/null || true
fi

"$PY_MAIN" -m py_compile scripts/scaleup_fetch_open_cti.py
"$PY_MAIN" scripts/scaleup_fetch_open_cti.py --out-dir "$OUT_DIR" --open-cti-dir "$OPEN_CTI" \
    --seed "$SEED" --workers 8 ${EXTRA_ARGS:-}
rm -rf "$XDG_CACHE_HOME"
