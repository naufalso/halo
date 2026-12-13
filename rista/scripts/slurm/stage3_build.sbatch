#!/bin/bash
#SBATCH --job-name=cybercti-s3-build
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 3 full build: every task with a generator (t10 and t11 are test-only SigmaHQ
# benchmarks built in Stage 1). CPU only, no network.
# Usage: sbatch scripts/slurm/stage3_build.sbatch (from the repository root)
#        (env overrides: TASKS, CUTOFF, SEED, OUT_DIR)
# Then:  sbatch --dependency=afterok:<jobid> scripts/slurm/stage3_dedup.sbatch
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
if [ ! -f "$ROOT/pyproject.toml" ] || [ ! -d "$ROOT/src/cybercti" ]; then
    echo "SLURM_SUBMIT_DIR=$ROOT is not the repository root" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p slurm_logs

TASKS=${TASKS:-t01,t02,t03,t04,t05,t06,t07,t08,t09,t12,t13,t14,t15,t16,t17,t18,t19}
OUT_DIR=${OUT_DIR:-data/processed/tasks}
ARGS=(--tasks "$TASKS" --out-dir "$OUT_DIR")
[ -n "${CUTOFF:-}" ] && ARGS+=(--cutoff "$CUTOFF")
[ -n "${SEED:-}" ] && ARGS+=(--seed "$SEED")

export PYTHONPATH="$ROOT/src" XDG_CACHE_HOME="$ROOT/.cache" CYBERCTI_RAW_DIR="$ROOT/data/raw"
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) start=$(date -u +%FT%TZ) tasks=$TASKS"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python -m cybercti.data.build "${ARGS[@]}"
wc -l "$OUT_DIR"/*.jsonl
echo "done end=$(date -u +%FT%TZ)"
