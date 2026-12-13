#!/bin/bash
#SBATCH --job-name=su-rl-v3-select
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Scale-up RL v3, step 2 of 2 after the hardness prescreen: scripts/scaleup_rl_v3.py select (CPU only). Reads the
# CTI replies (stage5_rl_resample.sbatch) and the general replies (scaleup_rl_prescreen_general.sbatch), drops long
# general rows, keeps rows whose rewards spread, takes the train set in the smoke run's stratum mix and writes
# $OUT/train_items.jsonl and $OUT/select_report.json. Exits non-zero (and writes no train set) when the prescreen is
# incomplete, the spread pool is under 2,000 rows or the train set overlaps an SFT or mid-training file, so an RL job
# chained afterok on this one does not start.
# Usage (from the repo root):
#   sbatch --dependency=afterany:<cti array>:<general array> scripts/slurm/scaleup_rl_v3_select.sbatch
# Variables: RL_V3 (default outputs/scaleup/rl_v3 of the main checkout), POOL, CTI_RUN, GENERAL_RUN, OUT,
# SELECT_ARGS (extra flags, for example --keep-held-out).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/scaleup_rl_v3.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
RL_V3=${RL_V3:-$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/rl_v3}
POOL=${POOL:-$RL_V3/pool}
CTI_RUN=${CTI_RUN:-$RL_V3/prescreen/cti}
GENERAL_RUN=${GENERAL_RUN:-$RL_V3/prescreen/general}
OUT=${OUT:-$RL_V3/train}
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/scaleup_rl_v3.py select --pool "$POOL" \
    --cti-run "$CTI_RUN" --general-run "$GENERAL_RUN" --out "$OUT" ${SELECT_ARGS:-}
