#!/bin/bash
#SBATCH --job-name=s5cmp-overlap-rsconv
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 comparison (CPU): 13-gram and record-ID overlap of the RedSage-Conv SFT subsample with every eval set
# (Stage 3 dev and test, all processed benchmarks, MINERVA dev), the same check as the DART one
# (scripts/stage5_overlap.py --eval-default). Lists and JSON under CyberCTI-stage4/outputs/stage5/compare/overlap/rsconv/.
# The examples file holds text of both sides and stays outside git. Usage: sbatch scripts/slurm/stage5_compare_overlap_rsconv.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
OUT=$S4/outputs/stage5/compare/overlap
RS=$PROJECT_DIR/workspace/external/redsage_conv/halo
mkdir -p "$OUT/rsconv"
export PYTHONPATH=$REPO/src
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
"$PY_MAIN" scripts/stage5_overlap.py --train "rsconv=$RS/sft_train.jsonl" --eval-default \
    --out-json "$OUT/overlap_rsconv.json" --list-dir "$OUT/rsconv" --examples "$RS/overlap_examples_rsconv.json"
echo done
