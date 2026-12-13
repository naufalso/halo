#!/bin/bash
#SBATCH --job-name=s5cmp-overlap
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 comparison, step 2 (CPU): overlap of DART with every eval set (Stage 3 dev and test, all
# processed benchmarks, MINERVA dev), and of our v1-tok25 and v1-large-tok25 with MINERVA dev
# (scripts/stage5_overlap.py). Writes item-ID lists and JSON under CyberCTI-stage4/outputs/stage5/compare/overlap/.
# Usage (from this worktree's root): sbatch scripts/slurm/stage5_compare_overlap.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
OUT=$S4/outputs/stage5/compare/overlap
mkdir -p "$OUT"
export PYTHONPATH=$REPO/src
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
"$PY_MAIN" scripts/stage5_overlap.py --train "dart=$DART_DIR/raw/train_v2_from_llama8b_direct_from_v3_cap200_seed.parquet" \
    --eval-default --out-json "$OUT/overlap_dart.json" --list-dir "$OUT" --examples "$DART_DIR/halo/overlap_examples_dart.json"
for v in v1-tok25 v1-large-tok25; do
    "$PY_MAIN" scripts/stage5_overlap.py --train "$v=$S4/outputs/stage4/sft_final/$v/sft_train.jsonl" \
        --eval "minerva_dev=$DART_DIR/raw/minerva_base_dev.parquet" \
        --out-json "$OUT/overlap_${v}_minerva_dev.json" --list-dir "$OUT/ours" --list-prefix "${v}__" \
        --examples "$DART_DIR/halo/overlap_examples_${v}_minerva_dev.json"
done
"$PY_MAIN" -I scripts/stage5_overlap_report.py "$OUT/overlap_dart.json" "$OUT/overlap_v1-tok25_minerva_dev.json" \
    "$OUT/overlap_v1-large-tok25_minerva_dev.json" > "$REPO/outputs/stage5/compare/overlap_tables.md"
echo done
