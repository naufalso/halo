#!/bin/bash
#SBATCH --job-name=s5cmp-overlap-midtrain
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 comparison (CPU): overlap of the v1-chat mid-training corpus (the four shards R3, R5 and R6 trained on, built
# from corpus/final) and of R6's label rows with MINERVA dev, the nine MINERVA Table 1 benchmarks (AthenaBench CKT,
# RCM, VSP, ATE, RMS, CyberMetric, APTNER, AnnoCTR, AZERG) and CTIBench (scripts/stage5_overlap.py, same measures).
# Lists: CyberCTI-stage4/outputs/stage5/compare/overlap/ours/{midtrain_v1chat,r6_label_rows}__<bench>.txt.
# Usage (from this worktree's root): sbatch scripts/slurm/stage5_compare_overlap_midtrain.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
export PYTHONPATH=$REPO/src
OUT=$S4/outputs/stage5/compare/overlap
B=$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks
M=$S4/outputs/stage4/midtrain/corpus/v1-chat
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain -- scripts | wc -l)"
(cd "$M" && sha256sum -c SHA256SUMS)
EVALS=(--eval "minerva_dev=$DART_DIR/raw/minerva_base_dev.parquet")
for b in athenabench_ckt athenabench_rcm athenabench_vsp athenabench_ate athenabench_rms cybermetric_500 aptner_ner annoctr_ner azerg_ner \
         ctibench_ate ctibench_mcq ctibench_rcm ctibench_taa ctibench_vsp; do
    EVALS+=(--eval "$b=$B/$b.jsonl")
done
"$PY_MAIN" scripts/stage5_overlap.py --train "midtrain_v1chat=$M/corpus-00000.jsonl,$M/corpus-00001.jsonl,$M/corpus-00002.jsonl,$M/corpus-00003.jsonl" \
    "${EVALS[@]}" --out-json "$OUT/overlap_midtrain_v1chat.json" --list-dir "$OUT/ours" --list-prefix "midtrain_v1chat__" \
    --examples "$DART_DIR/halo/overlap_examples_midtrain_v1chat.json"
"$PY_MAIN" scripts/stage5_overlap.py --train "r6_label_rows=$S4/outputs/stage5/compare/r6_data/r4_label_rows_midtrain.jsonl" \
    "${EVALS[@]}" --out-json "$OUT/overlap_r6_label_rows.json" --list-dir "$OUT/ours" --list-prefix "r6_label_rows__" \
    --examples "$DART_DIR/halo/overlap_examples_r6_label_rows.json"
"$PY_MAIN" -I scripts/stage5_overlap_report.py "$OUT/overlap_midtrain_v1chat.json" "$OUT/overlap_r6_label_rows.json" \
    > "$REPO/outputs/stage5/compare/overlap_tables_midtrain.md"
echo done
