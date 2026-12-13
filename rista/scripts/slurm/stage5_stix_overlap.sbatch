#!/bin/bash
#SBATCH --job-name=s5-stix-overlap
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5: 13-gram and record-ID overlap of every training set (DART and ours) with MINERVA's
# AnnoCTR and AZERG four-subtask test sets (scripts/build_azerg_stix_eval.py). Runs worker T's
# scripts/stage5_overlap.py from the s5-train worktree read only (no bytecode written there) on
# one row per unique passage: T2 to T4 repeat passages, which a per-file template filter would
# otherwise drop. Passage lists go to compare/overlap/stix/, then map to item ids (--propagate).
# Usage (from this worktree's root): sbatch scripts/slurm/stage5_stix_overlap.sbatch
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$REPO/src
PY=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
TOOL="$REPO/scripts/stage5_overlap.py"
S4=$PROJECT_DIR/workspace/CyberCTI-stage4
DATA=$S4/outputs/stage5/eval/_data/azerg_stix
OUT=$S4/outputs/stage5/compare/overlap/stix
EX=$DATA/overlap_examples  # shared text from both sides: outside git
mkdir -p "$OUT" "$EX"
M=$S4/outputs/stage4/midtrain/corpus/v1-chat
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) tool_commit=$(git -C "$(dirname "$TOOL")" rev-parse --short HEAD)"
TRAIN=(
    "dart=$PROJECT_DIR/workspace/external/minerva_baseline/raw/train_v2_from_llama8b_direct_from_v3_cap200_seed.parquet"
    "v1-tok25=$S4/outputs/stage4/sft_final/v1-tok25/sft_train.jsonl"
    "v1-large-tok25=$S4/outputs/stage4/sft_final/v1-large-tok25/sft_train.jsonl"
    "v2-tok25=$S4/outputs/stage4/v2/sft_final/v2-tok25/sft_train.jsonl"
    "v2-wide-tok25=$S4/outputs/stage4/v2/sft_final/v2-wide-tok25/sft_train.jsonl"
    "v2-large-tok25=$S4/outputs/stage4/v2/sft_final/v2-large-tok25/sft_train.jsonl"
    "v2-full-tok25=$S4/outputs/stage4/v2/sft_final/v2-full-tok25/sft_train.jsonl"
    "label_arm_t14_precut=$S4/outputs/stage4/v2/label_arm_t14_precut/sft_train_anscap5.jsonl"
    "midtrain_v1chat=$M/corpus-00000.jsonl,$M/corpus-00001.jsonl,$M/corpus-00002.jsonl,$M/corpus-00003.jsonl"
    "r6_label_rows=$S4/outputs/stage5/compare/r6_data/r4_label_rows_midtrain.jsonl"
)
for t in "${TRAIN[@]}"; do
    label=${t%%=*}
    "$PY" "$TOOL" --train "$t" \
        --eval "annoctr_stix=$DATA/processed/passages/annoctr_stix.jsonl" \
        --eval "azerg_stix=$DATA/processed/passages/azerg_stix.jsonl" \
        --out-json "$OUT/overlap_${label}.json" --list-dir "$OUT" --list-prefix "${label}__" \
        --examples "$EX/overlap_examples_${label}.json"
    echo "[$(date +%T)] $label done"
done
"$PY" scripts/build_azerg_stix_eval.py --out "$DATA/processed" --propagate "$OUT"
echo done
