#!/bin/bash
# Score the official-form MMLU-Pro runs and write outputs/coordinator/mmlu_official/tables.md (CPU only). From the repo root:
#   srun -A "$SLURM_ACCOUNT" -p prod -c 2 --mem 16G -t 60 bash scripts/slurm/mmlu_official_finish.sh
# Scores every run of configs/eval/mmlu_official*.txt that has predictions (six models, thinking off and on; the
# MT-v1 runs were cancelled and have no rescore files), then the report.
set -euo pipefail
E=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval
O=outputs/coordinator/mmlu_official
R=$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/mmlu_full/rescore
declare -A JS=([rista_off]=mmlu_full_rista_grpo200_off [base_off]=mmlu_full_base_off [rista_on]=mmlu_full_rista_grpo200_on [base_on]=mmlu_full_base_on+retry [v5_off]=mmlu_full_v5_off [v5_on]=mmlu_full_v5_on+retry [poc_off]=mmlu_full_rista_off [poc_on]=mmlu_full_rista_on+retry [mt_v2_off]=mmlu_full_mt_v2_off [mt_v2_on]=mmlu_full_mt_v2_on [s1_off]=mmlu_full_s1_off [s1_on]=mmlu_full_s1_on)
for k in rista_off base_off rista_on base_on v5_off v5_on poc_off poc_on mt_v2_off mt_v2_on s1_off s1_on; do
    P=$E/mmlu_official_$k/mmlu_full/predictions_seed42.jsonl
    [ -f "$P" ] || { echo "skip $k (no predictions)"; continue; }
    .venv/bin/python scripts/mmlu_official_score.py --items $O/mmlu_pro_official_full.jsonl --preds "$P" \
        --json-rescore "$R/${JS[$k]}.json" --out $O/$k.json --items-out $O/$k.items.jsonl
done
.venv/bin/python scripts/mmlu_official_report.py --dir $O
