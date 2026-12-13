#!/bin/bash
# Score the standard-prompt MATH-500 runs and write outputs/coordinator/math500_std/tables.md (CPU only). From the repo root:
#   srun -A "$SLURM_ACCOUNT" -p prod -c 2 --mem 16G -t 60 bash scripts/slurm/math500_std_finish.sh
# Scores every run of configs/eval/math500_std_*.txt that has predictions, then builds the paired report.
set -euo pipefail
E=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval
O=outputs/coordinator/math500_std
J=$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/cmp
export PYTHONPATH=$PWD/src CYBERCTI_TASKS_CONFIG=$PWD/configs/tasks.yaml
declare -A JS=([base]="thinkoff_rista_json/base" [mt_v2]="thinking_lenient_json/MT-v2" [s1]="thinking_lenient_json/S1"
               [v5]="thinkoff_rista_json/v5" [poc]="thinkoff_rista_json/PoC" [rista]="thinkoff_rista_json/RISTA")
for k in base mt_v2 s1 v5 poc rista; do
  for m in off on; do
    P=$E/math500_std_${k}_$m/mmlu_full/predictions_seed42.jsonl
    [ -f "$P" ] || { echo "skip $k $m (no predictions)"; continue; }
    .venv/bin/python scripts/math500_std_score.py --items $O/math500_std.jsonl --preds "$P" \
        --json-rescore "$J/${JS[$k]} ${m^^}.json" --out $O/${k}_$m.json --items-out $O/${k}_$m.items.jsonl > /dev/null
  done
done
.venv/bin/python scripts/math500_std_report.py --dir $O
