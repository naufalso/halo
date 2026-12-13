#!/bin/bash
# Regenerate compare/results_full.csv and compare/results_test_cap300.csv from the runs that exist.
# Run on a CPU node: srun --partition=prod --account="$SLURM_ACCOUNT" --cpus-per-task=4 --mem=16G bash scripts/stage5_results_csv.sh
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/src CYBERCTI_TASKS_CONFIG=$PWD/configs/tasks.yaml
V=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
E=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval
C=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare
FULL=(); TEST=()
for spec in "base|base|final_base|base_test" "DART-CTI|DART-CTI SFT|final_r2_dart|r2_dart_full_test" \
    "R3 mid-training only|mid-training|final_r3_midtrain|r3_midtrain_test" \
    "R2 SFT only|SFT|final_r2_v2tok25|r2_v2tok25_test" "R5|mid-training + SFT|final_r5|r5_midsft_v2tok25_full_test" \
    "R9|+ label rows|final_r9|r9_midsft_v2tok25label_ep2_full_test" "R12|+ label rows, 3 epochs|final_r12|r12_midsft_v2tok25label_ep3_full_test" \
    "RL ck40|+ RL 40 steps|final_rl_ck40|rl_r9_dapo60_ck40_test" "RL ck60|+ RL 60 steps|final_rl_ck60|rl_r9_dapo60_ck60_test" \
    "R5 seed 43|mid-training + SFT, seed 43|final_r5s2|"; do
    IFS='|' read -r n s f t <<< "$spec"

    [ -f "$E/$f/job.json" ] && FULL+=("$n|$s|$E/$f")
    if [ -n "$t" ] && [ -f "$E/$t/job.json" ] && [ -f "$E/$f/job.json" ]; then TEST+=("$n|$s|$E/$t,$E/$f"); fi
done
$V scripts/stage5_results_csv.py full --models "${FULL[@]}" --out $C/results_full.csv
$V scripts/stage5_results_csv.py test --ids $PWD/configs/subsets/stage3_test_cap300.txt --models "${TEST[@]}" --out $C/results_test_cap300.csv
