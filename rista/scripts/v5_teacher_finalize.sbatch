#!/bin/bash
#SBATCH --partition=prod
#SBATCH --job-name=v5-final
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=$PROJECT_DIR/workspace/CyberCTI/slurm_logs/v5_final_%j.log
# Assemble every v5 answer batch (pilot and full; mcq_ans_mi is a slice of mcq_ans_f, so it is not
# listed: its replies are read by id), decontaminate, write report.json, cost_ledger.json, SHA256SUMS.
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI-v5-teacher
R=scripts/v5_teacher_run.sh
B=mcq_ans_p,mcq_ans_f,mcq_ans_t,misp_ans_f,scn_ans_p,scn_hint_p,scn_rms_rw_p,scn_ans_f,scn_rms_rw_f
B=$B,tool_ans_p,tool_ans_f,math_boxed_p,math_boxed_f,math_json_p,math_json_f
$R build assemble --tag v5 --batches $B
$R build decontam --tag v5 --workers 8
$R build report --tag v5
