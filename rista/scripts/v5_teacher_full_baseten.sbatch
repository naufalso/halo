#!/bin/bash
#SBATCH --partition=prod
#SBATCH --job-name=v5-bt-full
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=$PROJECT_DIR/workspace/CyberCTI/slurm_logs/v5_bt_full_%j.log
# Weak-skill v5 teacher rows, full run on Baseten: one sequential chain (the cap check reads the
# ledger at the start of each batch, so only one Baseten process runs at a time). Each batch also
# has its own --run-budget. Order: all generation calls, then tool answers, ATE answers, RMS rewrites,
# MCQ answers, MISP answers.
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI-v5-teacher
R=scripts/v5_teacher_run.sh
B="--provider baseten --concurrency 32"
$R build misp-pages
$R build mcq-gen --name mcq_gen_f
$R build scn-gen --name scn_gen_f
$R build tool-gen --name tool_gen_f --n 680
$R build mcq-gen --name misp_gen_f --source misp --pages 260
$R api --batch mcq_gen_f $B --run-budget 8
$R api --batch scn_gen_f $B --run-budget 3
$R api --batch tool_gen_f $B --run-budget 6
$R api --batch misp_gen_f $B --run-budget 2
$R build tool-ans --name tool_ans_f --gen tool_gen_f
$R api --batch tool_ans_f $B --run-budget 5
$R build scn-ans --name scn_ans_f --gen scn_gen_f --ate-only
$R api --batch scn_ans_f $B --run-budget 18
$R build scn-rms --name scn_rms_rw_f --ans scn_ans_f_rms_norun
$R api --batch scn_rms_rw_f $B --run-budget 6
$R build mcq-ans --name mcq_ans_f --gen mcq_gen_f
$R api --batch mcq_ans_f $B --run-budget 30
$R build mcq-ans --name misp_ans_f --gen misp_gen_f
$R api --batch misp_ans_f $B --run-budget 5
$R build costs
