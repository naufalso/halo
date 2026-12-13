#!/bin/bash
#SBATCH --partition=prod
#SBATCH --job-name=v5-mi-top
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=$PROJECT_DIR/workspace/CyberCTI/slurm_logs/v5_mi_topup_%j.log
# Knowledge MCQ top-up on the Mistral API (same teacher): about 600 more pages (Enterprise software,
# CWE, CAPEC, CISA ICS), because the first pass projects below 5,000 kept rows. Runs after the
# Mistral MCQ half (one Mistral process at a time).
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI-v5-teacher
R=scripts/v5_teacher_run.sh
M="--provider mistral --concurrency 96 --max-rps 4"
$R build mcq-gen --name mcq_gen_t --topup
$R api --batch mcq_gen_t $M --run-budget 3
$R build mcq-ans --name mcq_ans_t --gen mcq_gen_t
$R api --batch mcq_ans_t $M --run-budget 6
