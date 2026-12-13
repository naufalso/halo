#!/bin/bash
#SBATCH --partition=prod
#SBATCH --job-name=v5-mi-mcq
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=$PROJECT_DIR/workspace/CyberCTI/slurm_logs/v5_mi_mcq_%j.log
# Second half of the knowledge MCQ answer calls on the Mistral API (same teacher model), for time:
# at 1.5 calls per second the Baseten chain would answer all MCQ questions in about 80 minutes.
# The Baseten run of mcq_ans_f skips every id that already has a reply. Runs after the math job
# (one Mistral process at a time).
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI-v5-teacher
R=scripts/v5_teacher_run.sh
$R build mcq-ans --name mcq_ans_mi --gen mcq_gen_f --slice 3300:
$R api --batch mcq_ans_mi --provider mistral --concurrency 96 --max-rps 4 --run-budget 10
