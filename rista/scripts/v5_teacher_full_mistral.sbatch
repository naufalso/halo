#!/bin/bash
#SBATCH --partition=prod
#SBATCH --job-name=v5-mi-math
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=$PROJECT_DIR/workspace/CyberCTI/slurm_logs/v5_mi_math_%j.log
# Weak-skill v5 math rows on the Mistral API (same teacher, DeepSeek-V4.1-Flash-1017, at most 4 calls
# per second). The Baseten ledger headroom (about 69 USD) is taken by the CTI builds and the tool rows.
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI-v5-teacher
R=scripts/v5_teacher_run.sh
M="--provider mistral --concurrency 48 --max-rps 4"
$R build math --name math_boxed_f --n 2400 --variant boxed
$R build math --name math_json_f --n 1350 --variant json
$R api --batch math_boxed_f $M --run-budget 25
$R api --batch math_json_f $M --run-budget 12
