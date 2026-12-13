#!/bin/bash
# Add one model to the full MMLU-Pro eval (thinking on and off) in one command, from the repo root:
#   bash scripts/slurm/mmlu_full_add.sh NAME CKPT [TIME]
# Writes configs/eval/mmlu_full_NAME.txt (runs mmlu_full_NAME_on and mmlu_full_NAME_off, seed 42) and
# submits it with stage5_eval_multi.sbatch on 1 GPU (TIME default 04:00:00: thinking on took up to
# about 2 h per model, off about 25 min). CKPT is a full checkpoint folder. When the job is done,
# rebuild the report (it reads every configs/eval/mmlu_full_*.txt):
#   srun -p prod -A "$SLURM_ACCOUNT" -c 2 --mem 16G -t 60 env PYTHONPATH=src .venv/bin/python scripts/mmlu_full_report.py
# Commit the new list file.
set -euo pipefail
NAME=${1:?NAME}; CKPT=${2:?CKPT}; TIME=${3:-04:00:00}
[ -f scripts/slurm/stage5_eval_multi.sbatch ] || { echo "run from the repo root" >&2; exit 1; }
[ -d "$CKPT" ] || { echo "CKPT $CKPT is not a folder" >&2; exit 1; }
LIST=configs/eval/mmlu_full_${NAME}.txt
[ -e "$LIST" ] && { echo "$LIST exists" >&2; exit 1; }
{
    echo "# Full MMLU-Pro test split (PARTS=mmlu_full), seed 42, $NAME. Lines: RUN_NAME KIND CKPT PARTS SEEDS THINKING."
    echo "mmlu_full_${NAME}_off full $CKPT mmlu_full 42 off"
    echo "mmlu_full_${NAME}_on full $CKPT mmlu_full 42 on"
} > "$LIST"
LIST=$LIST sbatch -J su-eval-mmlufull --time="$TIME" scripts/slurm/stage5_eval_multi.sbatch
