#!/bin/bash
#SBATCH --job-name=cybercti-s5-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Runs stage5_eval_checkpoint.sbatch on the single checkpoint-* folder of TRAIN_DIR, resolved at job
# start, for evals queued behind a training run whose final step count is not known at submit time.
# Usage: TRAIN_DIR=<training output_dir> RUN_NAME=... KIND=full REF=... sbatch --dependency=afterok:<train>
#        scripts/slurm/stage5_eval_checkpoint_last.sbatch
set -uo pipefail
: "${TRAIN_DIR:?set TRAIN_DIR}"
mapfile -t C < <(ls -d "$TRAIN_DIR"/checkpoint-* 2>/dev/null)
[ "${#C[@]}" -eq 1 ] || { echo "ERROR: expected one checkpoint in $TRAIN_DIR, found ${#C[@]}"; exit 1; }
export CKPT="${C[0]}"
echo "resolved CKPT=$CKPT"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
exec bash scripts/slurm/stage5_eval_checkpoint.sbatch
