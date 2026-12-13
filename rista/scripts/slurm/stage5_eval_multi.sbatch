#!/bin/bash
#SBATCH --job-name=su-eval-multi
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Run several stage5_eval_checkpoint.sbatch evals one after another in one 1-GPU job, so a batch
# of evals holds one GPU instead of one per model.
# Usage (from the repo root): LIST=path/to/list.txt sbatch scripts/slurm/stage5_eval_multi.sbatch
# LIST lines: RUN_NAME KIND CKPT PARTS SEEDS THINKING   (CKPT "-" for KIND=base; '#' starts a comment)
# A run whose folder already has report.md (or final/summary.md) is skipped, so a resubmitted job resumes. A failed run
# is logged and the job goes on to the next line; the job exits non-zero if any run failed.
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
: "${LIST:?set LIST}"
OUT_ROOT=${OUT_ROOT:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval}
FAILED=0
while read -r RUN KIND CKPT PARTS SEEDS THINKING; do
    [ -z "${RUN:-}" ] || [ "${RUN:0:1}" = "#" ] && continue
    # dev/general/mmlu_full runs end with report.md; PARTS=final runs end with final/summary.md.
    if [ -f "$OUT_ROOT/$RUN/report.md" ] || [ -f "$OUT_ROOT/$RUN/final/summary.md" ]; then
        echo "$(date +%H:%M) skip $RUN (done)"; continue; fi
    [ "$CKPT" = "-" ] && CKPT=""
    echo "$(date +%H:%M) start $RUN kind=$KIND parts=$PARTS seeds=$SEEDS thinking=$THINKING"
    if env RUN_NAME="$RUN" KIND="$KIND" CKPT="$CKPT" PARTS="$PARTS" SEEDS="$SEEDS" THINKING="$THINKING" \
           OUT_ROOT="$OUT_ROOT" bash scripts/slurm/stage5_eval_checkpoint.sbatch < /dev/null; then
        echo "$(date +%H:%M) done $RUN"
    else
        echo "$(date +%H:%M) FAILED $RUN" >&2; FAILED=1
    fi
done < "$LIST"
exit $FAILED
