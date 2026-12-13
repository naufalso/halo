#!/bin/bash
#SBATCH --job-name=su-open-full
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Run several open-model evals (scripts/slurm/stage5_eval_open_model.sbatch) one after another in
# one 1-GPU job, so a batch of open models holds one GPU instead of one per model. Each model keeps
# its own serving and sampling from the registry in that script; only the item set comes from SET.
# Usage (from the repo root):
#   LIST=configs/eval/open_full_a.txt sbatch --nice=100 scripts/slurm/stage5_eval_open_multi.sbatch
# LIST lines: RUN_NAME MODEL [KEY=VALUE ...]   ('#' starts a comment). KEY=VALUE pairs are extra
# environment for that run only (for example MAX_TOKENS=4096, SMOKE=20, EVERY=20).
# Defaults for every line: SET=full (every item of the 20 external benchmarks, PARTS=final, Sigma
# dropped), OUT_ROOT=outputs/coordinator/open_full/runs, CYBERCTI_API_TIMEOUT=3600 (per-request
# client timeout in seconds; the 600 s default aborted long-generation runs before). A run whose
# folder has job.json with exit 0 is skipped, so a resubmitted job resumes; a failed run is logged
# and the job goes on to the next line; the job exits non-zero if any run failed. The single-model
# script refuses a folder that already holds run_meta.json, so move a failed run's folder aside
# before resubmitting its list.
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
: "${LIST:?set LIST}"
export SET=${SET:-full}
export OUT_ROOT=${OUT_ROOT:-$REPO/outputs/coordinator/open_full/runs}
export CYBERCTI_API_TIMEOUT=${CYBERCTI_API_TIMEOUT:-3600}
mkdir -p "$OUT_ROOT" slurm_logs
FAILED=0
while read -r RUN MODEL EXTRA; do
    [ -z "${RUN:-}" ] || [ "${RUN:0:1}" = "#" ] && continue
    if grep -qs '"exit": 0' "$OUT_ROOT/$RUN/job.json"; then echo "$(date +%H:%M) skip $RUN (done)"; continue; fi
    read -ra KV <<< "${EXTRA:-}"
    echo "$(date +%H:%M) start $RUN model=$MODEL set=$SET extra=${EXTRA:-none}"
    if env RUN_NAME="$RUN" MODEL="$MODEL" "${KV[@]}" bash scripts/slurm/stage5_eval_open_model.sbatch < /dev/null; then
        echo "$(date +%H:%M) done $RUN"
    else
        echo "$(date +%H:%M) FAILED $RUN" >&2; FAILED=1
    fi
done < "$LIST"
exit $FAILED
