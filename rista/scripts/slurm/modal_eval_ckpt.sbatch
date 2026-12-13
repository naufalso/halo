#!/bin/bash
#SBATCH --job-name=modal-eval-ckpt
#SBATCH --partition=prod
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=05:00:00
#SBATCH --output=slurm_logs/%x-%j.out

# Modal backup of the Stage 5 checkpoint eval (stage5_eval_checkpoint.sbatch, KIND=full) for one full checkpoint.
# CPU job on prod: the GPU work runs on Modal (scripts/modal/eval_pipeline.py, one H200); this job uploads the
# checkpoint if the volume lacks it, waits on the Modal run, downloads the eval folder and runs
# scripts/modal/eval_inputs.sh finish, which writes OUT_ROOT/RUN_NAME/report.md as the cluster eval does.
# The staged inputs must already be on the volume at /runs/TAG/eval_inputs/<basename of STAGE_DIR>
# (docs/stages/modal_rerun.md, "RL checkpoint eval on Modal").
#
#   CK=/abs/.../scaleup_rl_v5_grpo/checkpoint-100 RUN_NAME=su_v5_rl_ck100_modal REF=su_v5_ep2_dev \
#       sbatch scripts/slurm/modal_eval_ckpt.sbatch
#
# Variables: CK (local checkpoint-N folder), RUN_NAME, REF (run name or path; empty for none), TAG (rl_v5),
# STAGE_DIR (outputs/coordinator/modal_rl_v5/eval_inputs/dev_general), PARTS (dev,general), SEEDS (42,43,44; the
# cluster dev eval default), CAP, GENERAL_CAP (as staged), OUT_ROOT (as eval_inputs.sh).
# Cost: about 6.20 USD per hour of Modal run (H200 4.99, 4 cores and 128 GiB 1.21); the app's timeout is 3 h.
set -euo pipefail
set +x
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/modal/eval_pipeline.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
: "${CK:?set CK (local checkpoint-N folder)}" "${RUN_NAME:?set RUN_NAME}"
TAG=${TAG:-rl_v5}
STAGE_DIR=${STAGE_DIR:-$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/modal_rl_v5/eval_inputs/dev_general}
PARTS=${PARTS:-dev,general}
SEEDS=${SEEDS:-42,43,44}
REF=${REF:-}
RESULTS=${RESULTS:-$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/modal_rl_v5/eval_results}
CK=${CK%/}
[ -f "$CK/config.json" ] || { echo "ERROR: $CK has no config.json" >&2; exit 1; }
REMOTE_CK="/$TAG/$(basename "$(dirname "$CK")")/$(basename "$CK")"
INPUTS="/runs/$TAG/eval_inputs/$(basename "$STAGE_DIR")"

source .env >/dev/null 2>&1  # Modal and HF auth from env; never echoed
export PYTHONUNBUFFERED=1
MODAL=$PROJECT_DIR/workspace/CyberCTI/.venv-modal/bin/modal
stamp() { echo "[modal-eval] $(date '+%F %T') $*"; }

# 1. Checkpoint upload, unless every local file is already on the volume.
nloc=$(find "$CK" -maxdepth 1 -type f | wc -l)
nrem=$("$MODAL" volume ls cybercti-runs "$REMOTE_CK" 2>/dev/null | grep -c "$(basename "$CK")/" || true)
if [ "$nrem" -lt "$nloc" ]; then
    [ "$nrem" -eq 0 ] || { echo "ERROR: $REMOTE_CK has $nrem of $nloc files; upload by hand to a new path" >&2; exit 1; }
    bytes=$(du -sb "$CK" | cut -f1); t0=$(date +%s)
    "$MODAL" volume put cybercti-runs "$CK" "$REMOTE_CK"
    dt=$(( $(date +%s) - t0 ))
    stamp "uploaded $bytes bytes in $dt s ($(( bytes / dt / 1000000 )) MB/s)"
    nrem=$("$MODAL" volume ls cybercti-runs "$REMOTE_CK" | grep -c "$(basename "$CK")/" || true)
    [ "$nrem" -eq "$nloc" ] || { echo "ERROR: $nrem of $nloc files on the volume" >&2; exit 1; }
else
    stamp "checkpoint already on the volume ($nrem files)"
fi

# 2. The eval on Modal; the client returns when the remote call ends.
t0=$(date +%s)
"$MODAL" run --detach scripts/modal/eval_pipeline.py::run_eval_ckpt --run-name "$RUN_NAME" --tag "$TAG" \
    --ckpt "/runs$REMOTE_CK" --inputs-local "$STAGE_DIR" --inputs-volume "$INPUTS" --parts "$PARTS" \
    --seeds "$SEEDS" || stamp "modal run exit $?"
stamp "modal run wall $(( $(date +%s) - t0 )) s"

# 3. Download and finish.
mkdir -p "$RESULTS"
"$MODAL" volume get cybercti-runs "/$TAG/eval/$RUN_NAME" "$RESULTS/"
cat "$RESULTS/$RUN_NAME/job.json"; echo
RUN_NAME=$RUN_NAME CKPT=$CK STAGE_DIR=$STAGE_DIR MODAL_DIR=$RESULTS/$RUN_NAME PARTS=$PARTS SEEDS=$SEEDS REF=$REF \
    bash scripts/modal/eval_inputs.sh finish
