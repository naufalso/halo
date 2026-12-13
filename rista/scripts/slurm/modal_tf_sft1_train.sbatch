#!/bin/bash
#SBATCH --job-name=modal-tf1-train
#SBATCH --partition=prod
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=slurm_logs/%x-%j.out

# TF-SFT1 training on Modal (user approved paid Modal, cap 40 USD, Dec 13). CPU job on prod: uploads RL v5 GRPO
# checkpoint-200 to the runs volume under tag tf_sft1 (unless already there) and the train file to the cache volume,
# runs scripts/modal/halo_pipeline.py::run_train_from_ckpt (4 H200, configs/modal/from_ckpt_tf_sft1.yaml, cluster
# config configs/train/halo/tf_sft1_full.yaml with paths changed only), then downloads the run folder to
# CyberCTI-stage4/outputs/stage5/compare/modal_tf_sft1/.
set -euo pipefail
set +x
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
source .env >/dev/null 2>&1  # Modal auth from env; never echoed
export PYTHONUNBUFFERED=1
MODAL=$PROJECT_DIR/workspace/CyberCTI/.venv-modal/bin/modal
TAG=tf_sft1
CK=$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/rl_v5/runs/scaleup_rl_v5_grpo/checkpoint-200
REMOTE_CK=/$TAG/scaleup_rl_v5_grpo/checkpoint-200
DATA=outputs/scaleup/tf_sft1/data/tf_sft1_train.jsonl
REMOTE_DATA=/local/outputs/scaleup/tf_sft1/data/tf_sft1_train.jsonl
DEST=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/modal_tf_sft1
stamp() { echo "[modal-tf1] $(date '+%F %T') $*"; }
stamp "commit $(git rev-parse --short HEAD)"

nloc=$(find "$CK" -maxdepth 1 -type f | wc -l)
nrem=$("$MODAL" volume ls cybercti-runs "$REMOTE_CK" 2>/dev/null | grep -c "checkpoint-200/" || true)
if [ "$nrem" -lt "$nloc" ]; then
    [ "$nrem" -eq 0 ] || { echo "ERROR: $REMOTE_CK has $nrem of $nloc files" >&2; exit 1; }
    t0=$(date +%s); "$MODAL" volume put cybercti-runs "$CK" "$REMOTE_CK"
    stamp "checkpoint uploaded in $(( $(date +%s) - t0 )) s"
else
    stamp "checkpoint already on the volume ($nrem files)"
fi
if ! "$MODAL" volume ls cybercti-hf-cache "$(dirname $REMOTE_DATA)" 2>/dev/null | grep -q tf_sft1_train.jsonl; then
    t0=$(date +%s); "$MODAL" volume put cybercti-hf-cache "$DATA" "$REMOTE_DATA"
    stamp "data uploaded in $(( $(date +%s) - t0 )) s"
fi

t0=$(date +%s)
"$MODAL" run --detach scripts/modal/halo_pipeline.py::run_train_from_ckpt --run tf_sft1 --tag "$TAG" \
    --runs-file configs/modal/from_ckpt_tf_sft1.yaml || { stamp "modal run exit $?"; exit 1; }
stamp "modal run wall $(( $(date +%s) - t0 )) s"

mkdir -p "$DEST"
t0=$(date +%s)
"$MODAL" volume get cybercti-runs "/$TAG/tf_sft1_full.joblogs" "$DEST/"
"$MODAL" volume get cybercti-runs "/$TAG/tf_sft1_full" "$DEST/"
stamp "downloaded in $(( $(date +%s) - t0 )) s"
ls -la "$DEST"/tf_sft1_full/checkpoint-* | head
cat "$DEST"/tf_sft1_full.joblogs/*done* 2>/dev/null || true
