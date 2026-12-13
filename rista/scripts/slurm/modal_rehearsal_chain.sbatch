#!/bin/bash
#SBATCH --job-name=cybercti-modalreh-chain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Modal rehearsal, GPU part (docs/stages/modal_rerun.md): what the Modal `train_chain` function runs, in the same
# image and layout (scripts/slurm/modal_rehearsal_env.sh), offline, on 4 H200: mid-training then SFT Stage 1 from its
# last checkpoint, STEPS steps each (default 10), with the cost guard and W&B online.
# Needs scripts/slurm/modal_rehearsal_prepare.sbatch to have filled $REH/cache.
# Usage: TAG=<tag> [STEPS=10] [STAGES=midtrain,sft_stage1] sbatch scripts/slurm/modal_rehearsal_chain.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/modal_rehearsal_env.sh
: "${TAG:?set TAG}"
STEPS=${STEPS:-10}
STAGES=${STAGES:-midtrain,sft_stage1}
CHAIN=configs/modal/chain_rehearsal.yaml
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
[ "$NGPU" -eq 4 ] || { echo "ERROR: need 4 GPUs, have $NGPU"; exit 1; }
mkdir -p "$REH/runs/$TAG"
SMI_PID=""
cleanup() { [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null; rm -rf "$JOBCACHE"; }
trap cleanup EXIT
T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} tag=$TAG steps=$STEPS stages=$STAGES commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l) reh=$REH"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# W&B online, as on Modal (secret cybercti-wandb there; here the key from .env through APPTAINERENV_, never printed).
set +u +x
# shellcheck disable=SC1091
source $PROJECT_DIR/workspace/CyberCTI/.env >/dev/null 2>&1
set -u
[ -n "${WANDB_API_KEY:-}" ] || { echo "ERROR: WANDB_API_KEY is unset after sourcing .env"; exit 1; }
export WANDB_MODE=online APPTAINERENV_WANDB_API_KEY="$WANDB_API_KEY" APPTAINERENV_WANDB_DIR="/runs/$TAG/wandb"
[ -n "${WANDB_ENTITY:-}" ] && export APPTAINERENV_WANDB_ENTITY="$WANDB_ENTITY"
unset HF_TOKEN WANDB_API_KEY
mkdir -p "$REH/runs/$TAG/wandb"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
    > "$REH/runs/$TAG/gpu-util-${SLURM_JOB_ID:-local}.csv" &
SMI_PID=$!

stamp "chain start"
export OMP_NUM_THREADS=8
modal_exec --nv env OMP_NUM_THREADS=8 python -m cybercti.halo_rerun chain --chain "$CHAIN" --tag "$TAG" \
    --stages "$STAGES" --max-steps "$STEPS" --run-name-suffix "modal-rehearsal-$TAG"
rc=$?
stamp "chain exit=$rc"
for d in "$REH/runs/$TAG"/*.joblogs; do
    echo "== $d"; ls "$d"
    grep -E 'Num examples|Total optimization steps|SFT training completed' "$d/train.log" | cut -c1-200
    grep -o -E "\{'loss': '[0-9.]+', 'grad_norm': '[0-9.]+'" "$d/train.log" | head -n 3
    grep -o -E "\{'loss': '[0-9.]+', 'grad_norm': '[0-9.]+'" "$d/train.log" | tail -n 2
    grep -o -E "'num_unmasked_output_tokens_seen': [0-9]+, 'num_input_tokens_seen': [0-9]+" "$d/train.log" | tail -n 1
    tail -n 3 "$d/train.log" | cut -c1-300
    [ -f "$d/stage_done.json" ] && cat "$d/stage_done.json"
done
du -sh "$REH/runs/$TAG"/*/checkpoint-* 2>/dev/null
exit $rc
