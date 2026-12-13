#!/bin/bash
#SBATCH --job-name=cybercti-s5-eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:15:00
#SBATCH --output=slurm_logs/%x-preview-%j.out
#SBATCH --error=slurm_logs/%x-preview-%j.err

# Stage 5 PREVIEW LoRA SFT (configs/train/halo/stage5_preview_sft_v1tok25_lora.yaml) with Halo
# 1.3.0 in Apptainer on 1 H200. The container settings are copied from the Stage 5 session's
# scripts/slurm/stage5_halo_env.sh (read only); this script writes nothing in that worktree.
# Usage: CONFIG=configs/train/halo/stage5_preview_sft_v1tok25_lora.yaml \
#        sbatch --dependency=singleton scripts/slurm/stage5_preview_sft_lora.sbatch
set -uo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs
CONFIG=${CONFIG:-configs/train/halo/stage5_preview_sft_v1tok25_lora.yaml}
DATA=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/sft_final/v1-tok25/sft_train.jsonl
DATA_SHA=2dedb12b2727e957cae6c2f1fbf3491ca10b001470d5894634a26e6dcdbd6180
OUT=$(grep '^output_dir:' "$CONFIG" | awk '{print $2}')
case "$OUT" in "") echo "ERROR: bad output_dir $OUT"; exit 1;; esac
# Halo refuses a non-empty output_dir, so the job logs go to a sibling folder.
[ -e "$OUT" ] && { echo "ERROR: output_dir $OUT already exists"; exit 1; }
LOGS="${OUT}.joblogs"

HALO=$PROJECT_DIR/workspace/halo-competition/halo-private
SIF=$PROJECT_DIR/containers/halo_hopper-1.3.0.sif
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5prev-${SLURM_JOB_ID:-local}"
mkdir -p "$JOBCACHE"/{home,triton,inductor,ext,hf_datasets,cute} "$LOGS"

halo_exec() {
    local nv=""
    if [ "${1:-}" = "--nv" ]; then nv="--nv"; shift; fi
    apptainer exec $nv --cleanenv \
        --home "$JOBCACHE/home" \
        --bind $PROJECT_DIR:$PROJECT_DIR \
        --bind "$HALO":/workspace \
        --bind "$JOBCACHE":"$JOBCACHE" \
        --pwd /workspace \
        --env HF_HOME=$PROJECT_DIR/hf_home \
        --env HF_HUB_OFFLINE=1 \
        --env HF_DATASETS_OFFLINE=1 \
        --env HF_DATASETS_CACHE="$JOBCACHE/hf_datasets" \
        --env TRITON_CACHE_DIR="$JOBCACHE/triton" \
        --env TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/inductor" \
        --env TORCH_EXTENSIONS_DIR="$JOBCACHE/ext" \
        --env FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="$JOBCACHE/cute" \
        --env PYTHONNOUSERSITE=1 \
        --env OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" \
        --env WANDB_MODE=disabled \
        --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$SIF" "$@"
}
SMI_PID=""
cleanup() { [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null; rm -rf "$JOBCACHE"; }
trap cleanup EXIT

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} config=$CONFIG commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
s=$(sha256sum "$DATA" | cut -d' ' -f1)
[ "$s" = "$DATA_SHA" ] || { echo "ERROR: $DATA sha256 $s, expected $DATA_SHA"; exit 1; }
cp "$CONFIG" "$LOGS/config.yaml"
echo "{\"data\": \"$DATA\", \"data_sha256\": \"$s\", \"config\": \"$CONFIG\", \"git_commit\": \"$(git --no-optional-locks rev-parse HEAD)\", \"slurm_job_id\": \"${SLURM_JOB_ID:-local}\", \"halo_sif\": \"$SIF\"}" > "$LOGS/run_meta.json"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
    > "$LOGS/gpu-util-${SLURM_JOB_ID:-local}.csv" &
SMI_PID=$!

t0=$(date +%s)
halo_exec --nv python scripts/training/sft.py "$REPO/$CONFIG" > "$LOGS/train.log" 2>&1
rc=$?
echo "train exit=$rc wall=$(( $(date +%s) - t0 ))s"
tail -n 30 "$LOGS/train.log"
ls -la "$OUT"
exit $rc
