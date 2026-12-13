#!/bin/bash
#SBATCH --job-name=cybercti-s5-bosab
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:20:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 <bos> A/B: LoRA raw-text run on the "<bos>"-prefixed bake, to compare with stage5_tput_raw_lora.
# Usage: sbatch --dependency=afterok:<checks job> scripts/slurm/stage5_bos_ab_1gpu.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
SMI_PID=""
cleanup() { [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null; rm -rf "$JOBCACHE"; }
trap cleanup EXIT

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 15 \
    > "$SMOKE/logs/gpu-util-bosab-${SLURM_JOB_ID:-local}.csv" &
SMI_PID=$!

halo_exec --nv python -c "import torch, halo; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))" \
    || { echo "ERROR: image GPU check failed"; exit 1; }

run() {
    local name=$1
    local t0=$(date +%s)
    halo_exec --nv python scripts/training/sft.py "$REPO/configs/train/halo/$name.yaml" \
        > "$SMOKE/logs/$name.log" 2>&1
    local rc=$?
    echo "[$name] exit=$rc wall=$(( $(date +%s) - t0 ))s"
    tail -n 25 "$SMOKE/logs/$name.log"
    return $rc
}

run stage5_tput_raw_lora_bos
echo "done"
