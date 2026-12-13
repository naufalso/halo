#!/bin/bash
#SBATCH --job-name=cybercti-s5-tput4
#SBATCH --partition=gpu
#SBATCH --gres=gpu:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=512G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 step D: full fine-tune throughput of Gemma 4 26B-A4B at EP=4 on 4 H200s, Halo in Apptainer.
#   1. full raw-text continued pretraining (20 steps, 2 micro-batches of 8,192 tokens per GPU per step)
#   2. full SFT (20 steps, packed 16,384 tokens per GPU per step; 12,288 if 16,384 runs out of memory)
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is set in stage5_halo_env.sh (job 1852997 ran out of memory with 16 GB reserved but unallocated).
# No checkpoints are written. One torchrun per node, as Halo's cluster docs ask.
# Usage: sbatch --dependency=afterok:<prepare job> scripts/slurm/stage5_tput_4gpu.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
SMI_PID=""
cleanup() { [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null; rm -rf "$JOBCACHE"; }
trap cleanup EXIT

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
ulimit -l; ulimit -s
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 15 \
    > "$SMOKE/logs/gpu-util-tput4-${SLURM_JOB_ID:-local}.csv" &
SMI_PID=$!

run() {
    local name=$1
    local t0=$(date +%s)
    halo_exec --nv torchrun --standalone --nproc_per_node=4 scripts/training/sft.py \
        "$REPO/configs/train/halo/$name.yaml" > "$SMOKE/logs/$name.log" 2>&1
    local rc=$?
    echo "[$name] exit=$rc wall=$(( $(date +%s) - t0 ))s"
    tail -n 25 "$SMOKE/logs/$name.log"
    return $rc
}

run stage5_tput_raw_full_ep4
run stage5_tput_sft_full_ep4 || run stage5_tput_sft_full_ep4_12k
echo "done"
