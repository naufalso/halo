#!/bin/bash
#SBATCH --job-name=cybercti-s5-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 step B: GPU node facts for the container route (driver, runtimes, internet, limits).
# Sized small (1 GPU, 2 CPUs, 10 min) to fit a backfill slot. Usage: sbatch scripts/slurm/stage5_probe.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local}"
echo "== nvidia-smi"; nvidia-smi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "== topology"; nvidia-smi topo -m
echo "== container runtimes"
for b in apptainer singularity enroot podman docker; do printf "%-12s %s\n" "$b" "$(command -v $b || echo missing)"; done
apptainer --version 2>/dev/null
srun --help 2>&1 | grep -i container || echo "srun: no container flags"
ls /etc/enroot /usr/lib/x86_64-linux-gnu/slurm*/spank_pyxis.so /usr/lib64/slurm/spank_pyxis.so 2>&1 | head
grep -v '^#' /etc/slurm/plugstack.conf 2>/dev/null | grep -v '^$' || echo "no plugstack.conf readable"
echo "max_user_namespaces=$(cat /proc/sys/user/max_user_namespaces 2>/dev/null)"
echo "== internet from the compute node (HTTP status)"
for u in https://huggingface.co https://pypi.org/simple/ https://public.ecr.aws/v2/ https://download.pytorch.org/whl/ https://api.modal.com; do
    printf "%-40s %s\n" "$u" "$(curl -s -o /dev/null -w '%{http_code}' -m 15 "$u" || echo fail)"
done
echo "== storage and limits"
df -h /tmp /dev/shm /dpc 2>/dev/null
ulimit -a
ls /dev/infiniband 2>/dev/null | head -3 || echo "no /dev/infiniband"
SIF=$PROJECT_DIR/containers/halo_hopper-1.3.0.sif
if [ -s "$SIF" ]; then
    echo "== Halo image GPU check"
    apptainer exec --nv --cleanenv "$SIF" python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
else
    echo "SIF not pulled yet; GPU check of the image runs in the smoke job"
fi
