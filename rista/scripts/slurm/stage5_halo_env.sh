# Stage 5: shared settings for running the Halo image under Apptainer on the H200 cluster.
# Sourced by scripts/slurm/stage5_*.sbatch. Compute nodes have no Docker; Apptainer runs the
# same public image (public.ecr.aws/whitecircle/halo:hopper-1.3.0) converted to a SIF file.
#
# Translation of Halo's `docker run` (agent-docs/infrastructure/docker.md):
#   -v $(pwd):/workspace -w /workspace  ->  --bind $HALO:/workspace --pwd /workspace
#   --gpus all                          ->  --nv
#   --ipc=host                          ->  Apptainer shares the host IPC namespace and /dev/shm by default
# --cleanenv keeps the host's module-loaded CUDA/NVHPC paths out of the container; the image's own
# ENV lines (PYTHONPATH=/workspace, NCCL settings) still apply. Caches go to node-local storage.

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
HALO=$PROJECT_DIR/workspace/halo-competition/halo-private
HALO_IMAGE=docker://public.ecr.aws/whitecircle/halo:hopper-1.3.0
SIF=$PROJECT_DIR/containers/halo_hopper-1.3.0.sif
MODEL=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
SMOKE=$REPO/outputs/stage5/smoke
TEMPLATE=/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja
PY_MAIN=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5-${SLURM_JOB_ID:-local}"
mkdir -p "$JOBCACHE"/{home,triton,inductor,ext,hf_datasets,cute} "$SMOKE/logs"

halo_exec() {
    # Usage: halo_exec [--nv] <command...>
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
