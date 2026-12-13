# Stage 5 comparison (worker T): settings for running the Halo image under Apptainer on the H200 cluster.
# Copied from the original Stage 5 setup (scripts/slurm/stage5_halo_env.sh) with
# REPO pointed at the submit directory. Sourced by stage5_compare_*.sbatch.
#
# Translation of Halo's `docker run` (agent-docs/infrastructure/docker.md):
#   -v $(pwd):/workspace -w /workspace  ->  --bind $HALO:/workspace --pwd /workspace
#   --gpus all                          ->  --nv
#   --ipc=host                          ->  Apptainer shares the host IPC namespace and /dev/shm by default
# --cleanenv keeps the host's module-loaded CUDA/NVHPC paths out of the container; the image's own
# ENV lines (PYTHONPATH=/workspace, NCCL settings) still apply. Caches go to node-local storage.
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is required for full fine-tuning at EP=4 (Stage 5
# job 1852997 ran out of memory without it).

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
HALO=$PROJECT_DIR/workspace/halo-competition/halo-private
SIF=$PROJECT_DIR/containers/halo_hopper-1.3.0.sif
MODEL=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
HALO_TEMPLATE=$HALO/jinja-templates/gemma4/gemma4-reasoning-effort.jinja
THINKOFF_TEMPLATE="$REPO/configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja"
PY_MAIN=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
PY_VLLM=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm/bin/python
DART_DIR=$PROJECT_DIR/workspace/external/minerva_baseline
S4=$PROJECT_DIR/workspace/CyberCTI-stage4
declare -A SFT_SHA=(
    [v1-tok25]=2dedb12b2727e957cae6c2f1fbf3491ca10b001470d5894634a26e6dcdbd6180
    [v1-large-tok25]=e21ae05e19ad8471df93c71dd88cdb693c751ee2c76aac2c283b3dc77dc968e8)

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5cmp-${SLURM_JOB_ID:-local}"
mkdir -p "$JOBCACHE"/{home,triton,inductor,ext,hf_datasets,cute}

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
        --env OMP_NUM_THREADS="${HALO_OMP_THREADS:-${SLURM_CPUS_PER_TASK:-1}}" \
        --env WANDB_MODE="${WANDB_MODE:-disabled}" \
        --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$SIF" "$@"
}
