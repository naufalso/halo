# Modal rehearsal on the cluster: the Halo image (the SIF pulled from public.ecr.aws/whitecircle/halo:hopper-1.3.0,
# digest sha256:aaeab65b..., the image scripts/modal/halo_pipeline.py pins) under Apptainer, with the container laid
# out as on Modal (cybercti.halo_rerun):
#   /cache        <- $REH/cache  (stands in for the Modal volume cybercti-hf-cache; HF_HOME=/cache/hf, data in /cache/data)
#   /runs         <- $REH/runs   (stands in for the Modal volume cybercti-runs)
#   /opt/cybercti <- this repo's src, configs, data/manifests and scripts, plus the eval catalogs (as the Modal image adds)
#   /workspace    <- the Halo checkout (as on the cluster and in the Modal image)
# Nothing else from /dpc is bound unless a job adds it (only the CPU check job binds the scale-up JSONL folder,
# read-only, for the JSONL-against-Parquet comparison), so a training run cannot reach a cluster path.
# Sourced by scripts/slurm/modal_rehearsal_{prepare,chain}.sbatch.

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
HALO=$PROJECT_DIR/workspace/halo-competition/halo-private
SIF=$PROJECT_DIR/containers/halo_hopper-1.3.0.sif
CATALOGS=$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs
REH="${REH_ROOT:-$PROJECT_DIR/workspace/CyberCTI/outputs/modal_rehearsal}"
PY_MAIN=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
mkdir -p "$REH/cache" "$REH/runs"

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-modalreh-${SLURM_JOB_ID:-local}"
mkdir -p "$JOBCACHE"/{home,tmp,triton,inductor,ext,hf_datasets,cute}

modal_exec() {
    # Usage: modal_exec [--nv] <command...>. HF_HUB_OFFLINE follows $REH_OFFLINE (1 for training, 0 for prepare).
    local nv=""
    if [ "${1:-}" = "--nv" ]; then nv="--nv"; shift; fi
    apptainer exec $nv --cleanenv \
        --home "$JOBCACHE/home" \
        --bind "$HALO":/workspace \
        --bind "$REH/cache":/cache \
        --bind "$REH/runs":/runs \
        --bind "$REPO/src":/opt/cybercti/src:ro \
        --bind "$REPO/configs":/opt/cybercti/configs:ro \
        --bind "$REPO/data/manifests":/opt/cybercti/data/manifests:ro \
        --bind "$REPO/scripts":/opt/cybercti/scripts:ro \
        --bind "$CATALOGS":/opt/cybercti/catalogs:ro \
        --bind "$JOBCACHE":"$JOBCACHE" \
        ${REH_EXTRA_BINDS:-} \
        --pwd /workspace \
        --env PYTHONPATH=/workspace:/opt/cybercti/src \
        --env CYBERCTI_REPO=/opt/cybercti \
        --env HF_HOME=/cache/hf \
        --env HF_HUB_OFFLINE="${REH_OFFLINE:-1}" \
        --env HF_DATASETS_OFFLINE="${REH_OFFLINE:-1}" \
        --env HF_DATASETS_CACHE="$JOBCACHE/hf_datasets" \
        --env TMPDIR="$JOBCACHE/tmp" \
        --env TRITON_CACHE_DIR="$JOBCACHE/triton" \
        --env TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/inductor" \
        --env TORCH_EXTENSIONS_DIR="$JOBCACHE/ext" \
        --env FLASH_ATTENTION_CUTE_DSL_CACHE_DIR="$JOBCACHE/cute" \
        --env PYTHONNOUSERSITE=1 \
        --env WANDB_MODE="${WANDB_MODE:-disabled}" \
        --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        "$SIF" "$@"
}
