# Stage 5 RL (worker L): settings for the Halo trainer image and the Halo vLLM rollout image under Apptainer.
# Copied from worker T's scripts/slurm/stage5_compare_env.sh with REPO pointed at this worktree, plus the
# rollout server image. Sourced by scripts/slurm/stage5_rl_*.sbatch.
#
# halo_exec runs a command in the trainer image (Halo 1.3.0, TRL 1.14.2) with Halo bound over /workspace and
# this worktree's src on PYTHONPATH, so the reward adapter (src/cybercti/rl_reward.py) imports our scorer.
# vllm_exec runs a command in the rollout image (public.ecr.aws/whitecircle/halo:vllm-0.32.0, the image the
# online GRPO trainer's preflight requires: weight-transfer patches, Gemma4Router reload, identity on /server_info).

REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
HALO=$PROJECT_DIR/workspace/halo-competition/halo-private
SIF=$PROJECT_DIR/containers/halo_hopper-1.3.0.sif
VLLM_SIF=$PROJECT_DIR/containers/halo_vllm-0.32.0.sif
VLLM_IMAGE=docker://public.ecr.aws/whitecircle/halo:vllm-0.32.0
MODEL=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
HALO_TEMPLATE=$HALO/jinja-templates/gemma4/gemma4-reasoning-effort.jinja
PY_MAIN=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
PY_VLLM=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm/bin/python
CATALOG_DIR=$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs
S4=$PROJECT_DIR/workspace/CyberCTI-stage4
RL_OUT=$S4/outputs/stage5/rl

JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5rl-${SLURM_JOB_ID:-local}"
mkdir -p "$JOBCACHE"/{home,vhome,triton,inductor,ext,hf_datasets,cute,vllm,wandb}

halo_exec() {
    # Usage: halo_exec [--nv] <command...>
    local nv=""
    if [ "${1:-}" = "--nv" ]; then nv="--nv"; shift; fi
    local wandb_mode="${WANDB_MODE:-online}"  # Dec 11: W&B on by default
    local wandb_env=(--env "WANDB_MODE=$wandb_mode")
    if [ "$wandb_mode" != "disabled" ]; then
        local wandb_dir="${WANDB_DIR:-$JOBCACHE/wandb}"
        mkdir -p "$wandb_dir"
        wandb_env+=(--env "WANDB_API_KEY=${WANDB_API_KEY:-}" --env "WANDB_ENTITY=${WANDB_ENTITY:-}" --env "WANDB_DIR=$wandb_dir")
    fi
    apptainer exec $nv --cleanenv \
        --home "$JOBCACHE/home" \
        --bind $PROJECT_DIR:$PROJECT_DIR \
        --bind "$HALO":/workspace \
        --bind "$JOBCACHE":"$JOBCACHE" \
        --pwd /workspace \
        --env PYTHONPATH="/workspace:$REPO/src" \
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
        "${wandb_env[@]}" \
        --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        ${HALO_EXTRA_ENV:-} \
        "$SIF" "$@"
}

vllm_exec() {
    # Usage: vllm_exec <command...>  (always --nv; the image's ENV keeps PYTHONPATH=/opt/vllm_patches:/opt/nccl_compat)
    apptainer exec --nv --cleanenv \
        --home "$JOBCACHE/vhome" \
        --bind $PROJECT_DIR:$PROJECT_DIR \
        --bind "$JOBCACHE":"$JOBCACHE" \
        --env HF_HOME=$PROJECT_DIR/hf_home \
        --env HF_HUB_OFFLINE=1 \
        --env VLLM_CACHE_ROOT="$JOBCACHE/vllm" \
        --env TRITON_CACHE_DIR="$JOBCACHE/triton" \
        --env TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/inductor" \
        --env VLLM_SERVER_DEV_MODE=1 \
        --env VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
        --env OMP_NUM_THREADS=1 \
        ${VLLM_EXTRA_ENV:-} \
        "$VLLM_SIF" "$@"
}
