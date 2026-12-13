#!/bin/bash
#SBATCH --job-name=qwen4-sif
#SBATCH --partition=prod
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:30:00
#SBATCH --output=slurm_logs/%x-%j.out
# Build an Apptainer image of vllm/vllm-openai:qwen4 (the vLLM recipe image for Qwen4-35B-A3B),
# pinned by digest, into a NEW file. Never overwrites an existing container.
set -euo pipefail
SIF=${SIF:-$PROJECT_DIR/containers/vllm-qwen4.sif}
OUT=$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/qwen4_eval
[ -e "$SIF" ] && { echo "ERROR: $SIF exists, not overwriting" >&2; exit 1; }
JOBCACHE="$PROJECT_DIR/containers/.build-${SLURM_JOB_ID}"
export APPTAINER_TMPDIR="$JOBCACHE/tmp" APPTAINER_CACHEDIR="$JOBCACHE/cache"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
apptainer --version
TOK=$(curl -s "https://auth.docker.io/token?service=registry.docker.io&scope=repository:vllm/vllm-openai:pull" \
    | sed -E 's/.*"token":"([^"]+)".*/\1/')
ACCEPT="application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.docker.distribution.manifest.v2+json,application/vnd.oci.image.manifest.v1+json"
DIGEST=$(curl -sI -H "Authorization: Bearer $TOK" -H "Accept: $ACCEPT" \
    https://registry-1.docker.io/v2/vllm/vllm-openai/manifests/qwen4 | tr -d '\r' | awk -F': ' 'tolower($1)=="docker-content-digest"{print $2}')
unset TOK
[ -n "$DIGEST" ] || { echo "ERROR: no digest" >&2; exit 1; }
echo "image vllm/vllm-openai:qwen4 digest $DIGEST"
echo "{\"image\": \"vllm/vllm-openai:qwen4\", \"digest\": \"$DIGEST\", \"resolved_at\": \"$(date -Is)\", \"sif\": \"$SIF\"}" > "$OUT/image_digest.json"
t0=$(date +%s)
apptainer build "$SIF.partial" "docker://vllm/vllm-openai@$DIGEST"
mv "$SIF.partial" "$SIF"
echo "[build] $(( $(date +%s) - t0 ))s"
ls -la "$SIF"
apptainer exec "$SIF" python3 -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__)' \
    | tee "$OUT/image_versions.txt"
apptainer exec "$SIF" python3 -c 'from vllm.model_executor.models.registry import ModelRegistry as R; print("Qwen4MoeForConditionalGeneration" in R.get_supported_archs())' | tee -a "$OUT/image_versions.txt"
du -sh "$APPTAINER_CACHEDIR" || true
