#!/bin/bash
#SBATCH --job-name=s5oss-venv-qwen4
#SBATCH --partition=prod
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
# New, separate venv for Qwen4 (nightly vLLM with Qwen4Exp support plus transformers 5.26.0). Never touches the existing envs.
set -euo pipefail
V=$PROJECT_DIR/workspace/venvs/qwen4
export UV_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/uv-cache-$SLURM_JOB_ID"
uv venv "$V" --python 3.12
uv pip install --python "$V/bin/python" --prerelease allow --index-strategy unsafe-best-match --link-mode copy \
    --extra-index-url https://wheels.vllm.ai/nightly vllm "transformers==5.26.0"
"$V/bin/python" -c 'import vllm, transformers, torch; print(vllm.__version__, transformers.__version__, torch.__version__, torch.version.cuda)'
du -sh "$V"
rm -rf "$UV_CACHE_DIR"
