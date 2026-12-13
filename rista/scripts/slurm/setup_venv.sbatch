#!/bin/bash
#SBATCH --job-name=cybercti-venv
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI
mkdir -p slurm_logs .cache/uv .cache/huggingface

[ -f .env ] && source .env || true

export XDG_CACHE_HOME="$PWD/.cache"
export UV_CACHE_DIR="$PWD/.cache/uv"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-${SLURM_JOB_ID}"
export TRITON_CACHE_DIR="$JOBCACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
trap 'rm -rf "$JOBCACHE"' EXIT

echo "=== STEP 1 REMAINING CHECKS (PROD NODE) ==="
hostname
date -u
df -h $PROJECT_DIR/workspace/CyberCTI /tmp

echo "--- Modules ---"
module list 2>&1 || true
(
  module purge
  module load intel_h200_gpu
  module load cuda/13.0 nvhpc/25.9
  module list
  which nvcc && nvcc --version
) 2>&1 || echo "GPU_MODULES_UNAVAILABLE_ON_PROD"

echo "--- Container runtimes ---"
for b in apptainer singularity enroot podman; do
  which "$b" 2>/dev/null || echo "missing: $b"
done
srun --help 2>&1 | grep -i container || echo "no container flags in srun"

echo "--- Outbound internet ---"
for url in https://huggingface.co https://pypi.org https://openrouter.ai; do
  code=$(curl -sS -o /dev/null -w "%{http_code}" --max-time 10 -I "$url" || echo "FAIL")
  echo "$url -> $code"
done

echo "--- uv ---"
which uv && uv --version

echo "=== STEP 2A: BUILD MAIN .venv (torch 2.9.1 cu130) ==="
[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python "torch==2.9.1" "torchvision==0.24.1" \
  --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/python - <<'PY'
import importlib.metadata as m
import sys
import torch
import torchvision
import cybercti

pkgs = [
    "torch", "torchvision", "datasets", "huggingface-hub",
    "openai", "pydantic", "PyYAML", "pyarrow", "numpy", "scipy",
    "pytest", "ruff", "cybercti",
]
print("python:", sys.version.split()[0])
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("torchvision:", torchvision.__version__)
print("cybercti:", cybercti.__file__)
for p in pkgs:
    print(f"  {p}: {m.version(p)}")
PY
.venv/bin/pytest --version

echo "=== STEP 2B: BUILD .venv-vllm (vllm 0.32.0 + transformers>=5.22) ==="
[ -d .venv-vllm ] || uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python "vllm==0.32.0" pyarrow openai huggingface-hub pyyaml pydantic
uv pip install --python .venv-vllm/bin/python -U "transformers>=5.22" \
  || echo "WARN: transformers>=5.22 conflicts with vllm pin; keeping installed version"
uv pip install --python .venv-vllm/bin/python --no-deps -e .

.venv-vllm/bin/python - <<'PY'
import importlib.metadata as m
import sys
import torch
import vllm
import transformers
import cybercti

pkgs = [
    "vllm", "torch", "torchvision", "transformers",
    "flashinfer-python", "triton", "huggingface-hub",
    "openai", "pydantic", "PyYAML", "pyarrow", "cybercti",
]
print("python:", sys.version.split()[0])
print("vllm:", vllm.__version__)
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("transformers:", transformers.__version__)
print("cybercti:", cybercti.__file__)
for p in pkgs:
    try:
        print(f"  {p}: {m.version(p)}")
    except m.PackageNotFoundError:
        print(f"  {p}: NOT_INSTALLED")
PY
ls -d .venv-vllm/lib/python3.12/site-packages/nvidia/cu13 2>/dev/null || echo "NO_BUNDLED_CU13"
du -sh .venv .venv-vllm .cache/uv 2>/dev/null || true
echo "=== DONE ==="
