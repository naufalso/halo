#!/bin/bash
#SBATCH --job-name=cybercti-s5rl-mnvgen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# MINERVA plain-GRPO arm, reward smoke step 2: R9 replies to 20 items of the arm's list (8 each, RL rollout sampling,
# offline vLLM from .venv-vllm), then MINERVA's reward through Halo's wrapper of the `minerva` term (Halo image).
# Outputs under $MNV/smoke (outside git).
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_rl_env.sh
MNV=$PROJECT_DIR/workspace/external/minerva_baseline/halo/rl
R9=$S4/outputs/stage5/compare/r9_midsft_v2tok25label_ep2_full/checkpoint-894
VENV_VLLM=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm
OUT=$MNV/smoke/gen_r9_${SLURM_JOB_ID}.jsonl
(
  export XDG_CACHE_HOME="$JOBCACHE/xdg" HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1
  export TRITON_CACHE_DIR="$JOBCACHE/triton" TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/inductor" VLLM_CACHE_ROOT="$JOBCACHE/vllm"
  export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
  export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
  "$VENV_VLLM/bin/python" scripts/stage5_rl_minerva_gen.py --model "$R9" --tokenizer "$MODEL" \
      --items "$MNV/train_items.jsonl" --out "$OUT" --n-items 20 --n-samples 8 --max-tokens 8192
)
halo_exec python "$REPO/scripts/stage5_rl_minerva_smoke.py" gen --items "$MNV/train_items.jsonl" --gen "$OUT" \
    --out "$MNV/smoke/gen_r9_${SLURM_JOB_ID}.score.json" 2>&1 | grep -v '^ ' | tail -5
rm -rf "$JOBCACHE"
