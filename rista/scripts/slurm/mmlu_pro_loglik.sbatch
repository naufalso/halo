#!/bin/bash
#SBATCH --job-name=su-loglik
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# MMLU-Pro next-token log-likelihood over the option letters for several Gemma 4 26B-A4B models,
# one after another on one H200 (method in the docstring of scripts/mmlu_pro_loglik.py).
# Order: prepare the items once (shared by every model), the 20-item smoke on Gemma base (the
# job stops if it fails), then each model in RUNS, one vLLM load per model.
# A run whose folder already has summary.json is skipped, so a resubmit resumes.
# Usage (from the repo root):
#   sbatch scripts/slurm/mmlu_pro_loglik.sbatch                  # smoke + the 4 default models
#   SMOKE=0 RUNS="mt_v2|/path/to/checkpoint-N|" sbatch scripts/slurm/mmlu_pro_loglik.sbatch
# Variables: RUNS (space-separated NAME|MODEL|REVISION; REVISION only for Hub ids), ROOT
# (outputs/coordinator/loglik; run NAME goes to ROOT/NAME), SMOKE (1), SEED (0, engine seed only;
# scoring is deterministic), TOP (20 logprobs).
# Tokenizer and chat template: always the base snapshot, as stage5_eval_checkpoint.sbatch
# serves full checkpoints (--tokenizer $BASE_SNAPSHOT).
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f scripts/mmlu_pro_loglik.py ] || { echo "ERROR: submit from the repo root" >&2; exit 1; }
mkdir -p slurm_logs

BASE_ID=google/gemma-4-26B-A4B-it
BASE_REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
C=$PROJECT_DIR/workspace/CyberCTI/outputs/stage5/compare
ROOT=${ROOT:-$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/loglik}
RUNS=${RUNS:-"gemma_base|$BASE_ID|$BASE_REV mt_v2|$C/scaleup_midtrain_v2d_g30_full_wb/checkpoint-5077| rista|$C/r9_midsft_v2tok25label_ep2_full/checkpoint-894| v5|$C/scaleup_sft_stage2_v5_ep2_full/checkpoint-4060|"}
SMOKE=${SMOKE:-1}
SEED=${SEED:-0}
TOP=${TOP:-20}
INPUTS="$ROOT/_inputs"

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
PY_VLLM="$VENV_VLLM/bin/python"
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/$BASE_REV

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-loglik-${JOB_TAG}"
export XDG_CACHE_HOME="$REPO/.cache"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$JOBCACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions"
export VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"
trap 'rm -rf "$JOBCACHE"' EXIT
export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$REPO/src"
export GIT_COMMIT=$(git --no-optional-locks rev-parse HEAD)

T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=$JOB_TAG root=$ROOT smoke=$SMOKE commit=$GIT_COMMIT dirty=$(git --no-optional-locks status --porcelain -- scripts/mmlu_pro_loglik.py scripts/build_general_safety_benchmarks.py | wc -l)"
echo "runs=$RUNS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

# 1. Items, once (cheap and deterministic; rebuilt each job so the check against the frozen
# subset always runs).
"$PY_MAIN" scripts/mmlu_pro_loglik.py prepare --out "$INPUTS"
stamp "prepared $INPUTS"

score() {  # $1 name, $2 model, $3 revision, $4 out folder, $5 limit
    if [ -f "$4/summary.json" ]; then stamp "skip $1: $4/summary.json exists"; return 0; fi
    stamp "start $1 ($2${3:+ @ $3})"
    "$PY_VLLM" scripts/mmlu_pro_loglik.py score --out "$4" --inputs "$INPUTS" --model "$2" --name "$1" \
        ${3:+--revision "$3"} --tokenizer "$BASE_SNAPSHOT" --top "$TOP" --limit "$5" --seed "$SEED" \
        || return $?  # explicit: set -e is off inside a function called from ||
    stamp "done $1"
}

# 2. Smoke on Gemma base, 20 items; set -e stops the job if it fails.
if [ "$SMOKE" = 1 ]; then
    score smoke_base "$BASE_ID" "$BASE_REV" "$ROOT/_smoke/gemma_base_20" 20
fi

# 3. Full runs, one after another. A failed model does not stop the later ones.
RC=0
for run in $RUNS; do
    IFS='|' read -r name model rev <<< "$run"
    score "$name" "$model" "$rev" "$ROOT/$name" 0 || { RC=1; stamp "FAILED $name"; }
done
stamp "finished with exit $RC"
exit $RC
