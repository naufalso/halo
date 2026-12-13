#!/bin/bash
#SBATCH --job-name=cybercti-s5rl-gate
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 5 RL hardness gate, step 2 of 2: keep the items whose pass rate on the start checkpoint is strictly
# between 0 and 1 (scripts/stage5_rl_gate.py select), then the answer and task caps of the SFT builder (configs/stage4_sft.yaml). CPU only.
# Usage (from this worktree's root, after the re-sampling array):
#   NAME=<start name> sbatch --dependency=afterok:<array job id> scripts/slurm/stage5_rl_gate_select.sbatch
# Variables: NAME, ITEMS (default $RL_OUT/items_v2_clean.jsonl), OUT (default $RL_OUT/gate/items_<NAME>.jsonl),
# N_SAMPLES (8), SELECT_ARGS (extra flags, for example --keep-spread or --no-caps).
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
: "${NAME:?set NAME}"
RL_OUT=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/rl
ITEMS=${ITEMS:-$RL_OUT/items_v2_clean.jsonl}
OUT=${OUT:-$RL_OUT/gate/items_${NAME}.jsonl}
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) name=$NAME"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/stage5_rl_gate.py select --items "$ITEMS" \
    --run "$RL_OUT/gate/$NAME" --out "$OUT" --n-samples "${N_SAMPLES:-8}" ${SELECT_ARGS:-}
