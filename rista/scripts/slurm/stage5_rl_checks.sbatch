#!/bin/bash
#SBATCH --job-name=cybercti-s5rl-checks
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 RL (worker L), CPU only, in the Halo trainer image: TRL's reward call, reward-adapter parity against the
# eval's recorded scores, and the rollout-prompt render check (scripts/stage5_rl_checks.py), then worker T's
# eval-prompt check on the RL prompts wrapped with a dummy assistant turn.
# Usage: ITEMS=<items jsonl> sbatch scripts/slurm/stage5_rl_checks.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_rl_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
: "${ITEMS:=$RL_OUT/items_v1_clean.jsonl}"
START=$S4/outputs/stage5/compare/r2_v1tok25_full/checkpoint-196
OUT=$RL_OUT/checks
mkdir -p "$OUT"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l) items=$ITEMS"
rc=0
halo_exec python "$REPO/scripts/stage5_rl_checks.py" trl > "$OUT/trl_reward_call.txt" 2>&1 || rc=1
head -80 "$OUT/trl_reward_call.txt"
halo_exec python "$REPO/scripts/stage5_rl_checks.py" parity --repo-src "$REPO/src" \
    --launcher "$REPO/scripts/stage5_rl_online.py" --out "$OUT/parity.json" 2>&1 | grep -v "Warning\|warn(" | tail -60 || rc=1
halo_exec python "$REPO/scripts/stage5_rl_checks.py" render --items "$ITEMS" --train-model "$START" \
    --train-template "$HALO_TEMPLATE" --wrapped-out "$JOBCACHE/wrapped.jsonl" --out "$OUT/render.json" 2>&1 | tail -40 || rc=1
halo_exec python "$REPO/scripts/stage5_check_eval_prompts.py" --model "$MODEL" --train-template "$HALO_TEMPLATE" \
    --sft "$JOBCACHE/wrapped.jsonl" 2>&1 | tail -8 || rc=1
echo "exit $rc"
