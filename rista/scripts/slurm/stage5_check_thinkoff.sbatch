#!/bin/bash
#SBATCH --job-name=cybercti-s5-thinkoff
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5: check the thinking-off template copy (scripts/stage5_check_thinkoff_render.py), then bake the
# title-only Stage 4 rows with Halo (chat mode, reasoning_effort_field) and decode the trained span.
# Usage: sbatch scripts/slurm/stage5_check_thinkoff.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
DIAG=$REPO/outputs/stage5/diag
NEW=$REPO/configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja
trap 'rm -rf "$JOBCACHE"' EXIT
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
CHK=(python "$REPO/scripts/stage5_check_thinkoff_render.py" --model "$MODEL" --old "$HALO/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
     --new "$NEW" --sft "$SMOKE/sft_50.jsonl" --s4ctx "$DIAG/s4_gen_context.jsonl" --sample "$DIAG/s4_sample64_r1.jsonl")
halo_exec "${CHK[@]}" --rows-out "$DIAG/s4_title_only_chat.jsonl" || exit 1
halo_exec python scripts/before_training/prepare_dataset.py \
    --input "$DIAG/s4_title_only_chat.jsonl" --output "$DIAG/baked_s4_title_only_chat" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 8192 \
    --conversation_field messages --chat_template "$NEW" --reasoning_effort_field reasoning_effort \
    --assistant_message_template $'<|turn>model\n' \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK" > "$DIAG/baked_s4_title_only_chat.bake.log" 2>&1 \
    || { echo "bake failed"; tail -30 "$DIAG/baked_s4_title_only_chat.bake.log"; exit 1; }
grep -h "Filtered out" "$DIAG/baked_s4_title_only_chat.bake.log"
halo_exec "${CHK[@]}" --baked "$DIAG/baked_s4_title_only_chat"
echo done
