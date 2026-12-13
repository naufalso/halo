#!/bin/bash
#SBATCH --job-name=cybercti-s5-bake-sft-v1
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5: bake the frozen Stage 4 SFT (RISys-Lab/CyberCTI-SFT revision 5d4168b7, sft/v1 and sft/v1-large) with Halo
# (chat mode, completion-only labels, max_length 16,384, thinking-off template copy) and check render and mask.
# Also bakes Stage 4's token-capped local variants (commit 7a8890a, scripts/stage4_token_cap.py).
# Usage: sbatch scripts/slurm/stage5_bake_sft_v1.sbatch            (VARIANTS="v1 v1-large" by default)
#        VARIANTS="v1-tok25 v1-tok30 v1-large-tok25 v1-large-tok30" sbatch scripts/slurm/stage5_bake_sft_v1.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
S4=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/sft_final
OUT=$REPO/outputs/stage5/sft_v1
NEW=$REPO/configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja
mkdir -p "$OUT"
trap 'rm -rf "$JOBCACHE"' EXIT
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
declare -A SHA=([v1]=f2f56f9da385ede5552001e77e438627cace2c1104bf7e568b9221370b3d01eb [v1-large]=ecc7a9cc
    [v1-tok25]=2dedb12b2727e957cae6c2f1fbf3491ca10b001470d5894634a26e6dcdbd6180
    [v1-tok30]=e38a33f0c10dd7e5fafa883b6aaa236ebe97860263d6ef91e9a7e8b349fecdf0
    [v1-large-tok25]=e21ae05e19ad8471df93c71dd88cdb693c751ee2c76aac2c283b3dc77dc968e8
    [v1-large-tok30]=68a842555968a73d318051f8b6f1c8705211d43dd48d5db968af317498db77d0)
for v in ${VARIANTS:-v1 v1-large}; do
    f=$S4/$v/sft_train.jsonl
    s=$(sha256sum "$f" | cut -d' ' -f1)
    echo "== $v sha256 $s"
    case "$s" in ${SHA[$v]}*) ;; *) echo "sha256 mismatch for $v"; exit 1;; esac
    halo_exec python scripts/before_training/prepare_dataset.py \
        --input "$f" --output "$OUT/baked_$v" --overwrite true \
        --model_name_or_path "$MODEL" --max_length 16384 \
        --conversation_field messages --chat_template "$NEW" \
        --assistant_message_template $'<|turn>model\n' \
        --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK" > "$OUT/baked_$v.bake.log" 2>&1 \
        || { echo "bake failed"; tail -30 "$OUT/baked_$v.bake.log"; exit 1; }
    grep -h -i "filtered out" "$OUT/baked_$v.bake.log"
    halo_exec python "$REPO/scripts/stage5_check_sft_v1.py" --model "$MODEL" \
        --old "$HALO/jinja-templates/gemma4/gemma4-reasoning-effort.jinja" --new "$NEW" \
        --sft "$f" --baked "$OUT/baked_$v" 2>&1 | grep -v -i warn
done
echo done
