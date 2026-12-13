#!/bin/bash
# Bake 20 rows of v2-tok25 as R2 does, then show 2 RedSage rows and 1 v2-tok25 row with the loss mask. Run by srun on prod.
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
S4=$PROJECT_DIR/workspace/CyberCTI-stage4
OUT=$S4/outputs/stage5/compare/format_check
mkdir -p "$OUT"
head -20 $S4/outputs/stage4/v2/sft_final/v2-tok25/sft_train.jsonl > "$OUT/v2tok25_head20.jsonl"
halo_exec python scripts/before_training/prepare_dataset.py --input "$OUT/v2tok25_head20.jsonl" --output "$OUT/baked_v2tok25" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 16384 --conversation_field messages --chat_template "$HALO_TEMPLATE" \
    --assistant_message_template $'<|turn>model\n' --num_shards 1 --num_proc 4 > "$OUT/bake_v2tok25.log" 2>&1 || { tail -20 "$OUT/bake_v2tok25.log"; exit 1; }
halo_exec python "$REPO/scripts/stage5_show_baked.py" --model "$MODEL" --baked $S4/outputs/stage5/compare/rsconv_data_check/baked --rows 0 1 2>&1 | grep -v -i warn
halo_exec python "$REPO/scripts/stage5_show_baked.py" --model "$MODEL" --baked "$OUT/baked_v2tok25" --rows 0 2>&1 | grep -v -i warn
