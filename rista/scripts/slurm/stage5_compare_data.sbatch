#!/bin/bash
#SBATCH --job-name=cybercti-s5cmp-data
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 comparison, step 1 (CPU):
#   1. MINERVA DART parquet -> Halo SFT rows (scripts/stage5_dart_to_halo.py, main .venv), outside git.
#   2. Token counts of DART, v1-tok25 and v1-large-tok25 under Halo's Gemma 4 template (.venv-vllm tokenizer).
#   3. Halo chat bake of the DART rows at max_length 16,384 (completion-only labels) and the Stage 5
#      render and mask check (scripts/stage5_check_sft_v1.py, copied from the Stage 5 session).
# Usage (from this worktree's root): sbatch scripts/slurm/stage5_compare_data.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
OUT=$DART_DIR/halo
CMP=$REPO/outputs/stage5/compare
mkdir -p "$OUT" "$CMP"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

echo "== 1. convert"
"$PY_MAIN" -I scripts/stage5_dart_to_halo.py \
    --input "$DART_DIR/raw/train_v2_from_llama8b_direct_from_v3_cap200_seed.parquet" \
    --output "$OUT/dart_train.jsonl" --report "$OUT/dart_train.report.json"

echo "== 2. token counts"
for v in v1-tok25 v1-large-tok25; do
    s=$(sha256sum "$S4/outputs/stage4/sft_final/$v/sft_train.jsonl" | cut -d' ' -f1)
    [ "$s" = "${SFT_SHA[$v]}" ] || { echo "sha256 mismatch for $v: $s"; exit 1; }
done
"$PY_VLLM" -I scripts/stage5_count_sft_tokens.py --model "$MODEL" --template "$HALO_TEMPLATE" \
    --out "$OUT/tokens_dart.json" --file "dart=$OUT/dart_train.jsonl"
"$PY_VLLM" -I scripts/stage5_count_sft_tokens.py --model "$MODEL" --template "$HALO_TEMPLATE" \
    --out "$CMP/tokens_ours.json" \
    --file "v1-tok25=$S4/outputs/stage4/sft_final/v1-tok25/sft_train.jsonl" \
    --file "v1-large-tok25=$S4/outputs/stage4/sft_final/v1-large-tok25/sft_train.jsonl"

echo "== 3. Halo bake and check of DART"
halo_exec python scripts/before_training/prepare_dataset.py \
    --input "$OUT/dart_train.jsonl" --output "$OUT/baked_dart" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 16384 \
    --conversation_field messages --chat_template "$HALO_TEMPLATE" \
    --assistant_message_template $'<|turn>model\n' \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK" > "$OUT/baked_dart.bake.log" 2>&1 \
    || { echo "bake failed"; tail -30 "$OUT/baked_dart.bake.log"; exit 1; }
grep -h -i "filtered out" "$OUT/baked_dart.bake.log" || echo "no 'filtered out' line in the bake log"
halo_exec python "$REPO/scripts/stage5_check_sft_v1.py" --model "$MODEL" \
    --old "$HALO_TEMPLATE" --new "$THINKOFF_TEMPLATE" \
    --sft "$OUT/dart_train.jsonl" --baked "$OUT/baked_dart" 2>&1 | grep -v -i warn | tee "$OUT/baked_dart.check.txt"
echo done
