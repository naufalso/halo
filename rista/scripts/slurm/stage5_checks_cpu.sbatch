#!/bin/bash
#SBATCH --job-name=cybercti-s5-checks
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 CPU checks (Halo image, no GPU):
#   1. raw-text corpus with the literal "<bos>" prefixed to every document, baked like baked_raw8192
#   2. text-bake check: does each packed document start with <bos>, with and without the prefix
#   3. Halo chat bake of the Stage 4 SFT v1 trace file at max_length 16384: dropped rows and the
#      trained-token share (read-only input; output under outputs/stage5/stage4_v1_check/)
# Usage: sbatch scripts/slurm/stage5_checks_cpu.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
mkdir -p slurm_logs
source scripts/slurm/stage5_halo_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
S4_SFT=${S4_SFT:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/sft/v1/cti_traces.jsonl}
CHECK=$REPO/outputs/stage5/stage4_v1_check
mkdir -p "$CHECK"
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

# 1. "<bos>"-prefixed copy of the timing corpus (same documents, same order)
"$PY_MAIN" -c '
import json, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
    for line in fi:
        row = json.loads(line)
        row["text"] = "<bos>" + row["text"]
        fo.write(json.dumps(row, ensure_ascii=False) + "\n")
' "$SMOKE/rawtext.jsonl" "$SMOKE/rawtext_bos.jsonl"
halo_exec python scripts/before_training/prepare_dataset.py \
    --input "$SMOKE/rawtext_bos.jsonl" --output "$SMOKE/baked_raw8192_bos" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 8192 \
    --mode text --text_field text --pack_sequences true --packing_strategy bfd_split \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK"

# 2. Text-bake check on both bakes
halo_exec python "$REPO/scripts/stage5_check_text_bake.py" --model "$MODEL" \
    --baked "$SMOKE/baked_raw8192" "$SMOKE/baked_raw8192_bos" --out "$SMOKE/text_bake_check.txt"

# 3. Stage 4 SFT v1 trace file through Halo's chat bake
sha256sum "$S4_SFT" | tee "$CHECK/input_sha256.txt"
halo_exec python scripts/before_training/prepare_dataset.py \
    --input "$S4_SFT" --output "$CHECK/baked" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 16384 \
    --conversation_field messages --chat_template "$TEMPLATE" \
    --assistant_message_template $'<|turn>model\n' \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK" 2>&1 | tee "$CHECK/bake.log" | grep -E "Filtered|examples|Packed|rejected" || true
halo_exec python -c '
import sys
from datasets import load_from_disk
ds = load_from_disk(sys.argv[1] + "/train")
tot = trained = 0
for r in ds:
    tot += len(r["input_ids"]); trained += sum(1 for l in r["labels"] if l != -100)
print(f"rows={len(ds)} tokens={tot} trained={trained} trained_share={trained / tot:.3f} mean_len={tot / len(ds):.0f}")
' "$CHECK/baked" | tee "$CHECK/summary.txt"
echo "done"
