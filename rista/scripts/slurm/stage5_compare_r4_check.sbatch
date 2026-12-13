#!/bin/bash
#SBATCH --job-name=s5cmp-r4-check
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 comparison, R4 (CPU): bake a mixed-mode SFT file (thinking-on rows and `reasoning_effort: off` rows) the way
# the R4 config trains it (thinking-off template copy, reasoning_effort_field, max_length 16,384, completion-only
# labels) and run scripts/stage5_check_mixed_modes.py on the source and the bake.
# Usage (from this worktree's root):
#   R4_DATA=<jsonl> R4_SHA=<sha256> [CHECK_NAME=<run>] sbatch scripts/slurm/stage5_compare_r4_check.sbatch
#     (any SFT file, all thinking on or mixed; output CyberCTI-stage4/outputs/stage5/compare/<CHECK_NAME or r4>_data_check/;
#     an all-thinking-on file renders byte-identical under both templates, so the check also covers R2-style data)
#   CHECK_ARGS="--check-source teacher1 ..." adds the per-source trained-span check of stage5_check_mixed_modes.py.
#   SELFTEST=1 sbatch scripts/slurm/stage5_compare_r4_check.sbatch   # builds a 300-row mixed file from v1-tok25 first
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
R4_TEMPLATE=$S4/outputs/stage5/compare/templates/gemma4-reasoning-effort-thinkoff.jinja
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain -- scripts configs | wc -l)"
if [ "${SELFTEST:-0}" = 1 ]; then
    OUT=$S4/outputs/stage5/compare/r4_selftest
    mkdir -p "$OUT"
    R4_DATA=$OUT/mixed_selftest.jsonl
    # 300 rows of v1-tok25; rows 200-299 become thinking off (reasoning removed, reasoning_effort "off").
    halo_exec python -I -c '
import json, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src) as f, open(dst, "w") as g:
    for i, line in enumerate(f):
        if i == 300:
            break
        r = json.loads(line)
        if i >= 200:
            for m in r["messages"]:
                m.pop("reasoning", None)
            r["reasoning_effort"] = "off"
        g.write(json.dumps(r, ensure_ascii=False) + "\n")
' "$S4/outputs/stage4/sft_final/v1-tok25/sft_train.jsonl" "$R4_DATA"
    R4_SHA=$(sha256sum "$R4_DATA" | cut -d' ' -f1)
else
    : "${R4_DATA:?set R4_DATA}" "${R4_SHA:?set R4_SHA}"
    OUT=$S4/outputs/stage5/compare/${CHECK_NAME:-r4}_data_check
    mkdir -p "$OUT"
fi
s=$(sha256sum "$R4_DATA" | cut -d' ' -f1)
[ "$s" = "$R4_SHA" ] || { echo "ERROR: $R4_DATA sha256 $s, expected $R4_SHA"; exit 1; }
echo "data $R4_DATA sha256 $s rows $(wc -l < "$R4_DATA")"
# A file with no reasoning_effort column (all thinking on) trains under R2: Halo's template and no field (Halo refuses
# a reasoning_effort_field the data does not carry). A file with the column trains under R4: the thinking-off copy.
if grep -q '"reasoning_effort"' "$R4_DATA"; then
    BAKE_TEMPLATE_ARGS=(--chat_template "$R4_TEMPLATE" --reasoning_effort_field reasoning_effort)
    echo "bake as R4: thinking-off template copy with reasoning_effort_field"
else
    BAKE_TEMPLATE_ARGS=(--chat_template "$HALO_TEMPLATE")
    echo "bake as R2: Halo's template, no reasoning_effort column in the file"
fi
halo_exec python scripts/before_training/prepare_dataset.py \
    --input "$R4_DATA" --output "$OUT/baked" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 16384 \
    --conversation_field messages "${BAKE_TEMPLATE_ARGS[@]}" \
    --assistant_message_template $'<|turn>model\n' \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK" > "$OUT/bake.log" 2>&1 \
    || { echo "bake failed"; tail -30 "$OUT/bake.log"; exit 1; }
grep -h -i "filtered out" "$OUT/bake.log" || echo "no 'filtered out' line in the bake log"
halo_exec python "$REPO/scripts/stage5_check_mixed_modes.py" --model "$MODEL" \
    --old "$HALO_TEMPLATE" --new "$R4_TEMPLATE" --sft "$R4_DATA" --baked "$OUT/baked" ${CHECK_ARGS:-} 2>&1 \
    | grep -v -i warn | tee "$OUT/check.txt"
grep -q "MIXED MODE CHECK PASS" "$OUT/check.txt" || exit 1
echo done
