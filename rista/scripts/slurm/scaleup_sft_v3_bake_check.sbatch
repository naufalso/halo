#!/bin/bash
#SBATCH --job-name=cybercti-sftv3-bake
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Scale-up SFT v3 CPU bake check (Halo image under Apptainer, no GPU, no model weights; tokenizer and config of the
# base model snapshot only). One job per stage: STAGE=1 or STAGE=2.
#   1. sha256 of both dataset files against outputs/scaleup/sft_v3_train/SHA256SUMS_stageN
#   2. source stats per file, and Halo's own list loader on the config's two paths
#   3. Halo prepare_dataset.py on the two files concatenated (cat, main file first, as the list loader orders them)
#      with the config's template, reasoning_effort_field, max_length, completion-only settings and packing (bfd)
#   4. unpacked bakes of the AnnoCTR file alone (per-source drops and tokens) and of the probe rows (decodes)
#   5. scripts/scaleup_sft_v3_bake_check.py analyze; Stage 2 also bakes and decodes R5 probe rows for comparison
# Usage: STAGE=2 sbatch --export=ALL scripts/slurm/scaleup_sft_v3_bake_check.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
STAGE=${STAGE:?set STAGE=1 or 2}
D=$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup
BASE=$D/sft_v3_train/bake_check
OUT=$BASE/stage${STAGE}_${SLURM_JOB_ID}
CHECK="$REPO/scripts/scaleup_sft_v3_bake_check.py"
NP=$((SLURM_CPUS_PER_TASK - 2))
if [ "$STAGE" = 1 ]; then
    MAIN=$D/sft_stage1_v3/sft_stage1.jsonl
    ANNO=$D/sft_v3_train/sft_stage1_annoctr_cc_by_sa_off.jsonl
    TPL=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/templates/gemma4-reasoning-effort-thinkoff.jinja
    REF=(--reasoning_effort_field reasoning_effort)
    REFC=(--reasoning-effort-field reasoning_effort)
    PICKS=(--pick "stage1 main row|$MAIN|any" --pick "stage1 AnnoCTR row|$ANNO|any")
else
    MAIN=$D/sft_stage2/final/cti_traces_v3-tok25/sft_train.jsonl
    ANNO=$D/sft_v3_train/sft_stage2_annoctr_cc_by_sa.jsonl
    TPL=/workspace/jinja-templates/gemma4/gemma4-reasoning-effort.jinja
    REF=()
    REFC=()
    PICKS=(--pick "stage2 CTI trace row|$MAIN|cti" --pick "stage2 AnnoCTR row|$ANNO|any"
           --pick "stage2 general row|$MAIN|general")
fi
mkdir -p "$BASE"
mkdir "$OUT"
exec > >(tee "$OUT/job.log") 2>&1
echo "host=$(hostname) job=$SLURM_JOB_ID stage=$STAGE commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
echo "halo-private=$(git -C "$HALO" rev-parse --short HEAD) sif=$SIF model=$MODEL template=$TPL"
df -h "$JOBCACHE" | tail -1

# 1. input hashes
for f in "$MAIN" "$ANNO"; do
    got=$(sha256sum "$f" | cut -d' ' -f1)
    want=$(grep " $(basename "$f")\$" "$D/sft_v3_train/SHA256SUMS_stage$STAGE" | cut -d' ' -f1)
    echo "sha256 $(basename "$f") $got expected $want"
    [ "$got" = "$want" ] || { echo "SHA MISMATCH, stopping"; exit 3; }
done
[ "$(tail -c1 "$MAIN" | od -An -c | tr -d ' ')" = '\n' ] || { echo "main file lacks a final newline"; exit 3; }

# 2. source stats and Halo's list loader
halo_exec python "$CHECK" source "$MAIN" "$ANNO" > "$OUT/source_stats.json" || echo "SOURCE STATS FAILED"
halo_exec python "$CHECK" loader "$MAIN" "$ANNO" "${REFC[@]}" > "$OUT/loader.json" 2> "$OUT/loader.log" || echo "LOADER CHECK FAILED"
grep -E "Removing columns|Essential column|Concatenating|after schema" "$OUT/loader.log" || true
cat "$OUT/loader.json"

# 3. full bake, packed as training packs
cat "$MAIN" "$ANNO" > "$JOBCACHE/concat.jsonl"
echo "concat rows $(wc -l < "$JOBCACHE/concat.jsonl")"
COMMON=(--model_name_or_path "$MODEL" --max_length 16384 --conversation_field messages --chat_template "$TPL"
        --assistant_message_template $'<|turn>model\n' --train_on_completions_only true --pad_token '<pad>'
        --num_shards 1 --num_proc "$NP" "${REF[@]}")
halo_exec python scripts/before_training/prepare_dataset.py --input "$JOBCACHE/concat.jsonl" \
    --output "$OUT/baked_packed" "${COMMON[@]}" --pack_sequences true --packing_strategy bfd > "$OUT/bake_packed.log" 2>&1
grep -E "Filtered|dropped|Dropped|exceed|rows|Packed|packed" "$OUT/bake_packed.log" | grep -v "%|" | tail -20 || true

# 4. AnnoCTR file alone and probe rows, unpacked
halo_exec python scripts/before_training/prepare_dataset.py --input "$ANNO" \
    --output "$OUT/baked_annoctr_unpacked" "${COMMON[@]}" > "$OUT/bake_annoctr.log" 2>&1
halo_exec python "$CHECK" probes "${PICKS[@]}" --out "$OUT/probes.jsonl"
halo_exec python scripts/before_training/prepare_dataset.py --input "$OUT/probes.jsonl" \
    --output "$OUT/baked_probes" "${COMMON[@]}" > "$OUT/bake_probes.log" 2>&1

# 5. analysis
halo_exec python "$CHECK" analyze --model "$MODEL" --packed "$OUT/baked_packed" \
    --part "annoctr=$OUT/baked_annoctr_unpacked" --probes-jsonl "$OUT/probes.jsonl" \
    --probes-baked "$OUT/baked_probes" --template "$TPL" "${REFC[@]}" --decodes "$OUT/decodes.txt" > "$OUT/analysis.json" || echo "ANALYZE FAILED"
cat "$OUT/analysis.json" | head -80

if [ "$STAGE" = 2 ]; then
    R5=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/v2/sft_final/v2-tok25/sft_train.jsonl
    halo_exec python "$CHECK" probes --pick "R5 CTI trace row|$R5|cti" --pick "R5 general row|$R5|general" \
        --out "$OUT/r5_probes.jsonl" || halo_exec python "$CHECK" probes --pick "R5 CTI trace row|$R5|cti" \
        --out "$OUT/r5_probes.jsonl"
    halo_exec python scripts/before_training/prepare_dataset.py --input "$OUT/r5_probes.jsonl" \
        --output "$OUT/baked_r5_probes" "${COMMON[@]}" > "$OUT/bake_r5_probes.log" 2>&1
    halo_exec python "$CHECK" analyze --model "$MODEL" --probes-jsonl "$OUT/r5_probes.jsonl" \
        --probes-baked "$OUT/baked_r5_probes" --template "$TPL" --decodes "$OUT/r5_decodes.txt" > "$OUT/r5_analysis.json"
fi
echo done
