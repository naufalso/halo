#!/bin/bash
#SBATCH --job-name=cybercti-rerun-fixes
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Data fixes for the final rerun (docs/stages/modal_rerun.md), CPU only, no GPU, no API:
#   1. sha256 of every input against its SHA256SUMS
#   2. postcut: drop mid-training rows (v2d_g30 and the knowledge mix) that mention an ATT&CK technique or tactic ID
#      created on or after 2025-07-01 (the Dec 10 audit's 39 IDs and matching rule); count-only on the SFT files
#   3. split: SFT Stage 1 rows over 16,384 tokens split at turn boundaries (Halo image, base model tokenizer)
#   4. Halo prepare_dataset.py bakes (packed, bfd, each config's render settings) of the three new datasets, and
#      their packed rows, steps, documents, tokens, trained tokens and length drops
# Outputs: new folders under outputs/scaleup/modal_final_v3/ (the job refuses a folder that exists). Nothing is
# deleted: the Halo datasets cache is kept under modal_final_v3/bake/jobcache-<job>.
# Usage: sbatch scripts/slurm/scaleup_rerun_data_fixes.sbatch
#        STAGE1_ONLY=1 SPLIT_NAME=<new folder> FIRST_ONLY=<task,...> sbatch --export=ALL <this file>  (split and its bake only)
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
D=$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup
OUT=$D/modal_final_v3
BAKE=$OUT/bake
JOBCACHE=$BAKE/jobcache-${SLURM_JOB_ID:-local}
mkdir -p "$JOBCACHE"/{home,triton,inductor,ext,hf_datasets,cute}
FIX="$REPO/scripts/scaleup_rerun_data_fixes.py"
IDS=$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/subject_inventory/context.json
TPL=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/templates/gemma4-reasoning-effort-thinkoff.jinja
S1_MAIN=$D/sft_stage1_v3/sft_stage1.jsonl
S1_ANNO=$D/sft_v3_train/sft_stage1_annoctr_cc_by_sa_off.jsonl
S2_MAIN=$D/sft_stage2/final/cti_traces_v3-tok25/sft_train.jsonl
S2_ANNO=$D/sft_v3_train/sft_stage2_annoctr_cc_by_sa.jsonl
NP=$((SLURM_CPUS_PER_TASK - 2))
mkdir -p "$OUT"
exec > >(tee "$OUT/job-${SLURM_JOB_ID:-local}.log") 2>&1
T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
export RERUN_GIT_COMMIT=$(git rev-parse HEAD) RERUN_GIT_DIRTY=$(git status --porcelain -- scripts | wc -l)
export APPTAINERENV_RERUN_GIT_COMMIT=$RERUN_GIT_COMMIT APPTAINERENV_RERUN_GIT_DIRTY=$RERUN_GIT_DIRTY
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$RERUN_GIT_COMMIT dirty=$RERUN_GIT_DIRTY halo-private=$(git -C "$HALO" rev-parse --short HEAD)"

# 1. input hashes
check() { (cd "$1" && sha256sum -c --quiet "$2") || { echo "SHA MISMATCH in $1/$2"; exit 3; }; echo "sha256 ok: $1/$2"; }
check "$D/midtrain_v2/final/v2d_g30" SHA256SUMS
check "$D/knowledge_v1/mix" SHA256SUMS
for f in "$S1_MAIN" "$S1_ANNO"; do
    got=$(sha256sum "$f" | cut -d' ' -f1); want=$(grep " $(basename "$f")\$" "$D/sft_v3_train/SHA256SUMS_stage1" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "SHA MISMATCH $f"; exit 3; }; echo "sha256 ok: $f"
done
for f in "$S2_MAIN" "$S2_ANNO"; do
    got=$(sha256sum "$f" | cut -d' ' -f1); want=$(grep " $(basename "$f")\$" "$D/sft_v3_train/SHA256SUMS_stage2" | cut -d' ' -f1)
    [ "$got" = "$want" ] || { echo "SHA MISMATCH $f"; exit 3; }; echo "sha256 ok: $f"
done

# 2. post-cutoff ID filter (stdlib only; host .venv); skipped with STAGE1_ONLY=1
if [ "${STAGE1_ONLY:-0}" != 1 ]; then
stamp "postcut midtrain"
"$PY_MAIN" "$FIX" postcut --ids-json "$IDS" --src-dir "$D/midtrain_v2/final/v2d_g30" --glob 'midtrain-*.jsonl' \
    --out-dir "$OUT/midtrain_v2d_g30_postcut" --nproc 12
stamp "postcut knowledge mix"
"$PY_MAIN" "$FIX" postcut --ids-json "$IDS" --src-dir "$D/knowledge_v1/mix" --glob 'midtrain-*.jsonl' \
    --out-dir "$OUT/knowledge_mix_postcut" --nproc 1
stamp "postcut counts on the SFT files (no rows removed)"
"$PY_MAIN" "$FIX" postcut --ids-json "$IDS" --src-dir "$(dirname "$S1_MAIN")" --glob "$(basename "$S1_MAIN")" \
    --count-only --report-dir "$OUT/postcut_counts/sft_stage1_main" --nproc 1
"$PY_MAIN" "$FIX" postcut --ids-json "$IDS" --src-dir "$(dirname "$S1_ANNO")" --glob "$(basename "$S1_ANNO")" \
    --count-only --report-dir "$OUT/postcut_counts/sft_stage1_annoctr" --nproc 1
"$PY_MAIN" "$FIX" postcut --ids-json "$IDS" --src-dir "$(dirname "$S2_MAIN")" --glob "$(basename "$S2_MAIN")" \
    --count-only --report-dir "$OUT/postcut_counts/sft_stage2_main" --nproc 1
"$PY_MAIN" "$FIX" postcut --ids-json "$IDS" --src-dir "$(dirname "$S2_ANNO")" --glob "$(basename "$S2_ANNO")" \
    --count-only --report-dir "$OUT/postcut_counts/sft_stage2_annoctr" --nproc 1
fi

# 3. Stage 1 split (Halo image: transformers with the Gemma 4 tokenizer)
#    SPLIT_NAME names the output folder; FIRST_ONLY lists tasks whose split rows keep only their first chunk.
SPLIT_NAME=${SPLIT_NAME:-sft_stage1_split}
stamp "split stage 1 -> $SPLIT_NAME (first chunk only: ${FIRST_ONLY:-none})"
halo_exec python "$FIX" split --src "$S1_MAIN" --out-dir "$OUT/$SPLIT_NAME" --model "$MODEL" --template "$TPL" \
    --first-chunk-only "${FIRST_ONLY:-}"
stamp "split done"

# 4. Halo bakes, packed as training packs (settings of the configs: thinking-off template, reasoning_effort field,
#    16,384 max length, completion-only labels from <|turn>model, pad <pad>, bfd packing)
COMMON=(--model_name_or_path "$MODEL" --max_length 16384 --conversation_field messages --chat_template "$TPL"
        --assistant_message_template $'<|turn>model\n' --train_on_completions_only true --pad_token '<pad>'
        --num_shards 1 --num_proc "$NP" --reasoning_effort_field reasoning_effort
        --pack_sequences true --packing_strategy bfd)
bake() {  # name, input files...
    local name=$1; shift
    cat "$@" > "$JOBCACHE/$name.jsonl"
    stamp "bake $name: $(wc -l < "$JOBCACHE/$name.jsonl") rows"
    halo_exec python scripts/before_training/prepare_dataset.py --input "$JOBCACHE/$name.jsonl" \
        --output "$BAKE/$name" "${COMMON[@]}" > "$BAKE/$name.log" 2>&1
    halo_exec python "$FIX" bakestats --baked "$BAKE/$name" --log "$BAKE/$name.log" | tee "$BAKE/$name.stats.json"
}
bake "$SPLIT_NAME" "$OUT/$SPLIT_NAME/sft_stage1.jsonl" "$S1_ANNO"
if [ "${STAGE1_ONLY:-0}" != 1 ]; then
    bake knowledge_mix_postcut "$OUT/knowledge_mix_postcut/midtrain-00000.jsonl"
    bake midtrain_v2d_g30_postcut "$OUT"/midtrain_v2d_g30_postcut/midtrain-*.jsonl
fi
stamp "done"
