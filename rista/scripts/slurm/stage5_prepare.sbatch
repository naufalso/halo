#!/bin/bash
#SBATCH --job-name=cybercti-s5-prepare
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 step A (CPU only):
#   1. apptainer pull of the Halo hopper-1.3.0 image to a SIF on /dpc (skipped if present)
#   2. smoke data from Stage 4 r1 sampling: sft_50, sft_1k, raw-text timing corpus
#   3. Halo prepare_dataset.py bake of sft_50 (chat mode, completion-only labels) and the
#      render and loss-mask check on it
#   4. Halo prepare_dataset.py bake of the raw-text corpus (text mode, packed at 8,192)
# Usage (from the repository root): sbatch scripts/slurm/stage5_prepare.sbatch
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
mkdir -p slurm_logs
source scripts/slurm/stage5_halo_env.sh
SEED=${SEED:-42}
RUN_DIR=${RUN_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/sampling/r1}
ATTACK_JSON=$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs/attack/enterprise-attack.json
trap 'rm -rf "$JOBCACHE"' EXIT

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
apptainer --version

# 1. Image
if [ ! -s "$SIF" ]; then
    mkdir -p "$(dirname "$SIF")"
    export APPTAINER_TMPDIR="$JOBCACHE/apptainer_tmp" APPTAINER_CACHEDIR="$JOBCACHE/apptainer_cache"
    mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
    t0=$(date +%s)
    apptainer pull "$SIF.partial" "$HALO_IMAGE"
    mv "$SIF.partial" "$SIF"
    echo "[pull] $(( $(date +%s) - t0 ))s, cache $(du -sh "$APPTAINER_CACHEDIR" | cut -f1)"
fi
ls -la "$SIF"
apptainer inspect "$SIF" | head -40
halo_exec python -c "import torch, transformers, trl, halo; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'trl', trl.__version__)"

# 2. Smoke data (kept if already built: the Stage 4 files are still growing, so a rerun would pick other rows)
if [ ! -s "$SMOKE/manifest.json" ]; then
    "$PY_MAIN" scripts/stage5_make_smoke_data.py --run-dir "$RUN_DIR" --attack-json "$ATTACK_JSON" \
        --out-dir "$SMOKE" --seed "$SEED"
else
    echo "[data] keeping existing $SMOKE (manifest.json present)"
fi

# 3. Chat bake of sft_50 and the render and mask check (a failed check is reported, not fatal)
halo_exec python scripts/before_training/prepare_dataset.py \
    --input "$SMOKE/sft_50.jsonl" --output "$SMOKE/baked_sft50" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 16384 \
    --conversation_field messages --chat_template "$TEMPLATE" \
    --assistant_message_template $'<|turn>model\n' \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK"
set +e
halo_exec python "$REPO/scripts/stage5_check_render_mask.py" \
    --model "$MODEL" --template "$HALO/jinja-templates/gemma4/gemma4-reasoning-effort.jinja" \
    --sft-file "$SMOKE/sft_50.jsonl" --baked-dir "$SMOKE/baked_sft50" \
    --out "$SMOKE/render_mask_check.txt"
echo "[check] render and mask check exit code $?"
set -e

# 4. Raw-text bake for the continued-pretraining timing runs
halo_exec python scripts/before_training/prepare_dataset.py \
    --input "$SMOKE/rawtext.jsonl" --output "$SMOKE/baked_raw8192" --overwrite true \
    --model_name_or_path "$MODEL" --max_length 8192 \
    --mode text --text_field text --pack_sequences true --packing_strategy bfd_split \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK"
cat "$SMOKE/baked_raw8192/metadata.json" 2>/dev/null | head -60 || true
echo "done"
