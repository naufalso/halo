#!/bin/bash
#SBATCH --job-name=cybercti-sft2-build
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Scale-up v2: SFT Stage 2 CTI traces (configs/scaleup_sft_stage2.yaml). CPU only.
#   STEP=flags: completeness gate on the new runs (r4, r5), then for each the passing SFT-pool
#               replies (stage4_build_sft.py --dump-passing) and the catalog flags with the v2.2
#               options (17.1 names, post-cutoff content), copied to $OUT/catalog/flags_<run>.jsonl
#   STEP=build: the traces into $OUT/$TRACES (refuses to overwrite), with item_ids.jsonl
#   STEP=assemble: Job B general rows (scaleup_stage2_general_rows.py), then the v2.2 post steps on
#               $OUT/$TRACES: stage4_assemble_sft.py (13-gram and CVE decontamination, dedup,
#               task cap again), stage4_overlap_id_check.py, stage4_token_cap.py --share 0.25
#   STEP=all:   flags and build (default)
#   TRACES:     traces folder name under $OUT (default cti_traces)
#   sbatch scripts/slurm/scaleup_build_sft_stage2.sbatch
#   dev on unfinished shards: ALLOW_PARTIAL=1 OUT=<dev dir> CONFIG=<dev config> sbatch ...
set -euo pipefail

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
mkdir -p slurm_logs

STEP=${STEP:-all}
CONFIG=${CONFIG:-configs/scaleup_sft_stage2.yaml}
OUT=${OUT:-$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/sft_stage2}
TRACES=${TRACES:-cti_traces}
NEW_RUNS=${NEW_RUNS:-"r4 r5"}
ALLOW_PARTIAL=${ALLOW_PARTIAL:-0}
SAMPLING=${SAMPLING_DIR:-$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/sampling}
CATDIR=$PROJECT_DIR/workspace/CyberCTI/outputs/stage4/v2/catalog_v2.2/catdir_17.1
PY=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
export PYTHONPATH="$REPO/src"
mkdir -p "$OUT/catalog" "$OUT/logs"

echo "[$(date +%T)] host=$(hostname) job=${SLURM_JOB_ID:-} step=$STEP config=$CONFIG commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"

# Every shard of a run has exactly one output folder with a final predictions file (no .partial)
# holding n_samples replies per item (N_SAMPLES, default 4; r6 uses 8).
complete() {
  local d=$1 n=${N_SAMPLES:-4} bad=0
  for s in "$d"/shard_??.jsonl; do
    local b=${s%.jsonl} dirs
    dirs=$(compgen -G "$b-*/" | wc -l)
    local f
    f=$(compgen -G "$b-*/predictions_seed42.jsonl" | head -1 || true)
    local want=$(( $(wc -l < "$s") * n ))
    if [ "$dirs" != 1 ] || [ -z "$f" ] || compgen -G "$b-*/predictions_seed42.jsonl.partial" > /dev/null; then
      echo "INCOMPLETE $b: $dirs output folders, final file '${f:-none}'"; bad=1; continue
    fi
    local got
    got=$(wc -l < "$f")
    [ "$got" = "$want" ] || { echo "INCOMPLETE $f: $got replies, want $want"; bad=1; }
  done
  return $bad
}

if [ "$STEP" = flags ] || [ "$STEP" = all ]; then
  for run in $NEW_RUNS; do
    if ! complete "$SAMPLING/$run"; then
      [ "$ALLOW_PARTIAL" = 1 ] || { echo "run $run is not complete; stop"; exit 1; }
      echo "run $run is not complete; ALLOW_PARTIAL=1, going on"
    fi
  done
  for run in $NEW_RUNS; do
    (
      "$PY" scripts/stage4_build_sft.py --config "$CONFIG" --runs "$run" --dump-passing "$run" \
        --out "$OUT/catalog/passing" > "$OUT/logs/dump_$run.log" 2>&1
      "$PY" scripts/stage4_catalog_check.py check --traces "$run=$OUT/catalog/passing/passing_$run.jsonl" \
        --pre-catalog-dir "$CATDIR" --post-cutoff-content --out-dir "$OUT/catalog/$run" > "$OUT/logs/check_$run.log" 2>&1
      cp "$OUT/catalog/$run/flags_$run.jsonl" "$OUT/catalog/flags_$run.jsonl"
      echo "[$(date +%T)] flags_$run: $(wc -l < "$OUT/catalog/flags_$run.jsonl") rows"
    ) &
  done
  wait
fi

if [ "$STEP" = build ] || [ "$STEP" = all ]; then
  [ -e "$OUT/$TRACES" ] && { echo "$OUT/$TRACES exists; not overwriting"; exit 1; }
  "$PY" scripts/stage4_build_sft.py --config "$CONFIG" --out "$OUT/$TRACES" > "$OUT/logs/build_$TRACES.log" 2>&1
  for run in $NEW_RUNS; do
    jq -r --arg r "$run" '.runs[$r] | "\($r): items_selected \(.items_selected) items_used \(.items_used) incomplete \(.items_incomplete)"' \
      "$OUT/$TRACES/build_report.json"
  done
  (cd "$OUT/$TRACES" && sha256sum cti_traces.jsonl item_ids.jsonl | tee sha256.txt)
fi

if [ "$STEP" = assemble ]; then
  PYV=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm/bin/python
  export HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1
  GEN=$OUT/general/general_rows.jsonl
  if [ ! -e "$GEN" ]; then
    "$PY" scripts/scaleup_stage2_general_rows.py \
      --raw '$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/sft_stage2_general/shard_*/raw.jsonl' --out "$GEN"
  fi
  F=$OUT/final/$TRACES
  [ -e "$F" ] && { echo "$F exists; not overwriting"; exit 1; }
  # general_share 0.5 by rows; the 25% token cap below is the binding general limit (as in v2.2)
  "$PY" scripts/stage4_assemble_sft.py --config "$CONFIG" --cti "$OUT/$TRACES/cti_traces.jsonl" \
    --general "$GEN" --general-share 0.5 \
    --out "$F" > "$OUT/logs/assemble_$TRACES.log" 2>&1
  "$PY" scripts/stage4_overlap_id_check.py --sft-dir "$F" > "$OUT/logs/overlap_$TRACES.log" 2>&1
  "$PYV" scripts/stage4_token_cap.py --sft "$F/sft_train.jsonl" --share 0.25 --out "$F-tok25" \
    > "$OUT/logs/tokcap_$TRACES.log" 2>&1
  sha256sum "$F/sft_train.jsonl" "$F-tok25/sft_train.jsonl"
  tail -3 "$OUT/logs/tokcap_$TRACES.log"
fi
echo "[$(date +%T)] done"
