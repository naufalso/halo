#!/bin/bash
# Cluster side of scripts/modal/eval_pipeline.py (the Stage 5 checkpoint eval on Modal). CPU only: run it inside
# srun on prod, from the repo root. Both modes use scripts/stage5_eval_checkpoint.py exactly as
# scripts/slurm/stage5_eval_checkpoint.sbatch does (KIND=full, SAMPLING=recommended, THINKING=on).
#
#   stage:  prepare the items of one eval into STAGE_DIR (absolute), with --kind base, so they can be uploaded
#           before the checkpoint exists. The subsets depend only on parts, caps and seeds, not on the checkpoint.
#           STAGE_DIR=<abs dir> PARTS=dev,general bash scripts/modal/eval_inputs.sh stage
#           STAGE_DIR=<abs dir> PARTS=final SEEDS=42 bash scripts/modal/eval_inputs.sh stage
#   finish: after the Modal eval, with the checkpoint and the eval folder downloaded: prepare RUN_DIR again with the
#           real checkpoint (run_meta.json records its hashes), check that its items equal the staged ones the Modal
#           eval scored, copy the predictions in, and write report.md (against REF).
#           RUN_NAME=... CKPT=<local checkpoint dir> STAGE_DIR=... MODAL_DIR=<downloaded eval folder> PARTS=...
#           SEEDS=... [REF=...] bash scripts/modal/eval_inputs.sh finish
set -euo pipefail
MODE=${1:?stage or finish}
REPO=$(pwd)
[ -f scripts/stage5_eval_checkpoint.py ] || { echo "ERROR: run from the repo root" >&2; exit 1; }
: "${STAGE_DIR:?set STAGE_DIR (absolute)}"
case "$STAGE_DIR" in /*) ;; *) echo "ERROR: STAGE_DIR must be absolute" >&2; exit 1 ;; esac
PARTS=${PARTS:-dev,general}
SEEDS=${SEEDS:-42,43,44}
CAP=${CAP:-300}
SEED=${SEED:-42}
GENERAL_CAP=${GENERAL_CAP:-100}
EXT_CAP=${EXT_CAP:-300}
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY_MAIN="$MAIN_REPO/.venv/bin/python"
PY_VLLM="$MAIN_REPO/.venv-vllm/bin/python"
TOOL="$REPO/scripts/stage5_eval_checkpoint.py"
OUT_ROOT=${OUT_ROOT:-$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval}
export PYTHONPATH="$REPO/src" CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml" HF_HUB_OFFLINE=1
KIND=full

settings() {  # $1: job id to record. The sbatch's SETTINGS for KIND=full, SAMPLING=recommended, THINKING=on.
    local vv; vv=$("$PY_VLLM" -c 'import vllm; print(vllm.__version__)')
    KIND=full LORA_ROUTE=merge SAMPLING=recommended TEMP=1.0 EXTRA_BODY='{"top_k": 64, "top_p": 0.95}' THINKING=on \
    ONLY="" MAX_TOKENS=16384 MAX_MODEL_LEN=32768 SEEDS=$SEEDS CONCURRENCY=256 SERVER_SEED=0 VLLM_VERSION=$vv \
    MAX_LORA_RANK=64 SLURM_JOB_ID="$1" "$PY_MAIN" -c '
import json, os
keys = ["KIND", "LORA_ROUTE", "SAMPLING", "TEMP", "EXTRA_BODY", "MAX_TOKENS", "MAX_MODEL_LEN",
        "SEEDS", "CONCURRENCY", "SERVER_SEED", "VLLM_VERSION", "MAX_LORA_RANK", "SLURM_JOB_ID",
        "THINKING", "ONLY"]
s = {k.lower(): os.environ[k] for k in keys}
s["flags"] = "--reasoning-parser gemma4 --language-model-only enable_thinking=true"
print(json.dumps(s))'
}

if [ "$MODE" = stage ]; then
    [ -e "$STAGE_DIR" ] && { echo "ERROR: $STAGE_DIR exists" >&2; exit 1; }
    "$PY_MAIN" "$TOOL" prepare --out "$STAGE_DIR" --cap "$CAP" --seed "$SEED" --general-cap "$GENERAL_CAP" \
        --kind base --settings "$(settings staging)" --parts "$PARTS" --ext-cap "$EXT_CAP" --ext-skip 0 \
        --general-skip 0
    du -sh "$STAGE_DIR/inputs"
    exit 0
fi
[ "$MODE" = finish ] || { echo "ERROR: mode must be stage or finish" >&2; exit 1; }
: "${RUN_NAME:?set RUN_NAME}" "${CKPT:?set CKPT}" "${MODAL_DIR:?set MODAL_DIR}"
REF=${REF:-}
if [ -n "$REF" ] && [ "${REF#/}" = "$REF" ]; then REF="$OUT_ROOT/$REF"; fi
if [ ! -f "$CKPT/config.json" ]; then
    mapfile -t SUBS < <(ls -d "$CKPT"/checkpoint-* 2>/dev/null)
    [ "${#SUBS[@]}" -eq 1 ] || { echo "ERROR: $CKPT: expected one checkpoint-*" >&2; exit 1; }
    CKPT="${SUBS[0]}"
fi
RUN_DIR="$OUT_ROOT/$RUN_NAME"
JOB=$("$PY_MAIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["exit"])' "$MODAL_DIR/job.json")
"$PY_MAIN" "$TOOL" prepare --out "$RUN_DIR" --cap "$CAP" --seed "$SEED" --general-cap "$GENERAL_CAP" \
    --kind "$KIND" --ckpt "$CKPT" --settings "$(settings modal)" --parts "$PARTS" --ext-cap "$EXT_CAP" \
    --ext-skip 0 --general-skip 0
# The Modal eval scored the staged items; they must equal the items of this run.
# Subset files byte for byte; the lists and manifests name their own folder, so compare them with it replaced.
diff -r --exclude='*_benchmarks.txt' --exclude=manifest.json "$STAGE_DIR/inputs" "$RUN_DIR/inputs"
(cd "$RUN_DIR/inputs" && find . \( -name '*_benchmarks.txt' -o -name manifest.json \)) | while read -r rel; do
    diff <(sed "s#$STAGE_DIR#@#g" "$STAGE_DIR/inputs/$rel") <(sed "s#$RUN_DIR#@#g" "$RUN_DIR/inputs/$rel")
done
echo "items identical to the staged ones"
for part in ${PARTS//,/ }; do
    [ -d "$MODAL_DIR/$part" ] && cp -r "$MODAL_DIR/$part" "$RUN_DIR/$part"
done
for f in served_models.json vllm.log modal_eval.json; do
    [ -f "$MODAL_DIR/$f" ] && cp "$MODAL_DIR/$f" "$RUN_DIR/$f"
done
RC=$JOB
"$PY_MAIN" "$TOOL" report --run "$RUN_DIR" ${REF:+--ref "$REF"} || RC=$?
ERRS="$REPO/scripts/stage5_rms_errors.py"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"
if [ -f "$RUN_DIR/dev/predictions_seed42.jsonl" ]; then
    "$PY_MAIN" "$ERRS" --preds "$RUN_DIR/dev/predictions_seed42.jsonl" \
        --subset "$RUN_DIR/inputs/dev/subset/t14_dev.clean.jsonl" --task t14 \
        --catalog-dir "$CATALOG_DIR" --out "$RUN_DIR/rms_errors_t14.json" > /dev/null || true
fi
cp "$MODAL_DIR/job.json" "$RUN_DIR/job.json"
echo "report: $RUN_DIR/report.md (Modal eval exit $JOB, finish exit $RC)"
exit "$RC"
