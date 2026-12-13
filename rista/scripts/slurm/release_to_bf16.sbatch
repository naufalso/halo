#!/bin/bash
#SBATCH --job-name=rista-release-bf16
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Build one public release folder: bf16 weights from a training checkpoint (scripts/release_to_bf16.py
# convert + verify), then the small files: config.json and generation_config.json and
# processor_config.json from the checkpoint (config.json without the top-level "use_cache": false left
# by training), tokenizer.json and tokenizer_config.json from the base snapshot (the checkpoint's
# tokenizer_config.json carries is_local/local_files_only and right padding), and the release chat
# template. Reports and the work folder sit outside the staging folder, which is uploaded as is.
#
# Usage (repo root):
#   SRC=outputs/scaleup/rl_v5/runs/scaleup_rl_v5_grpo/checkpoint-200 NAME=RISTA-Gemma-4-26B-A4B \
#       sbatch --job-name=rel-bf16-rista scripts/slurm/release_to_bf16.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
: "${SRC:?set SRC}" "${NAME:?set NAME}"
BASE=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
TEMPLATE=configs/release/chat_template_thinking_on.jinja
TEMPLATE_SHA=221b0ce039328e43885b8ff15d165adf76b66d534824abe94a9c345c769bcbb0
DST=outputs/release/$NAME
WORK=outputs/release/_work/$NAME
REPORT=outputs/release/_reports/$NAME
PY=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm/bin/python
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

mkdir -p "$REPORT"
T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} src=$SRC dst=$DST commit=$(git --no-optional-locks rev-parse --short HEAD)" | tee "$REPORT/job_start.txt"

"$PY" scripts/release_to_bf16.py convert --src "$SRC" --dst "$DST" --work "$WORK"
stamp "convert done"
"$PY" scripts/release_to_bf16.py verify --src "$SRC" --dst "$DST" --base "$BASE" --out "$REPORT/verify.json"
stamp "verify done"

cp "$SRC/generation_config.json" "$SRC/processor_config.json" "$DST/"
grep -v '^  "use_cache": false,$' "$SRC/config.json" > "$DST/config.json"
cp -L "$BASE/tokenizer.json" "$BASE/tokenizer_config.json" "$DST/"
cp "$TEMPLATE" "$DST/chat_template.jinja"

# Checks on the small files: valid JSON, the one config change, the template hash, tokenizer identical.
for f in "$DST"/*.json; do "$PY" -m json.tool "$f" > /dev/null || { echo "ERROR: bad JSON $f"; exit 1; }; done
diff "$SRC/config.json" "$DST/config.json" > "$REPORT/config.diff" || true
[ "$(grep -c . "$REPORT/config.diff")" -eq 2 ] || { echo "ERROR: unexpected config diff"; cat "$REPORT/config.diff"; exit 1; }
echo "$TEMPLATE_SHA  $DST/chat_template.jinja" | sha256sum -c -
cmp "$SRC/tokenizer.json" "$DST/tokenizer.json"
ls -la "$DST" | tee "$REPORT/listing.txt"
du -sb "$DST" | tee -a "$REPORT/listing.txt"
echo "{\"slurm_job_id\": \"${SLURM_JOB_ID:-local}\", \"seconds\": $(( $(date +%s) - T0 ))}" > "$REPORT/job.json"
stamp "finished"
