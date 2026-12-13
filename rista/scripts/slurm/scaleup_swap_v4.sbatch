#!/bin/bash
#SBATCH --job-name=bt-swap-v4
#SBATCH --partition=prod
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# SFT Stage 2 v4 (Dec 10): the base (v3c tok25, configs/scaleup_teacher_baseten.yaml swap.base) with
# only its Nebius rows swapped for Baseten replies. No API call. Steps: swap-candidates (pass rule,
# post-cutoff labels, template markers); the catalog check with the v2.2 options on the candidates;
# the held-out CVE rescan of the candidates (scripts/scaleup_swap_rescan.py, the v3c rule); swap
# (writes v4 only if the in-memory base/v4 diff passes); the rescan again on the swapped v4 rows
# (must drop none); an independent shell diff; SHA256SUMS; the DATA_SHA file for the training
# launcher (bare basenames); the token-cap script on v4 into the work dir (to read the
# general-token share; v4 itself is not re-capped).
#
#   sbatch scripts/slurm/scaleup_swap_v4.sbatch                       # the real build
#   SWAP_DIR=$PROJECT_DIR/.../swap_rehearsal2 sbatch scripts/slurm/scaleup_swap_v4.sbatch   # a rehearsal
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY="$MAIN_REPO/.venv/bin/python"
PY_TOK="$MAIN_REPO/.venv-vllm/bin/python"
cd "$REPO"
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
set -o noclobber

SU=$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup
BASE=$SU/sft_stage2/final/cti_traces_v3c-tok25/sft_train.jsonl
CC=$SU/sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl
PRE=$PROJECT_DIR/workspace/CyberCTI/outputs/stage4/v2/catalog_v2.2/catdir_17.1
if [[ -n "${SWAP_DIR:-}" ]]; then
    WD=$SWAP_DIR; V4=$SWAP_DIR/v4; ARG=(--swap-dir "$SWAP_DIR"); DATA_SHA_FILE=$SWAP_DIR/SHA256SUMS_stage2_v4_bn
else
    WD=$SU/teacher_baseten/swap
    V4=$SU/sft_stage2/final/cti_traces_v4-tok25
    ARG=()
    DATA_SHA_FILE=$SU/sft_v3_train/SHA256SUMS_stage2_v4_bn
fi
echo "job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) wd=$WD v4=$V4"

echo "== $(date +%H:%M:%S) swap-candidates"
"$PY" scripts/scaleup_teacher_baseten.py swap-candidates "${ARG[@]}"
echo "== $(date +%H:%M:%S) catalog check"
"$PY" scripts/stage4_catalog_check.py check --traces "bt=$WD/candidates.jsonl" --pre-catalog-dir "$PRE" \
    --post-cutoff-content --out-dir "$WD/catalog" > "$WD/catalog_check.log" 2>&1
tail -3 "$WD/catalog_check.log"
echo "== $(date +%H:%M:%S) held-out CVE rescan of the candidates"
"$PY" scripts/scaleup_swap_rescan.py --rows "$WD/candidates.jsonl" --out "$WD/rescan_candidates.jsonl"
echo "== $(date +%H:%M:%S) swap"
"$PY" scripts/scaleup_teacher_baseten.py swap "${ARG[@]}"
echo "== $(date +%H:%M:%S) held-out CVE rescan of the swapped v4 rows (must drop none)"
"$PY" scripts/scaleup_swap_rescan.py --rows "$V4/sft_train.jsonl" --only-source-api baseten \
    --out "$WD/rescan_v4_swapped.jsonl" --expect-no-drop

echo "== $(date +%H:%M:%S) independent diff (non-Nebius lines of the base against non-Baseten lines of v4)"
a=$(grep -v '"source_api": "nebius"' "$BASE" | sha256sum | cut -d' ' -f1)
b=$(grep -v '"source_api": "baseten"' "$V4/sft_train.jsonl" | sha256sum | cut -d' ' -f1)
n3=$(grep -vc '"source_api": "nebius"' "$BASE")
n4=$(grep -vc '"source_api": "baseten"' "$V4/sft_train.jsonl")
echo "base non-nebius lines $n3 sha256 $a" | tee "$WD/independent_diff.txt"
echo "v4 non-baseten lines $n4 sha256 $b" | tee -a "$WD/independent_diff.txt"
if [[ "$a" != "$b" ]]; then echo "INDEPENDENT DIFF FAILED" | tee -a "$WD/independent_diff.txt"; exit 1; fi
echo "identical" | tee -a "$WD/independent_diff.txt"

echo "== $(date +%H:%M:%S) SHA256SUMS and the DATA_SHA file (bare basenames)"
(cd "$V4" && sha256sum sft_train.jsonl swap_report.json > SHA256SUMS && cat SHA256SUMS)
{ echo "$(sha256sum "$V4/sft_train.jsonl" | cut -d' ' -f1)  sft_train.jsonl"
  echo "$(sha256sum "$CC" | cut -d' ' -f1)  $(basename "$CC")"; } > "$DATA_SHA_FILE"
cat "$DATA_SHA_FILE"

echo "== $(date +%H:%M:%S) token count (stage4_token_cap.py on v4 into the work dir; v4 is not re-capped)"
HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PY_TOK" scripts/stage4_token_cap.py --sft "$V4/sft_train.jsonl" --share 0.25 --out "$WD/tokcap_check"
echo "== $(date +%H:%M:%S) done"
