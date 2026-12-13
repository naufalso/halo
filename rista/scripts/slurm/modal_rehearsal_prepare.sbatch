#!/bin/bash
#SBATCH --job-name=cybercti-modalreh-prep
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Modal rehearsal, CPU part (docs/stages/modal_rerun.md): what the Modal `prepare` function does, in the same image
# and layout, plus the checks that need no GPU.
#   1. link check: the cluster configs' JSONL files are the sources the manifest records for the Parquet files
#      (basename and sha256 prefix; host .venv, reads /dpc).
#   2. prepare: model at its pinned revision and every Parquet file at its pinned Hub commit into /cache, sha256
#      against data/manifests/datasets.yaml (online, HF token from .env via APPTAINERENV_HF_TOKEN, never printed).
#   3. bake-compare per stage: first 48 rows of the cluster JSONL and of the Parquet file, Halo's bake of both.
#   4. reward-rows: cybercti.rl_reward in the image scores one RLVR v2 row of each kind.
# Usage: TAG=<tag> sbatch scripts/slurm/modal_rehearsal_prepare.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/modal_rehearsal_env.sh
: "${TAG:?set TAG}"
CHAIN=configs/modal/chain_rehearsal.yaml
CK=${CHECKS_NAME:-checks}  # with SKIP_PREPARE=1 and a new CHECKS_NAME, only the checks run again
CHECKS=/runs/$TAG/$CK
[ -e "$REH/runs/$TAG/$CK" ] && { echo "ERROR: $REH/runs/$TAG/$CK exists"; exit 1; }
cleanup() { rm -rf "$JOBCACHE"; }
trap cleanup EXIT
T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} tag=$TAG commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l) reh=$REH"

if [ "${SKIP_PREPARE:-0}" != 1 ]; then
stamp "link check start"
PYTHONPATH="$REPO/src" "$PY_MAIN" -m cybercti.halo_rerun link-check --chain "$CHAIN" --repo "$REPO" --tag "$TAG" \
    --verify-sha || { echo "ERROR: link check failed"; exit 1; }
stamp "link check done"

set +u +x
# shellcheck disable=SC1091
source $PROJECT_DIR/workspace/CyberCTI/.env >/dev/null 2>&1
set -u
[ -n "${HF_TOKEN:-}" ] || { echo "ERROR: HF_TOKEN is unset after sourcing .env"; exit 1; }
export APPTAINERENV_HF_TOKEN="$HF_TOKEN"
unset WANDB_API_KEY
stamp "prepare start"
REH_OFFLINE=0 modal_exec python -m cybercti.halo_rerun prepare --chain "$CHAIN" > "$REH/prepare-${SLURM_JOB_ID:-local}.log" 2>&1
rc=$?
unset APPTAINERENV_HF_TOKEN HF_TOKEN
grep -E '^\[prepare\]' "$REH/prepare-${SLURM_JOB_ID:-local}.log"
stamp "prepare exit=$rc"
[ $rc -eq 0 ] || { tail -n 30 "$REH/prepare-${SLURM_JOB_ID:-local}.log"; exit $rc; }
du -sh "$REH/cache/hf" "$REH/cache/data"
fi

export REH_EXTRA_BINDS="--bind $PROJECT_DIR/workspace/CyberCTI/outputs/scaleup:$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup:ro"
fail=0
for st in midtrain sft_stage1 sft_stage2; do
    stamp "bake-compare $st start"
    modal_exec python /opt/cybercti/scripts/modal/rehearsal_checks.py bake-compare --chain "$CHAIN" --stage "$st" \
        --tag "$TAG" --out "$CHECKS/bake_$st" --nproc 8 2>&1 | grep -v -i -E 'warn|^\s*$' | tail -n 30
    grep -q '"pass": true' "$REH/runs/$TAG/$CK/bake_$st/report.json" 2>/dev/null || fail=1
    stamp "bake-compare $st done"
done
unset REH_EXTRA_BINDS
stamp "reward-rows start"
modal_exec python /opt/cybercti/scripts/modal/rehearsal_checks.py reward-rows --chain "$CHAIN" --out "$CHECKS" 2>&1 \
    | grep -v -i -E 'warn|^\s*$' | tail -n 40
grep -q '"pass": true' "$REH/runs/$TAG/$CK/reward_rows.json" 2>/dev/null || fail=1
stamp "reward-rows done; fail=$fail"
exit $fail
