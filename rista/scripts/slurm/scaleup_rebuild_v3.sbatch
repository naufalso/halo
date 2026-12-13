#!/bin/bash
#SBATCH --job-name=cybercti-rebuild-v3
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Scale-up v2 rebuild v3 (Dec 10, user approved), after sampling runs r6 and r6cc. CPU only.
#   1. SFT Stage 2 main: catalog flags for r6, traces (configs/scaleup_sft_stage2.yaml: t13 cap
#      0.15, t01 to t03 0.20, t20 exact F1, RLVR v2 items held out), assembly, 25% token cap.
#   2. SFT Stage 2 CC-BY-SA: flags for r6cc, traces (configs/scaleup_sft_stage2_cc.yaml), assembly
#      without general rows (13-gram and CVE checks); its own folder, never mixed with step 1.
#   3. SFT Stage 1 with the RLVR v2 items as an RL list and no new RLVR reserve (--rlvr-share 0),
#      both Stage 2 files as --stage2-row-files, per-task answer caps.
#   4. Overlap check across RLVR v2 CTI items, both Stage 2 files and both Stage 1 files.
# NO_R6=1 (rebuild v3a): no new sampling; Stage 2 uses configs/scaleup_sft_stage2_nor6.yaml, step 2
# is skipped and Stage 1 reserves by the main Stage 2 file only.
# Every output goes to a new folder; existing outputs are not touched.
set -euo pipefail
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
cd "$REPO"
B=$PROJECT_DIR/workspace/CyberCTI
O=$B/outputs/scaleup
PY=$B/.venv/bin/python
export PYTHONPATH="$REPO/src"
NO_R6=${NO_R6:-0}
TAG=${TAG:-v3}
S2CONF=configs/scaleup_sft_stage2.yaml
[ "$NO_R6" = 1 ] && S2CONF=configs/scaleup_sft_stage2_nor6.yaml
S2=$O/sft_stage2
S2CC=$O/sft_stage2_cc
S1=$O/sft_stage1_$TAG
RLVR=$O/rlvr_v2_final/b/rlvr_v2_items_cti.jsonl
for p in "$S2/cti_traces_$TAG" "$S2/final/cti_traces_$TAG" "$S2CC/cti_traces_$TAG" "$S1"; do
  [ -e "$p" ] && { echo "$p exists; not overwriting"; exit 1; }
done
echo "[$(date +%T)] job=${SLURM_JOB_ID:-} commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"

echo "[$(date +%T)] 1. Stage 2 main"
[ "$NO_R6" = 1 ] || CONFIG=$S2CONF STEP=flags NEW_RUNS=r6 N_SAMPLES=8 bash scripts/slurm/scaleup_build_sft_stage2.sbatch
CONFIG=$S2CONF STEP=build TRACES=cti_traces_$TAG bash scripts/slurm/scaleup_build_sft_stage2.sbatch
CONFIG=$S2CONF STEP=assemble TRACES=cti_traces_$TAG bash scripts/slurm/scaleup_build_sft_stage2.sbatch

if [ "$NO_R6" != 1 ]; then
echo "[$(date +%T)] 2. Stage 2 CC-BY-SA"
CONFIG=configs/scaleup_sft_stage2_cc.yaml OUT=$S2CC STEP=flags NEW_RUNS=r6cc bash scripts/slurm/scaleup_build_sft_stage2.sbatch
CONFIG=configs/scaleup_sft_stage2_cc.yaml OUT=$S2CC STEP=build NEW_RUNS=r6cc TRACES=cti_traces_$TAG \
  bash scripts/slurm/scaleup_build_sft_stage2.sbatch
"$PY" scripts/stage4_assemble_sft.py --config configs/scaleup_sft_stage2_cc.yaml \
  --cti "$S2CC/cti_traces_$TAG/cti_traces.jsonl" --out "$S2CC/final/cti_traces_$TAG" > "$S2CC/logs/assemble_$TAG.log" 2>&1
sha256sum "$S2CC/final/cti_traces_$TAG/sft_train.jsonl"
fi

echo "[$(date +%T)] 3. Stage 1"
S2MAIN=$S2/final/cti_traces_$TAG-tok25/sft_train.jsonl
S2CCF=$S2CC/final/cti_traces_$TAG/sft_train.jsonl
CCROWS=$S2CCF; CCFILE="--file stage2_cc=$S2CCF"
[ "$NO_R6" = 1 ] && { CCROWS=""; CCFILE=""; }
OUT=$S1 RLVR_OUT=$S1/rlvr_reserve_empty.jsonl EXTRA="--rl $B/outputs/stage4/rl/v1/rl_candidates.jsonl \
$B/outputs/stage5/rl/items_v1_clean.jsonl $B/outputs/stage5/rl/items_v2_clean.jsonl \
$B/outputs/stage4/v2/sampling/rlfull/shard_??.jsonl $RLVR --rlvr-share 0 \
--stage2-row-files $S2MAIN $CCROWS --skip exploitintel --answer-cap-exempt t21 \
--answer-share-task t13=0.15 --answer-share-task t01=0.20 --answer-share-task t02=0.20 --answer-share-task t03=0.20" \
  bash scripts/slurm/scaleup_build_sft_stage1.sbatch

echo "[$(date +%T)] 4. overlap check"
"$PY" scripts/scaleup_check_stage_overlap.py --file rlvr=$RLVR --file stage2=$S2MAIN $CCFILE \
  --file stage1=$S1/sft_stage1.jsonl --file stage1_cc=$S1/sft_stage1_annoctr_cc_by_sa.jsonl \
  --out $O/tmp/overlap_$TAG.json
echo "[$(date +%T)] done"
