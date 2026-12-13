#!/bin/bash
#SBATCH --job-name=cybercti-s5-diag2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 diagnostic, second iteration, for the high raw-text loss (see docs/stages/05_training.md).
#   1. Reference loss with plain transformers (eager attention, no Halo code) on the baked ATT&CK
#      documents, plain-English passages, the sft_50 bake, and 32 rows of Stage 4's rewritten
#      mid-training sample; per-token dump for a few documents.
#   2. Halo text-mode loss at learning rate 1e-12 on the same Stage 4 sample (bake, then 8 steps),
#      to compare Halo with the reference on the data that matters.
#   3. Render one chat-wrapped diagnostic row with the reasoning-effort template.
# Usage: sbatch scripts/slurm/stage5_diag2.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
DIAG=$REPO/outputs/stage5/diag
S4=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/midtrain/sample64_r1.jsonl
mkdir -p "$DIAG/logs"
cleanup() { rm -rf "$JOBCACHE"; }
trap cleanup EXIT
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
cp "$S4" "$DIAG/s4_sample64_r1.jsonl"

echo "== 3. chat render"
halo_exec python -c '
import json, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
tmpl = open(sys.argv[2]).read()
row = json.loads(open(sys.argv[3]).readline())
s = tok.apply_chat_template(row["messages"], chat_template=tmpl, tokenize=False)
print(repr(s[:700])); print("..."); print(repr(s[-200:]))
' "$MODEL" "$TEMPLATE" "$DIAG/diag_chat.jsonl"

echo "== 2. Halo bake of the Stage 4 sample"
halo_exec python scripts/before_training/prepare_dataset.py --input "$DIAG/s4_sample64_r1.jsonl" --output "$DIAG/baked_s4_unpacked" \
    --overwrite true --model_name_or_path "$MODEL" --max_length 8192 --mode text --text_field text \
    --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK" > "$DIAG/baked_s4_unpacked.bake.log" 2>&1 || { echo "bake failed"; tail -20 "$DIAG/baked_s4_unpacked.bake.log"; }

echo "== 1. reference loss (plain transformers)"
halo_exec --nv python "$REPO/scripts/stage5_ref_loss.py" --model "$MODEL" \
    --text_bake "$DIAG/baked_text_unpacked" --sft_bake "$SMOKE/baked_sft50" \
    --extra "stage4_r1=$DIAG/s4_sample64_r1.jsonl" --extra_rows 32 --out "$DIAG" 2>&1 | grep -v -i "warn" | tail -n 80
echo "[ref] exit=${PIPESTATUS[0]}"

echo "== 2. Halo loss on the Stage 4 sample"
halo_exec --nv python scripts/training/sft.py "$REPO/configs/train/halo/stage5_diag_s4_unpacked.yaml" > "$DIAG/logs/s4_unpacked.log" 2>&1
echo "[s4_unpacked] exit=$?"
grep -o "{'loss'[^}]*}" "$DIAG/logs/s4_unpacked.log" | sed -E "s/.*'loss': '([^']*)'.*'num_attended_tokens_seen': '([^']*)', 'entropy': '([^']*)', 'mean_token_accuracy': '([^']*)'.*/  loss=\1 tokens_seen=\2 entropy=\3 acc=\4/"
echo "done"
