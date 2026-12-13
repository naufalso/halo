#!/bin/bash
#SBATCH --job-name=cybercti-s5-diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 diagnostic for the high raw-text loss: base-model loss (learning rate ~0) of Gemma 4
# 26B-A4B on the same 64 ATT&CK documents rendered four ways:
#   text_unpacked      plain text, one document per row
#   text_packed        plain text, bfd_split packing (the path the throughput run used), 1 row per step
#   text_bos_unpacked  "<bos>" + plain text, one document per row
#   chat               each document as the assistant reply to a one-line user request (SFT path)
# Data building and bakes run first on the CPUs of this allocation (about 1 minute).
# Usage: sbatch scripts/slurm/stage5_diag.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
DIAG=$REPO/outputs/stage5/diag
mkdir -p "$DIAG/logs"
SMI_PID=""
cleanup() { [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null; rm -rf "$JOBCACHE"; }
trap cleanup EXIT
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

# Same 64 documents (the first 64 of the timing corpus) in three renderings
"$PY_MAIN" -c '
import json, sys
src, out = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l, _ in zip(open(src, encoding="utf-8"), range(64))]
with open(f"{out}/diag_text.jsonl", "w") as ft, open(f"{out}/diag_text_bos.jsonl", "w") as fb, open(f"{out}/diag_chat.jsonl", "w") as fc:
    for r in rows:
        title, _, body = r["text"].partition("\n\n")
        ft.write(json.dumps({"text": r["text"]}) + "\n")
        fb.write(json.dumps({"text": "<bos>" + r["text"]}) + "\n")
        msgs = [{"role": "user", "content": f"Write the MITRE ATT&CK knowledge base entry for {title}."},
                {"role": "assistant", "content": body or r["text"]}]
        fc.write(json.dumps({"messages": msgs}) + "\n")
print("docs", len(rows))
' "$SMOKE/rawtext.jsonl" "$DIAG" || exit 1

bake() { # input output extra-flags...
    local in=$1 out=$2; shift 2
    halo_exec python scripts/before_training/prepare_dataset.py --input "$in" --output "$out" --overwrite true \
        --model_name_or_path "$MODEL" --max_length 8192 --mode text --text_field text \
        --num_shards 1 --num_proc "$SLURM_CPUS_PER_TASK" "$@" > "$out.bake.log" 2>&1 || { echo "bake failed: $out"; tail -20 "$out.bake.log"; exit 1; }
}
bake "$DIAG/diag_text.jsonl" "$DIAG/baked_text_unpacked"
bake "$DIAG/diag_text.jsonl" "$DIAG/baked_text_packed" --pack_sequences true --packing_strategy bfd_split
bake "$DIAG/diag_text_bos.jsonl" "$DIAG/baked_text_bos_unpacked"

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
for name in text_unpacked text_packed text_bos_unpacked chat; do
    t0=$(date +%s)
    halo_exec --nv python scripts/training/sft.py "$REPO/configs/train/halo/stage5_diag_$name.yaml" > "$DIAG/logs/$name.log" 2>&1
    echo "[$name] exit=$? wall=$(( $(date +%s) - t0 ))s"
    grep -o "{'loss'[^}]*}" "$DIAG/logs/$name.log" | sed -E "s/.*'loss': '([^']*)'.*'num_attended_tokens_seen': '([^']*)', 'entropy': '([^']*)', 'mean_token_accuracy': '([^']*)'.*/  loss=\1 tokens_seen=\2 entropy=\3 acc=\4/"
done
echo "done"
