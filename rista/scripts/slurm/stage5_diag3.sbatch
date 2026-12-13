#!/bin/bash
#SBATCH --job-name=cybercti-s5-diag3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 diagnostic, third iteration: does vLLM (.venv-vllm, vLLM 0.32, transformers 5.25.1) agree with
# the Halo image's transformers on the untrained model's loss?
#   1. In the Halo image: dump token IDs (plain passages, ATT&CK docs 0 to 3 with and without <bos>,
#      sft_50 row 0 with labels, Stage 4 rows 0 to 7) to outputs/stage5/diag/vllm_inputs.jsonl.
#   2. In .venv-vllm: prompt_logprobs on the same IDs (scripts/stage5_vllm_loss.py).
# Compare with outputs/stage5/diag/ref_loss_table.jsonl from job 1853492.
# Usage: sbatch scripts/slurm/stage5_diag3.sbatch
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_halo_env.sh
DIAG=$REPO/outputs/stage5/diag
VLLM_PY=$PROJECT_DIR/workspace/CyberCTI/.venv-vllm/bin/python
cleanup() { rm -rf "$JOBCACHE"; }
trap cleanup EXIT
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"

halo_exec python -c '
import json, sys
sys.path.insert(0, sys.argv[5] + "/scripts")
from stage5_ref_loss import PLAIN, load_rows
from transformers import AutoTokenizer
model, text_bake, sft_bake, s4, _, out = sys.argv[1:7]
tok = AutoTokenizer.from_pretrained(model)
bos = tok.bos_token_id
rows = []
for i, p in enumerate(PLAIN):
    ids = tok(p, add_special_tokens=False)["input_ids"]
    rows += [{"group": "plain", "name": f"passage{i}", "ids": ids}, {"group": "plain+bos", "name": f"passage{i}", "ids": [bos] + ids}]
for i, r in enumerate(load_rows(text_bake)[:4]):
    ids = list(r["input_ids"])
    rows += [{"group": "attck", "name": f"doc{i}", "ids": ids}, {"group": "attck+bos", "name": f"doc{i}", "ids": [bos] + ids}]
r = load_rows(sft_bake)[0]
rows.append({"group": "sft", "name": "row0", "ids": list(r["input_ids"]), "labels": list(r["labels"])})
for i, line in zip(range(8), open(s4, encoding="utf-8")):
    rows.append({"group": "stage4_r1", "name": f"row{i}", "ids": tok(json.loads(line)["text"], add_special_tokens=False)["input_ids"][:8192]})
with open(out, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("dumped", len(rows))
' "$MODEL" "$DIAG/baked_text_unpacked" "$SMOKE/baked_sft50" "$DIAG/s4_sample64_r1.jsonl" "$REPO" "$DIAG/vllm_inputs.jsonl" || exit 1

export HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="$JOBCACHE/vllm" XDG_CACHE_HOME="$JOBCACHE"
"$VLLM_PY" "$REPO/scripts/stage5_vllm_loss.py" --model "$MODEL" --inputs "$DIAG/vllm_inputs.jsonl" \
    --out "$DIAG/vllm_loss_tokens.jsonl" 2>&1 | grep -v -iE "warn|INFO" | tail -n 60
echo "[vllm] exit=${PIPESTATUS[0]}"
echo "done"
