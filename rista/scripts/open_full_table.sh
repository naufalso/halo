#!/bin/bash
# Full-set table of the open models (every item of the 20 external benchmarks, seed 42), strict and
# lenient, in the format of scripts/stage5_final_full.py, with Gemma base, MT-v1 + SFT-v2 (R9) and DART-CTI
# (Gemma SFT on DART-CTI) as reference columns.
# Strict: scripts/stage5_final_full.py (differences are paired by item against MT-v1 + SFT-v2, 2 SE).
# Lenient: scripts/stage5_lenient_rescore.py --reasoning (one fixed fallback for every model).
# New runs (outputs/coordinator/open_full/runs) without job.json exit 0 are left out and listed in the header.
# Run on a CPU node, never on the login node:
#   srun -p prod -A "$SLURM_ACCOUNT" -c 4 --mem 48G -t 60 bash scripts/open_full_table.sh
set -euo pipefail
REPO=$PROJECT_DIR/workspace/CyberCTI
cd "$REPO"
export PYTHONPATH=$REPO/src CYBERCTI_TASKS_CONFIG=$REPO/configs/tasks.yaml
V=$REPO/.venv/bin/python
E=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval
OLD=$PROJECT_DIR/workspace/CyberCTI-s5-eval/outputs/stage5/open_models/runs   # Dec 6 to 7 full runs (read only)
NEW=$REPO/outputs/coordinator/open_full/runs                                     # Dec 12 full runs
OUT=$REPO/outputs/coordinator/open_full
mkdir -p "$OUT"

# NAME=DIR. Names are the report aliases; DIR holds final/predictions_seed42.jsonl.
CAND=(
  "Gemma-base=$E/final_base" "MT-v1+SFT-v2=$E/final_r9" "DART-CTI=$E/final_r2_dart"
  "Qwen3.5-9B=$OLD/full_qwen35_9b" "Qwen3.8-27B=$OLD/full_qwen38_27b"
  "Nemotron-3.5-Lightning-30B-A3B=$OLD/full_nemotron35_lightning" "Muse-Glimmer-30B=$OLD/full_muse_glimmer30b"
  "Qwen3-8B-think=$NEW/full_qwen3_8b_think" "Qwen3-8B-nothink=$NEW/full_qwen3_8b_nothink"
  "Llama-3.1-8B-Instruct=$NEW/full_llama31_8b"
  "RedSage-Qwen3-8B-Ins=$OLD/full_redsage8b" "Foundation-Sec-8B-Instruct=$OLD/full_foundationsec8b"
  "Foundation-Sec-1.1-8B-Instruct=$NEW/full_foundationsec11" "Foundation-Sec-8B-Reasoning=$NEW/full_foundationsec8b_reasoning"
  "Llama-Primus-Merged=$NEW/full_primus_merged" "Llama-Primus-Reasoning=$NEW/full_primus_reasoning"
  "MiST-8B=$OLD/full_mist8b" "MiST-30B-A3B=$OLD/full_mist30b"
  "gpt-oss-120b=$NEW/full_gptoss120b" "DeepSeek-V4.1-Flash=$NEW/full_dsv41flash"
  "Nemotron-3.5-Super-120B-A12B=$NEW/full_nemotron35super" "GLM-5.3-Flash=$NEW/full_glm53flash"
)
RUNS=(); LEN=(); MISSING=()
for c in "${CAND[@]}"; do
    d=${c#*=}
    # New runs must have finished with exit 0. The older runs were checked on Dec 12 (20,182 rows, no API
    # errors); full_qwen38_27b keeps its first job.json (exit 3) but holds the merged retry rows.
    if [ -f "$d/final/predictions_seed42.jsonl" ] && { [ "${d#$NEW}" = "$d" ] || grep -qs '"exit": 0' "$d/job.json"; }; then
        RUNS+=("$c"); LEN+=(--run "$c")
    else
        MISSING+=("${c%%=*}")
    fi
done
echo "runs: ${#RUNS[@]}; missing: ${MISSING[*]:-none}"

"$V" scripts/stage5_final_full.py --runs "${RUNS[@]}" --vs MT-v1+SFT-v2 --out "$OUT/strict.md"
"$V" scripts/stage5_lenient_rescore.py "${LEN[@]}" --part final --reasoning \
    --catalog-dir "$REPO/data/raw/catalogs" --tasks "$REPO/configs/tasks.yaml" \
    --out "$OUT/lenient" --table-md "$OUT/lenient.md"

{
    echo "# Open models on the full sets"
    echo
    echo "Every item of the 20 external benchmarks (17,791 CTI and 2,391 general items; MMLU-Pro is the 500-item"
    echo "sample of PARTS=final), sampling seed 42, one reply per item, each model at its selection-sample serving and"
    echo "vendor sampling (scripts/slurm/stage5_eval_open_model.sbatch registry). Gemma-base, MT-v1+SFT-v2 (run R9) and"
    echo "DART-CTI (Gemma SFT on DART-CTI) are our full-set runs, thinking on (docs/model_aliases.md)."
    echo "Built $(date '+%Y-%m-%d %H:%M') at commit $(git rev-parse --short HEAD) by scripts/open_full_table.sh."
    echo "Runs: $(printf '%s\n' "${RUNS[@]}" | sed 's/=/: /' | paste -sd ';' | sed 's/;/; /g')."
    echo "Not yet available: ${MISSING[*]:-none}."
    echo "Qwen3.8-27B: 521 first-run timeouts rerun at a 3,600 s timeout and merged by item id."
    echo "The Sigma rows (t10, t11, our test-only tasks) are left out: only our models ran them; strict.md keeps them."
    echo
    echo "## Strict (scripts/stage5_final_full.py, differences against MT-v1+SFT-v2 = R9)"
    echo
    tail -n +4 "$OUT/strict.md" | sed 's/^## /### /' | grep -v -E '^\| (t10|t11) \||Sigma test'
    echo
    echo "## Lenient (scripts/stage5_lenient_rescore.py --reasoning)"
    echo
    tail -n +2 "$OUT/lenient.md" | sed 's/^## /### /'
} > "$OUT/open_full.md"
echo "wrote $OUT/open_full.md"
