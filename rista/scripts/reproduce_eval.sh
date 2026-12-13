#!/bin/bash
# Reproduce the RISTA evaluation on one GPU node: the public suite (20 external benchmarks plus the SigmaHQ
# test files t10 and t11) and the CTI-19 benchmark, sampling seeds 42, 43 and 44, then the headline tables.
# It chains the tools the reported numbers came from: vLLM 0.32.0 serving, `python -m cybercti.eval` for
# generation and scoring, and scripts/stage5_final_full.py for the public 3-seed table. See docs/reproduce.md.
#
# Usage (from anywhere; paths default to this checkout):
#   scripts/reproduce_eval.sh [--dry-run] eval  <name> <model> [revision]
#   scripts/reproduce_eval.sh [--dry-run] table <name> [<name> ...]
#   scripts/reproduce_eval.sh --help
#
#   eval   serves <model> (a Hugging Face repo id or a local checkpoint folder; the word `base` means
#          google/gemma-4-26B-A4B-it at the pinned revision) and writes
#          $OUT/<name>/final/   public suite, predictions_seed<N>.jsonl, summary.md, summary.json
#          $OUT/<name>/cti19/   the 17 CTI-19 tasks other than t10 and t11 (those two are in final/)
#   table  writes $OUT/tables/public_3seed.md (stage5_final_full.py; every run is compared with `base`,
#          so evaluate the base model under the name `base` first) and $OUT/tables/cti19_3seed.md
#          (per-task means over the seeds and the equal-weight CTI-19 mean).
#
# Environment (defaults in brackets):
#   OUT [<repo>/outputs/reproduce]  PY [<repo>/.venv/bin/python]  VLLM [<repo>/.venv-vllm/bin/vllm]
#   SEEDS [42,43,44]  PARTS [public,cti19]  PORT [8000]  CONCURRENCY [256]  GPU_MEM_UTIL [0.90]
#   BENCH_DIR [<repo>/data/processed/benchmarks]  (public suite JSONL, built by scripts/build_*_benchmarks.py)
#   CTI19_DIR [<repo>/data/processed/benchmark_v2_20261212/tasks]  (CTI-19 task JSONL: t01_test.jsonl ...)
#   CATALOG_DIR [<repo>/data/raw/catalogs]  (ATT&CK, CWE, CAPEC, CVSS 4.0 tables; scripts/download_catalogs.py)
#   TOKENIZER [google/gemma-4-26B-A4B-it]  TOKENIZER_REV [4d7ae4984b7db7de8f8457170b3f1a419ee76d52]
#     The reported runs served every checkpoint with the base model's tokenizer and chat template, thinking
#     on. Set TOKENIZER=none to use the tokenizer and template stored with <model> (the released models
#     carry a template that renders the same prompts when thinking is on).
# --dry-run prints every command and checks the inputs without starting a server or Python.
# Sampling: temperature 1.0, top_p 0.95, top_k 64, 16,384 new tokens, thinking on, max model length 32,768,
# vLLM server seed 0. One sample per item and seed.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=${OUT:-$REPO/outputs/reproduce}
PY=${PY:-$REPO/.venv/bin/python}
VLLM=${VLLM:-$REPO/.venv-vllm/bin/vllm}
SEEDS=${SEEDS:-42,43,44}
PARTS=${PARTS:-public,cti19}
PORT=${PORT:-8000}
CONCURRENCY=${CONCURRENCY:-256}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
BENCH_DIR=${BENCH_DIR:-$REPO/data/processed/benchmarks}
CTI19_DIR=${CTI19_DIR:-$REPO/data/processed/benchmark_v2_20261212/tasks}
CATALOG_DIR=${CATALOG_DIR:-$REPO/data/raw/catalogs}
BASE_ID=google/gemma-4-26B-A4B-it
BASE_REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
TOKENIZER=${TOKENIZER:-$BASE_ID}
TOKENIZER_REV=${TOKENIZER_REV:-$BASE_REV}
MAX_TOKENS=16384
MAX_MODEL_LEN=32768
SERVER_SEED=0
TEMP=1.0
EXTRA_BODY='{"top_k": 64, "top_p": 0.95}'

# Public suite, in the order of the reported runs: MINERVA Table 1 set, CTIBench and AthenaBench TAA,
# general and safety, SigmaHQ test files.
PUBLIC=(athenabench_ckt cybermetric_500 athenabench_rcm athenabench_vsp athenabench_ate athenabench_rms
        aptner_ner annoctr_ner azerg_ner ctibench_mcq ctibench_rcm ctibench_vsp ctibench_ate ctibench_taa
        athenabench_taa ifeval mmlu_pro math500 bfcl refusal_set sigmahq_t10_test sigmahq_t11_test)
CTI17=(t01 t02 t03 t04 t05 t06 t07 t08 t09 t12 t13 t14 t15 t16 t17 t18 t19)
CTI19=(t01 t02 t03 t04 t05 t06 t07 t08 t09 t10 t11 t12 t13 t14 t15 t16 t17 t18 t19)

DRY_RUN=0
usage() { sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
run() {  # print, then run unless --dry-run
    printf '+'; printf ' %q' "$@"; printf '\n'
    [ "$DRY_RUN" = 1 ] || "$@"
}
need() {  # need <file>: a missing input is an error, or a warning under --dry-run
    [ -e "$1" ] && return 0
    if [ "$DRY_RUN" = 1 ]; then echo "WARNING: missing $1" >&2; else echo "ERROR: missing $1" >&2; exit 1; fi
}
has_part() { case ",$PARTS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }
join() { local IFS=,; echo "$*"; }

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) DRY_RUN=1; shift ;;
        *) break ;;
    esac
done
CMD=${1:-}; [ -n "$CMD" ] || { usage; exit 1; }; shift

export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"
export OPENAI_API_KEY=local  # the local vLLM server takes any key
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0

cmd_eval() {
    local name=${1:?eval needs <name> <model> [revision]} model=${2:?eval needs <name> <model> [revision]}
    local rev=${3:-}
    if [ "$model" = base ]; then model=$BASE_ID; rev=$BASE_REV; fi
    local dir="$OUT/$name"
    if [ -e "$dir/final" ] || [ -e "$dir/cti19" ]; then
        echo "ERROR: $dir already holds a run; pick a new name" >&2; exit 1
    fi
    need "$PY"; need "$VLLM"; need "$CATALOG_DIR"
    local pub=() cti=() b
    for b in "${PUBLIC[@]}"; do need "$BENCH_DIR/$b.jsonl"; pub+=("$BENCH_DIR/$b.jsonl"); done
    for b in "${CTI17[@]}"; do need "$CTI19_DIR/${b}_test.jsonl"; cti+=("$CTI19_DIR/${b}_test.jsonl"); done
    [ "$DRY_RUN" = 1 ] || mkdir -p "$dir"

    local serve=("$VLLM" serve "$model" --served-model-name ckpt --port "$PORT"
                 --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL"
                 --max-num-seqs "$CONCURRENCY" --seed "$SERVER_SEED"
                 --reasoning-parser gemma4 --language-model-only
                 --default-chat-template-kwargs '{"enable_thinking": true}')
    [ -n "$rev" ] && serve+=(--revision "$rev")
    [ "$TOKENIZER" != none ] && serve+=(--tokenizer "$TOKENIZER" --tokenizer-revision "$TOKENIZER_REV")
    local vpid="" log="$dir/vllm.log"
    if [ "$DRY_RUN" = 1 ]; then
        printf '+'; printf ' %q' "${serve[@]}"; printf ' > %q 2>&1 &\n' "$log"
    else
        setsid "${serve[@]}" > "$log" 2>&1 &
        vpid=$!
        trap 'kill -TERM -- "-'"$vpid"'" 2>/dev/null || true' EXIT
        local i
        for i in $(seq 1 360); do
            curl -sf "http://localhost:$PORT/v1/models" >/dev/null && break
            kill -0 "$vpid" 2>/dev/null || { echo "ERROR: vLLM exited; see $log" >&2; exit 1; }
            [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready after 30 min; see $log" >&2; exit 1; }
            sleep 5
        done
        echo "server ready: $model"
    fi

    local rc=0
    score() {  # score <part dir> <benchmark list>; cybercti.eval exits 3 on API or scorer errors: keep going
        run "$PY" -m cybercti.eval --benchmark "$2" --catalog-dir "$CATALOG_DIR" --model ckpt \
            --base-url "http://localhost:$PORT/v1" --api-key-env OPENAI_API_KEY --seeds "$SEEDS" \
            --temperature "$TEMP" --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
            --reasoning-parser gemma4 --extra-body "$EXTRA_BODY" --output-dir "$1" || rc=$?
    }
    has_part public && score "$dir/final" "$(join "${pub[@]}")"
    has_part cti19 && score "$dir/cti19" "$(join "${cti[@]}")"
    if [ "$DRY_RUN" != 1 ]; then
        printf '{"model": "%s", "revision": "%s", "tokenizer": "%s", "tokenizer_revision": "%s", "seeds": "%s", "parts": "%s", "exit": %d}\n' \
            "$model" "$rev" "$TOKENIZER" "$TOKENIZER_REV" "$SEEDS" "$PARTS" "$rc" > "$dir/reproduce_meta.json"
    fi
    echo "eval $name finished with exit $rc"
    return $rc
}

task_scores() {  # task_scores <summary.md>: "<task> <score in points>" from the first results table
    awk -F'|' '/^\| Task \| Correct\/Total/ {t=1; next} t && !/^\|/ {exit}
               t && $2 !~ /---/ {gsub(/ /, "", $2); split($8, a, " "); printf "%s %.2f\n", $2, a[1] * 100}' "$1"
}

cmd_table() {
    [ $# -ge 1 ] || { echo "ERROR: table needs at least one run name" >&2; exit 1; }
    local names=("$@") n runs=() tdir="$OUT/tables"
    [ -d "$OUT/base/final" ] || need "$OUT/base/final"
    runs+=("base=$OUT/base")
    for n in "${names[@]}"; do [ "$n" = base ] || runs+=("$n=$OUT/$n"); need "$OUT/$n/final"; done
    [ "$DRY_RUN" = 1 ] || mkdir -p "$tdir" "$OUT/.no_overlap_lists"
    # --only-overlap with an empty folder: the "Overlap removed" section then equals "All items" (the
    # reported tables also drop items on the training-overlap lists, which are not shipped).
    run "$PY" "$REPO/scripts/stage5_final_full.py" --runs "${runs[@]}" --vs base \
        --only-overlap "$OUT/.no_overlap_lists" --out "$tdir/public_3seed.md"

    local md="$tdir/cti19_3seed.md" t s line f
    declare -A S
    local cols=(base) ; for n in "${names[@]}"; do [ "$n" = base ] || cols+=("$n"); done
    for n in "${cols[@]}"; do
        for f in "$OUT/$n/final/summary.md" "$OUT/$n/cti19/summary.md"; do
            need "$f"
            [ -f "$f" ] || continue
            while read -r t s; do S["$n:$t"]=$s; done < <(task_scores "$f")
        done
    done
    if [ "$DRY_RUN" = 1 ]; then echo "+ (table) CTI-19 means from final/summary.md and cti19/summary.md -> $md"; return 0; fi
    {
        echo "# CTI-19, sampling seeds $SEEDS"
        echo
        echo "Points (our scorer's mean per item x 100, averaged over the seeds). CTI-19 is the equal-weight mean of"
        echo "the 19 task means; t10 and t11 come from the public run (final/), the other 17 tasks from cti19/."
        echo
        line="| task |"; for n in "${cols[@]}"; do line+=" $n |"; done; echo "$line"
        line="| --- |"; for n in "${cols[@]}"; do line+=" ---: |"; done; echo "$line"
        for t in "${CTI19[@]}"; do
            line="| $t |"; for n in "${cols[@]}"; do line+=" ${S[$n:$t]:-n/a} |"; done; echo "$line"
        done
        line="| **CTI-19** |"
        for n in "${cols[@]}"; do
            local sum=0 k=0 v
            for t in "${CTI19[@]}"; do v=${S[$n:$t]:-}; [ -n "$v" ] && { sum=$(awk -v a="$sum" -v b="$v" 'BEGIN{print a+b}'); k=$((k + 1)); }; done
            if [ "$k" -eq 19 ]; then line+=" **$(awk -v a="$sum" 'BEGIN{printf "%.1f", a/19}')** |"; else line+=" n/a ($k of 19) |"; fi
        done
        echo "$line"
    } > "$md"
    echo "wrote $tdir/public_3seed.md and $md"
}

case "$CMD" in
    eval) cmd_eval "$@" ;;
    table) cmd_table "$@" ;;
    *) usage; exit 1 ;;
esac
