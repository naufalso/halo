#!/bin/bash
#SBATCH --job-name=cybercti-s3-freeze
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 3 freeze at one cutoff, in two phases with a commit between them.
#
# Phase A: build every task with the ATT&CK sentence blocklist off, dedup, remove
#   items that share their subject CVE or a whole sentence with a test item
#   (scripts/stage3_core_overlap.py), and write configs/attack_procedure_blocklist.json
#   for this cutoff (from the t12-t14 removals of both steps).
#   This changes a tracked file: review and commit it before phase B.
# Phase B: at that clean commit, build every task again (t15 and t18 now skip the
#   blocklisted sentences), dedup with clean output, run the core-overlap step, then
#   remove train/dev items whose gold answer shares a 13-gram with SigmaHQ
#   (scripts/stage3_answer_overlap.py). Each step updates contamination_report.*.
#
# Every task is built and every *_test.jsonl is a dedup target, so TASKS cannot be
# overridden. Before anything runs, every data/processed/benchmarks/*.jsonl must match
# the sha256 of its data/manifests/datasets.yaml entry. Each phase writes to a fresh
# directory, so no split file from another cutoff can enter dedup or the freeze. Run
# one cutoff at a time (the blocklist is one file). Submit from the repository root.
#
# Usage:
#   PHASE=A CUTOFF=2025-07-01 sbatch scripts/slurm/stage3_freeze.sbatch
#   git add configs/attack_procedure_blocklist.json && git commit ...
#   PHASE=B CUTOFF=2025-07-01 sbatch scripts/slurm/stage3_freeze.sbatch
# Output: data/processed/stage3/<cutoff>/{pass1,tasks,dedup}; the frozen train/dev
#   files are tasks/*_{train,dev}.clean.jsonl, test files are tasks/*_test.jsonl.
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
if [ ! -f "$ROOT/pyproject.toml" ] || [ ! -d "$ROOT/src/cybercti" ]; then
    echo "SLURM_SUBMIT_DIR=$ROOT is not the repository root" >&2
    exit 1
fi
cd "$ROOT"
mkdir -p slurm_logs

: "${PHASE:?set PHASE=A or PHASE=B}"
: "${CUTOFF:?set CUTOFF=YYYY-MM-DD}"
if [ -n "${TASKS:-}" ]; then
    echo "TASKS=$TASKS: the freeze builds every task and dedups against every test split" >&2
    exit 1
fi
ALL_TASKS=(t01 t02 t03 t04 t05 t06 t07 t08 t09 t12 t13 t14 t15 t16 t17 t18 t19)
TASKS=$(IFS=,; echo "${ALL_TASKS[*]}")
BASE=data/processed/stage3/$CUTOFF
PY=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python

export PYTHONPATH="$ROOT/src" XDG_CACHE_HOME="$ROOT/.cache" CYBERCTI_RAW_DIR="$ROOT/data/raw"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host=$(hostname) commit=$(git rev-parse --short HEAD) phase=$PHASE cutoff=$CUTOFF start=$(date -u +%FT%TZ)"

# Every benchmark file must be the one registered in datasets.yaml (sha256 of the
# entry whose local_path matches); stop on a mismatch or a file without an entry.
"$PY" -c 'import sys; from pathlib import Path; from cybercti.data.dedup import verify_manifest_sha256 as v; v([Path(p) for p in sys.argv[2:]], Path(sys.argv[1]), require_all_under="data/processed/benchmarks/"); print(f"{len(sys.argv) - 2} benchmark files match {sys.argv[1]}")' \
    data/manifests/datasets.yaml data/processed/benchmarks/*.jsonl

check_splits() {  # check_splits <tasks dir>: every task has train, dev and test files
    local t s
    for t in "${ALL_TASKS[@]}"; do
        for s in train dev test; do
            if [ ! -s "$1/${t}_${s}.jsonl" ]; then
                echo "missing or empty $1/${t}_${s}.jsonl" >&2
                exit 1
            fi
        done
    done
}

dedup() {  # dedup <tasks dir> <out dir>: dedup with clean output, then the core-overlap step
    local tasks=$1 out=$2
    check_splits "$tasks"
    "$PY" -m cybercti.data.dedup \
        --train "$tasks"/*_train.jsonl "$tasks"/*_dev.jsonl \
        --against data/processed/benchmarks/*.jsonl "$tasks"/*_test.jsonl \
        --out-dir "$out" --workers 8 --seed 42 --write-clean
    "$PY" scripts/stage3_core_overlap.py --dedup-dir "$out" --seed 42 \
        --train "$tasks"/*_train.jsonl "$tasks"/*_dev.jsonl \
        --against data/processed/benchmarks/*.jsonl "$tasks"/*_test.jsonl
}

case "$PHASE" in
A)
    if [ -e "$BASE/pass1" ]; then echo "$BASE/pass1 exists; move it away first" >&2; exit 1; fi
    CYBERCTI_PROCEDURE_BLOCKLIST=off "$PY" -m cybercti.data.build \
        --tasks "$TASKS" --cutoff "$CUTOFF" --out-dir "$BASE/pass1/tasks"
    dedup "$BASE/pass1/tasks" "$BASE/pass1/dedup"
    "$PY" scripts/make_attack_blocklist.py \
        --removed "$BASE/pass1/dedup/removed_ids.jsonl" --cutoff "$CUTOFF"
    git status --short configs/
    ;;
B)
    if [ -e "$BASE/tasks" ] || [ -e "$BASE/dedup" ]; then
        echo "$BASE/tasks or $BASE/dedup exists; move it away first" >&2
        exit 1
    fi
    "$PY" -m cybercti.data.build --tasks "$TASKS" --cutoff "$CUTOFF" --out-dir "$BASE/tasks"
    dedup "$BASE/tasks" "$BASE/dedup"
    "$PY" scripts/stage3_answer_overlap.py --dedup-dir "$BASE/dedup" \
        --train "$BASE/tasks/t19_train.jsonl" "$BASE/tasks/t19_dev.jsonl" \
        --against data/processed/benchmarks/sigmahq_t10_test.jsonl \
        data/processed/benchmarks/sigmahq_t11_test.jsonl
    wc -l "$BASE"/tasks/*.jsonl
    ;;
*)
    echo "PHASE must be A or B" >&2
    exit 1
    ;;
esac
echo "done end=$(date -u +%FT%TZ)"
