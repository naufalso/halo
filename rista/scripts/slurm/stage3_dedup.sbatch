#!/bin/bash
#SBATCH --job-name=cybercti-s3-dedup
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 3 W4 deduplication and contamination report (CPU only).
# Checks train and dev items against all benchmark and test items, plus
# within-train exact duplicates.
#
# Every file given under data/processed/benchmarks/ must match the sha256 of its
# data/manifests/datasets.yaml entry (same local_path); the job stops otherwise.
#
# Usage (from the repository root):
#   sbatch scripts/slurm/stage3_dedup.sbatch
#   OUT_DIR=data/processed/dedup_report WRITE_CLEAN=1 sbatch scripts/slurm/stage3_dedup.sbatch

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
if [ ! -f "$ROOT/pyproject.toml" ] || [ ! -d "$ROOT/src/cybercti" ]; then
    echo "SLURM_SUBMIT_DIR=$ROOT is not the repository root" >&2
    exit 1
fi
VENV_PY="${VENV_PY:-$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python}"
OUT_DIR="${OUT_DIR:-$ROOT/data/processed/dedup}"
THRESHOLD_JACCARD="${THRESHOLD_JACCARD:-0.8}"
NGRAM="${NGRAM:-13}"
NUM_PERM="${NUM_PERM:-128}"
WORKERS="${WORKERS:-8}"
SEED="${SEED:-42}"
WRITE_CLEAN="${WRITE_CLEAN:-0}"

cd "$ROOT"
mkdir -p slurm_logs "$OUT_DIR"

export PYTHONPATH="$ROOT/src"
export XDG_CACHE_HOME="$ROOT/.cache"
export CYBERCTI_RAW_DIR="${CYBERCTI_RAW_DIR:-$ROOT/data/raw}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "host=$(hostname) start=$(date -u +%FT%TZ) root=$ROOT out_dir=$OUT_DIR"

if [ -n "${TRAIN_INPUTS:-}" ]; then
    # shellcheck disable=SC2206
    TRAIN_ARGS=($TRAIN_INPUTS)
else
    TRAIN_ARGS=(data/processed/tasks/*_train.jsonl data/processed/tasks/*_dev.jsonl)
fi

if [ -n "${AGAINST_INPUTS:-}" ]; then
    # shellcheck disable=SC2206
    AGAINST_ARGS=($AGAINST_INPUTS)
else
    AGAINST_ARGS=(data/processed/benchmarks/*.jsonl data/processed/tasks/*_test.jsonl)
fi

BENCH_FILES=()
for f in "${AGAINST_ARGS[@]}"; do
    case "$f" in
    data/processed/benchmarks/* | "$ROOT"/data/processed/benchmarks/*) BENCH_FILES+=("$f") ;;
    esac
done
if [ "${#BENCH_FILES[@]}" -gt 0 ]; then
    "$VENV_PY" -c 'import sys; from pathlib import Path; from cybercti.data.dedup import verify_manifest_sha256 as v; v([Path(p) for p in sys.argv[2:]], Path(sys.argv[1]), require_all_under="data/processed/benchmarks/"); print(f"{len(sys.argv) - 2} benchmark files match {sys.argv[1]}")' \
        data/manifests/datasets.yaml "${BENCH_FILES[@]}"
fi

EXTRA_FLAGS=()
if [ "$WRITE_CLEAN" = "1" ]; then
    EXTRA_FLAGS+=(--write-clean)
fi

"$VENV_PY" -m cybercti.data.dedup \
    --train "${TRAIN_ARGS[@]}" \
    --against "${AGAINST_ARGS[@]}" \
    --out-dir "$OUT_DIR" \
    --threshold-jaccard "$THRESHOLD_JACCARD" \
    --ngram "$NGRAM" \
    --num-perm "$NUM_PERM" \
    --workers "$WORKERS" \
    --seed "$SEED" \
    "${EXTRA_FLAGS[@]}" \
    "$@"

echo "done end=$(date -u +%FT%TZ)"
