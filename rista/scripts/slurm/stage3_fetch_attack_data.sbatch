#!/bin/bash
#SBATCH --job-name=cybercti-s3-attack-data
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 3, t19: splunk/attack_data LFS pointers and logs (CPU only, git and Python stdlib).
# Usage, from the repository root:
#   sbatch scripts/slurm/stage3_fetch_attack_data.sbatch pointers <paths.json>
#   sbatch scripts/slurm/stage3_fetch_attack_data.sbatch download [<only.json>]
# Writes $CYBERCTI_RAW_DIR/sources/splunk_attack_data/logs/{pointers.json,DOWNLOAD.json,datasets/...}.
# The download step needs explicit approval (new data); see docs/stages/03_data_and_generators.md.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH=$PWD/src XDG_CACHE_HOME=$PWD/.cache
RAW=${CYBERCTI_RAW_DIR:-$PROJECT_DIR/workspace/CyberCTI-stage3/data/raw}
REPO=$RAW/sources/splunk_attack_data/repo
OUT=$RAW/sources/splunk_attack_data/logs
PY=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
echo "host=$(hostname) step=$1 start=$(date -u +%FT%TZ)"
case "$1" in
pointers)
    $PY scripts/fetch_attack_data_logs.py pointers --repo "$REPO" --paths "$2" --out-dir "$OUT"
    ;;
download)
    extra=()
    [ -n "${2:-}" ] && extra=(--only "$2")
    $PY scripts/fetch_attack_data_logs.py download --repo "$REPO" --out-dir "$OUT" "${extra[@]}"
    du -sh "$OUT"
    ;;
*)
    echo "unknown step $1" >&2; exit 2
    ;;
esac
echo "end=$(date -u +%FT%TZ)"
