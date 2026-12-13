#!/bin/bash
#SBATCH --job-name=cybercti-s3-cisa
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 3 W6: Fetch and parse CISA cybersecurity advisories using Firecrawl and Tavily.
# Usage: sbatch scripts/slurm/stage3_fetch_cisa.sbatch --mode dry-run --seed 42
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p slurm_logs $PROJECT_DIR/workspace/CyberCTI-stage3/data/raw/sources/cisa_advisories

export PYTHONPATH="$PWD/src"
export XDG_CACHE_HOME="$PWD/.cache"
export CYBERCTI_RAW_DIR=$PROJECT_DIR/workspace/CyberCTI-stage3/data/raw

set -a
source $PROJECT_DIR/workspace/CyberCTI/.env >/dev/null 2>&1
set +a

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} start=$(date -u +%FT%TZ)"
$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python scripts/fetch_cisa_advisories.py "$@"
echo "end=$(date -u +%FT%TZ)"
