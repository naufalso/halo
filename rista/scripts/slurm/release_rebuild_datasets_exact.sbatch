#!/bin/bash
#SBATCH --job-name=rel-rebuild-exact
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail
REPO=$PROJECT_DIR/workspace/CyberCTI
cd "$REPO"
mkdir -p slurm_logs
"$REPO/.venv/bin/python" scripts/release_build_datasets.py build --no-drops --seed 42
"$REPO/.venv/bin/python" scripts/release_build_datasets.py scan --seed 42
