#!/bin/bash
#SBATCH --job-name=rel-upload-datasets
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Private staging upload of RISTA-Datasets and RISTA-Benchmark under RISys-Lab.
set -euo pipefail

REPO=$PROJECT_DIR/workspace/CyberCTI
cd "$REPO"
mkdir -p slurm_logs
export XDG_CACHE_HOME="$REPO/.cache"
export HF_HOME="$REPO/.cache/huggingface"
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"

HF="$REPO/.venv/bin/hf"
STAGE="$REPO/outputs/release"
ORG=RISys-Lab
DATASETS=${DATASETS:-"RISTA-Datasets RISTA-Benchmark"}

for d in $DATASETS; do
    dir="$STAGE/$d"
    [ -f "$dir/README.md" ] && [ -f "$dir/LICENSE.md" ] && [ -d "$dir/data" ] || {
        echo "ERROR: staging folder incomplete: $dir" >&2
        exit 1
    }
    echo "== $d start $(date -Is) size=$(du -sb "$dir" | cut -f1)"
    "$HF" repos create "$ORG/$d" --repo-type dataset --private --exist-ok
    t0=$(date +%s)
    "$HF" upload "$ORG/$d" "$dir" . --repo-type dataset --commit-message "Release $d"
    echo "== $d done $(date -Is) seconds=$(( $(date +%s) - t0 ))"
done
