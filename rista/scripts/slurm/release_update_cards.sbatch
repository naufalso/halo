#!/bin/bash
#SBATCH --job-name=rel-update-cards
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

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

for m in RISTA-Gemma-4-26B-A4B RISTA-Gemma-4-26B-A4B-MT RISTA-Gemma-4-26B-A4B-SFT1 RISTA-Gemma-4-26B-A4B-SFT2; do
    echo "== $m"
    "$HF" upload "$ORG/$m" "$STAGE/$m/README.md" README.md --repo-type model --commit-message "Update card with public links and datasets metadata"
done

for d in RISTA-Datasets RISTA-Benchmark; do
    echo "== $d"
    "$HF" upload "$ORG/$d" "$STAGE/$d/README.md" README.md --repo-type dataset --commit-message "Update card with public links and datasets metadata"
done
