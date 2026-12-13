#!/bin/bash
#SBATCH --job-name=rel-upload-models
#SBATCH --partition=prod
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Public release of the four RISTA models (user approved, Dec 13 2026).
# Uploads the bf16 staging folders made by scripts/slurm/release_to_bf16.sbatch.
# Creates each repo public under RISys-Lab, then uploads. Rerun the same command to resume.
#   sbatch scripts/slurm/release_upload_models.sbatch
# MODELS="RISTA-Gemma-4-26B-A4B" sbatch ... uploads only the named ones.
# Uses the cached Hugging Face login; the token is never read or printed here.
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
MODELS=${MODELS:-"RISTA-Gemma-4-26B-A4B RISTA-Gemma-4-26B-A4B-SFT2 RISTA-Gemma-4-26B-A4B-SFT1 RISTA-Gemma-4-26B-A4B-MT"}

for m in $MODELS; do
    dir="$STAGE/$m"
    [ -f "$dir/README.md" ] && [ -f "$dir/model.safetensors.index.json" ] || { echo "ERROR: staging folder incomplete: $dir" >&2; exit 1; }
    echo "== $m start $(date -Is) size=$(du -sb "$dir" | cut -f1)"
    "$HF" repos create "$ORG/$m" --repo-type model --public --exist-ok
    t0=$(date +%s)
    "$HF" upload "$ORG/$m" "$dir" . --repo-type model --commit-message "Release $m"
    echo "== $m done $(date -Is) seconds=$(( $(date +%s) - t0 ))"
done
