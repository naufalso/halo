#!/bin/bash
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
export HF_HOME=$PROJECT_DIR/hf_home
halo_exec --nv python "$REPO/scripts/stage5_base_loss_variants.py" --model "$MODEL" --baked $PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/rsconv_data_check/baked --rows 0 1 2 3 4 5 6 7 2>&1 | grep -v -i "warn\|Loading weights"
