#!/bin/bash
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
trap 'rm -rf "$JOBCACHE"' EXIT
S4C=$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare
export HF_HOME=$PROJECT_DIR/hf_home
halo_exec --nv python "$REPO/scripts/stage5_base_loss_probe.py" --model "$MODEL" --baked rsconv=$S4C/rsconv_data_check/baked --baked v2tok25=$S4C/format_check/baked_v2tok25 --rows 0 1 2 3 4 5 6 7 2>&1 | grep -v -i warn
