#!/bin/bash
#SBATCH --job-name=cybercti-s4-teacher
#SBATCH --partition=prod
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#
# Stage 4 worker W: steps of scripts/stage4_teacher.py, run in order and separated by ';'.
# A step that starts with "tokens" runs scripts/stage4_teacher_tokens.py (transformers, .venv-vllm).
# A step that starts with "hint " runs scripts/stage4_hint_pilot.py (decoy-control pilot).
# A step that starts with "th " runs scripts/stage4_teacher_hint.py (hinted teacher run).
# A step that starts with "bt " runs scripts/scaleup_teacher_baseten.py (Baseten teacher runs).
# API keys come from the main checkout's .env, sourced silently and never printed.
#
#   STEPS="select;measure;tokens --pilot" sbatch scripts/slurm/stage4_teacher.sbatch
#   STEPS="run --batch b01 --provider nebius --model flash --slot 0 --limit 20" sbatch ...
set -euo pipefail
export GIT_OPTIONAL_LOCKS=0

REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PROJECT_DIR/workspace/CyberCTI}}
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
PY="$MAIN_REPO/.venv/bin/python"
PY_TOK="$MAIN_REPO/.venv-vllm/bin/python"
: "${STEPS:?set STEPS}"

cd "$REPO"
mkdir -p slurm_logs
set +u +x
set -a
# shellcheck disable=SC1091
source "$MAIN_REPO/.env" >/dev/null 2>&1
set +a
set -u
export PYTHONPATH="$REPO/src"
export CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml"

echo "job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) steps=$STEPS"
IFS=';' read -ra STEP_LIST <<< "$STEPS"
for step in "${STEP_LIST[@]}"; do
    step="${step#"${step%%[![:space:]]*}"}"
    echo "== $(date +%H:%M:%S) $step"
    # shellcheck disable=SC2086
    if [[ "$step" == tokens* ]]; then
        HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
            "$PY_TOK" scripts/stage4_teacher_tokens.py ${step#tokens}
    elif [[ "$step" == "bt "* ]]; then
        # Scale-up Baseten teacher steps (scripts/scaleup_teacher_baseten.py pools|prepare|...).
        "$PY" scripts/scaleup_teacher_baseten.py ${step#bt }
    elif [[ "$step" == "th "* ]]; then
        "$PY" scripts/stage4_teacher_hint.py ${step#th }
    elif [[ "$step" == "hint "* ]]; then
        # Decoy-control pilot (scripts/stage4_hint_pilot.py prepare|analyze ...).
        "$PY" scripts/stage4_hint_pilot.py ${step#hint }
    else
        "$PY" scripts/stage4_teacher.py $step
    fi
done
echo "== $(date +%H:%M:%S) done"
