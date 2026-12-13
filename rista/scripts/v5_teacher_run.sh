#!/bin/bash
# Runs a v5 teacher script on a compute node: sources the repository .env (keys stay in the
# environment, never printed), then runs the worktree script with the main .venv Python.
# Usage (from srun or sbatch): scripts/v5_teacher_run.sh <api|build> <args...>
set -euo pipefail
MAIN=$PROJECT_DIR/workspace/CyberCTI
WT=$PROJECT_DIR/workspace/CyberCTI-v5-teacher
cd "$MAIN"
set +u
source .env >/dev/null 2>&1
set -u
export XDG_CACHE_HOME=$MAIN/.cache HF_HOME=$MAIN/.cache/huggingface
cd "$WT"
what=$1; shift
exec "$MAIN/.venv/bin/python" "$WT/scripts/v5_teacher_${what}.py" "$@"
