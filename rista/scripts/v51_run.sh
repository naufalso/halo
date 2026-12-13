#!/bin/bash
# Runs a v5.1 rewrite step on a compute node: sources the repository .env (keys stay in the
# environment, never printed), then runs the v51-teacher worktree script with the main .venv Python.
# Usage (from srun or sbatch): scripts/v51_run.sh <api|rewrite|tokens> <args...>
#   api      -> scripts/v5_teacher_api.py --config configs/v51_teacher.yaml <args>
#   rewrite  -> scripts/v51_rewrite.py <args>
#   tokens   -> scripts/v51_rewrite.py tokens <args> with .venv-vllm (Gemma tokenizer)
set -euo pipefail
MAIN=$PROJECT_DIR/workspace/CyberCTI
WT=$PROJECT_DIR/workspace/CyberCTI-v51-teacher
cd "$MAIN"
set +u
source .env >/dev/null 2>&1
set -u
export XDG_CACHE_HOME=$MAIN/.cache UV_CACHE_DIR=$MAIN/.cache/uv HF_HOME=$MAIN/.cache/huggingface
cd "$WT"
what=$1; shift
case "$what" in
  api) exec "$MAIN/.venv/bin/python" "$WT/scripts/v5_teacher_api.py" --config "$WT/configs/v51_teacher.yaml" "$@" ;;
  rewrite) exec "$MAIN/.venv/bin/python" "$WT/scripts/v51_rewrite.py" "$@" ;;
  tokens) exec "$MAIN/.venv-vllm/bin/python" "$WT/scripts/v51_rewrite.py" tokens "$@" ;;
  *) echo "unknown step $what" >&2; exit 2 ;;
esac
