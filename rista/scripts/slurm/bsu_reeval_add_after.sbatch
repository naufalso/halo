#!/bin/bash
# Task R: register a Gemma checkpoint once its training job has ended, then queue its generation.
# Submit with --dependency=afterany:<training job>. Env: NAME, CKPT (exact checkpoint folder),
# optional LANE_DEP (GPU job ids, comma separated; the first still queued becomes the GPU job's
# afterany dependency, to keep at most 4 GPU jobs at once) and NICE (default 1000).
# It stops without registering when the checkpoint is incomplete: config.json, trainer_state.json,
# model.safetensors.index.json and every shard the index names must exist.
#SBATCH --partition=prod
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
set -euo pipefail
: "${NAME:?}" "${CKPT:?}"
WT=${WT:-~/orca/workspaces/CyberCTI/bsu2-reeval}
ROOT=$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/reeval
PY=$PROJECT_DIR/workspace/CyberCTI/.venv/bin/python
echo "host=$(hostname) job=${SLURM_JOB_ID:-} name=$NAME ckpt=$CKPT"
for f in config.json trainer_state.json model.safetensors.index.json; do
    [ -f "$CKPT/$f" ] || { echo "incomplete checkpoint: no $f; not registered"; exit 1; }
done
missing=0
for s in $(grep -o '"[^"]*\.safetensors"' "$CKPT/model.safetensors.index.json" | tr -d '"' | sort -u); do
    [ -s "$CKPT/$s" ] || { echo "missing shard $s"; missing=1; }
done
[ "$missing" = 0 ] || { echo "incomplete checkpoint; not registered"; exit 1; }
cd "$WT"
env PYTHONPATH="$WT/src" CYBERCTI_TASKS_CONFIG="$WT/configs/tasks.yaml" \
    "$PY" scripts/bsu_reeval.py --root "$ROOT" register --name "$NAME" --kind gemma_full --checkpoint "$CKPT"
DEP=""
for j in ${LANE_DEP//,/ }; do
    if [ -n "$(squeue -h -j "$j" 2>/dev/null)" ]; then DEP=$j; break; fi
done
echo "GPU dependency: ${DEP:-none}"
DEP=$DEP NICE=${NICE:-1000} EST_GPU_H=0.35 bash "$ROOT/gen.sh" "$NAME"
