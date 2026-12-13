#!/bin/bash
#SBATCH --job-name=cybercti-s5cmp-train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 comparison (worker T): one Halo SFT run (LoRA on 1 H200, or full fine-tune at EP=4 on 4 H200s)
# in Apptainer. The recipes are fixed in outputs/stage5/compare/recipes.md.
# Usage (from this worktree's root):
#   R1 (1 GPU):  CONFIG=configs/train/halo/stage5_cmp_r1_dart_lora.yaml DATA_SHA=<sha256> \
#                    sbatch --job-name=s5cmp-r1-dart scripts/slurm/stage5_compare_train.sbatch
#   R2 (4 GPUs): CONFIG=... DATA_SHA=... sbatch --job-name=s5cmp-r2-<data> --gres=gpu:4 \
#                    --cpus-per-task=16 --mem=192G --time=02:00:00 scripts/slurm/stage5_compare_train.sbatch
# Data paths come from the config's `dataset` entries and are checked against DATA_SHA (one sha256, or a
# SHA256SUMS file for several shards). `model_name_or_path: <run dir>/checkpoint-LAST` starts from an earlier run.
# R3: SFT from the mid-training checkpoint uses this; the resolved config is kept as <run>.joblogs/config.yaml.
# MINERVA fence: a run on DART data must write under external/minerva_baseline/checkpoints/.
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_compare_env.sh
: "${CONFIG:?set CONFIG}" "${DATA_SHA:?set DATA_SHA (sha256 of the data file, or a SHA256SUMS path)}"
NGPU=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
DATA=$(awk '/^dataset:/{f=1; next} f && /^- /{print $2; exit}' "$CONFIG")
OUT=$(awk '/^output_dir:/{print $2}' "$CONFIG")
CFG_EP=$(awk '/^expert_parallel_size:/{print $2}' "$CONFIG")
case "$OUT" in "") echo "ERROR: bad output_dir $OUT"; exit 1;; esac
case "$DATA" in
    "$DART_DIR"/*) case "$OUT" in "$DART_DIR"/checkpoints/*) ;; *) echo "ERROR: DART run must write under $DART_DIR/checkpoints"; exit 1;; esac ;;
    *) case "$OUT" in "$S4"/outputs/stage5/compare/*) ;; *) echo "ERROR: our-data run must write under $S4/outputs/stage5/compare"; exit 1;; esac ;;
esac
[ "$NGPU" -eq 1 ] || [ "$NGPU" -eq "$CFG_EP" ] || { echo "ERROR: $NGPU GPUs but expert_parallel_size $CFG_EP"; exit 1; }
# Halo refuses a non-empty output_dir, so the job logs go to a sibling folder.
[ -e "$OUT" ] && { echo "ERROR: output_dir $OUT already exists"; exit 1; }
LOGS="${OUT}.joblogs"
# W&B: on by default (WANDB_MODE=online, needs report_to: wandb in the config); WANDB_MODE=disabled turns it off. The key comes from .env and
# reaches the container through APPTAINERENV_ variables, so it is never on a command line.
export WANDB_MODE="${WANDB_MODE:-online}"  # Dec 11, user: training runs log to W&B by default; WANDB_MODE=disabled turns it off
if [ "$WANDB_MODE" != disabled ]; then
    source $PROJECT_DIR/workspace/CyberCTI/.env >/dev/null 2>&1
    [ -n "${WANDB_API_KEY:-}" ] || { echo "ERROR: WANDB_MODE=$WANDB_MODE but WANDB_API_KEY is unset"; exit 1; }
    mkdir -p "$LOGS/wandb"
    export APPTAINERENV_WANDB_API_KEY="$WANDB_API_KEY" APPTAINERENV_WANDB_DIR="$LOGS/wandb"
    [ -n "${WANDB_ENTITY:-}" ] && export APPTAINERENV_WANDB_ENTITY="$WANDB_ENTITY"
fi
mkdir -p "$LOGS"
SMI_PID=""
cleanup() { [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null; rm -rf "$JOBCACHE"; }
trap cleanup EXIT

echo "host=$(hostname) job=${SLURM_JOB_ID:-local} gpus=$NGPU cpus=${SLURM_CPUS_PER_TASK:-?} config=$CONFIG commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Data check. DATA_SHA is the sha256 of the single dataset file, or the path of a SHA256SUMS file
# that lists every dataset file of the config (multi-shard data such as the mid-training corpus).
if [ -f "$DATA_SHA" ]; then
    for d in $(awk '/^dataset:/{f=1; next} f && /^- /{print $2; next} f{exit}' "$CONFIG"); do
        want=$(awk -v n="$(basename "$d")" '$2 == n {print $1}' "$DATA_SHA")
        got=$(sha256sum "$d" | cut -d' ' -f1)
        [ -n "$want" ] && [ "$want" = "$got" ] || { echo "ERROR: $d sha256 $got, expected '$want' from $DATA_SHA"; exit 1; }
    done
    s="sha256sums:$(sha256sum "$DATA_SHA" | cut -d' ' -f1)"
else
    s=$(sha256sum "$DATA" | cut -d' ' -f1)
    [ "$s" = "$DATA_SHA" ] || { echo "ERROR: $DATA sha256 $s, expected $DATA_SHA"; exit 1; }
fi
# A config may start from the last checkpoint of an earlier run: `model_name_or_path: <run dir>/checkpoint-LAST`
# resolves to that run's only checkpoint-<N>; the resolved config is the one trained and kept.
RUNCFG="$LOGS/config.yaml"
INIT=$(awk '/^model_name_or_path:/{print $2}' "$CONFIG")
case "$INIT" in
    */checkpoint-LAST)
        cks=( "$(dirname "$INIT")"/checkpoint-* )
        [ "${#cks[@]}" -eq 1 ] && [ -f "${cks[0]}/config.json" ] || { echo "ERROR: need exactly one checkpoint with config.json under $(dirname "$INIT"): ${cks[*]}"; exit 1; }
        INIT=${cks[0]}
        sed "s#^model_name_or_path: .*#model_name_or_path: $INIT#" "$CONFIG" > "$RUNCFG" ;;
    *) cp "$CONFIG" "$RUNCFG" ;;
esac
case "$INIT" in "$DART_DIR"/*) case "$OUT" in "$DART_DIR"/*) ;; *) echo "ERROR: a DART-trained start must stay fenced"; exit 1;; esac ;;
esac
echo "{\"data\": \"$DATA\", \"data_sha256\": \"$s\", \"config\": \"$CONFIG\", \"init\": \"$INIT\", \"git_commit\": \"$(git --no-optional-locks rev-parse HEAD)\", \"slurm_job_id\": \"${SLURM_JOB_ID:-local}\", \"gpus\": $NGPU, \"halo_sif\": \"$SIF\"}" > "$LOGS/run_meta.json"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30 \
    > "$LOGS/gpu-util-${SLURM_JOB_ID:-local}.csv" &
SMI_PID=$!

t0=$(date +%s)
if [ "$NGPU" -eq 1 ]; then
    halo_exec --nv python scripts/training/sft.py "$RUNCFG" > "$LOGS/train.log" 2>&1
else
    # Each rank gets its share of the CPUs (the env script would give every rank all of them).
    export HALO_OMP_THREADS=$(( ${SLURM_CPUS_PER_TASK:-$NGPU} / NGPU ))
    halo_exec --nv torchrun --standalone --nproc_per_node="$NGPU" scripts/training/sft.py \
        "$RUNCFG" > "$LOGS/train.log" 2>&1
fi
rc=$?
echo "train exit=$rc wall=$(( $(date +%s) - t0 ))s"
tail -n 15 "$LOGS/train.log" | cut -c1-400
# Loss curve (one row per logged step) from the training log.
"$PY_MAIN" -I "$REPO/scripts/stage5_loss_curve.py" "$LOGS/train.log" "$LOGS/loss_curve.tsv" || true
ls -la "$OUT" "$OUT"/checkpoint-* 2>/dev/null
du -sh "$OUT"/checkpoint-* 2>/dev/null
exit $rc
