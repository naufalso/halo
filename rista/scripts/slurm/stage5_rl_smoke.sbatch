#!/bin/bash
#SBATCH --job-name=cybercti-s5rl-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=320G
#SBATCH --time=01:30:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 RL smoke (worker L): Halo online GRPO with our reward on 5 H200s of one node. The Halo vLLM rollout server
# (its own image) takes the 5th GPU; the trainer (Halo image, torchrun, EP=4) takes the first 4. Both containers see
# every job GPU and get disjoint CUDA_VISIBLE_DEVICES, as Halo's compose file does.
# Usage: RUN=<name> STEPS=<n> [CONFIG=configs/train/halo/stage5_rl_smoke.yaml] sbatch scripts/slurm/stage5_rl_smoke.sbatch
# Output: $RL_OUT/smoke/<RUN>/ (checkpoint, completions parquet), $RL_OUT/smoke/<RUN>.joblogs/ (logs, rewards, GPU memory).
set -uo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
source scripts/slurm/stage5_rl_env.sh
: "${RUN:?set RUN}" "${STEPS:?set STEPS}"
CONFIG=${CONFIG:-configs/train/halo/stage5_rl_smoke.yaml}
OUT=$RL_OUT/smoke/$RUN
LOGS=$OUT.joblogs
[ -e "$OUT" ] && { echo "ERROR: $OUT exists"; exit 1; }
mkdir -p "$LOGS/rewards"
VLLM_PID="" SMI_PID=""
cleanup() {
    [ -n "$SMI_PID" ] && kill "$SMI_PID" 2>/dev/null
    if [ -n "$VLLM_PID" ]; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null
        for _ in $(seq 1 15); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$VLLM_PID" 2>/dev/null
    fi
    rm -rf "$JOBCACHE"
}
trap cleanup EXIT
T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }

IFS=, read -r -a DEV <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4}"
[ "${#DEV[@]}" -ge 5 ] || { echo "ERROR: need 5 GPUs, have ${CUDA_VISIBLE_DEVICES:-none}"; exit 1; }
TRAIN_DEV="${DEV[0]},${DEV[1]},${DEV[2]},${DEV[3]}"
SERVE_DEV="${DEV[4]}"
PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
GROUP_PORT=$((PORT + 10000))
DATA=$(awk '/^dataset:/{print $2}' "$CONFIG")
START=$(awk '/^model_name_or_path:/{print $2}' "$CONFIG")
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} run=$RUN steps=$STEPS config=$CONFIG commit=$(git --no-optional-locks rev-parse --short HEAD) dirty=$(git --no-optional-locks status --porcelain -- src scripts configs | wc -l) train_gpus=$TRAIN_DEV serve_gpu=$SERVE_DEV port=$PORT group_port=$GROUP_PORT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
cp "$CONFIG" "$LOGS/config.yaml"
echo "{\"config\": \"$CONFIG\", \"data\": \"$DATA\", \"data_sha256\": \"$(sha256sum "$DATA" | cut -d' ' -f1)\", \"start\": \"$START\", \"git_commit\": \"$(git --no-optional-locks rev-parse HEAD)\", \"slurm_job_id\": \"${SLURM_JOB_ID:-local}\", \"steps\": $STEPS, \"trainer_sif\": \"$SIF\", \"vllm_sif\": \"$VLLM_SIF\"}" > "$LOGS/run_meta.json"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > "$LOGS/gpu_mem.csv" &
SMI_PID=$!

# 1. Rollout server: the trainer's preflight refuses it without these flags (Halo docker-compose.vllm.yml).
VLLM_EXTRA_ENV="--env CUDA_VISIBLE_DEVICES=$SERVE_DEV --env NCCL_IB_DISABLE=1 --env NCCL_P2P_LEVEL=NVL" \
setsid bash -c "source scripts/slurm/stage5_rl_env.sh; JOBCACHE=$JOBCACHE; vllm_exec vllm serve '$START' --port $PORT \
    --tokenizer '$MODEL' --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --dtype auto --max-model-len 16384 \
    --weight-transfer-config '{\"backend\": \"nccl\"}' --moe-backend triton --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs --enable-prefix-caching --seed 0" > "$LOGS/vllm.log" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 360); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then stamp "vLLM ready"; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM exited"; tail -n 60 "$LOGS/vllm.log"; exit 1; fi
    [ "$i" -eq 360 ] && { echo "ERROR: vLLM not ready after 30 min"; tail -n 60 "$LOGS/vllm.log"; exit 1; }
    sleep 5
done
curl -s "http://127.0.0.1:$PORT/v1/models" | head -c 600; echo
curl -s "http://127.0.0.1:$PORT/server_info" | head -c 1500; echo

# 2. Trainer
export HALO_OMP_THREADS=4
HALO_EXTRA_ENV="--env CUDA_VISIBLE_DEVICES=$TRAIN_DEV --env CYBERCTI_RL_LOG_DIR=$LOGS/rewards --env HALO_VLLM_GENERATION_TIMEOUT_SECONDS=3600 --env DIST_NCCL_TIMEOUT_MINUTES=60 --env NCCL_IB_DISABLE=1 --env NCCL_P2P_LEVEL=NVL"
stamp "trainer start"
halo_exec --nv torchrun --standalone --nproc_per_node=4 "$REPO/scripts/stage5_rl_online.py" "$REPO/$CONFIG" \
    --max_steps="$STEPS" --output_dir="$OUT" --vllm_server_port="$PORT" --vllm_group_port="$GROUP_PORT" \
    > "$LOGS/train.log" 2>&1
rc=$?
stamp "trainer exit=$rc"
tail -n 40 "$LOGS/train.log" | cut -c1-600
grep -E "'loss'|\"loss\"|phase_time|rewards/" "$LOGS/train.log" | tail -n 20 | cut -c1-2000
ls -la "$OUT" "$OUT"/checkpoint-* 2>/dev/null | head -50
du -sh "$OUT"/checkpoint-* 2>/dev/null
tail -n 5 "$LOGS/vllm.log"
exit $rc
