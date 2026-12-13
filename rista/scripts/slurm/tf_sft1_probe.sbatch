#!/bin/bash
#SBATCH --job-name=tf1-probe
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=160G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# TF-SFT1 thinking-off probe: serves each model of MODELS (NAME=CKPT, CKPT "-" for the base) with the eval's vLLM
# settings (scripts/slurm/stage5_eval_checkpoint.sbatch: Gemma 4 parser, recommended sampling, server default
# thinking on, enable_thinking=false per request) and runs python -m cybercti.eval on the three probe arms built by
# scripts/tf_sft1_diag.py probe-build (ITEMS/inputs/<arm>/subset/probe_<arm>.jsonl), seed 42, into OUT/<NAME>/<arm>/.
# Then, if LIST is set, runs scripts/slurm/stage5_eval_multi.sbatch with it in the same allocation.
# Usage: ITEMS=dir OUT=dir MODELS="RISTA=/path base=-" LIST=configs/eval/x.txt sbatch scripts/slurm/tf_sft1_probe.sbatch
set -uo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
: "${ITEMS:?}" "${OUT:?}" "${MODELS:?}"
HF_ID=google/gemma-4-26B-A4B-it
REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/$REV
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$MAIN_REPO/.venv/bin/python"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/tf1-probe-${SLURM_JOB_ID:-local}"
export XDG_CACHE_HOME="$REPO/.cache" HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$JOBCACHE/triton" TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions" VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT" "$OUT"
export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$REPO/src" CYBERCTI_TASKS_CONFIG="$REPO/configs/tasks.yaml" OPENAI_API_KEY=local
EXTRA_BODY='{"top_k": 64, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": false}}'
echo "host=$(hostname) job=${SLURM_JOB_ID:-local} commit=$(git --no-optional-locks rev-parse --short HEAD) models=$MODELS"
VLLM_PID=""
stop_server() {
    if [ -n "$VLLM_PID" ]; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
        VLLM_PID=""
    fi
}
trap 'stop_server; rm -rf "$JOBCACHE"' EXIT
RC=0
PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
for spec in $MODELS; do
    NAME=${spec%%=*}; CKPT=${spec#*=}
    if [ "$CKPT" = "-" ]; then SERVE=("$HF_ID" --revision "$REV" --served-model-name ckpt)
    else SERVE=("$CKPT" --served-model-name ckpt --tokenizer "$BASE_SNAPSHOT"); fi
    LOG="slurm_logs/vllm-tf1probe-${SLURM_JOB_ID:-local}-$NAME.log"
    setsid "$VENV_VLLM/bin/vllm" serve "${SERVE[@]}" --port "$PORT" --max-model-len 32768 \
        --gpu-memory-utilization 0.90 --max-num-seqs 256 --seed 0 --reasoning-parser gemma4 \
        --language-model-only --default-chat-template-kwargs '{"enable_thinking": true}' > "$LOG" 2>&1 &
    VLLM_PID=$!
    for i in $(seq 1 360); do
        curl -sf "http://localhost:$PORT/v1/models" >/dev/null && break
        kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM died for $NAME"; tail -n 40 "$LOG"; RC=1; break; }
        sleep 5
    done
    if kill -0 "$VLLM_PID" 2>/dev/null; then
        echo "$(date +%T) serving $NAME ($CKPT)"
        for arm in native plain eval; do
            "$PY_MAIN" -m cybercti.eval --benchmark "$ITEMS/inputs/$arm/subset/probe_$arm.jsonl" \
                --catalog-dir "$MAIN_REPO/data/raw/catalogs" --model ckpt --base-url "http://localhost:$PORT/v1" \
                --api-key-env OPENAI_API_KEY --seeds 42 --temperature 1.0 --max-tokens 16384 --concurrency 256 \
                --reasoning-parser gemma4 --extra-body "$EXTRA_BODY" --output-dir "$OUT/$NAME/$arm" \
                > "$OUT/$NAME.$arm.log" 2>&1 || echo "eval exit $? for $NAME $arm"
            echo "$(date +%T) $NAME $arm done"
        done
    fi
    stop_server
    sleep 10
done
if [ -n "${LIST:-}" ]; then
    LIST="$LIST" bash scripts/slurm/stage5_eval_multi.sbatch || RC=$?
fi
exit $RC
