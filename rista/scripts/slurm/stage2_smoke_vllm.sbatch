#!/bin/bash
#SBATCH --job-name=cybercti-s2-smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 2 Step 1: vLLM smoke test and rerun-noise check.
# One vLLM server (.venv-vllm) on one H200; the eval client (.venv) runs the actor suite
# twice against it (run_a, run_b), 3 seeds each, then compares the two summaries.
# Usage: sbatch scripts/slurm/stage2_smoke_vllm.sbatch  (env overrides: MODEL, PARSER, MAX_TOKENS)
set -euo pipefail
cd $PROJECT_DIR/workspace/CyberCTI
mkdir -p slurm_logs

MODEL=${MODEL:-Qwen/Qwen3.5-9B}
PARSER=${PARSER:-qwen3}
MAX_TOKENS=${MAX_TOKENS:-8192}
CONCURRENCY=${CONCURRENCY:-128}
SEEDS=${SEEDS:-42,43,44}
OUT=outputs/stage2/smoke/$(echo "$MODEL" | tr '/' '_')-${SLURM_JOB_ID}
mkdir -p "$OUT"

# No .env in this checkout: export what the job needs. Models come from the shared cache, offline.
export XDG_CACHE_HOME=$PWD/.cache
export HF_HOME=$PROJECT_DIR/hf_home
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
JOBCACHE=${SLURM_TMPDIR:-/tmp}/cybercti-${SLURM_JOB_ID}   # node-local: /dpc breaks Triton/Inductor caches
export TRITON_CACHE_DIR=$JOBCACHE/triton TORCHINDUCTOR_CACHE_DIR=$JOBCACHE/torchinductor
export TORCH_EXTENSIONS_DIR=$JOBCACHE/torch_extensions VLLM_CACHE_ROOT=$JOBCACHE/vllm
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"
VENV_VLLM=$PWD/.venv-vllm
export CUDA_HOME=$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13   # bundled CUDA 13 (as in SecSight)
export PATH=$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH   # venv bin for ninja (FlashInfer JIT)
export LD_LIBRARY_PATH=$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0

echo "host=$(hostname) commit=$(git rev-parse --short HEAD) dirty=$(git status --porcelain | wc -l)"
echo "model=$MODEL parser=$PARSER max_tokens=$MAX_TOKENS concurrency=$CONCURRENCY seeds=$SEEDS"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

PORT=$((20000 + SLURM_JOB_ID % 10000))
LOG=slurm_logs/vllm-server-${SLURM_JOB_ID}.log
"$VENV_VLLM/bin/vllm" serve "$MODEL" --port "$PORT" --served-model-name "$MODEL" \
    --reasoning-parser "$PARSER" --max-model-len 32768 --gpu-memory-utilization 0.90 \
    --max-num-seqs 128 --seed 0 --language-model-only > "$LOG" 2>&1 &
VLLM_PID=$!
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
    > "slurm_logs/gpu-util-${SLURM_JOB_ID}.csv" &
SMI_PID=$!
trap 'kill $VLLM_PID $SMI_PID 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$JOBCACHE"' EXIT

for i in $(seq 1 360); do   # up to 30 min
    curl -sf "http://localhost:$PORT/v1/models" >/dev/null && { echo "server ready after ~$((i*5))s"; break; }
    kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM exited early"; tail -60 "$LOG"; exit 1; }
    sleep 5
done
curl -sf "http://localhost:$PORT/v1/models" >/dev/null || { echo "server never became ready"; tail -60 "$LOG"; exit 1; }

export PYTHONPATH=$PWD/src
rc=0
for RUN in run_a run_b; do
    echo "[$(date +%T)] start $RUN"
    .venv/bin/python -m cybercti.eval --benchmark actor --model "$MODEL" \
        --base-url "http://localhost:$PORT/v1" --seeds "$SEEDS" --temperature 0.0 \
        --max-tokens "$MAX_TOKENS" --concurrency "$CONCURRENCY" \
        --reasoning-parser "$PARSER" --output-dir "$OUT/$RUN" || rc=$?
    echo "[$(date +%T)] done $RUN rc=$rc"
done

# Rerun check (rule agreed 2026-12-04, docs/stages/02_base_model_eval.md Step 1):
#  - item level first: for each seed, how many items got a different score in run_b;
#  - per task: |mean_a - mean_b| <= max(2 * sqrt((std_a^2 + std_b^2) / k), 1 / n), k seeds, n items;
#  - hard gates: 0 api and scorer errors, same totals, >= 90% of rows with server-separated reasoning;
#  - REVIEW (not PASS) when a task's parse failure or truncation rate is above 20%, since two broken
#    runs can agree trivially.
set +e  # keep going to report both exit codes
.venv/bin/python - "$OUT" <<'PY'
import json, math, sys
from collections import Counter
from pathlib import Path
out = Path(sys.argv[1])
sa, sb = (json.loads((out / r / "summary.json").read_text()) for r in ("run_a", "run_b"))
k = len(sa["seeds"])
verdict = "PASS"
print("== item level")
for seed in sa["seeds"]:
    rows = {}
    for run in ("run_a", "run_b"):
        with (out / run / f"predictions_seed{seed}.jsonl").open() as f:
            rows[run] = [json.loads(line) for line in f]
    key = lambda r: (r["task"], r["id"], r["sample_idx"])
    a = {key(r): r for r in rows["run_a"]}
    b = {key(r): r for r in rows["run_b"]}
    flips = sum(1 for x in a if x in b and not math.isclose(a[x]["score"], b[x]["score"]))
    same_text = sum(1 for x in a if x in b and a[x]["completion"] == b[x]["completion"])
    print(f"seed {seed}: score differs on {flips}/{len(a)} items; identical answer text {same_text}/{len(a)}")
    for run, rs in rows.items():
        sep = sum(1 for r in rs if r.get("reasoning"))
        fin = Counter(r.get("finish_reason") for r in rs)
        print(f"  {run}: reasoning separated {sep}/{len(rs)}; finish_reason {dict(fin)}")
        if sep < 0.9 * len(rs):
            verdict = "FAIL"
            print("  -> FAIL: the server parser did not separate reasoning on most rows")
print("== per task")
print(f"{'task':<16}{'n':>5}{'mean_a':>8}{'std_a':>7}{'mean_b':>8}{'std_b':>7}{'diff':>7}{'tol':>7}"
      f"{'pf_a':>6}{'pf_b':>6}{'tr_a':>6}{'tr_b':>6}  verdict")
for tid, ra in sa["aggregated"].items():
    rb = sb["aggregated"][tid]
    n = max(ra["total"] // k, 1)
    diff = abs(ra["our_score_mean"] - rb["our_score_mean"])
    tol = max(2 * math.sqrt((ra["our_score_std"] ** 2 + rb["our_score_std"] ** 2) / k), 1 / n)
    v = "PASS"
    if ra["total"] != rb["total"] or ra["api_errors"] + rb["api_errors"] + ra["scorer_errors"] + rb["scorer_errors"]:
        v = "FAIL"
    elif diff > tol + 1e-12:
        v = "FAIL"
    elif max(ra["parse_failures"], rb["parse_failures"], ra["truncated"], rb["truncated"]) > 0.2 * ra["total"]:
        v = "REVIEW"
    if v == "FAIL" or (v == "REVIEW" and verdict == "PASS"):
        verdict = v
    print(f"{tid:<16}{n:>5}{ra['our_score_mean']:>8.4f}{ra['our_score_std']:>7.4f}{rb['our_score_mean']:>8.4f}"
          f"{rb['our_score_std']:>7.4f}{diff:>7.4f}{tol:>7.4f}{ra['parse_failures']:>6}{rb['parse_failures']:>6}"
          f"{ra['truncated']:>6}{rb['truncated']:>6}  {v}")
print("RERUN CHECK:", verdict)
# A FAIL or REVIEW verdict must fail the job, so afterok dependencies do not run on it.
sys.exit(0 if verdict == "PASS" else 3)
PY
check_rc=$?
set -e
exit $(( rc != 0 ? rc : check_rc ))
