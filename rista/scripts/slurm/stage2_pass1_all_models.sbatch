#!/bin/bash
#SBATCH --job-name=cybercti-s2-pass1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Stage 2 Pass 1: evaluate candidates from configs/models.yaml (default ONLY_MODELS: Gemma 4 12B and Ministral-3-8B)
# on the actor benchmark suite (739 items, seeds 42,43,44) on one H200 using vLLM 0.32.0
# and per-model recommended sampling from configs/models.yaml.
# Usage: sbatch [--dependency=afterok:<dl_job_id>] scripts/slurm/stage2_pass1_all_models.sbatch
set -euo pipefail

cd $PROJECT_DIR/workspace/CyberCTI

SEEDS=${SEEDS:-42,43,44}
PREFLIGHT_SEED=${PREFLIGHT_SEED:-42}
MAX_TOKENS=${MAX_TOKENS:-8192}
CONCURRENCY=${CONCURRENCY:-128}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.90}
SERVER_SEED=${SERVER_SEED:-0}
CONFIG=${CONFIG:-configs/models.yaml}
ONLY_MODELS=${ONLY_MODELS:-gemma-4-12b:ministral-3-8b}
BENCHMARK=${BENCHMARK:-actor}
OUT_ROOT=${OUT_ROOT:-outputs/stage2/pass1}
MUSE_REASONING_STRENGTH=${MUSE_REASONING_STRENGTH:-}
QWEN38_REASONING_EFFORT=${QWEN38_REASONING_EFFORT:-}
MANIFEST=${MANIFEST:-data/manifests/datasets.yaml}

mkdir -p slurm_logs "$OUT_ROOT"

MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_MAIN="$MAIN_REPO/.venv"
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_MAIN="$VENV_MAIN/bin/python"
BENCH_DIR="$MAIN_REPO/data/processed/benchmarks"
CATALOG_DIR="$MAIN_REPO/data/raw/catalogs"

JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-${JOB_TAG}"

export XDG_CACHE_HOME="$PWD/.cache"
export HF_HOME=$PROJECT_DIR/hf_home
export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$JOBCACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions"
export VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"

export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$PWD/src"
export CYBERCTI_TASKS_CONFIG="$PWD/configs/tasks.yaml"

GIT_COMMIT=$(git rev-parse --short HEAD)
GIT_DIRTY=$(git status --porcelain | wc -l)
echo "host=$(hostname) job_id=$JOB_TAG commit=$GIT_COMMIT dirty=$GIT_DIRTY"
echo "config=$CONFIG only_models=${ONLY_MODELS:-ALL} benchmark=$BENCHMARK out_root=$OUT_ROOT muse_reasoning_strength=${MUSE_REASONING_STRENGTH:-default} qwen38_reasoning_effort=${QWEN38_REASONING_EFFORT:-default} manifest=$MANIFEST"
echo "seeds=$SEEDS preflight_seed=$PREFLIGHT_SEED max_tokens=$MAX_TOKENS"
echo "concurrency=$CONCURRENCY max_model_len=$MAX_MODEL_LEN gpu_mem_util=$GPU_MEM_UTIL server_seed=$SERVER_SEED"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

CURRENT_VLLM_PID=""
SMI_PID=""

stop_vllm() {
    local had_server=0
    if [ -n "${CURRENT_VLLM_PID:-}" ]; then
        had_server=1
        kill -TERM -- "-$CURRENT_VLLM_PID" 2>/dev/null || kill -TERM "$CURRENT_VLLM_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do
            if ! kill -0 "$CURRENT_VLLM_PID" 2>/dev/null; then
                break
            fi
            sleep 2
        done
        if kill -0 "$CURRENT_VLLM_PID" 2>/dev/null; then
            kill -KILL -- "-$CURRENT_VLLM_PID" 2>/dev/null || kill -KILL "$CURRENT_VLLM_PID" 2>/dev/null || true
        fi
        wait "$CURRENT_VLLM_PID" 2>/dev/null || true
        CURRENT_VLLM_PID=""
    fi

    if [ "$had_server" -eq 1 ]; then
        local apps=""
        local mem_used=0
        for _ in $(seq 1 30); do
            apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)
            mem_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || echo 0)
            if [ -z "$apps" ] && [ "${mem_used:-0}" -lt 1024 ]; then
                return 0
            fi
            sleep 2
        done
        echo "WARNING: GPU memory did not clear below 1024 MiB (apps='$apps' mem_used='${mem_used:-unknown}')"
    fi
}

cleanup() {
    stop_vllm
    if [ -n "${SMI_PID:-}" ]; then
        kill "$SMI_PID" 2>/dev/null || true
        wait "$SMI_PID" 2>/dev/null || true
    fi
    rm -rf "$JOBCACHE"
}
trap cleanup EXIT

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 30 \
    > "slurm_logs/gpu-util-${JOB_TAG}.csv" &
SMI_PID=$!

# Verify every benchmark resolved by BENCHMARK against data/manifests/datasets.yaml.
"$PY_MAIN" - "$MANIFEST" "$BENCH_DIR" "$BENCHMARK" <<'PY'
import hashlib
import sys
from pathlib import Path
import yaml

from cybercti.eval.runner import resolve_benchmark_paths

manifest_path = Path(sys.argv[1])
bench_dir = Path(sys.argv[2])
benchmark_arg = sys.argv[3]
entries = {d["name"]: d for d in yaml.safe_load(manifest_path.read_text(encoding="utf-8"))["datasets"]}
paths = resolve_benchmark_paths(benchmark_arg, benchmark_dir=bench_dir)

print("== Benchmark sha256 check ==")
total_rows = 0
for fpath in paths:
    name = fpath.stem
    if fpath.resolve().parent == bench_dir.resolve() and name not in entries:
        raise SystemExit(f"ERROR: Benchmark {name} is not in manifest {manifest_path}")
    if name in entries:
        expected = entries[name]["sha256"]
        hf_rev = entries[name].get("hf_revision")
        if not fpath.is_file():
            raise SystemExit(f"ERROR: Missing benchmark file: {fpath}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"ERROR: sha256 mismatch for {fpath}: actual={actual} expected={expected}")
        rows = sum(1 for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip())
        total_rows += rows
        print(f"  {name:<18} rows={rows:<5} sha256={actual[:12]}... hf_revision={hf_rev} OK")
    else:
        rows = sum(1 for ln in fpath.read_text(encoding="utf-8").splitlines() if ln.strip())
        total_rows += rows
        print(f"  {fpath} rows={rows} (unmanifested path)")
print(f"Verified {len(paths)} benchmarks, {total_rows} total items")
PY

# Build 20-item preflight JSONL (first 4 items of each of the 5 actor benchmarks).
PREFLIGHT_JSONL="$JOBCACHE/actor_preflight_20.jsonl"
: > "$PREFLIGHT_JSONL"
for bench in t18_test ctibench_taa ctibench_ate athenabench_taa athenabench_ate; do
    head -n 4 "$BENCH_DIR/${bench}.jsonl" >> "$PREFLIGHT_JSONL"
done
PREFLIGHT_LINES=$(wc -l < "$PREFLIGHT_JSONL")
echo "preflight_jsonl=$PREFLIGHT_JSONL lines=$PREFLIGHT_LINES"
if [ "$PREFLIGHT_LINES" -ne 20 ]; then
    echo "ERROR: Expected 20 lines in preflight JSONL, got $PREFLIGHT_LINES"
    exit 1
fi

STATUS_TSV="$JOBCACHE/model_statuses.tsv"
: > "$STATUS_TSV"

mapfile -t CANDIDATES < <("$PY_MAIN" - "$CONFIG" "$ONLY_MODELS" <<'PY'
import json
import re
import sys
import yaml

with open(sys.argv[1], encoding="utf-8") as f:
    candidates = yaml.safe_load(f)["candidates"]

raw_filter = sys.argv[2]
wanted = {tok.strip().lower() for tok in re.split(r"[,|;:]", raw_filter) if tok.strip()}
if wanted:
    candidates = [
        c for c in candidates
        if (
            re.sub(r"[^a-z0-9.+-]+", "-", c["name"].lower()).strip("-") in wanted
            or c["name"].lower() in wanted
            or c["hf_id"].lower() in wanted
        )
    ]
    if not candidates:
        raise SystemExit(f"No candidates matched ONLY_MODELS={raw_filter!r}")

for c in candidates:
    slug = re.sub(r"[^a-z0-9.+-]+", "-", c["name"].lower()).strip("-")
    parser = c.get("vllm_reasoning_parser") or "NONE"
    sampling = dict(c.get("sampling") or {})
    temp = sampling.pop("temperature", 0.0)
    extra_body = json.dumps(sampling, sort_keys=True) if sampling else "NONE"
    print(f"{slug}\t{c['name']}\t{c['hf_id']}\t{c['revision']}\t{c['model_type']}\t{parser}\t{temp}\t{extra_body}")
PY
)
if [[ ${#CANDIDATES[@]} -eq 0 ]]; then
    # A failed or empty model filter must not let a job that evaluated nothing report success.
    echo "ERROR: no candidate models selected (ONLY_MODELS=${ONLY_MODELS:-ALL}); check the slugs in $CONFIG" >&2
    exit 1
fi

JOB_NUM=${SLURM_JOB_ID:-$$}
ANY_FAILED=0
MODEL_IDX=0

for row in "${CANDIDATES[@]}"; do
    IFS=$'\t' read -r SLUG NAME HF_ID REV MODEL_TYPE PARSER TEMP EXTRA_BODY <<< "$row"
    PORT=$((20000 + (JOB_NUM % 9000) + MODEL_IDX))
    MODEL_IDX=$((MODEL_IDX + 1))

    LOG="slurm_logs/vllm-${SLUG}-${JOB_TAG}.log"
    # One folder per job, so a failed job never picks up an earlier job's results.
    OUT_DIR="${OUT_ROOT}/${SLUG}-${JOB_TAG}"
    mkdir -p "$OUT_DIR"

    SERVER_ARGS=(
        "$HF_ID"
        --revision "$REV"
        --served-model-name "$HF_ID"
        --port "$PORT"
        --max-model-len "$MAX_MODEL_LEN"
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --max-num-seqs "$CONCURRENCY"
        --seed "$SERVER_SEED"
    )
    EVAL_EXTRA_ARGS=()
    if [ "$PARSER" != "NONE" ]; then
        SERVER_ARGS+=(--reasoning-parser "$PARSER")
        EVAL_EXTRA_ARGS+=(--reasoning-parser "$PARSER")
    fi
    if [ "$EXTRA_BODY" != "NONE" ]; then
        EVAL_EXTRA_ARGS+=(--extra-body "$EXTRA_BODY")
    fi

    case "$MODEL_TYPE" in
        gemma4|gemma4_unified)
            SERVER_ARGS+=(--language-model-only --default-chat-template-kwargs '{"enable_thinking": true}')
            ;;
        qwen3_5)
            SERVER_ARGS+=(--language-model-only)
            if [ -n "${QWEN38_REASONING_EFFORT:-}" ]; then
                SERVER_ARGS+=(--default-chat-template-kwargs "{\"reasoning_effort\": \"${QWEN38_REASONING_EFFORT}\"}")
            fi
            ;;
        qwen3_5_moe)
            SERVER_ARGS+=(--language-model-only)
            ;;
        muse_glimmer)
            SERVER_ARGS+=(--language-model-only)
            if [ -n "${MUSE_REASONING_STRENGTH:-}" ]; then
                SERVER_ARGS+=(--default-chat-template-kwargs "{\"reasoning_strength\": \"${MUSE_REASONING_STRENGTH}\"}")
            fi
            ;;
        mistral3)
            SERVER_ARGS+=(--language-model-only --config-format mistral --load-format mistral --tokenizer-mode mistral)
            ;;
        nemotron_h)
            SERVER_ARGS+=(--default-chat-template-kwargs '{"enable_thinking": true}')
            ;;
        gpt_oss)
            ;;
        *)
            echo "WARNING: Unknown model_type '$MODEL_TYPE' for $NAME; using base server flags only"
            ;;
    esac

    echo ""
    echo "========================================================================"
    echo "[$(date +%T)] Starting [$MODEL_IDX/${#CANDIDATES[@]}] $NAME ($HF_ID @ $REV)"
    echo "slug=$SLUG model_type=$MODEL_TYPE parser=$PARSER temperature=$TEMP extra_body=$EXTRA_BODY port=$PORT"
    echo "========================================================================"

    setsid "$VENV_VLLM/bin/vllm" serve "${SERVER_ARGS[@]}" > "$LOG" 2>&1 &
    CURRENT_VLLM_PID=$!

    SERVER_READY=0
    SERVER_EXITED=0
    for i in $(seq 1 360); do
        if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then
            echo "[$(date +%T)] Server ready after ~$((i * 5))s"
            SERVER_READY=1
            break
        fi
        if ! kill -0 "$CURRENT_VLLM_PID" 2>/dev/null; then
            echo "[$(date +%T)] ERROR: vLLM exited early for $NAME"
            tail -n 60 "$LOG" || true
            SERVER_EXITED=1
            break
        fi
        sleep 5
    done

    if [ "$SERVER_READY" -ne 1 ]; then
        if [ "$SERVER_EXITED" -eq 0 ]; then
            echo "[$(date +%T)] ERROR: vLLM never became ready for $NAME (timeout)"
            tail -n 60 "$LOG" || true
            printf "%s\t%s\t%s\t%s\tSERVER_TIMEOUT\t%s\n" "$SLUG" "$NAME" "$HF_ID" "$REV" "$LOG" >> "$STATUS_TSV"
        else
            printf "%s\t%s\t%s\t%s\tSERVER_EXITED\t%s\n" "$SLUG" "$NAME" "$HF_ID" "$REV" "$LOG" >> "$STATUS_TSV"
        fi
        ANY_FAILED=1
        stop_vllm
        continue
    fi

    echo "[$(date +%T)] Running 20-item preflight for $NAME..."
    if "$PY_MAIN" -m cybercti.eval \
        --benchmark "$PREFLIGHT_JSONL" \
        --catalog-dir "$CATALOG_DIR" \
        --model "$HF_ID" \
        --base-url "http://localhost:$PORT/v1" \
        --seeds "$PREFLIGHT_SEED" \
        --temperature "$TEMP" \
        --max-tokens "$MAX_TOKENS" \
        --concurrency 20 \
        ${EVAL_EXTRA_ARGS[@]+"${EVAL_EXTRA_ARGS[@]}"} \
        --output-dir "$OUT_DIR/preflight"; then
        PF_RC=0
    else
        PF_RC=$?
    fi

    if [ "$PF_RC" -ne 0 ]; then
        echo "[$(date +%T)] ERROR: Preflight failed for $NAME (rc=$PF_RC)"
        tail -n 40 "$LOG" || true
        printf "%s\t%s\t%s\t%s\tPREFLIGHT_FAILED\trc=%s\n" "$SLUG" "$NAME" "$HF_ID" "$REV" "$PF_RC" >> "$STATUS_TSV"
        ANY_FAILED=1
        stop_vllm
        continue
    fi

    echo "[$(date +%T)] Running $BENCHMARK eval for $NAME..."
    if "$PY_MAIN" -m cybercti.eval \
        --benchmark "$BENCHMARK" \
        --benchmark-dir "$BENCH_DIR" \
        --catalog-dir "$CATALOG_DIR" \
        --model "$HF_ID" \
        --base-url "http://localhost:$PORT/v1" \
        --seeds "$SEEDS" \
        --temperature "$TEMP" \
        --max-tokens "$MAX_TOKENS" \
        --concurrency "$CONCURRENCY" \
        ${EVAL_EXTRA_ARGS[@]+"${EVAL_EXTRA_ARGS[@]}"} \
        --output-dir "$OUT_DIR"; then
        EVAL_RC=0
        printf "%s\t%s\t%s\t%s\tOK\trc=0\n" "$SLUG" "$NAME" "$HF_ID" "$REV" >> "$STATUS_TSV"
    else
        EVAL_RC=$?
        echo "[$(date +%T)] ERROR: Eval exited non-zero for $NAME (rc=$EVAL_RC)"
        printf "%s\t%s\t%s\t%s\tEVAL_FAILED\trc=%s\n" "$SLUG" "$NAME" "$HF_ID" "$REV" "$EVAL_RC" >> "$STATUS_TSV"
        ANY_FAILED=1
    fi
    echo "[$(date +%T)] Finished $NAME (eval_rc=$EVAL_RC)"

    stop_vllm
done

SUMMARY_MD="${OUT_ROOT}/summary_${JOB_TAG}.md"
SUMMARY_JSON="${OUT_ROOT}/summary_${JOB_TAG}.json"

OUT_ROOT="$OUT_ROOT" BENCHMARK="$BENCHMARK" MUSE_REASONING_STRENGTH="$MUSE_REASONING_STRENGTH" QWEN38_REASONING_EFFORT="$QWEN38_REASONING_EFFORT" JOB_TAG="$JOB_TAG" "$PY_MAIN" - "$STATUS_TSV" "$CONFIG" "$SUMMARY_MD" "$SUMMARY_JSON" "$SEEDS" "$MAX_TOKENS" "$CONCURRENCY" "$MAX_MODEL_LEN" "$SERVER_SEED" "$GIT_COMMIT" "$GIT_DIRTY" "$ONLY_MODELS" <<'PY'
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
import yaml

status_tsv = Path(sys.argv[1])
config_path = Path(sys.argv[2])
summary_md_path = Path(sys.argv[3])
summary_json_path = Path(sys.argv[4])
seeds_arg = sys.argv[5]
max_tokens = int(sys.argv[6])
concurrency = int(sys.argv[7])
max_model_len = int(sys.argv[8])
server_seed = int(sys.argv[9])
git_commit = sys.argv[10]
git_dirty = int(sys.argv[11])
raw_filter = sys.argv[12]

statuses = {}
for line in status_tsv.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    slug, name, hf_id, rev, status, detail = line.split("\t", 5)
    statuses[slug] = {
        "slug": slug,
        "name": name,
        "hf_id": hf_id,
        "revision": rev,
        "status": status,
        "detail": detail,
    }

with config_path.open(encoding="utf-8") as f:
    candidates = yaml.safe_load(f)["candidates"]

wanted = {tok.strip().lower() for tok in re.split(r"[,|;:]", raw_filter) if tok.strip()}
if wanted:
    candidates = [
        c for c in candidates
        if (
            re.sub(r"[^a-z0-9.+-]+", "-", c["name"].lower()).strip("-") in wanted
            or c["name"].lower() in wanted
            or c["hf_id"].lower() in wanted
        )
    ]

benchmark_arg = os.environ["BENCHMARK"]
muse_reasoning_strength = os.environ.get("MUSE_REASONING_STRENGTH") or "default"
qwen38_reasoning_effort = os.environ.get("QWEN38_REASONING_EFFORT") or "default"
out_root = Path(os.environ["OUT_ROOT"])

md_lines = [
    f"# Stage 2 Eval Summary (job {os.environ['JOB_TAG']})",
    "",
    f"- Git commit: `{git_commit}` (dirty: `{git_dirty}`)",
    f"- Config: `{config_path}` (only_models: `{raw_filter or 'ALL'}`)",
    f"- Benchmark: `{benchmark_arg}` | out_root: `{out_root}` | muse_reasoning_strength: `{muse_reasoning_strength}` | qwen38_reasoning_effort: `{qwen38_reasoning_effort}`",
    f"- Seeds: `{seeds_arg}` | max_tokens: `{max_tokens}` | max_model_len: `{max_model_len}` | concurrency: `{concurrency}` | server_seed: `{server_seed}`",
    "",
]

json_models = []

print("\n==================== STAGE 2 PASS 1 SUMMARY ====================")

for c in candidates:
    slug = re.sub(r"[^a-z0-9.+-]+", "-", c["name"].lower()).strip("-")
    st = statuses.get(
        slug,
        {
            "slug": slug,
            "name": c["name"],
            "hf_id": c["hf_id"],
            "revision": c["revision"],
            "status": "NOT_RUN",
            "detail": "",
        },
    )
    out_dir = out_root / f"{slug}-{os.environ['JOB_TAG']}"
    summary_file = out_dir / "summary.json"

    header = f"## {c['name']} ({c['hf_id']} @ {c['revision'][:12]}) - {st['status']} ({st['detail']})"
    print(f"\n{header}")
    md_lines.append(header)

    model_record = {
        **st,
        "model_type": c["model_type"],
        "vllm_reasoning_parser": c.get("vllm_reasoning_parser"),
        "sampling": c.get("sampling"),
        "benchmarks": {},
    }

    if st["status"] != "OK" or not summary_file.exists():
        msg = "No summary.json from this job."
        print(f"  {msg}")
        md_lines.extend(["", msg, ""])
        json_models.append(model_record)
        continue

    summary = json.loads(summary_file.read_text(encoding="utf-8"))

    # Compute share of rows with non-null `reasoning` per task and ALL across seeds.
    reason_total = defaultdict(int)
    reason_nonnull = defaultdict(int)
    for seed in summary.get("seeds", []):
        pred_file = out_dir / f"predictions_seed{seed}.jsonl"
        if not pred_file.exists():
            continue
        with pred_file.open(encoding="utf-8") as pf:
            for line in pf:
                if not line.strip():
                    continue
                row = json.loads(line)
                tid = str(row["task"])
                has_r = 1 if row.get("reasoning") is not None else 0
                reason_total[tid] += 1
                reason_nonnull[tid] += has_r
                reason_total["ALL"] += 1
                reason_nonnull["ALL"] += has_r

    tbl_hdr = (
        f"{'benchmark':<16}{'corr/tot':>11}{'our_mean':>10}{'our_std':>9}"
        f"{'min_mean':>10}{'min_std':>9}{'pf':>6}{'trunc':>7}{'api':>6}{'sc_err':>8}{'reas%':>8}"
    )
    print(tbl_hdr)
    print("-" * len(tbl_hdr))

    md_lines.extend(
        [
            "",
            "| Benchmark | Correct/Total | Our Mean | Our Std | Minerva Mean | Minerva Std | Parse Fail | Truncated | API Err | Scorer Err | Reasoning Share |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for tid, stats in summary.get("aggregated", {}).items():
        corr_tot = f"{stats['correct']}/{stats['total']}"
        our_m = f"{stats['our_score_mean']:.4f}"
        our_s = f"{stats['our_score_std']:.4f}"
        min_m = f"{stats['minerva_score_mean']:.4f}" if stats["minerva_score_mean"] is not None else "N/A"
        min_s = f"{stats['minerva_score_std']:.4f}" if stats["minerva_score_std"] is not None else "N/A"
        pf = int(stats["parse_failures"])
        tr = int(stats["truncated"])
        api_e = int(stats["api_errors"])
        sc_e = int(stats["scorer_errors"])

        rt = reason_total.get(tid, 0)
        rn = reason_nonnull.get(tid, 0)
        r_share = (rn / rt) if rt else 0.0
        r_pct = f"{100.0 * r_share:6.1f}%"

        print(
            f"{tid:<16}{corr_tot:>11}{our_m:>10}{our_s:>9}"
            f"{min_m:>10}{min_s:>9}{pf:>6}{tr:>7}{api_e:>6}{sc_e:>8}{r_pct:>8}"
        )
        md_lines.append(
            f"| {tid} | {corr_tot} | {our_m} | {our_s} | {min_m} | {min_s} | "
            f"{pf} | {tr} | {api_e} | {sc_e} | {r_share:.4f} ({rn}/{rt}) |"
        )
        model_record["benchmarks"][tid] = {
            **stats,
            "reasoning_nonnull": rn,
            "reasoning_total": rt,
            "reasoning_share": round(r_share, 6),
        }

    md_lines.append("")
    json_models.append(model_record)

summary_md_path.write_text("\n".join(md_lines), encoding="utf-8")
summary_json_path.write_text(
    json.dumps(
        {
            "git_commit": git_commit,
            "git_dirty": git_dirty,
            "config": str(config_path),
            "only_models": raw_filter or "ALL",
            "benchmark": benchmark_arg,
            "out_root": str(out_root),
            "muse_reasoning_strength": muse_reasoning_strength,
            "qwen38_reasoning_effort": qwen38_reasoning_effort,
            "seeds": [int(s) for s in seeds_arg.split(",") if s.strip()],
            "max_tokens": max_tokens,
            "concurrency": concurrency,
            "max_model_len": max_model_len,
            "server_seed": server_seed,
            "models": json_models,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
print(f"\nWrote {summary_md_path} and {summary_json_path}")
PY

exit "$ANY_FAILED"
