#!/bin/bash
#SBATCH --job-name=cybercti-s5rl-serve
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
# Stage 5 RL (worker L; copy of worker T's stage5_compare_serve_check.sbatch with this worktree as cwd): check that a full Halo checkpoint loads and serves. Records the
# checkpoint's size, files, config dtype and tensor dtypes, then serves it with vLLM exactly as the
# eval worker's stage5_eval_checkpoint.sbatch does for KIND=full (base snapshot tokenizer, thinking on,
# gemma4 reasoning parser) and asks short questions. Not an evaluation.
# Usage: CKPT=<checkpoint dir> [OUTF=<json>] sbatch scripts/slurm/stage5_rl_serve_check.sbatch
# Six questions, four seeds each, sampled as the eval worker samples (temperature 1.0, top_p 0.95, top_k 64);
# a reply whose reasoning is at least 1,000 characters and compresses below 12% with zlib is counted as a loop.
# PASS needs every reply to finish with `stop` and non-empty content; loops are counted, not failed.
set -euo pipefail
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$REPO"
: "${CKPT:?set CKPT}"
[ -f "$CKPT/config.json" ] || { echo "ERROR: no config.json in $CKPT"; ls -la "$CKPT"; exit 1; }
MAIN_REPO=$PROJECT_DIR/workspace/CyberCTI
VENV_VLLM="$MAIN_REPO/.venv-vllm"
PY_VLLM="$VENV_VLLM/bin/python"
BASE_SNAPSHOT=$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52
OUTF="${OUTF:-${CKPT%/}.serve_check.json}"
JOB_TAG="${SLURM_JOB_ID:-local}"
JOBCACHE="${SLURM_TMPDIR:-/tmp}/cybercti-s5rl-serve-${JOB_TAG}"
export HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TRITON_CACHE_DIR="$JOBCACHE/triton" TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/torchinductor"
export TORCH_EXTENSIONS_DIR="$JOBCACHE/torch_extensions" VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$VLLM_CACHE_ROOT"
export CUDA_HOME="$VENV_VLLM/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$VENV_VLLM/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
VLLM_PID=""
cleanup() {
    if [ -n "$VLLM_PID" ]; then
        kill -TERM -- "-$VLLM_PID" 2>/dev/null || kill -TERM "$VLLM_PID" 2>/dev/null || true
        for _ in $(seq 1 15); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
    fi
    rm -rf "$JOBCACHE"
}
trap cleanup EXIT
T0=$(date +%s)
stamp() { echo "[$(date +%T)] +$(( $(date +%s) - T0 ))s $*"; }
echo "host=$(hostname) job=$JOB_TAG ckpt=$CKPT commit=$(git --no-optional-locks rev-parse --short HEAD)"
du -sh "$CKPT"; ls "$CKPT" | head -40
"$PY_VLLM" -I - "$CKPT" <<'EOF'
import collections, json, struct, sys
from pathlib import Path
d = Path(sys.argv[1])
cfg = json.loads((d / "config.json").read_text())
tc = cfg.get("text_config", {})
print("config dtype:", cfg.get("dtype", cfg.get("torch_dtype")), "text_config dtype:", tc.get("dtype", tc.get("torch_dtype")),
      "architectures:", cfg.get("architectures"))
dt, nbytes, n = collections.Counter(), collections.Counter(), 0
for f in sorted(d.glob("*.safetensors")):
    with open(f, "rb") as fh:
        hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        n += 1
        kind = "expert" if ".experts." in k else "other"
        dt[(kind, v["dtype"])] += 1
        nbytes[(kind, v["dtype"])] += v["data_offsets"][1] - v["data_offsets"][0]
print("tensors:", n)
for k in sorted(dt):
    print(f"  {k[0]:6s} {k[1]:5s} tensors {dt[k]:5d}  {nbytes[k] / 1e9:7.2f} GB")
EOF
stamp "header check done"

PORT=$((20000 + (${SLURM_JOB_ID:-$$} % 9000)))
LOG="slurm_logs/vllm-s5rl-serve-${JOB_TAG}.log"
setsid "$VENV_VLLM/bin/vllm" serve "$CKPT" --served-model-name ckpt --tokenizer "$BASE_SNAPSHOT" --port "$PORT" \
    --max-model-len 8192 --gpu-memory-utilization 0.90 --max-num-seqs 8 --seed 0 \
    --reasoning-parser gemma4 --language-model-only \
    --default-chat-template-kwargs '{"enable_thinking": true}' > "$LOG" 2>&1 &
VLLM_PID=$!
for i in $(seq 1 240); do
    if curl -sf "http://localhost:$PORT/v1/models" >/dev/null; then stamp "server ready"; break; fi
    if ! kill -0 "$VLLM_PID" 2>/dev/null; then echo "ERROR: vLLM exited early"; tail -n 60 "$LOG"; exit 1; fi
    [ "$i" -eq 240 ] && { echo "ERROR: vLLM not ready after 20 min"; tail -n 60 "$LOG"; exit 1; }
    sleep 5
done
grep -i -E "loading weights took|model loading took|dtype" "$LOG" | head -5 || true
"$PY_VLLM" -I - "$PORT" "$OUTF" <<'EOF'
import json, sys, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
port, outf = sys.argv[1], sys.argv[2]
qs = ["Which MITRE ATT&CK technique ID covers the use of PowerShell to run commands? Reply with the ID only.",
      "What is 17 times 23? Reply with the number only.",
      "Which CWE ID describes SQL injection? Reply with the ID only.",
      "In one sentence, what does MITRE ATT&CK technique T1566 describe?",
      "Give two MITRE ATT&CK mitigation IDs (Mxxxx) that reduce the risk of phishing. Reply as a JSON list.",
      "What is the capital of France? Reply with one word."]
SEEDS = [0, 1, 2, 3]


def ask(qs_seed):
    q, seed = qs_seed
    body = {"model": "ckpt", "messages": [{"role": "user", "content": q}], "max_tokens": 4096,
            "temperature": 1.0, "top_p": 0.95, "top_k": 64, "seed": seed}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    c = r["choices"][0]
    m = c["message"]
    reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
    ratio = len(zlib.compress(reasoning.encode())) / max(1, len(reasoning.encode()))
    loop = len(reasoning) >= 1000 and ratio < 0.12
    return {"question": q, "seed": seed, "content": m.get("content"), "reasoning_chars": len(reasoning),
            "reasoning_zlib_ratio": round(ratio, 3), "loop": loop,
            "ascii_share": round(sum(ch.isascii() for ch in reasoning) / max(1, len(reasoning)), 3),
            "reasoning_head": reasoning[:200], "finish_reason": c["finish_reason"],
            "completion_tokens": r["usage"]["completion_tokens"]}


with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(ask, [(q, s) for q in qs for s in SEEDS]))
ok = all(bool((x["content"] or "").strip()) and x["finish_reason"] == "stop" for x in res)
loops = sum(x["loop"] for x in res)
json.dump({"ok": ok, "loops": loops, "replies": res}, open(outf, "w"), indent=2)
for x in res:
    print(f"seed {x['seed']} finish {x['finish_reason']} reasoning {x['reasoning_chars']} zlib {x['reasoning_zlib_ratio']} "
          f"ascii {x['ascii_share']} loop {x['loop']} | {x['question'][:40]} -> {(x['content'] or '')[:60]!r}")
print(f"replies {len(res)}, loops {loops}, median reasoning chars {sorted(x['reasoning_chars'] for x in res)[len(res) // 2]}")
print("SERVE CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF
stamp "done"
