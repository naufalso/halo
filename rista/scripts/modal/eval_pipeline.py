"""Modal app: the Stage 5 checkpoint eval of scripts/slurm/stage5_eval_checkpoint.sbatch (KIND=full) on one H200.

Run on Modal: cap-5 smokes (Dec 11, Dec 12) and the full dev,general eval of RL v5 GRPO checkpoint-50 (Dec 12,
2,827 s, about 4.90 USD); the final part has not run here. End to end with upload, download and finish:
scripts/slurm/modal_eval_ckpt.sbatch and docs/stages/modal_rerun.md. Only the GPU part moves: vLLM serves the checkpoint and ``python -m cybercti.eval``
scores the prepared items, with the sbatch's flags and defaults. The items are prepared on the cluster
(``scripts/modal/eval_inputs.sh stage``) and uploaded; ``run_meta.json`` and ``report.md`` are made on the cluster
afterwards (``scripts/modal/eval_inputs.sh finish``), from the downloaded predictions and the downloaded checkpoint.

Packages: the image installs the frozen package lists of the two cluster venvs (``configs/modal/eval_vllm_requirements.txt``
from ``.venv-vllm``: vLLM 0.32.0, torch 2.13.0 cu130; ``configs/modal/eval_client_requirements.txt`` from ``.venv``
without torch), each in its own venv, so server and client match the cluster runs package for package.

Volumes: ``cybercti-runs`` at /runs (checkpoints of halo_pipeline.py train runs, the uploaded inputs, the results
under /runs/<tag>/eval/<run name>), ``cybercti-hf-cache`` at /cache (base tokenizer files uploaded to TOKENIZER_DIR).

    modal run --detach scripts/modal/eval_pipeline.py::run_eval_ckpt --run-name su_v51_ep2_dev_modal \
        --ckpt /runs/v51/scaleup_sft_stage2_v51_ep2_full --inputs-local <staged dir> \
        --inputs-volume /runs/v51/eval_inputs/dev_general --parts dev,general --seeds 42,43,44
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
_IN_REPO = len(_HERE.parents) > 2
LOCAL_REPO = Path(os.environ.get("CYBERCTI_REPO_LOCAL") or (_HERE.parents[2] if _IN_REPO else "/nonexistent"))
LOCAL_CATALOGS = Path(os.environ.get("CYBERCTI_CATALOGS", "$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs"))

APP_NAME = "cybercti-eval"
CACHE_VOLUME = "cybercti-hf-cache"
RUNS_VOLUME = "cybercti-runs"
EVAL_TIMEOUT_S = 3 * 3600  # hard cost bound per call; on the cluster dev,general took 46 min, final 41 to 88 min
EVAL_GPU = "H200"
EVAL_CPU = 4.0
EVAL_MEMORY_MIB = 128 * 1024  # as the sbatch (--mem=128G); base serving peaked near 56 GB
# google/gemma-4-26B-A4B-it@4d7ae49: the non-weight files of the snapshot, which the sbatch passes as --tokenizer.
TOKENIZER_DIR = "/cache/tokenizer/gemma-4-26B-A4B-it/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TOKENIZER_SHA256 = {
    "chat_template.jinja": "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4",
    "config.json": "ed0c1eb3633de771906e9ba004a44cc5635bcc06ee2062077c3d2e88a50707d3",
    "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
}
# The sbatch defaults (SAMPLING=recommended, THINKING=on, KIND=full).
TEMP = "1.0"
EXTRA_BODY = '{"top_k": 64, "top_p": 0.95}'
MAX_TOKENS = "16384"
MAX_MODEL_LEN = "32768"
CONCURRENCY = "256"
GPU_MEM_UTIL = "0.90"
SERVER_SEED = "0"
PARSER = "gemma4"
CLIENT_MODEL = "ckpt"
PORT = 20000
PART_ORDER = ("dev", "final", "general", "t1", "cti")  # the sbatch order; dev and final use SEEDS, the rest seed 42

eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "build-essential")  # vLLM torch.compile builds Triton launchers with gcc at startup
    .add_local_file(LOCAL_REPO / "configs/modal/eval_vllm_requirements.txt", "/opt/req/vllm.txt", copy=True)
    .add_local_file(LOCAL_REPO / "configs/modal/eval_client_requirements.txt", "/opt/req/client.txt", copy=True)
    .run_commands(
        "python -m pip install --no-cache-dir uv==0.11.3",
        "uv venv --python 3.12 /opt/venv-vllm && uv pip install --python /opt/venv-vllm/bin/python --no-cache "
        "--no-deps -r /opt/req/vllm.txt",  # exact copy of the cluster venv (it has pins a resolver rejects)
        "uv venv --python 3.12 /opt/venv-main && uv pip install --python /opt/venv-main/bin/python --no-cache "
        "--no-deps -r /opt/req/client.txt",
    )
    .env({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "PYTHONNOUSERSITE": "1"})
    .add_local_dir(LOCAL_REPO / "src", "/opt/cybercti/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(LOCAL_REPO / "configs", "/opt/cybercti/configs", copy=True)
    .add_local_dir(LOCAL_CATALOGS, "/opt/cybercti/catalogs", copy=True)
)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, version=2)
runs = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True, version=2)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def _bench_list(inputs_volume: str, inputs_local: str, part: str, only: str) -> str:
    """The part's benchmark list with the cluster staging prefix replaced by the volume path, kept to ONLY."""
    raw = (Path(inputs_volume) / "inputs" / f"{part}_benchmarks.txt").read_text().strip()
    out = []
    for p in [x for x in raw.split(",") if x]:
        if not p.startswith(inputs_local.rstrip("/") + "/"):
            raise RuntimeError(f"{part}: {p} is not under the staged folder {inputs_local}")
        q = inputs_volume.rstrip("/") + p[len(inputs_local.rstrip("/")):]
        if not Path(q).is_file():
            raise RuntimeError(f"{part}: {q} missing on the volume")
        name = Path(q).name.removesuffix(".jsonl").removesuffix("_dev.clean")
        if not only or name in only.split(","):
            out.append(q)
    return ",".join(out)


@app.function(image=eval_image, gpu=EVAL_GPU, cpu=EVAL_CPU, memory=EVAL_MEMORY_MIB,
              volumes={"/cache": hf_cache, "/runs": runs}, timeout=EVAL_TIMEOUT_S, retries=0)
def eval_ckpt(run_name: str, ckpt: str, inputs_volume: str, inputs_local: str, parts: str, seeds: str,
              out_root: str, only: str = "", git_commit: str = "") -> dict:
    t0 = time.time()
    hf_cache.reload()
    runs.reload()
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], check=False)
    ck = Path(ckpt)
    if not (ck / "config.json").is_file():
        subs = sorted(ck.glob("checkpoint-*"))
        if len(subs) != 1:
            raise RuntimeError(f"{ckpt}: expected one checkpoint-* folder, found {[s.name for s in subs]}")
        ck = subs[0]
    for fname, want in TOKENIZER_SHA256.items():
        got = _sha256(Path(TOKENIZER_DIR) / fname)
        if got != want:
            raise RuntimeError(f"{TOKENIZER_DIR}/{fname}: sha256 {got}, expected {want}")
    out = Path(out_root) / run_name
    out.mkdir(parents=True, exist_ok=False)
    plist = [p for p in parts.split(",") if p]
    if set(plist) - set(PART_ORDER):
        raise RuntimeError(f"parts must be among {PART_ORDER}")
    benches = {p: _bench_list(inputs_volume, inputs_local, p, only) for p in PART_ORDER if p in plist}
    (out / "modal_eval.json").write_text(json.dumps({
        "run_name": run_name, "git_commit": git_commit, "ckpt": str(ck), "inputs_volume": inputs_volume,
        "inputs_local": inputs_local, "parts": plist, "seeds": seeds, "only": only, "benchmarks": benches, "started": time.strftime("%F %T %z"),
        "serve": {"temp": TEMP, "extra_body": EXTRA_BODY, "max_tokens": MAX_TOKENS, "max_model_len": MAX_MODEL_LEN,
                  "concurrency": CONCURRENCY, "gpu_mem_util": GPU_MEM_UTIL, "server_seed": SERVER_SEED}},
        indent=1))
    venv = "/opt/venv-vllm"
    cuda = f"{venv}/lib/python3.12/site-packages/nvidia/cu13"
    jobcache = "/tmp/s5eval"
    env = dict(os.environ, CUDA_HOME=cuda, PATH=f"{cuda}/bin:{venv}/bin:{os.environ.get('PATH', '')}",
               LD_LIBRARY_PATH=f"{cuda}/lib:{os.environ.get('LD_LIBRARY_PATH', '')}".rstrip(":"),
               VLLM_WORKER_MULTIPROC_METHOD="spawn", VLLM_USE_FLASHINFER_SAMPLER="0",
               TRITON_CACHE_DIR=f"{jobcache}/triton", TORCHINDUCTOR_CACHE_DIR=f"{jobcache}/torchinductor",
               TORCH_EXTENSIONS_DIR=f"{jobcache}/torch_extensions", VLLM_CACHE_ROOT=f"{jobcache}/vllm")
    vllm_log = out / "vllm.log"
    cmd = [f"{venv}/bin/vllm", "serve", str(ck), "--served-model-name", CLIENT_MODEL, "--tokenizer", TOKENIZER_DIR,
           "--port", str(PORT), "--max-model-len", MAX_MODEL_LEN, "--gpu-memory-utilization", GPU_MEM_UTIL,
           "--max-num-seqs", CONCURRENCY, "--seed", SERVER_SEED, "--reasoning-parser", PARSER,
           "--language-model-only", "--default-chat-template-kwargs", '{"enable_thinking": true}']
    rc_all = 0
    with open(vllm_log, "wb") as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for i in range(361):
            try:
                body = urllib.request.urlopen(f"http://localhost:{PORT}/v1/models", timeout=5).read()
                break
            except OSError:
                if server.poll() is not None:
                    raise RuntimeError(f"vLLM exited early ({server.returncode}); see {vllm_log}") from None
                if i == 360:
                    raise RuntimeError("vLLM not ready after 30 min") from None
                time.sleep(5)
        (out / "served_models.json").write_bytes(body)
        ids = [m["id"] for m in json.loads(body)["data"]]
        if CLIENT_MODEL not in ids:  # a wrong model would silently score something else
            raise RuntimeError(f"served models {ids} lack {CLIENT_MODEL}")
        print(f"[eval] server ready after {time.time() - t0:.0f} s", flush=True)
        cenv = dict(os.environ, PYTHONPATH="/opt/cybercti/src", CYBERCTI_TASKS_CONFIG="/opt/cybercti/configs/tasks.yaml",
                    OPENAI_API_KEY="local")
        for part, blist in benches.items():
            if not blist:
                continue
            part_seeds = seeds if part in ("dev", "final") else "42"
            ccmd = ["/opt/venv-main/bin/python", "-m", "cybercti.eval", "--benchmark", blist,
                    "--catalog-dir", "/opt/cybercti/catalogs", "--model", CLIENT_MODEL,
                    "--base-url", f"http://localhost:{PORT}/v1", "--api-key-env", "OPENAI_API_KEY",
                    "--seeds", part_seeds, "--temperature", TEMP, "--max-tokens", MAX_TOKENS,
                    "--concurrency", CONCURRENCY, "--reasoning-parser", PARSER, "--extra-body", EXTRA_BODY,
                    "--output-dir", str(out / part)]
            rc = subprocess.run(ccmd, env=cenv, cwd="/opt/cybercti", check=False).returncode
            print(f"[eval] {part} done (exit {rc}) at +{time.time() - t0:.0f} s", flush=True)
            rc_all = rc_all or rc
            runs.commit()
    finally:
        if server.poll() is None:
            try:
                os.killpg(server.pid, 15)
                server.wait(timeout=60)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(server.pid, 9)
                except ProcessLookupError:
                    pass
        res = {"modal": True, "seconds": round(time.time() - t0), "exit": rc_all, "ckpt": str(ck)}
        (out / "job.json").write_text(json.dumps(res))
        runs.commit()
    return res


@app.local_entrypoint()
def run_eval_ckpt(run_name: str, ckpt: str, inputs_local: str, inputs_volume: str, parts: str, seeds: str,
                  tag: str = "v51", only: str = "") -> None:
    dirty = subprocess.run(["git", "-C", str(LOCAL_REPO), "status", "--porcelain", "--", "src", "configs",
                            "scripts/modal"], capture_output=True, text=True, check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"repo {LOCAL_REPO} has uncommitted changes under src, configs or scripts/modal")
    for p in parts.split(","):
        f = Path(inputs_local) / "inputs" / f"{p}_benchmarks.txt"
        if not f.is_file():
            raise SystemExit(f"{f} missing: stage the inputs with scripts/modal/eval_inputs.sh stage")
    if not os.path.isabs(inputs_local):
        raise SystemExit("--inputs-local must be the absolute path the staged benchmark lists name")
    if not ckpt.startswith(f"/runs/{tag}/") or not inputs_volume.startswith(f"/runs/{tag}/"):
        raise SystemExit(f"ckpt and inputs-volume must be under /runs/{tag}/")
    head = subprocess.run(["git", "-C", str(LOCAL_REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    print(eval_ckpt.remote(run_name=run_name, ckpt=ckpt, inputs_volume=inputs_volume, inputs_local=inputs_local,
                           parts=parts, seeds=seeds, out_root=f"/runs/{tag}/eval", only=only, git_commit=head))


if __name__ == "__main__":
    sys.exit("run with: modal run scripts/modal/eval_pipeline.py::run_eval_ckpt ...")
