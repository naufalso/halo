"""Modal app for the CyberCTI final rerun: Halo full fine-tuning of Gemma 4 26B-A4B on H200s.

Read docs/stages/modal_rerun.md first. The work itself is in ``cybercti.halo_rerun`` (no Modal import), which the
cluster rehearsal runs in the same image and layout; this file only wraps it.

Functions (all in the Halo trainer image, pinned by digest, with the Halo checkout the cluster uses at /workspace):

- ``prepare`` (CPU): model at its pinned revision and every dataset Parquet file at its pinned Hub commit into the
  volume ``cybercti-hf-cache``; sha256 checked against data/manifests/datasets.yaml.
- ``train_chain`` (H200:4): mid-training, SFT Stage 1, SFT Stage 2, each a cluster Halo config converted by changing
  paths only, each starting from the previous stage's last checkpoint, outputs on the volume ``cybercti-runs``.
  Stage-level resume (a stage with a done marker is skipped), cost guard (estimate printed before each stage; a stage
  is stopped at 1.2 times its estimated wall time), W&B online.
- ``rl`` (H200:4 trainer) plus ``rl_rollout_server`` (H200:2, Halo vLLM image): UNVERIFIED. Halo documents no Modal
  recipe for online GRPO; the trainer and the rollout server are separate images, so they run as two containers on
  Modal's IPv6 container network (i6pn). Refuses to start without ``--confirm-unverified``.

Commands (from the repo root, with the Modal client venv; see the doc for the full order):
    modal run scripts/modal/halo_pipeline.py::run_prepare
    modal run scripts/modal/halo_pipeline.py::run_train_chain --tag final
The default chain is configs/modal/chain_final_a.yaml (branch A); branch B (knowledge continuation after
mid-training) is configs/modal/chain_final_b.yaml, passed with --chain. Both chains share the mid-training config
and output folder, so with the same --tag the second chain skips mid-training by its done marker.
Secrets are referenced by name only: ``cybercti-hf`` (HF_TOKEN) and ``cybercti-wandb`` (WANDB_API_KEY).
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import modal

# --- Pins -----------------------------------------------------------------------------------------------------------
# public.ecr.aws/whitecircle/halo:hopper-1.3.0, the image the cluster SIF was pulled from on Dec 5
# ($PROJECT_DIR/containers/halo_hopper-1.3.0.sif: revision 14a6ce319, created 2026-12-01, version 1.3.0, the same
# labels as this digest's config). Do not use the moving tag `hopper`: it is Halo 1.3.1 since Dec 9.
HALO_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
# public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 (the release pin of the cluster's halo_vllm-0.32.0.sif).
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo@sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db"
# The Halo checkout the cluster binds over /workspace (halo-private, v1.3.0-112-g9484e38a). The image's own
# /workspace (Halo 1.3.0) is kept at /opt/halo-1.3.0-workspace and this checkout is copied to /workspace.
HALO_COMMIT = "9484e38a"

_HERE = Path(__file__).resolve()
_IN_REPO = len(_HERE.parents) > 2
LOCAL_REPO = Path(os.environ.get("CYBERCTI_REPO_LOCAL") or (_HERE.parents[2] if _IN_REPO else "/nonexistent"))
LOCAL_HALO = Path(os.environ.get("HALO_CHECKOUT", "$PROJECT_DIR/workspace/halo-competition/halo-private"))
LOCAL_CATALOGS = Path(os.environ.get("CYBERCTI_CATALOGS", "$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs"))

APP_NAME = "cybercti-halo-rerun"
CACHE_VOLUME = "cybercti-hf-cache"
RUNS_VOLUME = "cybercti-runs"
HOUR = 3600
PREPARE_TIMEOUT_S = 3 * HOUR
TRAIN_TIMEOUT_S = 24 * HOUR  # Modal's maximum; the per-stage cost guard is the tighter bound
RL_TIMEOUT_S = 24 * HOUR
TRAIN_GPU = "H200:4"
TRAIN_CPU = 16.0  # physical cores (billed per core)
TRAIN_MEMORY_MIB = 192 * 1024  # the cluster runs these stages in 192G
RL_SERVER_GPU = "H200:2"

# --- Images ---------------------------------------------------------------------------------------------------------

halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])  # drop NGC's banner entrypoint
    .run_commands("mv /workspace /opt/halo-1.3.0-workspace && mkdir -p /workspace")
    .env({
        "PYTHONPATH": "/workspace:/opt/cybercti/src",
        "CYBERCTI_REPO": "/opt/cybercti",
        "HF_HOME": "/cache/hf",
        "HF_DATASETS_CACHE": "/tmp/hf_datasets",  # container disk, as the cluster's node-local cache
        "TMPDIR": "/tmp/halo",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "HALO_IN_CONTAINER": "1",
        "PYTHONNOUSERSITE": "1",
    })
    .add_local_dir(LOCAL_HALO, "/workspace", copy=True, ignore=[".git", "**/__pycache__", "**/*.pyc"])
    .add_local_dir(LOCAL_REPO / "src", "/opt/cybercti/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(LOCAL_REPO / "configs", "/opt/cybercti/configs", copy=True)
    .add_local_file(LOCAL_REPO / "data/manifests/datasets.yaml", "/opt/cybercti/data/manifests/datasets.yaml",
                    copy=True)
    .add_local_file(LOCAL_REPO / "scripts/stage5_rl_online.py", "/opt/cybercti/scripts/stage5_rl_online.py",
                    copy=True)
    .add_local_dir(LOCAL_REPO / "scripts/modal", "/opt/cybercti/scripts/modal", copy=True,
                   ignore=["**/__pycache__"])
    .add_local_dir(LOCAL_CATALOGS, "/opt/cybercti/catalogs", copy=True)
)

# Halo's vLLM image fails Modal's startup on Image Builder 2025.06 unless the Modal client is in the image
# (Halo human-docs/modal.md, "Serving with vLLM"). Keep the image's PYTHONPATH so the weight-sync patches load.
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": "/cache/hf", "HF_HUB_OFFLINE": "1", "VLLM_SERVER_DEV_MODE": "1"})
)

app = modal.App(APP_NAME)
hf_cache = modal.Volume.from_name(CACHE_VOLUME, create_if_missing=True, version=2)
runs = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True, version=2)
HF_SECRET = modal.Secret.from_name("cybercti-hf", required_keys=["HF_TOKEN"])
WANDB_SECRET = modal.Secret.from_name("cybercti-wandb", required_keys=["WANDB_API_KEY"])
RENDEZVOUS = modal.Dict.from_name("cybercti-rl-rendezvous", create_if_missing=True)


# --- Remote functions -----------------------------------------------------------------------------------------------


@app.function(image=halo_image, cpu=8.0, memory=32 * 1024, volumes={"/cache": hf_cache}, secrets=[HF_SECRET],
              timeout=PREPARE_TIMEOUT_S, retries=0)
def prepare(chain: str = "configs/modal/chain_final_a.yaml", stages: str = "", with_model: bool = True) -> dict:
    from cybercti import halo_rerun as hr

    os.environ["HF_HUB_OFFLINE"] = "0"
    spec = hr.load_chain(f"{hr.REPO_ROOT}/{chain}")
    try:
        return hr.prepare(spec, stages=stages or None, with_model=with_model)
    finally:
        hf_cache.commit()


@app.function(image=halo_image, gpu=TRAIN_GPU, cpu=TRAIN_CPU, memory=TRAIN_MEMORY_MIB,
              volumes={"/cache": hf_cache, "/runs": runs}, secrets=[WANDB_SECRET], timeout=TRAIN_TIMEOUT_S,
              retries=0)
def train_chain(chain: str = "configs/modal/chain_final_a.yaml", tag: str = "final", stages: str = "",
                max_steps: int = 0, run_name_suffix: str = "", meta: dict | None = None,
                set_aside_stopped: bool = False) -> list:
    from cybercti import halo_rerun as hr

    os.environ.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "online",
                       "WANDB_DIR": f"/runs/{tag}/wandb"})
    Path(f"/runs/{tag}/wandb").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo").mkdir(parents=True, exist_ok=True)
    hf_cache.reload()
    runs.reload()
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], check=False)
    spec = hr.load_chain(f"{hr.REPO_ROOT}/{chain}")
    return hr.run_chain(spec, tag=tag, stages=stages or None, max_steps=max_steps or None,
                        run_name_suffix=run_name_suffix, on_stage_end=runs.commit, meta=meta,
                        set_aside_stopped=set_aside_stopped)


@app.function(image=halo_image, gpu=TRAIN_GPU, cpu=TRAIN_CPU, memory=TRAIN_MEMORY_MIB,
              volumes={"/cache": hf_cache, "/runs": runs}, secrets=[WANDB_SECRET], timeout=TRAIN_TIMEOUT_S,
              retries=0)
def train_from_ckpt(run: str, runs_file: str = "configs/modal/from_ckpt_v51.yaml", tag: str = "v51",
                    max_steps: int = 0, run_name_suffix: str = "", out_suffix: str = "", startup_min: float = 0,
                    meta: dict | None = None, set_aside_stopped: bool = False) -> dict:
    """One SFT run from an uploaded cluster checkpoint on uploaded cluster JSONL (cybercti.halo_from_ckpt), e.g.
    SFT Stage 2 v5.1 from SFT Stage 1 v3. Upload the checkpoint and data first (docs: outputs/coordinator/
    modal_v51_plan.md)."""
    from cybercti import halo_from_ckpt as hfc

    os.environ.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "online",
                       "WANDB_DIR": f"/runs/{tag}/wandb"})
    Path(f"/runs/{tag}/wandb").mkdir(parents=True, exist_ok=True)
    Path("/tmp/halo").mkdir(parents=True, exist_ok=True)
    hf_cache.reload()
    runs.reload()
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], check=False)
    spec = hfc.load_runs(f"/opt/cybercti/{runs_file}")
    return hfc.run_from_ckpt(spec, run, tag=tag, max_steps=max_steps or None, run_name_suffix=run_name_suffix,
                             out_suffix=out_suffix, startup_min=startup_min, meta=meta,
                             set_aside_stopped=set_aside_stopped, on_end=runs.commit)


def rl_rollout_server(key: str, start: str, port: int = 8000, tp: int = 2) -> int:
    """UNVERIFIED. The Halo vLLM rollout server with the flags of scripts/slurm/stage5_rl_train_tp2.sbatch, its IPv6
    address published under ``key`` in the rendezvous Dict; runs until the trainer sets ``<key>:done``."""
    import socket

    tok = "/cache/hf/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    cmd = ["vllm", "serve", start, "--host", "::", "--port", str(port), "--tokenizer", tok,
           "--tensor-parallel-size", str(tp), "--gpu-memory-utilization", "0.85", "--dtype", "auto",
           "--max-model-len", "16384", "--weight-transfer-config", '{"backend": "nccl"}', "--moe-backend", "triton",
           "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs", "--enable-prefix-caching",
           "--seed", "0"]
    proc = subprocess.Popen(cmd)
    addrs = {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET6)}
    RENDEZVOUS[key] = {"addrs": sorted(addrs), "port": port, "started": time.time()}
    while proc.poll() is None and not RENDEZVOUS.get(f"{key}:done"):
        time.sleep(15)
    if proc.poll() is None:
        proc.terminate()
        proc.wait(timeout=120)
    return proc.returncode or 0


# Dec 11: Modal cannot read the Python version of the Halo vLLM image ("unable to determine the version of Python"),
# and `modal run` builds the image of every registered function, so registering the rollout server broke every
# entrypoint, including train_from_ckpt. It is registered only when CYBERCTI_MODAL_RL=1 (RL on Modal is unverified
# anyway); `rl` needs it, so run RL with that variable set after fixing the image.
ENABLE_RL_SERVER = os.environ.get("CYBERCTI_MODAL_RL") == "1"
if ENABLE_RL_SERVER:
    rl_rollout_server = app.function(image=vllm_image, gpu=RL_SERVER_GPU, cpu=8.0, memory=128 * 1024,
                                     volumes={"/cache": hf_cache, "/runs": runs}, timeout=RL_TIMEOUT_S, retries=0,
                                     i6pn=True)(rl_rollout_server)


@app.function(image=halo_image, gpu=TRAIN_GPU, cpu=TRAIN_CPU, memory=TRAIN_MEMORY_MIB,
              volumes={"/cache": hf_cache, "/runs": runs}, secrets=[WANDB_SECRET], timeout=RL_TIMEOUT_S, retries=0,
              i6pn=True)
def rl(rl_config: str, steps: int, est_hours: float, chain: str = "configs/modal/chain_final_a.yaml",
       tag: str = "final", confirm_unverified: bool = False) -> dict:
    """UNVERIFIED online GRPO: trainer (EP=4 on this container's 4 H200) plus a rollout server container."""
    if not confirm_unverified:
        raise RuntimeError("rl on Modal is unverified (docs/stages/modal_rerun.md); pass --confirm-unverified")
    from cybercti import halo_rerun as hr

    os.environ.update({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "WANDB_MODE": "online",
                       "WANDB_DIR": f"/runs/{tag}/wandb"})
    spec = hr.load_chain(f"{hr.REPO_ROOT}/{chain}")
    manifest = hr.load_manifest(f"{hr.REPO_ROOT}/data/manifests/datasets.yaml")
    last = hr.prepare_stage_config(spec, spec.stages[-1], tag=tag, repo=hr.REPO_ROOT, manifest=manifest)
    stage = hr.Stage(name="rl", cluster_config=rl_config, datasets=["rlvr_v2"], gpus=4,
                     estimate={"steps_per_epoch": steps, "sec_per_step": est_hours * HOUR / max(1, steps),
                               "startup_min": 0, "save_min": 0}, cpu=TRAIN_CPU, memory_gib=TRAIN_MEMORY_MIB / 1024)
    ps = hr.prepare_stage_config(spec, stage, tag=tag, repo=hr.REPO_ROOT, manifest=manifest)
    start = hr.resolve_init(ps, last)
    out = f"/runs/{tag}/rl_{Path(rl_config).stem}"
    logs = Path(f"{out}.joblogs")
    logs.mkdir(parents=True, exist_ok=False)
    (logs / "config.yaml").write_text(ps.text.replace(f"model_name_or_path: {ps.cfg['model_name_or_path']}",
                                                      f"model_name_or_path: {start}"))
    key = f"{tag}-{int(time.time())}"
    server = rl_rollout_server.spawn(key, start)
    t0 = time.time()
    while not RENDEZVOUS.get(key):
        if time.time() - t0 > 1800:
            raise RuntimeError("rollout server did not publish an address in 30 min")
        time.sleep(10)
    info = RENDEZVOUS[key]
    host = info["addrs"][0]
    import urllib.request

    for _ in range(360):
        try:
            urllib.request.urlopen(f"http://[{host}]:{info['port']}/health", timeout=5)
            break
        except OSError:
            time.sleep(5)
    est = hr.estimate_stage({"max_steps": steps}, stage)
    print(hr.format_estimate(est), flush=True)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
           "/opt/cybercti/scripts/stage5_rl_online.py", str(logs / "config.yaml"), f"--max_steps={steps}",
           f"--output_dir={out}", f"--vllm_server_host={host}", f"--vllm_server_port={info['port']}",
           f"--vllm_group_port={info['port'] + 10000}"]
    env = dict(os.environ, CYBERCTI_RL_LOG_DIR=str(logs / "rewards"), HALO_VLLM_GENERATION_TIMEOUT_SECONDS="3600",
               DIST_NCCL_TIMEOUT_MINUTES="60", OMP_NUM_THREADS="4")
    try:
        rc, wall, guarded = hr.run_guarded(cmd, limit_s=est["guard_s"], log_path=logs / "train.log",
                                           cwd=hr.HALO_ROOT, env=env)
    finally:
        RENDEZVOUS[f"{key}:done"] = True
        runs.commit()
    server.get(timeout=300)
    return {"rc": rc, "wall_s": round(wall), "guard_stopped": guarded, "out": out}


# --- Local entrypoints (run on the machine that calls `modal run`) -----------------------------------------------------


def _local_meta() -> dict:
    """Git state of this repo and of the Halo checkout, checked before anything is sent to Modal."""

    def git(path: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True,
                              check=True).stdout.strip()

    halo_head = git(LOCAL_HALO, "rev-parse", "HEAD")
    if not halo_head.startswith(HALO_COMMIT):
        # A later commit is accepted only when it changes nothing the trainer reads (the checkout moved to 24577140
        # on Dec 10 with a docs-only commit, competition/docs/SUBMISSION_CHECKLIST.md).
        trained = ("halo", "scripts", "jinja-templates")
        ok = subprocess.run(["git", "-C", str(LOCAL_HALO), "merge-base", "--is-ancestor", HALO_COMMIT, halo_head],
                            capture_output=True, check=False).returncode == 0
        if not ok or git(LOCAL_HALO, "diff", "--name-only", HALO_COMMIT, halo_head, "--", *trained):
            raise SystemExit(f"Halo checkout {LOCAL_HALO} is at {halo_head[:8]}, expected {HALO_COMMIT} or a later "
                             f"commit with no change under halo/, scripts/ or jinja-templates/")
    if git(LOCAL_HALO, "status", "--porcelain", "--", "halo", "scripts", "jinja-templates"):
        raise SystemExit(f"Halo checkout {LOCAL_HALO} has local changes under halo/, scripts/ or jinja-templates/")
    dirty = git(LOCAL_REPO, "status", "--porcelain", "--", "src", "scripts", "configs", "data/manifests")
    if dirty:
        raise SystemExit(f"repo {LOCAL_REPO} has uncommitted changes under src, scripts, configs or data/manifests")
    sys.path.insert(0, str(LOCAL_REPO / "src"))
    return {"git_commit": git(LOCAL_REPO, "rev-parse", "HEAD"), "halo_commit": halo_head, "halo_image": HALO_IMAGE,
            "submitted": time.strftime("%F %T %z")}


def _local_plan(chain: str, tag: str, stages: str, max_steps: int) -> float:
    from cybercti import halo_rerun as hr

    spec = hr.load_chain(LOCAL_REPO / chain)
    manifest = hr.load_manifest(LOCAL_REPO / "data/manifests/datasets.yaml")
    total_guard = total_usd = 0.0
    for s in spec.select(stages or None):
        ps = hr.prepare_stage_config(spec, s, tag=tag, repo=LOCAL_REPO, manifest=manifest)
        e = hr.estimate_stage(ps.cfg, s, max_steps or None)
        print(hr.format_estimate(e))
        total_guard += e["guard_s"]
        total_usd += e["usd"]
    print(f"[plan] chain {spec.name}, tag {tag}: about ${total_usd:.2f}; guard limits sum to "
          f"{total_guard / HOUR:.2f} h of the {TRAIN_TIMEOUT_S / HOUR:.0f} h function timeout")
    if total_guard > TRAIN_TIMEOUT_S - 1800:
        raise SystemExit("the selected stages may not fit one function call; run them with --stages in two calls "
                         "(a finished stage is skipped by its done marker)")
    return total_usd


@app.local_entrypoint()
def run_prepare(chain: str = "configs/modal/chain_final_a.yaml", stages: str = "", no_model: bool = False) -> None:
    _local_meta()
    print(prepare.remote(chain=chain, stages=stages, with_model=not no_model))


@app.local_entrypoint()
def run_train_chain(chain: str = "configs/modal/chain_final_a.yaml", tag: str = "final", stages: str = "",
                    max_steps: int = 0, run_name_suffix: str = "", set_aside_stopped: bool = False) -> None:
    meta = _local_meta()
    _local_plan(chain, tag, stages, max_steps)
    for r in train_chain.remote(chain=chain, tag=tag, stages=stages, max_steps=max_steps,
                                run_name_suffix=run_name_suffix, meta=meta, set_aside_stopped=set_aside_stopped):
        print(r)


@app.local_entrypoint()
def run_train_from_ckpt(run: str, tag: str = "v51", runs_file: str = "configs/modal/from_ckpt_v51.yaml",
                        max_steps: int = 0, run_name_suffix: str = "", out_suffix: str = "", startup_min: float = 0,
                        set_aside_stopped: bool = False) -> None:
    meta = _local_meta()
    from cybercti import halo_from_ckpt as hfc

    spec = hfc.load_runs(LOCAL_REPO / runs_file)
    # Cluster-side checks before anything is sent: conversion, SHA256SUMS agreement, the start checkpoint, estimate.
    hfc.local_plan(spec, [run], tag=tag, repo=LOCAL_REPO, max_steps=max_steps or None, out_suffix=out_suffix,
                   startup_min=startup_min)
    print(train_from_ckpt.remote(run=run, runs_file=runs_file, tag=tag, max_steps=max_steps,
                                 run_name_suffix=run_name_suffix, out_suffix=out_suffix, startup_min=startup_min,
                                 meta=meta, set_aside_stopped=set_aside_stopped))


@app.local_entrypoint()
def run_rl(rl_config: str, steps: int, est_hours: float, chain: str = "configs/modal/chain_final_a.yaml",
           tag: str = "final", confirm_unverified: bool = False) -> None:
    _local_meta()
    print(rl.remote(rl_config=rl_config, steps=steps, est_hours=est_hours, chain=chain, tag=tag,
                    confirm_unverified=confirm_unverified))
