"""Halo rerun on Modal: config conversion, data preparation, the stage chain and the cost guard.

Plain module with no ``modal`` import, so the same code runs in three places:

- ``scripts/modal/halo_pipeline.py`` wraps it as Modal functions in the Halo image;
- ``scripts/slurm/modal_rehearsal_*.sbatch`` run it in the same image under Apptainer on the cluster, with local
  folders bound at the Modal mount points (``/cache``, ``/runs``, ``/opt/cybercti``), so the converted configs are
  byte-identical to the ones Modal trains with;
- the tests (``tests/test_halo_rerun.py``) in the main ``.venv``.

Layout inside the container (Modal and rehearsal alike):

- ``/cache``: volume ``cybercti-hf-cache``. ``/cache/hf`` is ``HF_HOME`` (model snapshot at its pinned revision),
  ``/cache/data/<repo>/<revision>/<path>`` holds each dataset Parquet file at its pinned Hub commit.
- ``/runs``: volume ``cybercti-runs``. ``/runs/<tag>/<run>/`` is a stage's Halo ``output_dir`` and
  ``/runs/<tag>/<run>.joblogs/`` its logs, resolved config, plan and done marker.
- ``/opt/cybercti``: this repo's ``src``, ``configs``, the dataset manifest, ``scripts/stage5_rl_online.py`` and the
  eval catalogs (``/opt/cybercti/catalogs``).
- ``/workspace``: the Halo checkout the cluster binds there.

Configs for Modal are made from the cluster configs by ``convert_config_text``, which changes path values only
(``PATH_KEYS``) and replaces the ``dataset:`` list by the pinned Parquet files; ``validate_conversion`` checks that
every other key is unchanged and that no cluster path is left. Recipe overrides for a rehearsal (``max_steps``,
``run_name``) go on the trainer's command line, never through the converter.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CACHE_ROOT = "/cache"
RUNS_ROOT = "/runs"
REPO_ROOT = "/opt/cybercti"
HALO_ROOT = "/workspace"
HF_HOME = f"{CACHE_ROOT}/hf"
DATA_ROOT = f"{CACHE_ROOT}/data"

MODEL_REPO = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

# Modal prices read Dec 5 (docs/stages/05_training.md): H200 $0.001386/s, CPU per physical core and memory per GiB.
H200_USD_PER_GPU_HOUR = 4.99
CPU_USD_PER_CORE_SECOND = 0.0000131
MEM_USD_PER_GIB_SECOND = 0.00000222
GUARD_FACTOR = 1.2
GUARD_RC = 124  # exit code booked when the cost guard stops a stage

# Keys whose values are paths. Everything else in a config must survive the conversion unchanged.
PATH_KEYS = frozenset({"model_name_or_path", "chat_template", "output_dir", "dataset", "catalog_dir",
                       "tokenizer_path"})
ALLOWED_ROOTS = (f"{CACHE_ROOT}/", f"{RUNS_ROOT}/", f"{REPO_ROOT}/", f"{HALO_ROOT}/")

# Cluster prefix -> container prefix, longest first. ``{tag}`` is the chain tag (one folder per rerun).
CLUSTER_PREFIX_MAP: tuple[tuple[str, str], ...] = (
    ("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/templates/",
     f"{REPO_ROOT}/configs/train/templates/"),
    ("$PROJECT_DIR/workspace/CyberCTI/configs/train/templates/", f"{REPO_ROOT}/configs/train/templates/"),
    ("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs", f"{REPO_ROOT}/catalogs"),
    ("$PROJECT_DIR/hf_home/", f"{HF_HOME}/"),
    ("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/", RUNS_ROOT + "/{tag}/"),
    ("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/rl/", RUNS_ROOT + "/{tag}/rl/"),
    # TF-SFT1 (Dec 13): an SFT continuation that starts from an RL v5 checkpoint uploaded to /runs/<tag>/<run>/.
    ("$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/rl_v5/runs/", RUNS_ROOT + "/{tag}/"),
)
CLUSTER_ROOT = "$PROJECT_DIR/"

_KEY_LINE = re.compile(r"^(?P<indent>\s*)(?P<dash>-\s+)?(?P<key>[A-Za-z_][\w]*):(?P<rest>.*)$")
_LIST_ITEM = re.compile(r"^\s*-\s")
_NOTE_SOURCE = re.compile(r"([\w.\-]+\.jsonl) ([0-9a-f]{12})")


class RerunError(RuntimeError):
    """A refusal with a message meant for the person running the rerun."""


# --------------------------------------------------------------------------------------------------------------------
# Config conversion
# --------------------------------------------------------------------------------------------------------------------


def prefix_map_for(tag: str) -> list[tuple[str, str]]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-]*", tag):
        raise RerunError(f"bad chain tag {tag!r}: letters, digits, '_', '.', '-' only")
    return [(src, dst.replace("{tag}", tag)) for src, dst in CLUSTER_PREFIX_MAP]


def map_path(value: str, prefix_map: list[tuple[str, str]]) -> str:
    """One path value under the prefix map; a cluster path that no prefix covers is refused."""
    for src, dst in prefix_map:
        if src.endswith("/"):
            if value.startswith(src):
                return dst + value[len(src):]
        elif value == src or value.startswith(src + "/"):
            return dst + value[len(src):]
    if value.startswith(CLUSTER_ROOT):
        raise RerunError(f"no container path for cluster path {value!r}; add a prefix to CLUSTER_PREFIX_MAP")
    return value


def _split_value(rest: str) -> tuple[str, str]:
    """``rest`` after ``key:`` as (value, trailing comment); quotes kept on the value."""
    body = rest.strip()
    m = re.match(r"^(\"[^\"]*\"|'[^']*'|[^#]*?)(\s+#.*)?$", body)
    if not m:
        return body, ""
    return m.group(1).strip(), (m.group(2) or "")


def _unquote(value: str) -> tuple[str, str]:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1], value[0]
    return value, ""


def convert_config_text(text: str, *, prefix_map: list[tuple[str, str]], dataset_paths: list[str],
                        header: str = "") -> str:
    """The cluster config text with path values mapped and the top-level ``dataset:`` replaced by
    ``dataset_paths``. Every other line is copied unchanged (comments included)."""
    out: list[str] = [f"# {line}" if line else "#" for line in header.splitlines()] if header else []
    lines = text.splitlines()
    i = 0
    seen_dataset = False
    while i < len(lines):
        line = lines[i]
        m = _KEY_LINE.match(line)
        if m and not line.lstrip().startswith("#"):
            key, rest = m.group("key"), m.group("rest")
            if key == "dataset" and m.group("indent") == "" and not m.group("dash"):
                if seen_dataset:
                    raise RerunError("config has two top-level dataset: keys")
                seen_dataset = True
                value, _ = _split_value(rest)
                i += 1
                if not value:  # block list: skip its items
                    while i < len(lines) and _LIST_ITEM.match(lines[i]):
                        i += 1
                if not dataset_paths:
                    raise RerunError("no dataset paths for the converted config")
                out.append("dataset:")
                out.extend(f"- {p}" for p in dataset_paths)
                continue
            if key in PATH_KEYS and key != "dataset":
                value, comment = _split_value(rest)
                if value:
                    raw, quote = _unquote(value)
                    new = map_path(raw, prefix_map)
                    prefix = f"{m.group('indent')}{m.group('dash') or ''}{key}: "
                    out.append(f"{prefix}{quote}{new}{quote}{comment}")
                    i += 1
                    continue
        out.append(line)
        i += 1
    if not seen_dataset:
        raise RerunError("config has no top-level dataset: key")
    return "\n".join(out) + "\n"


def _iter_strings(obj: Any) -> Any:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_strings(v)


def _strip_paths(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_paths(v) for k, v in obj.items() if k not in PATH_KEYS}
    if isinstance(obj, list):
        return [_strip_paths(v) for v in obj]
    return obj


def _path_values(obj: Any) -> list[str]:
    vals: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in PATH_KEYS:
                vals.extend(_iter_strings(v))
            else:
                vals.extend(_path_values(v))
    elif isinstance(obj, list):
        for v in obj:
            vals.extend(_path_values(v))
    return vals


def validate_conversion(src: dict[str, Any], dst: dict[str, Any]) -> None:
    """The recipe is unchanged: equal configs once path keys are dropped; no cluster path is left anywhere; every
    path value sits under a container root."""
    a, b = _strip_paths(src), _strip_paths(dst)
    if a != b:
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)) if isinstance(a, dict) else ["<root>"]
        raise RerunError(f"conversion changed non-path keys: {diff}")
    left = [s for s in _iter_strings(dst) if CLUSTER_ROOT in s]
    if left:
        raise RerunError(f"cluster paths left after conversion: {left[:5]}")
    bad = [p for p in _path_values(dst) if p.startswith("/") and not p.startswith(ALLOWED_ROOTS)]
    if bad:
        raise RerunError(f"path values outside {ALLOWED_ROOTS}: {bad[:5]}")


def cluster_datasets(cfg: dict[str, Any]) -> list[str]:
    ds = cfg.get("dataset")
    return [ds] if isinstance(ds, str) else list(ds or [])


# --------------------------------------------------------------------------------------------------------------------
# Manifest and data
# --------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HubFile:
    name: str
    repo: str
    revision: str
    path: str
    sha256: str
    rows: int | None
    notes: str = ""
    # Chain-file renames (manifest basename -> cluster basename) for a source the cluster config lists under another
    # name with the same bytes; the sha256 prefix still has to match (verify_cluster_sources).
    source_names: tuple[tuple[str, str], ...] = ()

    @property
    def volume_path(self) -> str:
        return f"{DATA_ROOT}/{self.repo}/{self.revision}/{self.path}"

    @property
    def pending(self) -> bool:
        return self.revision == PENDING_REVISION

    def sources(self) -> list[tuple[str, str]]:
        """(JSONL basename, sha256 prefix) the Parquet file was converted from, read off the manifest notes."""
        ren = dict(self.source_names)
        return [(ren.get(b, b), s) for b, s in _NOTE_SOURCE.findall(self.notes)]


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)["datasets"]


def resolve_dataset(manifest: list[dict[str, Any]], name: str, spec: dict[str, str]) -> list[HubFile]:
    """The pinned Parquet files of one logical dataset (``repo`` plus ``folder``), sorted by path. A dataset with no
    manifest entry (not frozen yet) is refused."""
    repo, folder = spec["repo"], spec["folder"].rstrip("/") + "/"
    files = []
    for e in manifest:
        p = e.get("hf_path") or ""
        if e.get("hf_repo") != repo or not p.startswith(folder) or not p.endswith(".parquet"):
            continue
        if p[len(folder):].count("/"):
            continue  # a deeper folder is another config
        sha = e.get("parquet_sha256") or e.get("sha256")
        if not (e.get("hf_revision") and sha and len(str(e["hf_revision"])) == 40):
            raise RerunError(f"manifest entry {e.get('name')} lacks a 40-character hf_revision or a sha256")
        files.append(HubFile(name=e["name"], repo=repo, revision=str(e["hf_revision"]), path=p, sha256=str(sha),
                             rows=e.get("rows"), notes=str(e.get("notes") or ""),
                             source_names=tuple(sorted((spec.get("source_names") or {}).items()))))
    if not files:
        raise RerunError(f"dataset {name}: no manifest entry for {repo} {folder} (not frozen in "
                         f"data/manifests/datasets.yaml yet?)")
    return sorted(files, key=lambda f: f.path)


PENDING_REVISION = "PENDING"


def resolve_pending(name: str, spec: dict[str, Any]) -> list[HubFile]:
    """Planning stand-ins for a dataset that is built but not on the Hub yet: one entry per JSONL file of the chain
    file's ``pending`` block (folder and SHA256SUMS on the cluster), with the source basename and sha256 prefix
    the manifest note will carry. Only the planning commands accept these (``--allow-pending``); ``prepare`` and
    ``chain`` never do, so nothing can train on data without a pinned Hub revision."""
    pend = spec.get("pending")
    if not pend:
        raise RerunError(f"dataset {name}: no manifest entry and no pending block in the chain file")
    folder = Path(pend["dir"])
    sums = folder / pend.get("sha256sums", "SHA256SUMS")
    if not sums.is_file():
        raise RerunError(f"dataset {name}: pending {sums} not found (planning on the cluster only)")
    files = []
    for ln in sums.read_text().splitlines():
        if not ln.strip():
            continue
        sha, base = ln.split()[0], ln.split()[-1].lstrip("*")
        if pend.get("files") and base not in pend["files"]:
            continue
        files.append(HubFile(name=f"pending:{name}:{base}", repo=spec["repo"], revision=PENDING_REVISION,
                             path=f"{spec['folder'].rstrip('/')}/{base}", sha256=sha, rows=None,
                             notes=f"PENDING upload, from {base} {sha[:12]}"))
    if not files:
        raise RerunError(f"dataset {name}: no files in {sums}")
    return sorted(files, key=lambda f: f.path)


def resolve_or_pending(manifest: list[dict[str, Any]], name: str, spec: dict[str, str],
                       allow_pending: bool) -> list[HubFile]:
    try:
        return resolve_dataset(manifest, name, spec)
    except RerunError as e:
        if not allow_pending or "no manifest entry" not in str(e):
            raise
        return resolve_pending(name, spec)


def check_dataset_link(cluster_paths: list[str], files: list[HubFile]) -> None:
    """The cluster config's dataset files are exactly the JSONL files the Parquet files were converted from (by
    basename, from the manifest notes)."""
    want = sorted({os.path.basename(p) for p in cluster_paths})
    have = sorted({b for f in files for b, _ in f.sources()})
    if want != have:
        raise RerunError(f"cluster dataset files {want} do not match the Parquet sources in the manifest {have}")


def order_like_cluster(cluster_paths: list[str], files: list[HubFile]) -> list[HubFile]:
    """The Parquet files in the order of the cluster dataset list (Halo concatenates entries in list order): by the
    first cluster position of each file's sources, then by path (the shards of one conversion)."""
    pos = {os.path.basename(p): i for i, p in enumerate(cluster_paths)}
    return sorted(files, key=lambda f: (min(pos[b] for b, _ in f.sources()), f.path))


def verify_cluster_sources(cluster_paths: list[str], files: list[HubFile]) -> list[dict[str, Any]]:
    """On the cluster: sha256 of each cluster JSONL against the 12-character prefix the manifest notes record."""
    prefixes: dict[str, set[str]] = {}
    for f in files:
        for b, s in f.sources():
            prefixes.setdefault(b, set()).add(s)
    out = []
    for p in cluster_paths:
        got = sha256_file(p)
        ok = got[:12] in prefixes.get(os.path.basename(p), set())
        out.append({"path": p, "sha256": got, "ok": ok})
        if not ok:
            raise RerunError(f"{p}: sha256 {got[:12]} not among {prefixes.get(os.path.basename(p))}")
    return out


def sha256_file(path: str | Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------------
# Chain spec and estimates
# --------------------------------------------------------------------------------------------------------------------


@dataclass
class Stage:
    name: str
    cluster_config: str
    datasets: list[str]
    gpus: int
    estimate: dict[str, float]
    cpu: float = 16.0
    memory_gib: float = 192.0
    recipe_config: str = ""  # the frozen cluster config this rerun config must equal outside path keys


@dataclass
class Chain:
    name: str
    datasets: dict[str, dict[str, str]]
    stages: list[Stage]
    path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def stage(self, name: str) -> Stage:
        for s in self.stages:
            if s.name == name:
                return s
        raise RerunError(f"no stage {name!r} in chain {self.name} ({[s.name for s in self.stages]})")

    def select(self, names: str | list[str] | None) -> list[Stage]:
        if not names:
            return list(self.stages)
        want = names.split(",") if isinstance(names, str) else names
        return [self.stage(n.strip()) for n in want if n.strip()]


def load_chain(path: str | Path) -> Chain:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    stages = [Stage(name=s["name"], cluster_config=s["cluster_config"], datasets=list(s["datasets"]),
                    gpus=int(s["gpus"]), estimate=dict(s["estimate"]), cpu=float(s.get("cpu", 16.0)),
                    memory_gib=float(s.get("memory_gib", 192.0)), recipe_config=str(s.get("recipe_config") or ""))
              for s in raw["stages"]]
    names = [s.name for s in stages]
    if len(set(names)) != len(names):
        raise RerunError(f"duplicate stage names in {path}")
    return Chain(name=raw["name"], datasets=raw["datasets"], stages=stages, path=str(path),
                 extra={k: v for k, v in raw.items() if k not in ("name", "datasets", "stages")})


def planned_steps(cfg: dict[str, Any], est: dict[str, float], max_steps: int | None = None) -> int:
    ms = max_steps if max_steps else int(cfg.get("max_steps") or 0)
    if ms > 0:
        return ms
    return round(float(est["steps_per_epoch"]) * float(cfg.get("num_train_epochs", 1)))


def estimate_stage(cfg: dict[str, Any], stage: Stage, max_steps: int | None = None) -> dict[str, Any]:
    """Wall time, GPU-hours and USD of one stage: steps x seconds per step, plus startup and one save per
    ``save_steps`` and the final save."""
    est = stage.estimate
    steps = planned_steps(cfg, est, max_steps)
    saves = 1
    if cfg.get("save_strategy") == "steps" and int(cfg.get("save_steps") or 0) > 0:
        saves = steps // int(cfg["save_steps"]) + (0 if steps % int(cfg["save_steps"]) == 0 else 1)
    wall_s = (float(est["startup_min"]) * 60 + steps * float(est["sec_per_step"])
              + saves * float(est["save_min"]) * 60)
    return {"stage": stage.name, "steps": steps, "saves": saves, "wall_s": round(wall_s),
            "gpus": stage.gpus, **cost(wall_s, stage.gpus, stage.cpu, stage.memory_gib),
            "guard_s": round(guard_limit_s(wall_s))}


def cost(wall_s: float, gpus: int, cpu: float, mem_gib: float) -> dict[str, float]:
    gpu_h = wall_s / 3600 * gpus
    gpu_usd = gpu_h * H200_USD_PER_GPU_HOUR
    cpu_usd = wall_s * cpu * CPU_USD_PER_CORE_SECOND
    mem_usd = wall_s * mem_gib * MEM_USD_PER_GIB_SECOND
    return {"gpu_hours": round(gpu_h, 3), "gpu_usd": round(gpu_usd, 2), "cpu_usd": round(cpu_usd, 2),
            "mem_usd": round(mem_usd, 2), "usd": round(gpu_usd + cpu_usd + mem_usd, 2)}


def guard_limit_s(est_wall_s: float, factor: float = GUARD_FACTOR) -> float:
    return est_wall_s * factor


def guard_exceeded(elapsed_s: float, est_wall_s: float, factor: float = GUARD_FACTOR) -> bool:
    return elapsed_s > guard_limit_s(est_wall_s, factor)


def format_estimate(e: dict[str, Any]) -> str:
    return (f"[estimate] {e['stage']}: {e['steps']} steps, {e['saves']} saves, wall {e['wall_s'] / 3600:.2f} h on "
            f"{e['gpus']} H200 = {e['gpu_hours']:.2f} GPU-h; GPU ${e['gpu_usd']:.2f} + CPU ${e['cpu_usd']:.2f} + "
            f"memory ${e['mem_usd']:.2f} = ${e['usd']:.2f}; cost guard stops it after "
            f"{e['guard_s'] / 3600:.2f} h ({GUARD_FACTOR}x)")


# --------------------------------------------------------------------------------------------------------------------
# Guarded process
# --------------------------------------------------------------------------------------------------------------------

_TOTAL_STEPS = re.compile(r"Total optimization steps = ([\d,]+)")


def run_guarded(cmd: list[str], *, limit_s: float, log_path: str | Path, cwd: str | None = None,
                env: dict[str, str] | None = None, poll_s: float = 10.0, grace_s: float = 60.0,
                on_total_steps: Callable[[int], None] | None = None) -> tuple[int, float, bool]:
    """Run ``cmd`` in its own process group with output to ``log_path``; stop the whole group once it has run
    ``limit_s`` seconds. Returns (exit code, wall seconds, stopped by the guard)."""
    t0 = time.time()
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        seen_total = False
        while True:
            try:
                rc = proc.wait(timeout=poll_s)
                return rc, time.time() - t0, False
            except subprocess.TimeoutExpired:
                pass
            if on_total_steps and not seen_total:
                n = _scan_total_steps(log_path)
                if n:
                    seen_total = True
                    on_total_steps(n)
            if time.time() - t0 > limit_s:
                print(f"[cost guard] stage passed {limit_s / 3600:.2f} h; stopping process group {proc.pid}",
                      flush=True)
                _kill_group(proc, grace_s)
                return GUARD_RC, time.time() - t0, True


def _scan_total_steps(log_path: str | Path) -> int | None:
    try:
        with open(log_path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - (8 << 20)))
            m = _TOTAL_STEPS.search(fh.read().decode("utf-8", "replace"))
        return int(m.group(1).replace(",", "")) if m else None
    except OSError:
        return None


def _kill_group(proc: subprocess.Popen, grace_s: float) -> None:
    for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 30.0)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


# --------------------------------------------------------------------------------------------------------------------
# Stage chain
# --------------------------------------------------------------------------------------------------------------------


def final_checkpoint(out_dir: str | Path) -> tuple[str, int]:
    """The last checkpoint of a finished run: highest ``checkpoint-N`` whose trainer_state says step N of N."""
    out = Path(out_dir)
    cks = sorted((int(p.name.split("-")[1]), p) for p in out.glob("checkpoint-*") if p.name.split("-")[1].isdigit())
    if not cks:
        raise RerunError(f"no checkpoint-N under {out}")
    step, ck = cks[-1]
    st_path = ck / "trainer_state.json"
    if not (ck / "config.json").is_file() or not st_path.is_file():
        raise RerunError(f"{ck} lacks config.json or trainer_state.json")
    state = json.loads(st_path.read_text())
    if int(state.get("global_step", -1)) != step or int(state.get("max_steps", step)) != step:
        raise RerunError(f"{ck}: trainer_state global_step {state.get('global_step')} max_steps "
                         f"{state.get('max_steps')} is not a finished run at step {step}")
    return str(ck), step


def done_marker(out_dir: str) -> Path:
    return Path(f"{out_dir}.joblogs") / "stage_done.json"


@dataclass
class PreparedStage:
    stage: Stage
    cluster_cfg: dict[str, Any]
    text: str
    cfg: dict[str, Any]
    files: list[HubFile]
    out_dir: str


def check_recipe(stage: Stage, src_cfg: dict[str, Any], repo: str | Path) -> None:
    """A rerun cluster config equals its frozen recipe config once the path keys (data, start, output, template) are
    dropped, so the rerun cannot change a hyperparameter."""
    if not stage.recipe_config:
        return
    rp = Path(repo) / stage.recipe_config
    if not rp.is_file():
        raise RerunError(f"stage {stage.name}: recipe config {stage.recipe_config} is not in the repo")
    a, b = _strip_paths(yaml.safe_load(rp.read_text(encoding="utf-8"))), _strip_paths(src_cfg)
    if a != b:
        diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
        raise RerunError(f"stage {stage.name}: {stage.cluster_config} differs from its recipe {stage.recipe_config} "
                         f"outside path keys: {diff}")


def prepare_stage_config(chain: Chain, stage: Stage, *, tag: str, repo: str | Path,
                         manifest: list[dict[str, Any]], allow_pending: bool = False) -> PreparedStage:
    """Converted config of one stage (paths only), with the dataset link and the recipe checks. ``allow_pending``
    (planning only) accepts a dataset from the chain file's ``pending`` block when it has no manifest entry yet."""
    src_path = Path(repo) / stage.cluster_config
    if not src_path.is_file():
        raise RerunError(f"stage {stage.name}: cluster config {stage.cluster_config} is not in the repo; the recipe "
                         f"must be frozen as a cluster config first")
    src_text = src_path.read_text(encoding="utf-8")
    src_cfg = yaml.safe_load(src_text)
    check_recipe(stage, src_cfg, repo)
    files = [f for name in stage.datasets
             for f in resolve_or_pending(manifest, name, chain.datasets[name], allow_pending)]
    check_dataset_link(cluster_datasets(src_cfg), files)
    files = order_like_cluster(cluster_datasets(src_cfg), files)
    header = (f"Generated by cybercti.halo_rerun from {stage.cluster_config} (sha256 "
              f"{hashlib.sha256(src_text.encode()).hexdigest()[:12]}), chain {chain.name}, tag {tag}.\n"
              f"Only path values changed; dataset = the pinned Hub Parquet files of {', '.join(stage.datasets)}.")
    text = convert_config_text(src_text, prefix_map=prefix_map_for(tag), dataset_paths=[f.volume_path for f in files],
                               header=header)
    cfg = yaml.safe_load(text)
    validate_conversion(src_cfg, cfg)
    return PreparedStage(stage=stage, cluster_cfg=src_cfg, text=text, cfg=cfg, files=files, out_dir=cfg["output_dir"])


_CKPT = re.compile(r"^(?P<parent>.+)/checkpoint-(?P<n>LAST|\d+)$")


def check_init_link(ps: PreparedStage, previous: PreparedStage | None) -> tuple[str, str | None]:
    """Static part of the stage graph: the first stage starts outside ``/runs`` (the base model); every later stage
    starts from ``<previous output_dir>/checkpoint-LAST`` or ``checkpoint-N``. Returns (init, N or 'LAST' or None)."""
    init = str(ps.cfg["model_name_or_path"])
    m = _CKPT.match(init)
    if previous is None:
        if init.startswith(f"{RUNS_ROOT}/"):
            raise RerunError(f"stage {ps.stage.name} is first in the chain but starts from a run: {init}")
        return init, None
    if not m or m.group("parent") != previous.out_dir:
        raise RerunError(f"stage {ps.stage.name} starts from {init}, not from a checkpoint of the previous stage's "
                         f"output_dir ({previous.out_dir})")
    return init, m.group("n")


def resolve_init(ps: PreparedStage, previous: PreparedStage | None) -> str:
    """``model_name_or_path``. A later stage must start from the previous stage's run; ``checkpoint-LAST`` resolves
    to the checkpoint the previous stage's done marker records, and a named ``checkpoint-N`` must be that same
    checkpoint (a step count taken from another dataset would name a checkpoint that does not exist)."""
    init, n = check_init_link(ps, previous)
    if previous is None:
        return init
    marker = done_marker(previous.out_dir)
    if not marker.is_file():
        raise RerunError(f"stage {ps.stage.name}: previous stage has no done marker at {marker}")
    recorded = json.loads(marker.read_text())["checkpoint"]
    if n != "LAST" and recorded != init:
        raise RerunError(f"stage {ps.stage.name} names {init}, but the previous stage ended at {recorded}; use "
                         f"checkpoint-LAST")
    return recorded


def check_chain_graph(prepared: list[PreparedStage]) -> list[str]:
    """Static checks over the whole chain (no volume needed): init links, distinct output dirs, and the step count
    of a named ``checkpoint-N`` against the planned steps of the previous stage. Returns notes; raises on errors."""
    notes = []
    outs = [ps.out_dir for ps in prepared]
    if len(set(outs)) != len(outs):
        raise RerunError(f"two stages share an output_dir: {outs}")
    previous = None
    for ps in prepared:
        init, n = check_init_link(ps, previous)
        if n and n != "LAST":
            planned = planned_steps(previous.cfg, previous.stage.estimate)
            if int(n) != planned:
                raise RerunError(f"stage {ps.stage.name} names checkpoint-{n}, but the previous stage plans "
                                 f"{planned} steps; use checkpoint-LAST")
            notes.append(f"{ps.stage.name}: named checkpoint-{n} equals the planned steps; checkpoint-LAST is safer")
        notes.append(f"{ps.stage.name}: starts from {init}")
        previous = ps
    return notes


def run_chain(chain: Chain, *, tag: str, repo: str | Path = REPO_ROOT, stages: str | list[str] | None = None,
              overrides: list[str] | None = None, max_steps: int | None = None, dry_run: bool = False,
              on_stage_end: Callable[[], None] | None = None, meta: dict[str, Any] | None = None,
              python: str = sys.executable, run_name_suffix: str = "",
              set_aside_stopped: bool = False) -> list[dict[str, Any]]:
    """Run the selected stages in order; skip a stage whose done marker exists; refuse a stage whose output_dir
    exists without one (a stopped run is never overwritten or deleted). ``run_name_suffix`` (rehearsals and smoke
    tests) adds ``--run_name=<config run_name>-<suffix>`` so their W&B runs are not mistaken for the real ones."""
    manifest = load_manifest(Path(repo) / "data/manifests/datasets.yaml")
    selected = {s.name for s in chain.select(stages)}
    all_ps = [prepare_stage_config(chain, s, tag=tag, repo=repo, manifest=manifest) for s in chain.stages
              if s.name in selected or _needed_by_later(chain, s, selected)]
    overrides = list(overrides or [])
    if max_steps:
        overrides.append(f"--max_steps={max_steps}")
    results = []
    previous: PreparedStage | None = None
    for ps in all_ps:
        marker = done_marker(ps.out_dir)
        if marker.is_file():
            print(f"[chain] {ps.stage.name}: done marker {marker} exists, skipping", flush=True)
            results.append({"stage": ps.stage.name, "skipped": True, **json.loads(marker.read_text())})
            previous = ps
            continue
        if ps.stage.name not in selected:
            raise RerunError(f"stage {ps.stage.name} is needed by a later stage but has no done marker")
        est = estimate_stage(ps.cfg, ps.stage, max_steps)
        print(format_estimate(est), flush=True)
        stopped = [p for p in (Path(ps.out_dir), Path(f"{ps.out_dir}.joblogs")) if p.exists()]
        if stopped and not (set_aside_stopped and not dry_run):
            raise RerunError(f"stage {ps.stage.name}: {ps.out_dir} or its .joblogs exists without a done marker (a "
                             f"stopped run). Nothing is deleted: rerun with --set-aside-stopped to rename them to "
                             f"<name>.stopped-<time> and run the stage again, or start a new tag.")
        if stopped:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            for p in stopped:
                dest = p.with_name(f"{p.name}.stopped-{stamp}")
                if dest.exists():
                    raise RerunError(f"{dest} exists; not renaming {p}")
                p.rename(dest)
                print(f"[chain] {ps.stage.name}: stopped run {p} set aside as {dest}", flush=True)
        if dry_run and previous is not None:
            check_init_link(ps, previous)
            init = "<previous stage checkpoint>"
        else:
            init = resolve_init(ps, previous)
        for f in ps.files:
            if not dry_run:
                got = sha256_file(f.volume_path)
                if got != f.sha256:
                    raise RerunError(f"{f.volume_path}: sha256 {got}, manifest {f.sha256}; run prepare")
        if dry_run:
            print(f"[chain] dry run {ps.stage.name}: init {init}\n{ps.text}", flush=True)
            results.append({"stage": ps.stage.name, "dry_run": True, **est})
            previous = ps
            continue
        logs = Path(f"{ps.out_dir}.joblogs")
        logs.mkdir(parents=True, exist_ok=False)
        run_text = re.sub(r"(?m)^model_name_or_path: .*$", f"model_name_or_path: {init}", ps.text)
        (logs / "config.yaml").write_text(run_text)
        (logs / "plan.json").write_text(json.dumps({"estimate": est, "init": init, "overrides": overrides,
                                                    "run_name_suffix": run_name_suffix,
                                                    "data": [f.__dict__ for f in ps.files], "meta": meta or {}},
                                                   indent=1))
        stage_overrides = list(overrides)
        if run_name_suffix:
            stage_overrides.append(f"--run_name={ps.cfg.get('run_name') or ps.stage.name}-{run_name_suffix}")
        cmd = [python, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={ps.stage.gpus}",
               f"{HALO_ROOT}/scripts/training/sft.py", str(logs / "config.yaml"), *stage_overrides]
        env = dict(os.environ)
        env.setdefault("OMP_NUM_THREADS", str(max(1, int(ps.stage.cpu) // max(1, ps.stage.gpus))))
        print(f"[chain] {ps.stage.name}: start {time.strftime('%F %T')}; init {init}; log {logs / 'train.log'}",
              flush=True)

        def _refine(n: int, _ps: PreparedStage = ps, _plan: int = est["steps"]) -> None:
            e2 = estimate_stage(_ps.cfg, _ps.stage, n)
            print(f"[chain] {_ps.stage.name}: trainer reports {n} optimization steps (plan {_plan}); "
                  f"at the planned speed that is {e2['wall_s'] / 3600:.2f} h, ${e2['usd']:.2f}", flush=True)

        rc, wall, guarded = run_guarded(cmd, limit_s=est["guard_s"], log_path=logs / "train.log", cwd=HALO_ROOT,
                                        env=env, on_total_steps=_refine)
        res = {"stage": ps.stage.name, "rc": rc, "wall_s": round(wall), "guard_stopped": guarded,
               "estimate_wall_s": est["wall_s"], **cost(wall, ps.stage.gpus, ps.stage.cpu, ps.stage.memory_gib)}
        print(f"[chain] {ps.stage.name}: exit {rc} after {wall / 3600:.2f} h (estimate {est['wall_s'] / 3600:.2f} h)",
              flush=True)
        if rc == 0:
            ck, step = final_checkpoint(ps.out_dir)
            res.update(checkpoint=ck, global_step=step, init=init, finished=time.strftime("%F %T"))
            marker.write_text(json.dumps(res, indent=1))
        else:
            (logs / "stage_failed.json").write_text(json.dumps(res, indent=1))
        if on_stage_end:
            on_stage_end()
        results.append(res)
        if rc != 0:
            raise RerunError(f"stage {ps.stage.name} failed (exit {rc}{', cost guard' if guarded else ''}); "
                             f"log {logs / 'train.log'}")
        previous = ps
    return results


def _needed_by_later(chain: Chain, stage: Stage, selected: set[str]) -> bool:
    """A stage before a selected one is loaded (for its output_dir and done marker) but never run."""
    names = [s.name for s in chain.stages]
    return any(names.index(stage.name) < names.index(n) for n in selected)


# --------------------------------------------------------------------------------------------------------------------
# Prepare
# --------------------------------------------------------------------------------------------------------------------


def prepare(chain: Chain, *, stages: str | list[str] | None = None, repo: str | Path = REPO_ROOT,
            with_model: bool = True, data_root: str = DATA_ROOT) -> dict[str, Any]:
    """Download the model at its pinned revision into HF_HOME and each dataset Parquet file at its pinned Hub commit
    into ``data_root``; verify each file's sha256 against the manifest. Writes ``<data_root>/prepared.json``."""
    from huggingface_hub import hf_hub_download, snapshot_download

    manifest = load_manifest(Path(repo) / "data/manifests/datasets.yaml")
    names = [n for s in chain.select(stages) for n in s.datasets]
    if not stages:
        names += list(chain.extra.get("prepare_extra") or [])  # data no training stage reads (the RL items)
    # resolve every file before any download, so a dataset missing from the manifest stops the call at once
    todo = [(name, f) for name in dict.fromkeys(names) for f in resolve_dataset(manifest, name, chain.datasets[name])]
    report: dict[str, Any] = {"model": None, "files": [], "started": time.strftime("%F %T")}
    if with_model:
        t0 = time.time()
        snap = snapshot_download(MODEL_REPO, revision=MODEL_REVISION)
        if Path(snap).name != MODEL_REVISION:
            raise RerunError(f"model snapshot {snap} is not revision {MODEL_REVISION}")
        idx = json.loads((Path(snap) / "model.safetensors.index.json").read_text())
        missing = sorted({f for f in idx["weight_map"].values() if not (Path(snap) / f).is_file()})
        if missing or not (Path(snap) / "config.json").is_file():
            raise RerunError(f"model snapshot {snap} incomplete: {missing[:5]}")
        size = sum((Path(snap) / f).stat().st_size for f in set(idx["weight_map"].values()))
        report["model"] = {"repo": MODEL_REPO, "revision": MODEL_REVISION, "path": snap, "weights_bytes": size,
                           "seconds": round(time.time() - t0)}
        print(f"[prepare] model {snap}: {size / 1e9:.1f} GB weights in {time.time() - t0:.0f} s", flush=True)
    for name, f in todo:
        t0 = time.time()
        local_dir = f"{data_root}/{f.repo}/{f.revision}"
        got_path = hf_hub_download(f.repo, f.path, repo_type="dataset", revision=f.revision, local_dir=local_dir)
        got = sha256_file(got_path)
        ok = got == f.sha256
        report["files"].append({"dataset": name, "entry": f.name, "path": got_path, "sha256": got, "ok": ok,
                                "bytes": Path(got_path).stat().st_size, "seconds": round(time.time() - t0)})
        print(f"[prepare] {name} {f.path}@{f.revision[:8]}: sha256 {'ok' if ok else 'MISMATCH'} "
              f"({Path(got_path).stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f} s)", flush=True)
        if not ok:
            raise RerunError(f"{got_path}: sha256 {got}, manifest {f.sha256}")
    report["finished"] = time.strftime("%F %T")
    Path(data_root).mkdir(parents=True, exist_ok=True)
    rec = Path(data_root) / "prepared.json"
    prior = json.loads(rec.read_text()) if rec.is_file() else []
    rec.write_text(json.dumps([*prior, report], indent=1))
    return report


# --------------------------------------------------------------------------------------------------------------------
# CLI (same entry points as the Modal functions; used by the rehearsal)
# --------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cybercti.halo_rerun")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "chain", "estimate", "convert", "link-check"):
        p = sub.add_parser(name)
        p.add_argument("--chain", required=True)
        p.add_argument("--repo", default=os.environ.get("CYBERCTI_REPO", REPO_ROOT))
        p.add_argument("--stages", default="")
        p.add_argument("--tag", default="final")
        if name == "prepare":
            p.add_argument("--no-model", action="store_true")
        if name in ("chain", "estimate"):
            p.add_argument("--max-steps", type=int, default=0)
        if name == "chain":
            p.add_argument("--dry-run", action="store_true")
            p.add_argument("--override", action="append", default=[], help="--key=value for the trainer")
            p.add_argument("--run-name-suffix", default="")
            p.add_argument("--set-aside-stopped", action="store_true",
                           help="rename a stopped stage's folders to <name>.stopped-<time> and run it again")
        if name == "link-check":
            p.add_argument("--verify-sha", action="store_true", help="hash the cluster JSONL files (cluster only)")
        if name in ("estimate", "convert", "link-check"):
            p.add_argument("--allow-pending", action="store_true",
                           help="planning only: accept a dataset of the chain file's pending block (built on the "
                                "cluster, not on the Hub yet); prepare and chain never accept one")
    a = ap.parse_args(argv)
    chain = load_chain(Path(a.repo) / a.chain if not os.path.isabs(a.chain) else a.chain)
    if a.cmd == "prepare":
        print(json.dumps(prepare(chain, stages=a.stages, repo=a.repo, with_model=not a.no_model), indent=1))
    elif a.cmd == "chain":
        res = run_chain(chain, tag=a.tag, repo=a.repo, stages=a.stages, overrides=a.override,
                        max_steps=a.max_steps or None, dry_run=a.dry_run, run_name_suffix=a.run_name_suffix,
                        set_aside_stopped=a.set_aside_stopped)
        print(json.dumps(res, indent=1))
    elif a.cmd in ("estimate", "convert", "link-check"):
        manifest = load_manifest(Path(a.repo) / "data/manifests/datasets.yaml")
        total = wall = gpu_h = guard = 0.0
        selected = {s.name for s in chain.select(a.stages)}
        prepared = [prepare_stage_config(chain, s, tag=a.tag, repo=a.repo, manifest=manifest,
                                         allow_pending=a.allow_pending)
                    for s in chain.stages if s.name in selected or _needed_by_later(chain, s, selected)]
        for note in check_chain_graph(prepared):
            print(f"[graph] {note}")
        for ps in prepared:
            s = ps.stage
            if s.name not in selected:
                continue
            pend = sorted({f.path.rsplit('/', 1)[0] for f in ps.files if f.pending})
            if pend:
                print(f"[pending] {s.name}: not on the Hub yet (no manifest entry): {', '.join(pend)}")
            if a.cmd == "convert":
                print(ps.text)
            elif a.cmd == "estimate":
                e = estimate_stage(ps.cfg, s, a.max_steps or None)
                total += e["usd"]
                wall += e["wall_s"]
                gpu_h += e["gpu_hours"]
                guard += e["guard_s"]
                print(format_estimate(e))
            else:
                print(f"[link] {s.name}: {len(cluster_datasets(ps.cluster_cfg))} cluster files match the manifest "
                      f"sources of {len(ps.files)} Parquet files")
                if a.verify_sha:
                    for r in verify_cluster_sources(cluster_datasets(ps.cluster_cfg), ps.files):
                        print(f"[link]   {os.path.basename(r['path'])} sha256 {r['sha256'][:12]} ok")
        if a.cmd == "estimate":
            print(f"[estimate] total ${total:.2f}, wall {wall / 3600:.2f} h, {gpu_h:.2f} H200-hours; guard limits sum "
                  f"to {guard / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
