"""Re-evaluation of scored models on the provisional benchmark (v2-provisional), task R.

Generate once per model and item, save every reply, score offline.

Layout under ROOT (default ``phase2/reeval``):
- ``models/<name>.json``: one write-once record per model (route, checkpoint, serving and sampling).
  ``models.yaml`` is an index regenerated from them.
- ``replies/<model>/<tag>/replies.jsonl``: saved replies, one row per (task, id, prompt sha256),
  imported from an earlier run or ingested from a generation run. Never rewritten.
- ``gen/<model>/<tag>/items/<task>.jsonl``: items that had no reply (``pending``); the generation
  job writes ``gen/<model>/<tag>/out/`` with ``python -m cybercti.eval`` and ``ingest`` stores it.
- ``scores/<build_id>/<tag>/``: offline scores of every model with full coverage of the build
  (``score``): per model and task the harness's score-only output, ``item_scores.jsonl`` and
  ``results.json`` / ``results.md`` with bootstrap intervals per task, subset and label source.
- ``test_ledger_v2p.jsonl`` (one row per ingested generation run) and ``gpu_ledger.tsv``.
- Sampling seed (``--seed``, default 42): seed 42 uses the folders above unchanged; another seed N keeps
  its own ``replies_seedN/``, ``gen_seedN/`` and ``scores_seedN/`` (same layout inside) and passes N to
  ``python -m cybercti.eval --seeds`` exactly as the public full-set evals vary seeds (vLLM server seed 0).

The key of a reply is (task, id, sha256 of the prompt messages), so a changed label (same prompt)
reuses the reply and a changed prompt needs a new one. A MINERVA-trained model is refused.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shlex
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/reeval")
BUILDS_ROOT = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/benchmark_v2_provisional")
FROZEN_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks")
CATALOG_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs")
HF_HOME = Path("$PROJECT_DIR/hf_home")
GEMMA_ID = "google/gemma-4-26B-A4B-it"
GEMMA_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
GEMMA_SNAPSHOT = HF_HOME / "hub/models--google--gemma-4-26B-A4B-it/snapshots" / GEMMA_REV
SEED = 42
BOOT_SEED = 20261210
BOOT_N = 10000
# The task-mean group: every item but those outside the means (experimental, pending review).
TASK_MEAN = "task_mean"
# Readable name of the group of every item, shown wherever "all" is printed.
ALL_LABEL = "all (includes experimental and pending items)"
# Subsets that builds before the task_mean group put outside the means.
KNOWN_OUT_OF_MEANS = ("new_kev_ai_experimental", "new_ai_translated_pending_review")
# MINERVA-trained models are outside this task's rules.
REFUSED = re.compile(r"minerva|mgrpo", re.IGNORECASE)
# Tasks scored with a cluster bootstrap and the item field that names the cluster when
# meta.extra.cluster is missing (frozen Stage 3 items have none).
CLUSTER_TASKS = {"t15": "group", "t18": "group", "t16": "capec", "t17": "capec"}
GEMMA_SERVE = {
    "temp": "1.0",
    "extra_body": '{"top_k": 64, "top_p": 0.95}',
    "parser": "gemma4",
    "chat_kwargs": '{"enable_thinking": true}',
    "lm_only": "1",
    "max_tokens": "16384",
    "max_model_len": "32768",
    "concurrency": "256",
    "server_seed": "0",
    "tokenizer": str(GEMMA_SNAPSHOT),
    "note": "rista_reproduce.md 5.2: vLLM 0.32.0, thinking on, base tokenizer and chat template",
}


def utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def stamp() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_sha(prompt: Iterable[Any]) -> str:
    """sha256 of the prompt messages (role and content), the part of an item a reply depends on."""
    msgs = []
    for m in prompt:
        if isinstance(m, dict):
            msgs.append({"role": m["role"], "content": m["content"]})
        else:
            msgs.append({"role": m.role, "content": m.content})
    blob = json.dumps(msgs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_new(path: Path, text: str) -> None:
    """Write a file that must not exist yet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(text)


def write_jsonl_new(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def check_allowed(*values: str | None) -> None:
    for v in values:
        if v and REFUSED.search(v):
            raise SystemExit(f"refused: {v!r} names a MINERVA-trained model, outside this task")


# ---------------------------------------------------------------- items and builds


def task_files(tasks_dir: Path, tasks: list[str] | None = None) -> dict[str, Path]:
    out = {}
    for p in sorted(tasks_dir.glob("t*_test.jsonl")):
        task = p.name.split("_")[0]
        if tasks is None or task in tasks:
            out[task] = p
    if tasks:
        missing = sorted(set(tasks) - set(out))
        if missing:
            raise SystemExit(f"{tasks_dir}: no test file for {missing}")
    return out


def load_item_rows(path: Path) -> list[dict[str, Any]]:
    """Items as dicts (validated by the harness at scoring time)."""
    return read_jsonl(path)


def cluster_of(row: dict[str, Any]) -> str | None:
    """Cluster for the cluster bootstrap: meta.extra.cluster, else the task's own key.

    t15 and t18 cluster by ATT&CK group ID (``group_id`` / ``target_group_id``), t16 and t17 by
    CAPEC pattern (``meta.source_id``, ``CAPEC-<n>``). New items carry ``cluster`` in the same
    key space (Track B: ``G1050``).
    """
    meta = row.get("meta") or {}
    ex = meta.get("extra") or {}
    if ex.get("cluster"):
        return str(ex["cluster"])
    kind = CLUSTER_TASKS.get(row.get("task", ""))
    if kind == "group":
        for k in ("group_id", "target_group_id"):
            if ex.get(k):
                return str(ex[k])
    if kind == "capec":
        sid = str(meta.get("source_id") or "")
        m = re.match(r"CAPEC-\d+", sid)
        if m:
            return m.group(0)
        ids = ex.get("capec_ids") or []
        if ids:
            return str(ids[0])
    return None


# Report aliases (docs/model_aliases.md in the main checkout, coordinator rule Dec 10); the run ID
# stays as a tag in brackets.
MODEL_ALIASES = {
    "gemma_base": "Gemma base",
    "r3_midtrain": "MT-v1",
    "r9": "MT-v1 + SFT-v2",
    "rl_ck40": "MT-v1 + SFT-v2 + RL (40 steps)",
    "rl_ck60": "MT-v1 + SFT-v2 + RL (60 steps)",
    "su_midtrain_1ep": "MT-v2",
    "su_midtrain_2ep": "MT-v2 (2 ep)",
    "su_v3a": "MT-v2 + SFT-v3",
    "su_v3a_ep2": "MT-v2 + SFT-v3 (S2 2 ep)",
    "su_v3b": "MT-v2 + K + SFT-v3",
    "su_v3split": "MT-v2 + SFT-v3 (split S1)",
    "su_v4": "MT-v2 + SFT-v3 (Baseten traces)",
    "su_v3a_rl": "MT-v2 + SFT-v3 + RL",
    "redsage8b": "RedSage-Qwen3-8B",
    "foundationsec8b": "Foundation-Sec-8B-Instruct",
    "foundationsec11": "Foundation-Sec-1.1-8B-Instruct",
    "foundationsec8b_reasoning": "Foundation-Sec-8B-Reasoning",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen38_27b": "Qwen3.8-27B",
    "qwen3_8b_nothink": "Qwen3-8B (thinking off)",
    "qwen3_8b_think": "Qwen3-8B (thinking on)",
    "llama31_8b": "Llama-3.1-8B-Instruct",
    "primus_merged": "Llama-Primus-Merged",
    "primus_reasoning": "Llama-Primus-Reasoning",
    "mist8b": "MiST-8B",
    "mist30b": "MiST-30B-A3B",
    "muse_glimmer30b": "Muse-Glimmer-30B",
    "nemotron35_lightning": "Nemotron-3.5-Lightning-30B-A3B",
    "gptoss120b": "gpt-oss-120b",
    "nemotron35super": "Nemotron-3.5-Super",
    "dsv41flash": "DeepSeek-V4.1-Flash",
    "glm53flash": "GLM-5.3-Flash",
}


def model_label(name: str) -> str:
    alias = MODEL_ALIASES.get(name)
    return f"{alias} [{name}]" if alias else name


def task_label(task: str) -> str:
    """Readable task name with the code in brackets (user request Dec 10): CVE→Technique (t01)."""
    if task == "capec_family":
        return "CAPEC family (t16+t17)"
    try:
        from cybercti.benchlabel.sheets import TASK_NAMES
    except ImportError:  # pragma: no cover
        TASK_NAMES = {}
    name = TASK_NAMES.get(task)
    return f"{name} ({task})" if name else task


def label_group(label_source: str | None) -> str:
    if label_source in (None, "", "source_original"):
        return "source_labelled"
    return "ai_labelled"


# ---------------------------------------------------------------- reply store


def seed_dir(root: Path, name: str, seed: int = SEED) -> Path:
    """``replies``, ``gen`` or ``scores`` of a sampling seed: seed 42 keeps the original folder, seed N uses
    ``<name>_seedN`` (so every seed-42 path and output stays as it was)."""
    return root / (name if seed == SEED else f"{name}_seed{seed}")


def store_dir(root: Path, model: str, seed: int = SEED) -> Path:
    return seed_dir(root, "replies", seed) / model


def load_store(root: Path, model: str, seed: int = SEED) -> dict[tuple[str, str, str], dict[str, Any]]:
    """All saved replies of a model. A reply without an API error wins over one with an error;
    among equals the first file in sorted order wins (imports are tagged so that they sort
    before generation runs only by name; duplicates other than error retries do not occur)."""
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    d = store_dir(root, model, seed)
    if not d.exists():
        return best
    for f in sorted(d.glob("*/replies.jsonl")):
        for r in read_jsonl(f):
            key = (r["task"], r["id"], r["prompt_sha256"])
            old = best.get(key)
            if old is None or (old.get("api_error") and not r.get("api_error")):
                best[key] = r
    return best


def reply_row(pred: dict[str, Any], item: dict[str, Any], source: str, seed: int = SEED) -> dict[str, Any]:
    return {
        "id": item["id"],
        "task": item["task"],
        "prompt_sha256": prompt_sha(item["prompt"]),
        "seed": int(pred.get("seed", seed)),
        "completion": pred.get("completion", ""),
        "reasoning": pred.get("reasoning"),
        "finish_reason": pred.get("finish_reason"),
        "usage": pred.get("usage"),
        "provider": pred.get("provider"),
        "api_error": pred.get("api_error"),
        "source": source,
    }


def join_preds(preds: list[dict[str, Any]], items: list[dict[str, Any]], source: str, seed: int = SEED
               ) -> tuple[list[dict[str, Any]], Counter]:
    by_key = {(it["task"], it["id"]): it for it in items}
    rows, stats = [], Counter()
    seen = set()
    for p in preds:
        if int(p.get("seed", seed)) != seed or int(p.get("sample_idx", 0)) != 0:
            stats["other_seed_or_sample"] += 1
            continue
        key = (p["task"], p["id"])
        it = by_key.get(key)
        if it is None:
            stats["no_item"] += 1
            continue
        if key in seen:
            raise SystemExit(f"duplicate prediction {key} in {source}")
        seen.add(key)
        rows.append(reply_row(p, it, source, seed))
        stats["api_error" if p.get("api_error") else "ok"] += 1
        if p.get("finish_reason") == "length":
            stats["truncated"] += 1
    return rows, stats


# ---------------------------------------------------------------- model registry


def model_path(root: Path, name: str) -> Path:
    return root / "models" / f"{name}.json"


def load_model(root: Path, name: str) -> dict[str, Any]:
    p = model_path(root, name)
    if not p.exists():
        raise SystemExit(f"model {name} is not registered ({p})")
    return json.loads(p.read_text())


def checkpoint_finished(ckpt: Path) -> tuple[bool, str]:
    """A full checkpoint is ready when it has config.json, its weights index and trainer_state.json."""
    if not (ckpt / "config.json").exists():
        return False, "no config.json"
    if not ((ckpt / "model.safetensors.index.json").exists() or (ckpt / "model.safetensors").exists()):
        return False, "no safetensors weights"
    if not (ckpt / "trainer_state.json").exists():
        return False, "no trainer_state.json"
    return True, "ok"


def resolve_checkpoint(path: Path) -> Path:
    """A run folder with exactly one checkpoint-* subfolder resolves to it."""
    if (path / "config.json").exists():
        return path
    subs = sorted(path.glob("checkpoint-*"))
    if len(subs) == 1:
        return subs[0]
    raise SystemExit(f"{path}: not a checkpoint and not a run folder with one checkpoint ({len(subs)} found)")


def cmd_register(a: argparse.Namespace) -> None:
    root = Path(a.root)
    check_allowed(a.name, a.checkpoint, a.from_run)
    p = model_path(root, a.name)
    if p.exists():
        print(f"{a.name} already registered: {p}")
        return
    rec: dict[str, Any] = {"name": a.name, "kind": a.kind, "registered_utc": utc_now(), "note": a.note or ""}
    if a.kind == "gemma_base":
        rec.update(hf_id=GEMMA_ID, revision=GEMMA_REV, checkpoint=None, serve_model=GEMMA_ID,
                   serve={**GEMMA_SERVE, "revision": GEMMA_REV, "tokenizer": ""})
    elif a.kind == "gemma_full":
        ckpt = resolve_checkpoint(Path(a.checkpoint))
        ok, why = checkpoint_finished(ckpt)
        if not ok and not a.allow_unfinished:
            raise SystemExit(f"{ckpt}: not a finished checkpoint ({why})")
        rec.update(hf_id=None, checkpoint=str(ckpt), serve_model=str(ckpt), serve=dict(GEMMA_SERVE),
                   checkpoint_files={n: sha256_file(ckpt / n) for n in ("config.json", "trainer_state.json")
                                     if (ckpt / n).exists()})
    elif a.kind in ("open_local", "api"):
        meta = json.loads((Path(a.from_run) / "run_meta.json").read_text())
        s = meta["settings"]
        rec["from_run"] = a.from_run
        rec["recorded_settings"] = s
        if a.kind == "open_local":
            snap = HF_HOME / "hub" / f"models--{s['hf_id'].replace('/', '--')}" / "snapshots" / s["rev"]
            rec.update(hf_id=s["hf_id"], revision=s["rev"], checkpoint=str(snap), serve_model=str(snap), serve={
                "temp": s["temp"], "extra_body": s.get("extra_body", ""), "parser": s.get("parser", ""),
                "chat_kwargs": s.get("chat_kwargs", ""), "lm_only": s.get("lm_only", "0"),
                "max_tokens": s.get("max_tokens", "16384"), "max_model_len": s.get("max_model_len", "32768"),
                "concurrency": s.get("concurrency", "256"), "server_seed": s.get("server_seed", "0"),
                "tokenizer": "", "note": s.get("thinking_note", ""),
                "dtype": "bfloat16"})
        else:
            rec.update(hf_id=s.get("api_id"), checkpoint=None, serve_model=None, serve={
                "provider": s.get("provider"), "base_url": s.get("base_url"), "temp": s.get("temp"),
                "extra_body": s.get("extra_body"), "max_tokens": s.get("max_tokens"),
                "p_in_usd_per_mtok": s.get("p_in"), "p_out_usd_per_mtok": s.get("p_out")})
    else:
        raise SystemExit(f"unknown kind {a.kind}")
    write_new(p, json.dumps(rec, indent=1) + "\n")
    write_index(root)
    print(f"registered {a.name}: {p}")


def write_index(root: Path) -> None:
    """models.yaml: an index of models/*.json (regenerated; the JSON records are the source).

    reply_sets lists the seed-42 reply sets only (replies/<model>/); sets of other seeds in replies_seedN/ are
    not listed here."""
    lines = ["# Models of task R (generated from models/*.json; do not edit)", "models:"]
    for p in sorted((root / "models").glob("*.json")):
        r = json.loads(p.read_text())
        lines.append(f"  - name: {r['name']}")
        for k in ("kind", "hf_id", "revision", "checkpoint", "from_run", "registered_utc"):
            if r.get(k):
                lines.append(f"    {k}: {json.dumps(r[k])}")
        s = r.get("serve") or {}
        keep = {k: s[k] for k in ("temp", "extra_body", "parser", "chat_kwargs", "max_tokens", "provider") if s.get(k)}
        lines.append(f"    sampling: {json.dumps(keep)}")
        imports = sorted(d.name for d in (root / "replies" / r["name"]).glob("*") if d.is_dir()) \
            if (root / "replies" / r["name"]).exists() else []
        lines.append(f"    reply_sets: {json.dumps(imports)}")
    tmp = root / "models.yaml.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, root / "models.yaml")


def cmd_serve_env(a: argparse.Namespace) -> None:
    """Shell assignments for the generation sbatch."""
    rec = load_model(Path(a.root), a.model)
    check_allowed(rec["name"], rec.get("checkpoint"))
    if rec["kind"] == "api":
        raise SystemExit(f"{a.model} runs on a paid API; not started in this task")
    s = rec["serve"]
    env = {
        "SERVE_MODEL": rec["serve_model"],
        "SERVE_REVISION": s.get("revision", ""),
        "TOKENIZER": s.get("tokenizer", ""),
        "TEMP": s["temp"],
        "EXTRA_BODY": s.get("extra_body", ""),
        "PARSER": s.get("parser", ""),
        "CHAT_KWARGS": s.get("chat_kwargs", ""),
        "LM_ONLY": s.get("lm_only", "0"),
        "MAX_TOKENS": s.get("max_tokens", "16384"),
        "MAX_MODEL_LEN": s.get("max_model_len", "32768"),
        "CONCURRENCY": s.get("concurrency", "256"),
        "SERVER_SEED": s.get("server_seed", "0"),
        "DTYPE": s.get("dtype", ""),
        "CKPT_PATH": rec.get("checkpoint") or "",
    }
    for k, v in env.items():
        print(f"{k}={shlex.quote(str(v))}")


# ---------------------------------------------------------------- import, pending, ingest


def cmd_import(a: argparse.Namespace) -> None:
    """Store the replies of one sampling seed (``--seed``, default 42) of an earlier run (prompts checked
    against that run's item files)."""
    root = Path(a.root)
    load_model(root, a.model)
    preds_path = Path(a.preds)
    if preds_path.name.endswith(".partial"):
        raise SystemExit("refusing an unfinished predictions file")
    items: list[dict[str, Any]] = []
    for d in a.items:
        p = Path(d)
        for f in ([p] if p.is_file() else sorted(p.glob("*.jsonl"))):
            items.extend(load_item_rows(f))
    rows, stats = join_preds(read_jsonl(preds_path), items, f"import:{preds_path}", a.seed)
    out = store_dir(root, a.model, a.seed) / a.tag / "replies.jsonl"
    n = write_jsonl_new(out, rows)
    meta = {"model": a.model, "tag": a.tag, "source_predictions": str(preds_path),
            "source_sha256": sha256_file(preds_path), "item_files": a.items, "rows": n,
            "stats": dict(stats), "imported_utc": utc_now()}
    write_new(out.parent / "source.json", json.dumps(meta, indent=1) + "\n")
    write_index(root)
    print(json.dumps(meta))


def pending_items(store: dict, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out, seen = [], set()
    for it in items:
        key = (it["task"], it["id"], prompt_sha(it["prompt"]))
        if key in seen:
            continue
        seen.add(key)
        r = store.get(key)
        if r is None or r.get("api_error"):
            out.append(it)
    return out


def collect_items(dirs: list[str], tasks: list[str] | None) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d in dirs:
        p = Path(d)
        if (p / "tasks").is_dir():
            p = p / "tasks"
        for f in task_files(p, None).values():
            if tasks and f.name.split("_")[0] not in tasks:
                continue
            items.extend(load_item_rows(f))
    return items


def cmd_pending(a: argparse.Namespace) -> None:
    root = Path(a.root)
    rec = load_model(root, a.model)
    check_allowed(rec["name"], rec.get("checkpoint"))
    tasks = a.tasks.split(",") if a.tasks else None
    items = collect_items(a.sets, tasks)
    pend = pending_items(load_store(root, a.model, a.seed), items)
    if a.limit:  # a small first run (for example to check the API cost guard); the rest stays pending
        pend = pend[: a.limit]
    by_task: dict[str, list] = defaultdict(list)
    for it in pend:
        by_task[it["task"]].append(it)
    gdir = seed_dir(root, "gen", a.seed) / a.model / a.tag
    if gdir.exists():
        raise SystemExit(f"{gdir} exists")
    files = []
    for task, rows in sorted(by_task.items()):
        f = gdir / "items" / f"{task}_test.jsonl"
        write_jsonl_new(f, rows)
        files.append(str(f))
    info = {"model": a.model, "tag": a.tag, "sets": a.sets, "tasks": tasks, "items_considered": len(items),
            "pending": len(pend), "per_task": {t: len(v) for t, v in sorted(by_task.items())},
            "files": files, "written_utc": utc_now()}
    if a.seed != SEED:
        info["seed"] = a.seed
    write_new(gdir / "pending.json", json.dumps(info, indent=1) + "\n")
    (gdir / "benchmarks.txt").write_text(",".join(files) + "\n") if files else None
    print(json.dumps({k: info[k] for k in ("model", "tag", "pending", "per_task")}))


def cmd_ingest(a: argparse.Namespace) -> None:
    root = Path(a.root)
    rec = load_model(root, a.model)
    gdir = seed_dir(root, "gen", a.seed) / a.model / a.tag
    items: list[dict[str, Any]] = []
    files = sorted((gdir / "items").glob("*.jsonl"))
    for f in files:
        items.extend(load_item_rows(f))
    preds_path = gdir / a.out_subdir / f"predictions_seed{a.seed}.jsonl"
    if not preds_path.exists():
        raise SystemExit(f"{preds_path} missing (generation did not finish)")
    rows, stats = join_preds(read_jsonl(preds_path), items, f"gen:{a.tag}", a.seed)
    missing = len(items) - len(rows)
    out = store_dir(root, a.model, a.seed) / a.tag / "replies.jsonl"
    n = write_jsonl_new(out, rows)
    meta = {"model": a.model, "tag": a.tag, "source_predictions": str(preds_path),
            "source_sha256": sha256_file(preds_path), "rows": n, "items": len(items),
            "missing": missing, "stats": dict(stats), "ingested_utc": utc_now(),
            "slurm_job_id": a.job_id}
    write_new(out.parent / "source.json", json.dumps(meta, indent=1) + "\n")
    pend = json.loads((gdir / "pending.json").read_text())
    row = {
        "model": a.model, "checkpoint": rec.get("checkpoint") or rec.get("hf_id"), "tag": a.tag,
        "sets": pend.get("sets"), "files": {f.name: sha256_file(f) for f in files}, "items": len(items),
        "replies": n, "api_errors": stats.get("api_error", 0), "truncated": stats.get("truncated", 0),
        "slurm_job_id": a.job_id, "utc": utc_now(), "benchmark_version": "v2-provisional"}
    if a.seed != SEED:
        row["seed"] = a.seed
    append_jsonl(root / "test_ledger_v2p.jsonl", row)
    write_index(root)
    print(json.dumps(meta))


# ---------------------------------------------------------------- bootstrap and stats


def boot_ci(values: list[float], clusters: list[str] | None, *, n_boot: int = BOOT_N,
            seed: int = BOOT_SEED) -> tuple[float, float, float, int]:
    """Mean and percentile 95% interval. With clusters, resample whole clusters and take the
    pooled item mean of the resample. Returns (mean, lo, hi, units)."""
    import numpy as np

    v = np.asarray(values, dtype=float)
    n = len(v)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 0
    mean = float(v.mean())
    rng = np.random.default_rng(seed)
    if clusters is None:
        units = n
        stats = []
        for start in range(0, n_boot, 500):
            b = min(500, n_boot - start)
            idx = rng.integers(0, n, size=(b, n))
            stats.append(v[idx].mean(axis=1))
        s = np.concatenate(stats)
    else:
        keys = sorted(set(clusters))
        pos = {k: i for i, k in enumerate(keys)}
        cid = np.array([pos[c] for c in clusters])
        sums = np.bincount(cid, weights=v, minlength=len(keys))
        cnts = np.bincount(cid, minlength=len(keys)).astype(float)
        units = len(keys)
        idx = rng.integers(0, units, size=(n_boot, units))
        s = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(s, [2.5, 97.5])
    return mean, float(lo), float(hi), units


def group_stats(rows: list[dict[str, Any]], cluster: bool) -> dict[str, Any]:
    vals = [float(r["score"]) for r in rows]
    cl = None
    method = "item"
    if cluster:
        cl = [r["cluster"] or f"_item:{r['id']}" for r in rows]
        method = "cluster"
    mean, lo, hi, units = boot_ci(vals, cl)
    return {
        "n": len(rows), "mean": mean, "lo": lo, "hi": hi, "method": method,
        "units": units, "unclustered": sum(1 for r in rows if cluster and not r["cluster"]),
        "parse_failures": sum(1 for r in rows if r["parse_failed"]),
        "api_errors": sum(1 for r in rows if r["api_error"]),
        "scorer_errors": sum(1 for r in rows if r["scorer_error"]),
        "truncated": sum(1 for r in rows if r["truncated"]),
    }


def parse_variant(spec: str) -> dict[str, Any]:
    """NAME:TASK:KIND:V1,V2: a reported group of TASK without the items whose KIND (subset, cluster or
    id) is one of the values, for example no_unnameable:t15:cluster:G1056,G1058,G1050."""
    name, task, kind, values = spec.split(":", 3)
    if kind not in ("subset", "cluster", "id"):
        raise SystemExit(f"variant kind must be subset, cluster or id: {spec}")
    return {"name": name, "task": task, "kind": kind, "values": sorted(v for v in values.split(",") if v)}


def task_groups(rows: list[dict[str, Any]], variants: list[dict[str, Any]] = ()) -> dict[str, list[dict[str, Any]]]:
    """Named groups of one task: all, without known limits, per subset and per label source, and
    the variants (all items but those a variant names, with and without known limits)."""
    g: dict[str, list[dict[str, Any]]] = {"all": rows}
    # The task mean: items whose meta.extra.in_task_mean is not false and whose subset the build
    # manifest does not list as outside the means. ``all`` also holds experimental and pending items.
    mean_rows = [r for r in rows if r.get("in_task_mean", True)]
    g[TASK_MEAN] = mean_rows
    has_limit = any(r["known_limit"] for r in rows)
    if has_limit:
        g["all|no_known_limit"] = [r for r in rows if not r["known_limit"]]
        g["known_limit_only"] = [r for r in rows if r["known_limit"]]
        g[f"{TASK_MEAN}|no_known_limit"] = [r for r in mean_rows if not r["known_limit"]]
    for lg in sorted({r["label_group"] for r in rows}):
        g[f"label:{lg}"] = [r for r in rows if r["label_group"] == lg]
        if has_limit:
            g[f"label:{lg}|no_known_limit"] = [r for r in g[f"label:{lg}"] if not r["known_limit"]]
    for ls in sorted({r["label_source"] for r in rows}):
        g[f"label_source:{ls}"] = [r for r in rows if r["label_source"] == ls]
    for sub in sorted({r["subset"] for r in rows}):
        g[f"subset:{sub}"] = [r for r in rows if r["subset"] == sub]
        if any(r["known_limit"] for r in g[f"subset:{sub}"]):
            g[f"subset:{sub}|no_known_limit"] = [r for r in g[f"subset:{sub}"] if not r["known_limit"]]
    for v in variants:
        keep = [r for r in rows if r[v["kind"]] not in v["values"]]
        g[f"all|{v['name']}"] = keep
        g[f"only|{v['name']}"] = [r for r in rows if r[v["kind"]] in v["values"]]
        if has_limit:
            g[f"all|no_known_limit|{v['name']}"] = [r for r in keep if not r["known_limit"]]
    return {k: v for k, v in g.items() if v}


def item_score_rows(scored: list[dict[str, Any]], items: list[dict[str, Any]], model: str,
                    out_of_means: Iterable[str] = (), known_limits: dict[str, str] | None = None
                    ) -> list[dict[str, Any]]:
    """One row per scored item. ``out_of_means``: subsets outside every task mean (the build manifest's
    ``subsets_out_of_task_means``); ``known_limits``: {item id: limit} for items whose own record
    does not carry one (v1 items of the frozen v2 keep their v1 bytes, so their limits are only in
    the v2 manifest)."""
    by_key = {(it["task"], it["id"]): it for it in items}
    out_of_means = set(out_of_means)
    known_limits = known_limits or {}
    out = []
    for r in scored:
        it = by_key[(r["task"], r["id"])]
        ex = (it.get("meta") or {}).get("extra") or {}
        subset = ex.get("subset") or "frozen_v1"
        out.append({
            "model": model, "task": r["task"], "id": r["id"], "score": float(r["score"]),
            "correct": bool(r["correct"]), "parse_failed": bool(r["parse_failed"]),
            "api_error": bool(r.get("api_error")), "scorer_error": bool(r.get("scorer_error")),
            "truncated": r.get("finish_reason") == "length",
            "subset": subset,
            "in_task_mean": ex.get("in_task_mean") is not False and subset not in out_of_means,
            "label_source": ex.get("label_source") or "source_original",
            "label_group": label_group(ex.get("label_source")),
            "known_limit": ex.get("known_limit") or known_limits.get(r["id"]) or None,
            "cluster": cluster_of(it),
        })
    return out


def summarize(item_rows: list[dict[str, Any]], variants: list[dict[str, Any]] = ()) -> dict[str, Any]:
    """results[model][task][group] = stats; CAPEC family when t16 and t17 are both present."""
    res: dict[str, Any] = {}
    by_mt: dict[tuple[str, str], list] = defaultdict(list)
    for r in item_rows:
        by_mt[(r["model"], r["task"])].append(r)
    for (model, task), rows in sorted(by_mt.items()):
        cl = task in CLUSTER_TASKS
        tv = [v for v in variants if v["task"] == task]
        res.setdefault(model, {})[task] = {name: group_stats(g, cl) for name, g in task_groups(rows, tv).items()}
    for model, mres in res.items():
        t16, t17 = by_mt.get((model, "t16")), by_mt.get((model, "t17"))
        if t16 and t17:
            fam = [r for r in t16 + t17 if r["subset"] == "frozen_v1"]
            mres["capec_family"] = {"frozen_v1 t16+t17": group_stats(fam, True)}
    return res


def group_label(group: str) -> str:
    """The printed name of a group: ``all`` is marked as holding experimental and pending items."""
    if group == "all":
        return ALL_LABEL
    if group == "all|no_known_limit":  # a variant (all|<name>) chooses its own items and is not labelled
        return f"{group} (includes experimental and pending items)"
    return group


def build_inputs(src: Path, tdir: Path, known_limits_path: str | None) -> tuple[list[str], dict[str, str], dict]:
    """Subsets outside the means from the build manifest (``subsets_out_of_task_means``, also accepted
    from a frozen v2 manifest), and known limits by item id from ``--known-limits``: a JSONL of
    {item_id, known_limit} rows or a v2 ``manifest.json`` (its ``known_limits`` map)."""
    out_of_means: list[str] = []
    record: dict[str, Any] = {}
    for m in (src / "manifest.json", tdir.parent / "manifest.json"):
        if m.is_file():
            man = json.loads(m.read_text(encoding="utf-8"))
            out_of_means = list(man.get("subsets_out_of_task_means") or [])
            record["manifest"] = {"path": str(m), "sha256": sha256_file(m)}
            if not known_limits_path and isinstance(man.get("known_limits"), dict):  # a frozen v2 manifest
                known_limits_path = str(m)
            break
    limits: dict[str, str] = {}
    if known_limits_path:
        p = Path(known_limits_path)
        if p.suffix == ".json":
            limits = dict(json.loads(p.read_text(encoding="utf-8"))["known_limits"])
        else:
            limits = {r["item_id"]: r["known_limit"] for r in read_jsonl(p)}
        record["known_limits"] = {"path": str(p), "sha256": sha256_file(p), "items": len(limits)}
    record["subsets_out_of_task_means"] = out_of_means
    return out_of_means, limits, record


def render_md(results: dict[str, Any], title: str) -> str:
    lines = [f"# {title}", "",
             (f"Scores in points (our scorer's mean per item x 100). 95% percentile bootstrap, {BOOT_N} resamples, "
             f"seed {BOOT_SEED}; cluster bootstrap for {', '.join(sorted(CLUSTER_TASKS))} and the CAPEC family."), ""]
    tasks = sorted({t for m in results.values() for t in m})
    for task in tasks:
        lines += [f"## {task_label(task)}", "", "| Group | Model | n | Mean | 95% interval | Units | Parse fail | API err | Trunc |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        groups = []
        for m in results.values():
            for g in m.get(task, {}):
                if g not in groups:
                    groups.append(g)
        n_all = {model: m.get(task, {}).get("all", {}).get("n") for model, m in results.items()}
        for g in groups:
            for model, m in results.items():
                s = m.get(task, {}).get(g)
                if not s or (g not in ("all", TASK_MEAN) and "|" not in g and s["n"] == n_all.get(model)):
                    continue
                lines.append(f"| {group_label(g)} | {model_label(model)} | {s['n']} | {100 * s['mean']:.1f} | "
                             f"{100 * s['lo']:.1f} to {100 * s['hi']:.1f} | {s['units']} {s['method']} | "
                             f"{s['parse_failures']} | {s['api_errors']} | {s['truncated']} |")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- scoring


def score_model_task(root: Path, model: str, store: dict, task: str, task_file: Path, out_dir: Path,
                     allow_missing: bool, seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    from cybercti.eval.runner import run_eval

    items = load_item_rows(task_file)
    preds, missing = [], []
    for it in items:
        r = store.get((it["task"], it["id"], prompt_sha(it["prompt"])))
        if r is None:
            missing.append(it["id"])
            continue
        preds.append({"id": it["id"], "task": it["task"], "split": "test", "seed": seed, "sample_idx": 0,
                      "completion": r["completion"], "reasoning": r.get("reasoning"),
                      "finish_reason": r.get("finish_reason"), "usage": r.get("usage"),
                      "provider": r.get("provider"), "api_error": r.get("api_error")})
    if missing and not allow_missing:
        return [], items, len(missing)
    bench = task_file
    if missing:  # score the covered items only (reported as partial)
        keep = {p["id"] for p in preds}
        bench = out_dir / "covered_items.jsonl"
        write_jsonl_new(bench, [it for it in items if it["id"] in keep])
        items = [it for it in items if it["id"] in keep]
    pred_file = out_dir / "input_predictions.jsonl"
    write_jsonl_new(pred_file, preds)
    run_eval(benchmark_paths=[bench], model=model, base_url=None, api_key="EMPTY", seeds=[seed],
             temperature=0.0, max_tokens=0, concurrency=1, n_samples=1, catalog_dir=CATALOG_DIR,
             output_dir=out_dir / "scored", score_only_path=pred_file, require_seeds=True)
    scored = read_jsonl(out_dir / "scored" / f"predictions_seed{seed}.jsonl")
    return scored, items, len(missing)


def cmd_score(a: argparse.Namespace) -> None:
    root = Path(a.root)
    src = Path(a.tasks_dir)
    tdir = src / "tasks" if (src / "tasks").is_dir() else src
    build_id = a.build_id or src.name
    tasks = a.tasks.split(",") if a.tasks else None
    files = task_files(tdir, tasks)
    models = a.models.split(",") if a.models else sorted(p.stem for p in (root / "models").glob("*.json"))
    tag = a.tag or stamp()
    out = seed_dir(root, "scores", a.seed) / build_id / tag
    if out.exists():
        raise SystemExit(f"{out} exists")
    out_of_means, limits, inputs_record = build_inputs(src, tdir, a.known_limits)
    out.mkdir(parents=True)
    all_rows: list[dict[str, Any]] = []
    coverage: dict[str, dict[str, Any]] = {}
    for model in models:
        rec = load_model(root, model)
        check_allowed(rec["name"], rec.get("checkpoint"))
        store = load_store(root, model, a.seed)
        coverage[model] = {}
        rows_m: list[dict[str, Any]] = []
        complete = True
        for task, f in files.items():
            scored, items, missing = score_model_task(root, model, store, task, f, out / model / task, a.allow_missing,
                                                      a.seed)
            coverage[model][task] = {"items": len(load_item_rows(f)), "missing": missing,
                                     "scored": len(scored)}
            if missing and not a.allow_missing:
                complete = False
                continue
            rows_m.extend(item_score_rows(scored, items, model, out_of_means, limits))
        if complete or a.allow_missing:
            all_rows.extend(rows_m)
        status = "scored" if complete or a.allow_missing else "SKIPPED (missing replies)"
        print(f"{model} {status}: " + ", ".join(f"{t} {c['items'] - c['missing']}/{c['items']}" for t, c in coverage[model].items()))
    write_jsonl_new(out / "item_scores.jsonl", all_rows)
    variants = [parse_variant(s) for s in a.variant]
    results = summarize(all_rows, variants)
    meta = {"build_id": build_id, "tasks_dir": str(tdir), "tag": tag, "models": models,
            "files": {t: {"path": str(f), "sha256": sha256_file(f)} for t, f in files.items()},
            "coverage": coverage, "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "interval": "percentile 95%",
                                                "cluster_tasks": CLUSTER_TASKS},
            "variants": variants, "allow_missing": a.allow_missing, "scored_utc": utc_now(), "git": _git(),
            "task_mean_group": TASK_MEAN, "all_group": ALL_LABEL, "inputs": inputs_record}
    title = f"Re-evaluation on {build_id} ({tag})"
    if a.seed != SEED:
        meta["seed"] = a.seed
        title = f"Re-evaluation on {build_id} ({tag}, sampling seed {a.seed})"
    write_new(out / "results.json", json.dumps({"meta": meta, "results": results}, indent=1) + "\n")
    write_new(out / "results.md", render_md(results, title))
    print(f"wrote {out}")


def _git() -> dict[str, Any]:
    try:
        from cybercti.provenance import git_info

        c, d = git_info()
        return {"commit": c, "dirty": d}
    except Exception:  # noqa: BLE001
        return {}


def mean_group(groups: dict[str, Any], wanted: str = TASK_MEAN) -> str:
    """The group to report for a task. The task-mean group by default; a results.json written before
    that group existed falls back to the ``main`` variant, and to ``all`` only when the task has no
    subset that builds put outside the means."""
    if wanted != TASK_MEAN or wanted in groups:
        if wanted not in groups:
            raise SystemExit(f"group {wanted!r} is not in the results")
        return wanted
    if "all|main" in groups:
        return "all|main"
    outside = [s for s in KNOWN_OUT_OF_MEANS if f"subset:{s}" in groups]
    if outside:
        raise SystemExit(f"no task-mean group, and the results hold {outside}; rescore, or pass --group all")
    return "all"


def resolve_group(name: str, groups: dict[str, Any]) -> str | None:
    """A table group name for one task's results, with the fallbacks of ``mean_group`` for results
    written before the task_mean group existed (None: no group stands for it)."""
    if name in groups or not name.startswith(TASK_MEAN):
        return name
    try:
        base = mean_group(groups)
    except SystemExit:
        return None
    if name == TASK_MEAN:
        return base
    rest = name.removeprefix(TASK_MEAN)  # e.g. "|no_known_limit"
    if base == "all|main":
        return f"all{rest}|main"
    return f"all{rest}"


def cmd_compare(a: argparse.Namespace) -> None:
    """Compare a score folder's per-task means with an earlier run's seed-42 summary."""
    res = json.loads((Path(a.scores) / "results.json").read_text())["results"]
    worst = 0.0
    for spec in a.pairs:
        model, summ = spec.split("=", 1)
        old = json.loads(Path(summ).read_text())["per_seed"][str(SEED)]
        for task, groups in sorted(res.get(model, {}).items()):
            if task not in old:
                continue
            name = mean_group(groups, a.group)
            new_mean, n = groups[name]["mean"], groups[name]["n"]
            o = old[task]
            diff = new_mean - o["our_score"]
            worst = max(worst, abs(diff))
            print(f"{model} {task} [{group_label(name)}]: new {100 * new_mean:.2f} (n {n}) old {100 * o['our_score']:.2f} "
                  f"(n {o['total']}) diff {100 * diff:+.3f}")
    print(f"largest absolute difference: {100 * worst:.3f} points")


def cmd_table(a: argparse.Namespace) -> None:
    """A wide markdown table: one row per task and group, one column per model (mean, interval)."""
    res = json.loads((Path(a.scores) / "results.json").read_text())["results"]
    models = a.models.split(",") if a.models else sorted(res)
    groups = a.groups.split(",")
    tasks = sorted({t for m in models for t in res.get(m, {})})
    lines = ["| Task | Group | n | " + " | ".join(model_label(m) for m in models) + " |", "| --- | --- | --- | " + "--- | " * len(models)]
    for task in tasks:
        names = []
        for m in models:
            have = res.get(m, {}).get(task, {})
            wanted = [resolve_group(g, have) for g in groups]
            for g in have:
                if g not in names and (g in wanted or any(g.startswith(p) for p in groups if p.endswith((":", "|")))):
                    names.append(g)
        for g in names:
            cells, n = [], ""
            for m in models:
                s = res.get(m, {}).get(task, {}).get(g)
                if s:
                    n = s["n"]
                    cells.append(f"{100 * s['mean']:.1f} ({100 * s['lo']:.1f}-{100 * s['hi']:.1f})")
                else:
                    cells.append("")
            lines.append(f"| {task_label(task)} | {group_label(g)} | {n} | " + " | ".join(cells) + " |")
    print("\n".join(lines))


def cmd_api_cost(a: argparse.Namespace) -> None:
    """Estimated cost of the pending items of each API model: the mean prompt and completion tokens
    per item of its saved replies of the same task (all tasks when a task has none) times the
    recorded USD prices per million tokens. Nothing is called."""
    root = Path(a.root)
    tasks = a.tasks.split(",") if a.tasks else None
    items = collect_items(a.sets, tasks)
    total = 0.0
    for p in sorted((root / "models").glob("*.json")):
        rec = json.loads(p.read_text())
        if rec["kind"] != "api":
            continue
        s = rec["serve"]
        p_in, p_out = float(s["p_in_usd_per_mtok"]), float(s["p_out_usd_per_mtok"])
        store = load_store(root, rec["name"])  # token counts: the seed-42 replies
        tok: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for r in store.values():
            u = r.get("usage") or {}
            if "prompt_tokens" in u and "completion_tokens" in u:
                tok[r["task"]].append((u["prompt_tokens"], u["completion_tokens"]))
        every = [t for v in tok.values() for t in v]
        pend = pending_items(load_store(root, rec["name"], a.seed) if a.seed != SEED else store, items)
        per_task = Counter(it["task"] for it in pend)
        for spec in (a.extra or "").split(","):
            if spec:
                t, n = spec.split("=")
                per_task[t] += int(n)
        cost = 0.0
        for task, n in per_task.items():
            src = tok.get(task) or every
            if not src:  # no saved reply with token counts: nothing to estimate from
                print(f"{rec['name']}: {task}: no saved replies with usage, no estimate")
                continue
            mi = sum(x for x, _ in src) / len(src)
            mo = sum(y for _, y in src) / len(src)
            cost += n * (mi * p_in + mo * p_out) / 1e6
        total += cost
        print(f"{rec['name']}: pending {sum(per_task.values())} {dict(per_task)} est {cost:.2f} USD "
              f"(p_in {p_in}, p_out {p_out} USD per M tokens; {rec['serve'].get('provider')})")
    print(f"total est {total:.2f} USD")


def cmd_assemble(a: argparse.Namespace) -> None:
    from cybercti.benchlabel.assemble import assemble

    man = assemble(a.build_id, a.new_items, tasks=a.tasks.split(",") if a.tasks else None,
                   decisions_files=a.decisions, known_limits_files=a.known_limits, out_root=a.out_root)
    print(json.dumps({"build_id": man["build_id"], "total_items": man["total_items"], "tasks": man["tasks"]}))


# ---------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--seed", type=int, default=SEED,
                    help="sampling seed (default 42: the original replies/, gen/ and scores/ folders; seed N uses "
                    "replies_seedN/, gen_seedN/ and scores_seedN/)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("register")
    p.add_argument("--name", required=True)
    p.add_argument("--kind", required=True, choices=["gemma_base", "gemma_full", "open_local", "api"])
    p.add_argument("--checkpoint")
    p.add_argument("--from-run")
    p.add_argument("--note")
    p.add_argument("--allow-unfinished", action="store_true")
    p.set_defaults(fn=cmd_register)
    p = sub.add_parser("serve-env")
    p.add_argument("--model", required=True)
    p.set_defaults(fn=cmd_serve_env)
    p = sub.add_parser("import")
    p.add_argument("--model", required=True)
    p.add_argument("--preds", required=True)
    p.add_argument("--items", nargs="+", required=True, help="item files or folders the run answered")
    p.add_argument("--tag", required=True)
    p.set_defaults(fn=cmd_import)
    p = sub.add_parser("pending")
    p.add_argument("--model", required=True)
    p.add_argument("--sets", nargs="+", required=True, help="build folders or task folders")
    p.add_argument("--limit", type=int, default=0, help="keep only the first N pending items")
    p.add_argument("--tasks")
    p.add_argument("--tag", required=True)
    p.set_defaults(fn=cmd_pending)
    p = sub.add_parser("ingest")
    p.add_argument("--model", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID"))
    p.add_argument("--out-subdir", default="out", help="folder of the generation run (test19 for API runs)")
    p.set_defaults(fn=cmd_ingest)
    p = sub.add_parser("score")
    p.add_argument("--tasks-dir", required=True, help="a build folder or a folder of tNN_test.jsonl")
    p.add_argument("--build-id")
    p.add_argument("--tasks")
    p.add_argument("--models")
    p.add_argument("--tag")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--variant", action="append", default=[], help="NAME:TASK:subset|cluster|id:V1,V2 (repeatable)")
    p.add_argument("--known-limits", help="known limits by item id: a JSONL of {item_id, known_limit} or a v2 "
                   "manifest.json (default: the known_limits map of the tasks folder's manifest, if it has one; "
                   "v1 items of the frozen v2 carry theirs only there)")
    p.set_defaults(fn=cmd_score)
    p = sub.add_parser("compare")
    p.add_argument("--scores", required=True)
    p.add_argument("--pairs", nargs="+", required=True, help="model=path/to/summary.json")
    p.add_argument("--group", default=TASK_MEAN, help="group to compare (default: the task mean; all includes "
                   "experimental and pending items)")
    p.set_defaults(fn=cmd_compare)
    p = sub.add_parser("assemble", help="the kit's assembler (cybercti.benchlabel.assemble), from the command line")
    p.add_argument("--build-id", required=True)
    p.add_argument("--new-items", nargs="*", default=[])
    p.add_argument("--tasks")
    p.add_argument("--decisions", nargs="*", default=[])
    p.add_argument("--known-limits", nargs="*", default=[])
    p.add_argument("--out-root", default=str(BUILDS_ROOT))
    p.set_defaults(fn=cmd_assemble)
    p = sub.add_parser("table")
    p.add_argument("--scores", required=True)
    p.add_argument("--models")
    p.add_argument("--groups", default=f"{TASK_MEAN},{TASK_MEAN}|no_known_limit,subset:",
                   help="group names; a name ending in : is a prefix. all includes experimental and pending items")
    p.set_defaults(fn=cmd_table)
    p = sub.add_parser("api-cost")
    p.add_argument("--sets", nargs="+", required=True)
    p.add_argument("--tasks")
    p.add_argument("--extra", help="hypothetical new items, e.g. t01=200,t02=200,t03=200")
    p.set_defaults(fn=cmd_api_cost)
    p = sub.add_parser("index")
    p.set_defaults(fn=lambda a: write_index(Path(a.root)))
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
