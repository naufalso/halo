"""MINERVA dev evaluation for Stage 5 checkpoints: their prompts, their reward code, plus ours.

MINERVA (github.com/Athena-Software-Group/minerva, commit 6e19415) is the baseline. Its code
has no license, so it is never copied here: `score` and `golden` import it from a local clone
(default $PROJECT_DIR/workspace/external/minerva_baseline/repo) at run time. Its data stays
in $PROJECT_DIR/workspace/external/minerva_baseline/raw and is never written into this repo.

Subcommands (all CPU except `generate`, which needs a running vLLM server):

  convert   minerva_base_dev.parquet -> items.jsonl (id minerva_dev_<extra_info.index>, their
            system and user messages unchanged, ground truth, reward_fn, task, extra_info).
  golden    Score the 1,200 stored Llama replies in minerva_dev_v2_*.parquet with their
            reward_minerva and report agreement with the stored final_reward. This checks
            that their code runs here as it did for them.
  generate  Send every item to an OpenAI-compatible server through cybercti.eval.runner's own
            request function (same seeds rule, reasoning field and extra_body as the dev runs).
  score     Their score: reward_minerva(data_source, answer channel, ground_truth, extra_info)
            exactly as verl calls it (dev split, so their fallback extraction is on). Ours: the
            answer inside the last \\boxed{} mapped onto our scorer for the matching task
            (strict: no box is a parse failure). Per-row format flags: empty answer,
            truncated, no box, their fallback used, CWE mention penalty.
  selftest  Write fake predictions (gold inside \\boxed{}, and empty) for the plumbing check.

Their headline (verl ray_trainer `val-core/minerva-dev/reward/mean`) is the item mean over
the whole dev file; per data_source (reward function) means are their breakdown. We also
report the mean over the 16 tasks.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")
EXT = Path("$PROJECT_DIR/workspace/external/minerva_baseline")
DEV_PARQUET = EXT / "raw/minerva_base_dev.parquet"
GOLDEN_PARQUET = EXT / "raw/minerva_dev_v2_from_minerva_dev_v3_from_v2.parquet"
MINERVA_REPO = EXT / "repo"
PYDEPS = EXT / "pydeps"
MINERVA_COMMIT = "6e19415aae8248521cb94aa4191e7d5c19086721"
CATALOG_DIR = MAIN_REPO / "data/raw/catalogs"
API_MAX_CONSECUTIVE_ERRORS = 20

# MINERVA reward function -> (our task whose scorer applies, reply key, value kind).
OURS = {
    "reward_technique_id": ("t01", "technique", "technique"),
    "reward_technique_detection_sigma": ("t01", "technique", "technique"),
    "reward_technique_detection_art": ("t01", "technique", "technique"),
    "reward_technique_detection_sentinel": ("t01", "technique", "technique"),
    "reward_technique_detection_splunk": ("t01", "technique", "technique"),
    "reward_tactic_ids": ("t13", "tactics", "tactics"),
    "reward_mitigation_ids": ("t14", "mitigations", "mitigations"),
    "reward_cwe_ids": ("t04", "cwe", "cwe"),
    "reward_cvss_v31": ("t05", "vector", "vector"),
    "reward_threat_actor_name": ("t15", "groups", "groups"),
    "reward_capec_id": ("t16", "capec", "capec"),
}
_IC = re.IGNORECASE
ID_RE = {
    "technique": re.compile(r"T\d{4}(?:\.\d{3})?", _IC),
    "tactics": re.compile(r"TA\d{4}", _IC),
    "mitigations": re.compile(r"M\d{4}", _IC),
    "cwe": re.compile(r"CWE-\d+", _IC),
    "capec": re.compile(r"CAPEC-\d+", _IC),
    "vector": re.compile(r"CVSS:3\.1/[A-Z:/]+", _IC),
}
BOXED_RE = re.compile(r"\\boxed\s*\{")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str:
    sys.path.insert(0, str(REPO / "src"))
    from cybercti.provenance import git_info

    commit, dirty = git_info()
    return f"{commit}{'+dirty' if dirty else ''}"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _plain(value: Any) -> Any:
    """numpy and pyarrow scalars and arrays -> plain Python (for json)."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


# ----------------------------------------------------------------------- their reward code


def load_reward(repo: Path) -> Any:
    """Import their reward_minerva from the clone and check it is fully wired."""
    head = (repo / ".git/HEAD").read_text().strip() if (repo / ".git/HEAD").exists() else ""
    if head and not head.startswith(MINERVA_COMMIT[:7]) and MINERVA_COMMIT not in head:
        print(f"note: clone HEAD is {head!r}, expected {MINERVA_COMMIT[:7]}")
    rdir = repo / "rlvr/verl/utils/reward_score"
    # Register their helper under both names so reward_minerva never imports rlvr.verl
    # (whose __init__ pulls in the training stack).
    spec = importlib.util.spec_from_file_location("myreward_boxed", rdir / "myreward_boxed.py")
    boxed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(boxed)
    sys.modules["myreward_boxed"] = boxed
    sys.modules["rlvr.verl.utils.reward_score.myreward_boxed"] = boxed
    if str(repo) not in sys.path:
        sys.path.append(str(repo))
    # Their CVSS reward needs PyPI `cvss` (3.6, LGPLv3+), unpacked outside our repo.
    if PYDEPS.is_dir() and str(PYDEPS) not in sys.path:
        sys.path.append(str(PYDEPS))
    spec = importlib.util.spec_from_file_location("reward_minerva", rdir / "reward_minerva.py")
    rm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rm)
    if rm.minerva_reward is None:
        raise SystemExit("their minerva.reward failed to import; every task would score 0")
    if not rm._ALIAS_DICT:
        raise SystemExit("their aliases.csv is missing or empty")
    if not rm.minerva_reward._load_threat_actor_lookup():
        raise SystemExit("their threat_actor_lookup.json is missing (LFS pointer?)")
    return rm


def their_score(rm: Any, row: dict[str, Any], answer: str) -> float:
    return float(rm.reward_minerva(row["data_source"], answer, row["ground_truth"],
                                   extra_info=row["extra_info"]))


# ------------------------------------------------------------------------------ convert


def cmd_convert(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    table = pq.read_table(args.parquet).to_pylist()
    items, seen = [], set()
    for r in table:
        ei = _plain(r["extra_info"])
        idx = int(ei["index"])
        if idx in seen:
            raise SystemExit(f"duplicate extra_info.index {idx}")
        seen.add(idx)
        if ei.get("split") != "dev":
            raise SystemExit(f"row {idx} has split {ei.get('split')!r}, expected dev")
        msgs = [{"role": m["role"], "content": m["content"]} for m in _plain(r["prompt"])]
        if msgs[0]["role"] != "system" or msgs[0]["content"] != ei.get("system_prompt"):
            raise SystemExit(f"row {idx}: first message is not their system prompt")
        items.append({
            "id": f"minerva_dev_{idx:04d}",
            "index": idx,
            "task": ei["task"],
            "data_source": r["data_source"],
            "reward_fn": ei["reward_fn"],
            "messages": msgs,
            "ground_truth": r["reward_model"]["ground_truth"],
            "extra_info": ei,
        })
    items.sort(key=lambda x: x["index"])
    bad = [i["id"] for i in items if i["data_source"] != i["reward_fn"]]
    if bad:
        raise SystemExit(f"data_source differs from reward_fn on {len(bad)} rows, e.g. {bad[:3]}")
    write_jsonl(args.out, items)
    by_task: dict[str, int] = defaultdict(int)
    examples: dict[str, list[str]] = defaultdict(list)
    for i in items:
        by_task[f"{i['task']} ({i['reward_fn']})"] += 1
        if len(examples[i["reward_fn"]]) < 3:
            examples[i["reward_fn"]].append(str(i["ground_truth"])[:80])
    meta = {"source": str(args.parquet), "source_sha256": sha256_file(args.parquet),
            "items": len(items), "tasks": dict(sorted(by_task.items())),
            "ground_truth_examples": examples, "git_commit": git_commit(), "seed": args.seed}
    write_json(args.out.with_suffix(".meta.json"), meta)
    print(json.dumps(meta, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------- golden


def cmd_golden(args: argparse.Namespace) -> None:
    import pyarrow.parquet as pq

    rm = load_reward(args.minerva_repo)
    rows = pq.read_table(args.parquet).to_pylist()
    variants = {
        "response/dev": ("response", "dev"),
        "response/train": ("response", "train"),
        "response_final/dev": ("response_final", "dev"),
        "response_final/train": ("response_final", "train"),
    }
    agree: dict[str, dict[str, list[int]]] = {v: defaultdict(lambda: [0, 0]) for v in variants}
    mism: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        stored = float(r["final_reward"])
        for name, (col, split) in variants.items():
            row = {"data_source": r["data_source"], "ground_truth": r["answer"],
                   "extra_info": {"split": split}}
            got = their_score(rm, row, r[col] or "")
            ok = abs(got - stored) < 1e-6
            cell = agree[name][r["data_source"]]
            cell[0] += ok
            cell[1] += 1
            if not ok and len(mism[name]) < 5:
                mism[name].append({"uid": r["uid"], "data_source": r["data_source"],
                                   "stored": stored, "got": got, "answer": r["answer"],
                                   "tail": (r[col] or "")[-200:]})
    out = {"parquet": str(args.parquet), "sha256": sha256_file(args.parquet), "rows": len(rows),
           "agreement": {v: {ds: c for ds, c in sorted(d.items())} for v, d in agree.items()},
           "totals": {v: [sum(c[0] for c in d.values()), sum(c[1] for c in d.values())]
                      for v, d in agree.items()},
           "mismatch_examples": mism, "git_commit": git_commit()}
    write_json(args.out, out)
    for v, (ok, n) in out["totals"].items():
        print(f"{v}: {ok}/{n} agree")
    for v, d in out["agreement"].items():
        print(v, {ds: f"{c[0]}/{c[1]}" for ds, c in d.items()})


# ----------------------------------------------------------------------------- generate


def cmd_generate(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "src"))
    from openai import OpenAI

    from cybercti.eval.runner import API_MAX_RETRIES, _call_chat_completion
    from cybercti.schema import ChatMessage, Item, ItemMeta

    items = read_jsonl(args.items)
    if args.tasks:
        keep = set(args.tasks.split(","))
        items = [r for r in items if r["task"] in keep]
        if not items:
            raise SystemExit(f"no items for tasks {sorted(keep)}")
    if args.limit:
        items = items[: args.limit]
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    client = OpenAI(base_url=args.base_url, api_key="local", max_retries=API_MAX_RETRIES)
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    def to_item(r: dict[str, Any]) -> Any:
        return Item(id=r["id"], task="minerva_dev", split="dev",
                    prompt=[ChatMessage(role=m["role"], content=m["content"]) for m in r["messages"]],
                    answer=json.dumps({"ground_truth": r["ground_truth"]}),
                    meta=ItemMeta(source="minerva_base_dev", source_id=str(r["index"]),
                                  license="eval-only", generator_version="stage5_minerva_eval"))

    def one(r: dict[str, Any]) -> dict[str, Any]:
        base = {"id": r["id"], "index": r["index"], "task": r["task"],
                "data_source": r["data_source"], "seed": args.seed}
        try:
            reply = _call_chat_completion(client, model=args.model, item=to_item(r),
                                          temperature=args.temperature, max_tokens=args.max_tokens,
                                          seed=args.seed * 1000, extra_body=extra_body)
        except Exception as exc:  # noqa: BLE001 - an API failure becomes a failed row
            return {**base, "completion": None, "reasoning": None, "finish_reason": None,
                    "usage": None, "api_error": f"{type(exc).__name__}: {exc}"}
        return {**base, "completion": reply.content, "reasoning": reply.reasoning,
                "finish_reason": reply.finish_reason, "usage": reply.usage, "api_error": None}

    t0 = time.time()
    rows: list[dict[str, Any]] = []
    partial = out_dir / f"predictions_seed{args.seed}.jsonl.partial"
    consecutive = 0
    with partial.open("w", encoding="utf-8") as fh, \
            ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = [pool.submit(one, r) for r in items]
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            consecutive = consecutive + 1 if row["api_error"] else 0
            if consecutive >= API_MAX_CONSECUTIVE_ERRORS:
                for f in futures:
                    f.cancel()
                raise SystemExit(f"{consecutive} API errors in a row; last: {row['api_error']}")
    rows.sort(key=lambda r: r["index"])
    write_jsonl(out_dir / f"predictions_seed{args.seed}.jsonl", rows)
    partial.unlink()
    errors = sum(1 for r in rows if r["api_error"])
    meta = {"items": str(args.items), "items_sha256": sha256_file(args.items), "model": args.model,
            "base_url": args.base_url, "seed": args.seed, "call_seed": args.seed * 1000,
            "temperature": args.temperature, "max_tokens": args.max_tokens,
            "extra_body": extra_body, "concurrency": args.concurrency, "rows": len(rows),
            "api_errors": errors, "seconds": round(time.time() - t0, 1),
            "git_commit": git_commit()}
    write_json(out_dir / "generate_meta.json", meta)
    print(json.dumps(meta, indent=1))
    if errors:
        sys.exit(3)


# -------------------------------------------------------------------------------- score


def last_boxed(text: str) -> str | None:
    """Content of the last balanced \\boxed{...}, or None."""
    for m in reversed(list(BOXED_RE.finditer(text or ""))):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            return text[m.end(): i - 1].strip()
    return None


def _ids(kind: str, text: str) -> list[str]:
    seen: list[str] = []
    for m in ID_RE[kind].findall(text or ""):
        v = m.upper()
        if v not in seen:
            seen.append(v)
    return seen


def _payload(kind: str, text: str) -> dict[str, Any] | None:
    """Our reply payload from a boxed answer (or the gold string); None if nothing usable."""
    if kind == "groups":
        names = [n.strip(" .*`'\"") for n in re.split(r"[,;\n]|\band\b", text or "")]
        names = [n for n in names if n]
        return {"groups": names} if names else None
    if kind == "vector":
        v = _ids("vector", text)
        return {"vector": v[0]} if v else None
    ids = _ids(kind, text)
    if kind in ("technique", "capec"):
        return {kind: ids[0]} if ids else None
    return {kind: ids}


class Ours:
    """Our scorers applied to MINERVA items through a synthetic Item of the matching task."""

    def __init__(self, catalog_dir: Path) -> None:
        sys.path.insert(0, str(REPO / "src"))
        from cybercti.catalogs import CatalogBundle
        from cybercti.schema import ChatMessage, Item, ItemMeta
        from cybercti.scoring import score

        self.catalogs = CatalogBundle.load_default(catalog_dir)
        self.Item, self.ChatMessage, self.ItemMeta, self.score = Item, ChatMessage, ItemMeta, score

    def __call__(self, row: dict[str, Any], answer: str) -> dict[str, Any]:
        spec = OURS.get(row["reward_fn"])
        if spec is None:
            return {"ours": None, "ours_minerva": None, "ours_parse_failed": None}
        task, _key, kind = spec
        gold = _payload(kind, str(row["ground_truth"]))
        if gold is None:
            return {"ours": None, "ours_minerva": None, "ours_parse_failed": None,
                    "ours_error": "gold not parseable"}
        item = self.Item(id=row["id"], task=task, split="dev",
                         prompt=[self.ChatMessage(role="user", content="-")],
                         answer=json.dumps(gold),
                         meta=self.ItemMeta(source="minerva_base_dev", source_id=row["id"],
                                            license="eval-only",
                                            generator_version="stage5_minerva_eval"))
        boxed = last_boxed(answer)
        pred = _payload(kind, boxed) if boxed is not None else None
        completion = json.dumps(pred) if pred is not None else ""
        res = self.score(item, completion, catalogs=self.catalogs, reasoning_separated=True)
        return {"ours": res.score, "ours_minerva": res.minerva_score,
                "ours_parse_failed": res.parse_failed}


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def cmd_score(args: argparse.Namespace) -> None:
    rm = load_reward(args.minerva_repo)
    ours = Ours(args.catalog_dir) if not args.no_ours else None
    items = {r["id"]: r for r in read_jsonl(args.items)}
    preds = read_jsonl(args.preds)
    missing = set(items) - {p["id"] for p in preds}
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} items have no prediction, e.g. {sorted(missing)[:3]}")
    scored = []
    for p in preds:
        row = items[p["id"]]
        answer = p.get("completion") or ""
        theirs = their_score(rm, row, answer)
        boxed = last_boxed(answer)
        pred_their = rm._extract_predicted(row["data_source"], answer, allow_fallback=True)
        rec = {
            "id": p["id"], "index": row["index"], "task": row["task"],
            "data_source": row["data_source"], "seed": p.get("seed"),
            "theirs": theirs,
            "empty": not answer.strip(),
            "truncated": p.get("finish_reason") == "length",
            "no_box": boxed is None,
            "their_fallback": boxed is None and bool(pred_their),
            "api_error": bool(p.get("api_error")),
        }
        if row["data_source"] == "reward_cwe_ids":
            n_true = len(set(_ids("cwe", str(row["ground_truth"]))))
            rec["cwe_penalty"] = len(set(_ids("cwe", answer))) > n_true > 0
        if ours is not None:
            rec.update(ours(row, answer))
        scored.append(rec)
    out_dir: Path = args.out
    write_jsonl(out_dir / "scored.jsonl", scored)
    summary = summarize(scored)
    summary.update(items=str(args.items), preds=str(args.preds),
                   preds_sha256=sha256_file(args.preds), minerva_repo=str(args.minerva_repo),
                   minerva_commit=MINERVA_COMMIT, answer_text="answer channel only (completion)",
                   git_commit=git_commit(), seed=args.seed)
    write_json(out_dir / "summary.json", summary)
    md = summary_md(summary)
    (out_dir / "summary.md").write_text(md)
    print(md)


FLAGS = ("empty", "truncated", "no_box", "their_fallback", "api_error")


def _group(scored: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        groups[r[key]].append(r)
    out = {}
    for g, rows in sorted(groups.items()):
        ours_rows = [r["ours"] for r in rows if r.get("ours") is not None]
        e = {"n": len(rows), "theirs": _mean([r["theirs"] for r in rows]),
             "ours": _mean(ours_rows), "ours_n": len(ours_rows),
             "ours_minerva": _mean([r["ours_minerva"] for r in rows
                                    if r.get("ours_minerva") is not None]),
             "ours_parse_failed": sum(1 for r in rows if r.get("ours_parse_failed"))}
        for f in FLAGS:
            e[f] = sum(1 for r in rows if r.get(f))
        e["cwe_penalty"] = sum(1 for r in rows if r.get("cwe_penalty"))
        e["item_theirs"] = {r["id"]: r["theirs"] for r in rows}
        e["item_ours"] = {r["id"]: r["ours"] for r in rows if r.get("ours") is not None}
        out[g] = e
    return out


def summarize(scored: list[dict[str, Any]], exclude: set[str] | None = None) -> dict[str, Any]:
    rows = [r for r in scored if not exclude or r["id"] not in exclude]
    by_task = _group(rows, "task")
    by_ds = _group(rows, "data_source")
    ours_rows = [r["ours"] for r in rows if r.get("ours") is not None]
    return {
        "n": len(rows),
        "excluded": len(scored) - len(rows),
        "theirs_item_mean": _mean([r["theirs"] for r in rows]),
        "theirs_mean_over_tasks": _mean([t["theirs"] for t in by_task.values()]),
        "theirs_mean_over_data_sources": _mean([t["theirs"] for t in by_ds.values()]),
        "ours_item_mean": _mean(ours_rows),
        "ours_n": len(ours_rows),
        "flags": {f: sum(1 for r in rows if r.get(f)) for f in (*FLAGS, "cwe_penalty")},
        "ours_parse_failed": sum(1 for r in rows if r.get("ours_parse_failed")),
        "tasks": by_task,
        "data_sources": by_ds,
    }


def _f(x: float | None) -> str:
    return "" if x is None else f"{x:.4f}"


def summary_md(s: dict[str, Any]) -> str:
    lines = ["# MINERVA dev", "",
             (f"{s['n']} items (excluded {s['excluded']}). Their score: reward_minerva at "
              f"{MINERVA_COMMIT[:7]} on the answer channel, dev split (fallback extraction on); "
              "threat-actor names use their threat_actor_lookup.json. Ours: our scorer for the "
              "matching task on the last \\boxed{} answer, no fallback."), "",
             f"- Their headline (item mean): **{_f(s['theirs_item_mean'])}**",
             (f"- Mean over 16 tasks: {_f(s['theirs_mean_over_tasks'])}; over 11 reward "
              f"functions: {_f(s['theirs_mean_over_data_sources'])}"),
             (f"- Ours (item mean over {s['ours_n']} mapped items): {_f(s['ours_item_mean'])}; "
              f"our parse failures {s['ours_parse_failed']}"),
             "- Format: " + ", ".join(f"{k} {v}" for k, v in s["flags"].items()), "",
             ("| task | n | theirs | ours | ours (Minerva rule) | empty | truncated | no box | "
              "their fallback | CWE penalty |"),
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for t, e in s["tasks"].items():
        lines.append(f"| {t} | {e['n']} | {_f(e['theirs'])} | {_f(e['ours'])} | "
                     f"{_f(e['ours_minerva'])} | {e['empty']} | {e['truncated']} | "
                     f"{e['no_box']} | {e['their_fallback']} | {e['cwe_penalty']} |")
    lines += ["", "| reward function | n | theirs | ours |", "| --- | ---: | ---: | ---: |"]
    for d, e in s["data_sources"].items():
        lines.append(f"| {d} | {e['n']} | {_f(e['theirs'])} | {_f(e['ours'])} |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- selftest


def cmd_selftest(args: argparse.Namespace) -> None:
    items = read_jsonl(args.items)
    gold, empty = [], []
    for r in items:
        base = {"id": r["id"], "index": r["index"], "task": r["task"],
                "data_source": r["data_source"], "seed": args.seed, "reasoning": None,
                "finish_reason": "stop", "usage": None, "api_error": None}
        gold.append({**base, "completion": f"Reasoning.\n\n\\boxed{{{r['ground_truth']}}}"})
        empty.append({**base, "completion": ""})
    write_jsonl(args.out / "gold_boxed.jsonl", gold)
    write_jsonl(args.out / "empty.jsonl", empty)
    print(f"wrote {len(gold)} fake rows each to {args.out}")


# -------------------------------------------------------------------------------- paired


def paired(run: dict[str, float], ref: dict[str, float]) -> tuple[float, float, int]:
    keys = sorted(set(run) & set(ref))
    d = [run[k] - ref[k] for k in keys]
    if not d:
        return math.nan, math.nan, 0
    se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return sum(d) / len(d), se, len(d)


# ----------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("convert")
    p.add_argument("--parquet", type=Path, default=DEV_PARQUET)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42, help="unused; all items are kept")
    p = sub.add_parser("golden")
    p.add_argument("--parquet", type=Path, default=GOLDEN_PARQUET)
    p.add_argument("--minerva-repo", type=Path, default=MINERVA_REPO)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42, help="unused; no sampling")
    p = sub.add_parser("generate")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--extra-body", default='{"top_k": 64, "top_p": 0.95}')
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--concurrency", type=int, default=256)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tasks", default="", help="comma list of task names to keep (default all)")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--minerva-repo", type=Path, default=MINERVA_REPO)
    p.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    p.add_argument("--no-ours", action="store_true")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42, help="unused; recorded")
    p = sub.add_parser("selftest")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    {"convert": cmd_convert, "golden": cmd_golden, "generate": cmd_generate,
     "score": cmd_score, "selftest": cmd_selftest}[args.cmd](args)


if __name__ == "__main__":
    main()
