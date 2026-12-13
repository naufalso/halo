"""Stage 4 teacher traces (worker W): DeepSeek models answer SFT-pool items Gemma never solved.

The Gemma sampling runs (r1, r2, later r3) define the list. An SFT-pool train item is never
solved when none of its replies passes decision 1; RL candidates are excluded. A second tier,
listed but not sent by default, holds items whose passing replies all misname a catalog entry.

Teachers get the original prompt (no hint) with thinking on. Each reply is scored by the eval
runner's own row builder (cybercti scorer), then the decision 1 pass rule, the chat-template
marker check and the catalog-name check (scripts/stage4_catalog_check.py) on passing replies.
An item is solved when one reply passes all of them. Every call goes to a per-provider call log
with its cost; before each call the worst case is held against that provider's cap.

sample_idx is a slot fixed per item: 0 and 1 for the first two replies, 2 for the next model,
and so on; the call seed is seed + sample_idx. A slot that already has a reply is never called
again, so reruns resume.

    python scripts/stage4_teacher.py select
    python scripts/stage4_teacher.py measure
    python scripts/stage4_teacher.py batch --name b01 --tasks t14,t12,t13
    python scripts/stage4_teacher.py run --batch b01 --provider nebius --model flash --slot 0 \\
        [--only-unsolved] [--limit 20] [--cost-cap 45] [--concurrency 48]
    python scripts/stage4_teacher.py export
    python scripts/stage4_teacher.py report

Gemma token counts (needs transformers): scripts/stage4_teacher_tokens.py, between export and report.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import glob
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cybercti.data import stage4 as s4  # noqa: E402
from cybercti.provenance import code_fingerprint, git_info, sha256_file  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "stage4_teacher.yaml"
# Fields of a prediction row that the pass rule reads, besides reasoning and completion.
PASS_FIELDS = ("id", "task", "sample_idx", "finish_reason", "parse_failed", "api_error", "scorer_error",
               "score", "correct", "details")


# ---------------------------------------------------------------- helpers


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        # A line without its newline is still being written by a running job: skip it.
        return [json.loads(line) for line in fh if line.strip() and line.endswith("\n")]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Written to a temporary file and renamed, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def quantiles(vals: list[int | float]) -> dict:
    if not vals:
        return {"n": 0}
    v = sorted(vals)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]  # noqa: E731
    return {"n": len(v), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": v[-1],
            "mean": round(sum(v) / len(v), 1)}


def load_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    sft_path = Path(cfg["sft_config"])
    if not sft_path.is_absolute():
        sft_path = ROOT / sft_path
    cfg["_sft_path"] = str(sft_path)
    sft = yaml.safe_load(sft_path.read_text(encoding="utf-8"))
    base = sft.pop("extends", None)
    if base:  # one level, as s4.load_config (the base path is relative to the repository root)
        bp = Path(base) if Path(base).is_absolute() else ROOT / base
        sft = {**yaml.safe_load(bp.read_text(encoding="utf-8")), **sft}
    cfg["_sft"] = sft
    return cfg


def out_dir(cfg: dict) -> Path:
    return Path(cfg["out_dir"])


def provenance(cfg: dict) -> dict:
    commit, dirty = git_info()
    return {"git_commit": commit, "git_dirty": dirty, "git_code_fingerprint": code_fingerprint(),
            "config": cfg["_path"], "config_sha256": sha256_file(Path(cfg["_path"])),
            "sft_config": cfg["_sft_path"], "sft_config_sha256": sha256_file(Path(cfg["_sft_path"])),
            "time": datetime.datetime.now().isoformat(timespec="seconds")}


def gold_key(item: dict) -> str:
    return json.dumps(item.get("answer"), sort_keys=True)


class CatalogChecker:
    """The per-reply part of stage4_catalog_check.check_file: wrong catalog names in a reply."""

    def __init__(self, catalog_dir: Path) -> None:
        import stage4_catalog_check as cc

        self.cc = cc
        self.cat = cc.load_catalog(catalog_dir)

    def wrong(self, reasoning: str, completion: str) -> list[dict]:
        cc, out = self.cc, []
        ans = cc.answer_ids(completion or "")
        for where, text in (("reasoning", reasoning or ""), ("reply", completion or "")):
            for i, n, _ in cc.pairs_in(text):
                v, o = cc.verdict(i, n, self.cat)
                if v == "wrong":
                    out.append({"id": i, "name": n, "where": where, "in_answer": i in ans, "belongs_to": o})
        return out


def passes(row: dict, sft_cfg: dict) -> bool:
    """Decision 1 pass rule plus the chat-template marker check (as the SFT builder applies it)."""
    return bool(s4.passes(row, sft_cfg)) and not (
        s4.has_template_marker(row.get("reasoning") or "") or s4.has_template_marker(row.get("completion") or ""))


# ---------------------------------------------------------------- select


def stream_run(run_dir: Path, sft_cfg: dict) -> tuple[dict[str, dict], dict[str, dict[int, dict]]]:
    """Items and slim replies of one sampling run. Reasoning and reply text are kept only for
    replies that pass (for the catalog check); other replies keep a one-character stand-in."""
    items: dict[str, dict] = {}
    for f in sorted(glob.glob(f"{run_dir}/shard_??.jsonl")):
        for it in read_jsonl(Path(f)):
            items[it["id"]] = it
    rows: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for f in s4.prediction_files(run_dir):
        if str(f).endswith(".partial"):  # a shard still running: its items count once it finishes
            continue
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                slim = {k: r.get(k) for k in PASS_FIELDS}
                slim["reasoning"] = "x" if (r.get("reasoning") or "").strip() else ""
                slim["completion"] = "x" if (r.get("completion") or "").strip() else ""
                if s4.passes(slim, sft_cfg):
                    slim["reasoning"], slim["completion"] = r.get("reasoning") or "", r.get("completion") or ""
                rows[r["id"]][int(r["sample_idx"])] = slim
    return items, dict(rows)


def cmd_select(a: argparse.Namespace, cfg: dict) -> None:
    sft = cfg["_sft"]
    od = out_dir(cfg) / a.select_dir
    od.mkdir(parents=True, exist_ok=True)
    rl_ids = {json.loads(line)["id"] for line in open(cfg["rl_candidates"], encoding="utf-8")}
    r1_flags: set[tuple[str, int]] = set()
    for line in open(cfg["r1_catalog_flags"], encoding="utf-8"):
        f = json.loads(line)
        if int(f.get("n_wrong") or 0) > 0:
            r1_flags.add((f["id"], int(f["sample_idx"])))
    checker = CatalogChecker(Path(cfg["catalog_dir"]))

    all_items: dict[str, dict] = {}
    meta: dict[str, dict] = {}
    stats: dict[str, dict] = collections.defaultdict(lambda: collections.Counter())
    runs = [r.strip() for r in a.runs.split(",")] if a.runs else list(cfg["sampling_runs"])
    for run in runs:
        spec = cfg["sampling_runs"][run]
        items, rows = stream_run(Path(spec["dir"]), sft)
        n = int(spec["n"])
        complete = {i: v for i, v in rows.items() if len(v) == n and i in items}
        by_task: dict[str, list[str]] = collections.defaultdict(list)
        for i in sorted(complete):
            by_task[items[i]["task"]].append(i)
        for i, it in items.items():
            if i not in complete:
                stats[it["task"]][f"{run}_incomplete"] += 1
        for t, ids in sorted(by_task.items()):
            pool = s4.sft_pool(t, ids, sft)
            st = stats[t]
            st[f"{run}_items"] += len(ids)
            st[f"{run}_sft_pool"] += len(pool)
            for i in ids:
                if i not in pool:
                    continue
                if i in rl_ids:
                    st[f"{run}_sft_pool_in_rl"] += 1
                    continue
                # The builder's count (s4.passes), so r1 matches r1_item_stats.jsonl.
                passing = [s for s, r in complete[i].items() if s4.passes(r, sft)]
                if run == "r1":
                    clean = [s for s in passing if (i, s) not in r1_flags]
                else:
                    clean = [s for s in passing
                             if not checker.wrong(complete[i][s]["reasoning"], complete[i][s]["completion"])]
                if i in meta:  # an item sampled in two runs: merge the counts
                    m = meta[i]
                    m["runs"].append(run)
                    m["n"] += n
                    m["n_pass"] += len(passing)
                    m["n_clean"] += len(clean)
                    continue
                all_items[i] = items[i]
                meta[i] = {"id": i, "task": t, "runs": [run], "n": n, "n_pass": len(passing), "n_clean": len(clean)}
    for m in meta.values():
        m["tier"] = "never" if m["n_pass"] == 0 else ("flagged_only" if m["n_clean"] == 0 else "solved")
        stats[m["task"]][m["tier"]] += 1
        stats[m["task"]][f"{m['runs'][0]}_{m['tier']}"] += 1
        if len(m["runs"]) > 1:
            stats[m["task"]]["in_two_runs"] += 1

    # Priority order: task value, then within a task gold answers round robin in hash order, so a
    # partial batch spreads over answers (the builder caps traces per gold answer).
    prio = {t: k for k, t in enumerate(cfg["task_priority"])}
    by_task_tier: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for i, m in meta.items():
        if m["tier"] != "solved":
            by_task_tier[(m["task"], m["tier"])].append(i)
    order: list[str] = []
    for tier in ("never", "flagged_only"):
        for t in sorted({t for t, _ in by_task_tier}, key=lambda t: (prio.get(t, 99), t)):
            ids = sorted(by_task_tier.get((t, tier), []), key=lambda i: s4.h(cfg["seed"], "teacher", i))
            rank: collections.Counter = collections.Counter()
            keyed = []
            for i in ids:
                g = gold_key(all_items[i])
                keyed.append((rank[g], s4.h(cfg["seed"], "teacher", i), i))
                rank[g] += 1
            order += [i for _, _, i in sorted(keyed)]
    for k, i in enumerate(order):
        meta[i]["order"] = k
    write_jsonl(od / "never_solved.jsonl", [all_items[i] for i in order if meta[i]["tier"] == "never"])
    write_jsonl(od / "flagged_only.jsonl", [all_items[i] for i in order if meta[i]["tier"] == "flagged_only"])
    write_jsonl(od / "item_meta.jsonl", [meta[i] for i in order])
    tasks = sorted(stats, key=lambda t: (prio.get(t, 99), t))
    table = {t: dict(stats[t]) for t in tasks}
    tot = collections.Counter()
    for t in tasks:
        tot.update(stats[t])
    report = {"runs": {r: cfg["sampling_runs"][r] for r in runs}, "rl_candidates": cfg["rl_candidates"],
              "rl_candidates_sha256": sha256_file(Path(cfg["rl_candidates"])), "rl_ids": len(rl_ids),
              "r1_catalog_flags": cfg["r1_catalog_flags"], "r1_flagged_replies": len(r1_flags),
              "never_solved": sum(m["tier"] == "never" for m in meta.values()),
              "flagged_only": sum(m["tier"] == "flagged_only" for m in meta.values()),
              "per_task": table, "total": dict(tot), **provenance(cfg)}
    write_text(od / "select_report.json", json.dumps(report, indent=2))
    cols = ([f"{r}_{k}" for k in ("items", "sft_pool") for r in runs] + [f"{r}_never" for r in runs] + ["never"]
            + [f"{r}_flagged_only" for r in runs] + ["flagged_only", "solved"]
            + [f"{r}_{k}" for k in ("sft_pool_in_rl", "incomplete") for r in runs] + ["in_two_runs"])
    print("task " + " ".join(cols))
    for t in tasks + ["all"]:
        st = tot if t == "all" else stats[t]
        print(t, " ".join(str(st.get(c, 0)) for c in cols))


# ---------------------------------------------------------------- measure (pilot, free)


def cmd_measure(a: argparse.Namespace, cfg: dict) -> None:
    pilot = Path(a.pilot_dir)
    checker = CatalogChecker(Path(cfg["catalog_dir"]))
    rows = read_jsonl(pilot / "pilot_scored.jsonl")
    out, L = [], ["model task replies pass clean_pass items_clean", ""]
    agg: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
    toks: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for r in rows:
        k = (r["model"], r["task"])
        agg[k]["replies"] += 1
        if r.get("passed"):
            agg[k]["pass"] += 1
            w = checker.wrong(r.get("reasoning") or "", r.get("completion") or "")
            agg[k]["clean"] += not w
            out.append({"id": r["id"], "model": r["model"], "task": r["task"], "n_wrong": len(w), "wrong": w,
                        "completion_tokens": (r.get("usage") or {}).get("completion_tokens")})
            toks[(r["model"], "pass")].append(int((r.get("usage") or {}).get("completion_tokens") or 0))
        toks[(r["model"], "all")].append(int((r.get("usage") or {}).get("completion_tokens") or 0))
    for (m, t), c in sorted(agg.items()):
        L.append(f"{m} {t} {c['replies']} {c['pass']} {c['clean']}")
    for m in sorted({m for m, _ in agg}):
        al = toks[(m, "all")]
        L.append(f"{m} completion tokens all {quantiles(al)}; passing {quantiles(toks[(m, 'pass')])}; "
                 f"all over 6144: {sum(x > 6144 for x in al)}, over 8192: {sum(x > 8192 for x in al)}, "
                 f"passing over 8192: {sum(x > 8192 for x in toks[(m, 'pass')])}")
    clean_items = collections.defaultdict(set)
    for o in out:
        if not o["n_wrong"]:
            clean_items[o["task"]].add(o["id"])
    L += ["", "items with a clean pass by task: " + json.dumps({t: len(v) for t, v in sorted(clean_items.items())}),
          f"items with a clean pass: {len(set().union(*clean_items.values()) if clean_items else set())}"]
    od = out_dir(cfg) / "measure"
    write_jsonl(od / "pilot_catalog_flags.jsonl", out)
    (od / "pilot_measure.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- batches


def cmd_batch(a: argparse.Namespace, cfg: dict) -> None:
    od = out_dir(cfg)
    path = od / "batches" / f"{a.name}.jsonl"
    if path.exists():
        raise SystemExit(f"{path} exists; batches are never rewritten")
    used = set()
    for p in sorted((od / "batches").glob("*.jsonl")):
        used |= {json.loads(line)["id"] for line in open(p, encoding="utf-8")}
    src = od / a.select_dir / ("never_solved.jsonl" if a.tier == "never" else "flagged_only.jsonl")
    tasks = set(a.tasks.split(","))
    items = [it for it in read_jsonl(src) if it["task"] in tasks and it["id"] not in used]
    if a.per_task:  # "t14=14,t12=3": the first N of each task in list order
        want = {t: int(n) for t, n in (x.split("=") for x in a.per_task.split(","))}
        got: collections.Counter = collections.Counter()
        keep = []
        for it in items:
            if got[it["task"]] < want.get(it["task"], 0):
                keep.append(it)
                got[it["task"]] += 1
        items = keep
    if a.max_items:
        items = items[: a.max_items]
    write_jsonl(path, items)
    meta_path = od / "batches" / "batches.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[a.name] = {"tasks": sorted(tasks), "tier": a.tier, "source": str(src), "source_sha256": sha256_file(src),
                    "items": len(items), "per_task": dict(collections.Counter(it["task"] for it in items)),
                    **provenance(cfg)}
    write_text(meta_path, json.dumps(meta, indent=2))
    print(json.dumps(meta[a.name], indent=1))


# ---------------------------------------------------------------- run


def call_logs(cfg: dict) -> dict[str, Path]:
    """The first shared log per provider (runs before 08:35 on Dec 6 appended to it)."""
    return {p: out_dir(cfg) / "calls" / f"{p}.jsonl" for p in cfg["providers"]}


def provider_logs(cfg: dict, provider: str) -> list[Path]:
    """Every call log of a provider: the shared first log and one file per later run
    (<provider>.<batch>.s<slots>.<time>.jsonl). Two jobs on different nodes appending to one
    file interleaved long lines on this filesystem, so each run now writes its own file."""
    cd = out_dir(cfg) / "calls"
    first = call_logs(cfg)[provider]
    return ([first] if first.exists() else []) + sorted(cd.glob(f"{provider}.*.jsonl"))


def load_calls(cfg: dict) -> list[dict]:
    rows = []
    for p in cfg["providers"]:
        for path in provider_logs(cfg, p):
            rows += read_jsonl(path)
    return rows


def best_rows(calls: list[dict]) -> dict[tuple[str, int], dict]:
    """One row per (item, slot): the last reply without an API error, else the last error row."""
    out: dict[tuple[str, int], dict] = {}
    for r in calls:
        k = (r["id"], int(r["sample_idx"]))
        if k not in out or out[k].get("api_error") or not r.get("api_error"):
            out[k] = r
    return out


def provider_spent(cfg: dict, provider: str) -> float:
    """Spend so far: the provider's call log, its probe log, and adjustments (the worst case of
    calls that were in flight when a run was cancelled, so never logged)."""
    total = 0.0
    cd = out_dir(cfg) / "calls"
    for path in (*provider_logs(cfg, provider), cd / f"probe_{provider}.jsonl", cd / f"adjust_{provider}.jsonl"):
        if path.exists():
            total += sum(float(r.get("cost_usd") or 0) for r in read_jsonl(path))
    return total


def cmd_repair(a: argparse.Namespace, cfg: dict) -> None:
    """Recover the records of a shared call log whose lines interleaved (two writers). Every
    complete record inside a broken line is kept; a record whose start is there but that does not
    decode is lost: its slot is called again later, and its worst-case cost goes to
    adjust_<provider>.jsonl. The original file is kept as <name>.corrupt."""
    import re

    path = call_logs(cfg)[a.provider]
    raw = path.read_text(encoding="utf-8")
    good, bad = [], []
    for ln in raw.split("\n"):
        if not ln.strip():
            continue
        try:
            good.append(json.loads(ln))
        except json.JSONDecodeError:
            bad.append(ln)
    if not bad:
        print("nothing to repair")
        return
    dec = json.JSONDecoder()
    head = re.compile(r'\{"id": "([^"]+)", "task": "(t\d+)", "split": [^,]*, "seed": \d+, "sample_idx": (\d+)')
    recovered, heads = [], set()
    for ln in bad:
        heads |= {(m.group(1), int(m.group(3))) for m in head.finditer(ln)}
        until = 0
        for m in head.finditer(ln):
            if m.start() < until:
                continue
            try:
                obj, end = dec.raw_decode(ln, m.start())
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "cost_usd" in obj and "sample_idx" in obj:
                recovered.append(obj)
                until = end
    have = {(r["id"], int(r["sample_idx"]), r.get("started")) for r in good}
    recovered = [r for r in recovered if (r["id"], int(r["sample_idx"]), r.get("started")) not in have]
    got = {(r["id"], int(r["sample_idx"])) for r in recovered}
    lost = sorted(heads - got)
    mcfg = cfg["models"]["flash"][a.provider]
    pin, pout = mcfg["price"]
    worst = (int(cfg["generation"]["max_tokens"]) * pout + int(cfg["generation"]["prompt_tokens_est"]) * pin) / 1e6
    backup = path.with_name(path.name + ".corrupt")
    if not backup.exists():
        backup.write_text(raw, encoding="utf-8")
    write_jsonl(path, good + recovered)
    # The runner printed every call (id#slot and cost) to the job's stdout: calls printed there
    # but in no log are lost, with their exact cost (this also catches overwritten records).
    printed: dict[tuple[str, int], float] = {}
    line_re = re.compile(r"^\d+/\d+ (\S+)#(\d+) \S+ .* cost=([0-9.]+) spent=")
    for sp in [s for s in a.stdout.split(",") if s]:
        for ln in open(sp, encoding="utf-8"):
            m = line_re.match(ln)
            if m:
                printed[(m.group(1), int(m.group(2)))] = float(m.group(3))
    if printed:
        present = {(r["id"], int(r["sample_idx"])) for r in load_calls(cfg)}
        missing = {k: v for k, v in printed.items() if k not in present}
        lost = sorted(set(lost) | set(missing))
        cost = sum(missing.values()) + worst * len([k for k in lost if k not in missing]) + 0.01
        how = (f"exact printed cost of {len(missing)} calls in the job stdout but in no log "
               f"({len(printed)} printed calls checked), plus 0.01")
    else:
        cost = len(lost) * worst + 0.05
        how = f"the worst case {worst:.4f} USD each plus 0.05"
    note = {"provider": a.provider, "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "cost_usd": round(cost, 4), "lost_records": [list(x) for x in lost],
            "note": (f"repair of {path.name}: {len(bad)} broken lines from two writers; {len(recovered)} records "
                     f"recovered, {len(lost)} lost; cost booked: {how}")}
    with open(out_dir(cfg) / "calls" / f"adjust_{a.provider}.jsonl", "a", encoding="utf-8") as fo:
        fo.write(json.dumps(note) + "\n")
    print(json.dumps({k: note[k] for k in ("cost_usd", "lost_records", "note")}, indent=1))


def request_kwargs(prov: dict, mcfg: dict, gen: dict, seed: int, extra: dict | None) -> dict:
    """Sampling arguments; the seed goes under the provider's own name (Mistral: random_seed)."""
    body = dict(extra or {})
    body.update(mcfg.get("extra_body") or {})
    kw: dict[str, Any] = {"temperature": gen["temperature"], "top_p": gen["top_p"]}
    sp = prov.get("seed_param", "seed")
    if sp == "seed":
        kw["seed"] = seed
    elif sp:
        body[sp] = seed
    for k in mcfg.get("omit_params") or []:  # a sampling field the provider does not take for this model
        kw.pop(k, None)
    if body:
        kw["extra_body"] = body
    return kw


def ratelimit_headers(headers: Any) -> dict:
    """The rate-limit headers of a reply (x-ratelimit-*, retry-after), to read the real limits."""
    return {k.lower(): v for k, v in dict(headers or {}).items()
            if "ratelimit" in k.lower() or k.lower() == "retry-after"}


def worst_cost(prompt: list[dict], max_tokens: int, gen: dict, pin: float, pout: float) -> float:
    """Worst case of one call (USD): max_tokens of output, and the larger of prompt_tokens_est
    and the prompt's characters / 2 as input (a rewrite prompt carries a whole draft reasoning)."""
    chars = sum(len(m.get("content") or "") for m in prompt)
    return (max_tokens * pout + max(int(gen["prompt_tokens_est"]), chars // 2) * pin) / 1e6


def guard_items(cfg: dict, items: list[dict]) -> None:
    """Item guard of configs with an `inputs` block (scale-up teacher runs): every item (its base
    id, before '::') is a train item, on no RL list and on no benchmark or test decontamination list."""
    inp = cfg.get("inputs") or {}
    if not inp.get("rl_holdout"):
        return
    rl_ids, _ = s4.load_id_lists(inp["rl_holdout"])
    bad_ids = set()
    for p in inp.get("decontam") or []:
        bad_ids |= {r["id"] for r in read_jsonl(Path(p))}
    problems = []
    for it in items:
        base = it["id"].split("::")[0]
        if it.get("split") != "train":
            problems.append((it["id"], "split " + str(it.get("split"))))
        if base in rl_ids:
            problems.append((it["id"], "rl_holdout"))
        if base in bad_ids:
            problems.append((it["id"], "decontam"))
    if problems:
        raise SystemExit(f"item guard: {len(problems)} items refused, e.g. {problems[:5]}")


def split_message(msg: Any) -> tuple[str, str | None]:
    """Answer text and reasoning: a separate reasoning field (Nebius), or thinking chunks inside a
    list-valued content (Mistral's format for reasoning models)."""
    mx = getattr(msg, "model_extra", None) or {}
    reasoning = mx.get("reasoning_content") or mx.get("reasoning") or getattr(msg, "reasoning_content", None)
    content = msg.content
    if isinstance(content, list):
        texts, thinks = [], []
        for ch in content:
            d = ch if isinstance(ch, dict) else (ch.model_dump() if hasattr(ch, "model_dump") else vars(ch))
            if d.get("type") == "thinking":
                th = d.get("thinking")
                if isinstance(th, list):
                    thinks += [x.get("text", "") for x in th if isinstance(x, dict)]
                else:
                    thinks.append(str(th or ""))
            elif d.get("type") == "text":
                texts.append(d.get("text") or "")
        content = "".join(texts)
        reasoning = reasoning or ("".join(thinks) or None)
    return content or "", reasoning


def error_text(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    return f"{type(exc).__name__}: {exc}{' body=' + json.dumps(body)[:400] if body else ''}"[:700]


def cmd_probe(a: argparse.Namespace, cfg: dict) -> None:
    """One short call per request variant; saves the raw response so the reasoning format can be
    read. Costs count against the provider cap (probe_<provider>.jsonl)."""
    from openai import OpenAI

    prov = cfg["providers"][a.provider]
    mcfg = cfg["models"][a.model][a.provider]
    pin, pout = mcfg["price"]
    cap = float(prov["cap_usd"])
    variants = json.loads(a.variants)
    it = read_jsonl(out_dir(cfg) / "batches" / f"{a.batch}.jsonl")[0]
    retries = 1 if prov.get("max_retries") is None else min(1, int(prov["max_retries"]))
    client = OpenAI(base_url=prov["base_url"], api_key=os.environ[prov["key_env"]], max_retries=retries, timeout=600)
    path = out_dir(cfg) / "calls" / f"probe_{a.provider}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)  # before the first call, so every call is logged
    for k, v in enumerate(variants):
        if provider_spent(cfg, a.provider) + (2048 * pout + 2000 * pin) / 1e6 > cap:
            raise SystemExit("cap")
        kw = {"temperature": cfg["generation"]["temperature"], **v}
        row: dict[str, Any] = {"variant": v, "id": it["id"], "model": mcfg["name"], "provider": a.provider}
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=mcfg["name"], messages=[{"role": x["role"], "content": x["content"]} for x in it["prompt"]],
                max_tokens=2048, extra_body={kk: vv for kk, vv in kw.items() if kk != "temperature"} or None,
                temperature=kw["temperature"])
            data = json.loads(raw.http_response.text)
            u = data.get("usage") or {}
            row.update(raw=data, cost_usd=(int(u.get("prompt_tokens") or 0) * pin
                                           + int(u.get("completion_tokens") or 0) * pout) / 1e6)
            if prov.get("require_usage") and not u.get("completion_tokens"):
                row.update(cost_usd=(2048 * pout + 2000 * pin) / 1e6, usage_missing=True)
            msg = raw.parse().choices[0].message
            content, reasoning = split_message(msg)
            row.update(parsed_content=content[:300], parsed_reasoning_chars=len(reasoning or ""))
        except Exception as exc:  # noqa: BLE001
            row.update(error=error_text(exc), cost_usd=0.0)
        with open(path, "a", encoding="utf-8") as fo:
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
        msg0 = ((row.get("raw") or {}).get("choices") or [{}])[0].get("message") or {}
        print(k, json.dumps(v), "error" if row.get("error") else "ok", row.get("error", "")[:300],
              "| message keys", sorted(msg0), "| content type", type(msg0.get("content")).__name__,
              "| reasoning chars", row.get("parsed_reasoning_chars"), "| cost", round(row["cost_usd"], 5), flush=True)
        if row.get("usage_missing"):
            raise SystemExit("probe: reply without usage; worst case booked, stopped")


def cmd_run(a: argparse.Namespace, cfg: dict) -> None:
    from openai import OpenAI

    from cybercti.catalogs import CatalogBundle
    from cybercti.eval.runner import ChatReply, _score_row
    from cybercti.schema import Item

    prov = cfg["providers"][a.provider]
    mcfg = cfg["models"][a.model][a.provider]
    model_name, (pin, pout) = mcfg["name"], mcfg["price"]
    cap = float(prov["cap_usd"]) if a.cost_cap is None else min(float(a.cost_cap), float(prov["cap_usd"]))
    gen = cfg["generation"]
    max_tokens = int(a.max_tokens or gen["max_tokens"])
    extra = gen.get("extra_body")
    sft = cfg["_sft"]
    od = out_dir(cfg)
    items = read_jsonl(od / "batches" / f"{a.batch}.jsonl")
    if a.tasks:  # only these tasks of the batch
        items = [it for it in items if it["task"] in set(a.tasks.split(","))]
    guard_items(cfg, items)
    # Provider defaults (scale-up Baseten config): a rate cap and a retry cap the command line
    # cannot loosen, and a usage block required on every reply.
    # A model's own max_rps (its own rate limit) replaces the provider's.
    rps_cap = mcfg.get("max_rps", prov.get("max_rps"))
    if rps_cap:
        a.max_rps = min(a.max_rps or float(rps_cap), float(rps_cap))
    backoff_429 = float(prov.get("backoff_429_s") or 0)
    if prov.get("max_retries") is not None:
        a.max_retries = min(a.max_retries, int(prov["max_retries"]))
    require_usage = bool(prov.get("require_usage"))
    calls = load_calls(cfg)
    best = best_rows(calls)
    solved = {r["id"] for r in best.values() if r.get("solved")}
    slots = [int(s) for s in str(a.slot).split(",")]
    todo = []
    for it in items:
        if a.only_unsolved and it["id"] in solved:
            continue
        for s in slots:
            r = best.get((it["id"], s))
            if r is not None and not r.get("api_error"):
                continue
            if r is not None and r.get("model") != model_name:
                continue  # a failed slot is retried only with its own model
            todo.append((it, s))
    if a.limit:
        todo = todo[: a.limit]
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    log_path = od / "calls" / f"{a.provider}.{a.batch}.s{'-'.join(map(str, slots))}.{stamp}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    spent0 = provider_spent(cfg, a.provider)
    run_meta = {"log": log_path.name, "batch": a.batch, "provider": a.provider, "model": model_name, "model_key": a.model,
                "slots": slots, "only_unsolved": a.only_unsolved, "calls_planned": len(todo), "cap_usd": cap, "run_budget_usd": a.run_budget,
                "spent_before_usd": round(spent0, 4), "price_per_m": [pin, pout], "max_tokens": max_tokens,
                "temperature": gen["temperature"], "top_p": gen["top_p"], "extra_body": extra,
                "concurrency": a.concurrency, "max_rps": a.max_rps, "seed": cfg["seed"], **provenance(cfg)}
    meta_path = od / "calls" / "run_meta.jsonl"
    with open(meta_path, "a", encoding="utf-8") as fo:
        fo.write(json.dumps(run_meta) + "\n")
    print(json.dumps(run_meta), flush=True)
    if not todo:
        print("nothing to do")
        return

    catalogs = CatalogBundle.load_default(cfg["catalog_dir"])
    checker = CatalogChecker(Path(cfg["catalog_dir"]))
    client = OpenAI(base_url=prov["base_url"], api_key=os.environ[prov["key_env"]], max_retries=a.max_retries,
                    timeout=900)
    lock = threading.Condition()
    state = {"spent": spent0, "calls": 0, "stopped": False, "errors": 0, "solved": 0, "in_flight": 0}
    # A run can also stop below the provider cap: --run-budget (USD for this run) or a stop file
    # (calls/STOP_<provider>); calls already sent finish and are logged.
    run_cap = spent0 + a.run_budget if a.run_budget else cap
    stop_file = od / "calls" / f"STOP_{a.provider}"
    rate_lock, rate = threading.Lock(), {"next": 0.0}

    def one(it: dict, s: int) -> dict | None:
        worst = worst_cost(it["prompt"], max_tokens, gen, pin, pout)
        with lock:
            # The worst case of every call in flight is held. A call that does not fit waits for
            # calls in flight to settle (they usually cost a tenth of the worst case); the run
            # stops only when it does not fit with nothing in flight.
            while not state["stopped"] and state["spent"] + worst > min(cap, run_cap) and state["in_flight"]:
                lock.wait()
            if state["spent"] + worst > min(cap, run_cap) or state["stopped"] or stop_file.exists():
                state["stopped"] = True
                lock.notify_all()
                return None
            state["spent"] += worst
            state["in_flight"] += 1
        if a.max_rps:  # --max-rps: calls start at most this often (Mistral returns 429 at about 30 per second)
            with rate_lock:
                start_at = max(time.time(), rate["next"])
                rate["next"] = start_at + 1.0 / a.max_rps
            time.sleep(max(0.0, start_at - time.time()))
        seed = int(cfg["seed"]) + s
        row: dict[str, Any] = {"id": it["id"], "task": it["task"], "split": it.get("split"), "seed": seed,
                               "sample_idx": s}
        base = {"batch": a.batch, "model": model_name, "model_key": a.model, "provider": a.provider,
                "started": datetime.datetime.now().isoformat(timespec="seconds")}
        cost, t0, missing, rl_headers = 0.0, time.time(), False, {}
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=model_name, messages=[{"role": x["role"], "content": x["content"]} for x in it["prompt"]],
                max_tokens=max_tokens, **request_kwargs(prov, mcfg, gen, seed, extra))
            rl_headers = ratelimit_headers(raw.headers) or {"none; header names": sorted(k.lower() for k in raw.headers)}
            resp = raw.parse()
            msg = resp.choices[0].message
            content, reasoning = split_message(msg)
            u = resp.usage
            pt = int(getattr(u, "prompt_tokens", 0) or 0) if u else 0
            ct = int(getattr(u, "completion_tokens", 0) or 0) if u else 0
            det = getattr(u, "completion_tokens_details", None) if u else None
            rt = getattr(det, "reasoning_tokens", None) if det else None
            reported = (getattr(u, "model_extra", None) or {}).get("cost") if u else None
            # Speculative decoding: whether rejected draft tokens are billed is not documented, so a
            # provider with ledger_rejected_predictions books them too (the ledger errs high).
            rej = int(getattr(det, "rejected_prediction_tokens", 0) or 0) if det else 0
            ct_bill = ct + (rej if prov.get("ledger_rejected_predictions") else 0)
            cost = float(reported) if reported is not None else (pt * pin + ct_bill * pout) / 1e6
            if require_usage and not ct:
                # No usage block: the call is paid but its cost is unknown. Its worst case stays
                # booked and the run stops (no new call; calls in flight finish).
                cost = worst
                missing = True
            reply = ChatReply(content=content, reasoning=reasoning,
                              finish_reason=resp.choices[0].finish_reason,
                              usage={"prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt},
                              provider=a.provider)
            row = _score_row(Item.model_validate(it), seed, s, reply, catalogs)
            row.update(cost_usd=cost, cost_source="worst_case_no_usage" if missing else
                       "reported" if reported is not None else "price_table", usage_missing=missing)
            row["passed"] = passes(row, sft)
            wrong = checker.wrong(row.get("reasoning") or "", row.get("completion") or "") if row["passed"] else []
            row["catalog_wrong"] = wrong
            row["solved"] = bool(row["passed"] and not wrong)
        except Exception as exc:  # noqa: BLE001 - one failed call stays a failed row
            # A reply that came back and failed later (scoring) keeps its cost. Under require_usage,
            # a call with no HTTP status below 500 (timeout, connection, server error) may have been
            # billed, so its worst case is booked.
            status = getattr(exc, "status_code", None)
            if status == 429 and backoff_429 and a.max_rps:
                # Back off: no call starts for backoff_429_s after a rate-limit reply.
                with rate_lock:
                    rate["next"] = max(rate["next"], time.time() + backoff_429)
            if getattr(exc, "response", None) is not None and not rl_headers:
                rl_headers = ratelimit_headers(exc.response.headers) or {
                    "none; header names": sorted(k.lower() for k in exc.response.headers)}
            how = "price_table" if cost else "none"
            if not cost and require_usage and not (isinstance(status, int) and status < 500):
                cost, how = worst, "worst_case_unknown"
            row.update(completion=None, reasoning=None, finish_reason=None, usage=None, provider=a.provider,
                       score=0.0, minerva_score=None, correct=False, parse_failed=False,
                       api_error=error_text(exc), scorer_error=None, details={},
                       cost_usd=cost, cost_source=how, passed=False, catalog_wrong=[], solved=False,
                       usage_missing=missing)
        row.update(base, seconds=round(time.time() - t0, 1), teacher_model=model_name)
        if rl_headers:
            row["ratelimit_headers"] = rl_headers
        with lock:
            state["spent"] += cost - worst
            state["in_flight"] -= 1
            lock.notify_all()
            state["calls"] += 1
            state["errors"] += bool(row.get("api_error"))
            state["solved"] += bool(row.get("solved"))
            # --stop-on-error: no new call after the first API error (calls in flight finish).
            if a.stop_on_error and row.get("api_error") and not state.get("error_stop"):
                state["stopped"] = True
                state["error_stop"] = row["api_error"]
            # --max-errors: no new call once this run has this many API errors.
            if a.max_errors and state["errors"] >= a.max_errors and not state.get("error_stop"):
                state["stopped"] = True
                state["error_stop"] = f"{state['errors']} API errors (--max-errors); last: {row.get('api_error')}"
            if row.get("usage_missing") and not state.get("error_stop"):
                state["stopped"] = True
                state["error_stop"] = "reply without usage (worst case booked)"
            row["provider_spent_usd"] = round(state["spent"], 4)
        return row

    with open(log_path, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        futs = [pool.submit(one, it, s) for it, s in todo]
        for fut in as_completed(futs):
            r = fut.result()
            if r is None:
                continue
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            u = r.get("usage") or {}
            print(f"{state['calls']}/{len(todo)} {r['id']}#{r['sample_idx']} {r['model_key']} "
                  f"{r.get('finish_reason')} ct={u.get('completion_tokens')} pass={int(r['passed'])} "
                  f"solved={int(r['solved'])} cost={r['cost_usd']:.4f} spent={r['provider_spent_usd']:.3f} "
                  f"{r['seconds']}s{' ERR ' + r['api_error'][:120] if r.get('api_error') else ''}", flush=True)
    done = {**{k: run_meta[k] for k in ("batch", "provider", "model", "slots")}, "calls": state["calls"],
            "api_errors": state["errors"], "solved_replies": state["solved"], "spent_usd": round(state["spent"], 4),
            "cap_usd": cap, "stopped_at_cap": state["stopped"] and not state.get("error_stop"),
            "stopped_on_error": state.get("error_stop"),
            "ended": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(meta_path, "a", encoding="utf-8") as fo:
        fo.write(json.dumps({"done": done}) + "\n")
    print(f"done {done}")
    if state.get("error_stop"):
        raise SystemExit(5)  # a job's later steps do not run


# ---------------------------------------------------------------- export


def cmd_export(a: argparse.Namespace, cfg: dict) -> None:
    """The run dir in the sampling-run format: shard_NN.jsonl (one per batch, items with at least
    one reply), shard_NN-<run>/predictions_seed42.jsonl, selection.json, and the catalog flags of
    every passing reply (flags_<run>.jsonl, the format of stage4_catalog_check.check_file)."""
    import stage4_catalog_check as cc

    od = out_dir(cfg)
    run = cfg["run_name"]
    rd = od / run
    rd.mkdir(parents=True, exist_ok=True)
    best = best_rows(load_calls(cfg))
    tok_path = od / "tokens" / "gemma_tokens.jsonl"
    gemma = {}
    if tok_path.exists():
        for r in read_jsonl(tok_path):
            gemma[(r["id"], int(r["sample_idx"]))] = r
    batches = json.loads((od / "batches" / "batches.json").read_text())
    shard_info, sft_rows = {}, []
    for k, name in enumerate(sorted(batches)):
        items = read_jsonl(od / "batches" / f"{name}.jsonl")
        have = [it for it in items if any((it["id"], s) in best for s in range(16))]
        if not have:
            continue
        preds = []
        for it in have:
            for s in range(16):
                r = best.get((it["id"], s))
                if r is None:
                    continue
                g = gemma.get((it["id"], s))
                r = {**r, "gemma_tokens": g}
                preds.append(r)
                if s4.passes(r, cfg["_sft"]):  # every reply the builder may count, markers included
                    sft_rows.append(s4.sft_row(it, r, run))
        write_jsonl(rd / f"shard_{k:02d}.jsonl", have)
        sd = rd / f"shard_{k:02d}-{run}_{name}"
        write_jsonl(sd / "predictions_seed42.jsonl", preds)
        shard_info[f"shard_{k:02d}"] = {"batch": name, "items": len(have), "replies": len(preds),
                                        "predictions_sha256": sha256_file(sd / "predictions_seed42.jsonl")}
    # Catalog flags of every passing reply, by the check script itself.
    cdir = rd / "catalog_check"
    write_jsonl(cdir / "passing_sft_rows.jsonl", sft_rows)
    cat = cc.load_catalog(Path(cfg["catalog_dir"]))
    flags, _ = cc.check_file(cdir / "passing_sft_rows.jsonl", cat)
    write_jsonl(rd / f"flags_{run}.jsonl", flags)
    disagree = [f for f in flags if best[(f["id"], int(f["sample_idx"]))].get("passed")
                and bool(f["n_wrong"]) != bool(best[(f["id"], int(f["sample_idx"]))]["catalog_wrong"])]
    over = sorted({k for k, g in gemma.items() if g.get("total", 0) > int(cfg["max_gemma_tokens"])})
    write_jsonl(rd / "over_length.jsonl", [{"id": i, "sample_idx": s, **gemma[(i, s)]} for i, s in over])
    sel = {"run": run, "kind": "teacher", "seed": cfg["seed"], "shards": shard_info,
           "models": cfg["models"], "generation": cfg["generation"], "max_gemma_tokens": cfg["max_gemma_tokens"],
           "sample_idx": "a slot per item: 0 and 1 first two replies, then one slot per later call; seed = "
                         f"{cfg['seed']} + sample_idx; replies per item vary",
           "flags_file": f"flags_{run}.jsonl", "flags_inline_disagreements": len(disagree),
           "over_length_file": "over_length.jsonl", "over_length_replies": len(over),
           "gemma_token_counts": str(tok_path) if tok_path.exists() else None, **provenance(cfg)}
    write_text(rd / "selection.json", json.dumps(sel, indent=2))
    print(json.dumps({k: sel[k] for k in ("shards", "flags_inline_disagreements", "over_length_replies")}, indent=1))
    print(f"passing replies {len(sft_rows)}, flagged {sum(1 for f in flags if f['n_wrong'])}")


# ---------------------------------------------------------------- report


def cmd_report(a: argparse.Namespace, cfg: dict) -> None:
    od = out_dir(cfg)
    run = cfg["run_name"]
    rd = od / run
    best = best_rows(load_calls(cfg))
    calls = load_calls(cfg)
    batches = json.loads((od / "batches" / "batches.json").read_text())
    item_batch = {}
    for name in batches:
        for it in read_jsonl(od / "batches" / f"{name}.jsonl"):
            item_batch[it["id"]] = (name, it)
    gemma = {}
    tok_path = od / "tokens" / "gemma_tokens.jsonl"
    if tok_path.exists():
        for r in read_jsonl(tok_path):
            gemma[(r["id"], int(r["sample_idx"]))] = r
    over = {(r["id"], int(r["sample_idx"])) for r in read_jsonl(rd / "over_length.jsonl")} \
        if (rd / "over_length.jsonl").exists() else set()
    rows = list(best.values())
    usable = lambda r: bool(r.get("solved")) and (r["id"], int(r["sample_idx"])) not in over  # noqa: E731
    prio = {t: k for k, t in enumerate(cfg["task_priority"])}
    tasks = sorted({r["task"] for r in rows}, key=lambda t: (prio.get(t, 99), t))
    models = sorted({r["model"] for r in rows})
    cost_all = collections.defaultdict(float)  # every paid call, including replaced error rows
    for r in calls:
        cost_all[(r["model"], r["task"])] += float(r.get("cost_usd") or 0)
    L = [f"# Stage 4 teacher traces ({run})", "",
         ("SFT-pool train items that Gemma never solved in the sampling runs "
          f"({', '.join(cfg['sampling_runs'])}), RL candidates excluded, sent to DeepSeek teachers with the "
          "original prompt (no hint) and thinking on. A reply passes when it meets the decision 1 rule "
          "(cybercti scorer, finish_reason stop, reasoning and answer present) and has no chat-template marker; "
          "it is clean when the catalog-name check finds no wrong name in its reasoning or reply; it is usable when "
          f"it is also within {cfg['max_gemma_tokens']} Gemma tokens (prompt, reasoning and answer). An item is "
          "solved when it has a usable reply."), "",
         "## Solved items per task and model", "",
         "| task | model | items tried | replies | api err | stop | pass | clean pass | usable | items solved | cost USD | USD per solved item |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        for m in models + ["all"]:
            ss = [r for r in rows if r["task"] == t and (m == "all" or r["model"] == m)]
            if not ss:
                continue
            tried = {r["id"] for r in ss}
            solved = {r["id"] for r in ss if usable(r)}
            cost = sum(v for (mm, tt), v in cost_all.items() if tt == t and (m == "all" or mm == m))
            L.append(f"| {t} | {m.split('/')[-1]} | {len(tried)} | {len(ss)} | "
                     f"{sum(bool(r.get('api_error')) for r in ss)} | {sum(r.get('finish_reason') == 'stop' for r in ss)} | "
                     f"{sum(bool(r.get('passed')) for r in ss)} | {sum(bool(r.get('solved')) for r in ss)} | "
                     f"{sum(usable(r) for r in ss)} | {len(solved)} ({100 * len(solved) / max(1, len(tried)):.1f}%) | "
                     f"{cost:.2f} | {cost / len(solved) if solved else float('nan'):.3f} |")
    tried_all = {r["id"] for r in rows}
    solved_all = {r["id"] for r in rows if usable(r)}
    spend = {p: provider_spent(cfg, p) for p in cfg["providers"]}
    L += ["", f"All tasks: {len(solved_all)} of {len(tried_all)} items solved; {len(rows)} reply slots, "
          f"{len(calls)} paid or failed calls in the logs. Spend by provider (call and probe logs): "
          + ", ".join(f"{p} {v:.2f} USD (cap {cfg['providers'][p]['cap_usd']})" for p, v in sorted(spend.items()))
          + ".", ""]
    # Marginal yield by slot: items first solved at each slot.
    L += ["## Yield by slot (items whose first usable reply is in this slot)", "",
          "| task | slot | model | calls | newly solved | cost USD | USD per newly solved item |", "|---|---|---|---|---|---|---|"]
    for t in tasks:
        first: dict[str, int] = {}
        for r in sorted((r for r in rows if r["task"] == t and usable(r)), key=lambda r: int(r["sample_idx"])):
            first.setdefault(r["id"], int(r["sample_idx"]))
        for s in sorted({int(r["sample_idx"]) for r in rows if r["task"] == t}):
            ss = [r for r in calls if r["task"] == t and int(r["sample_idx"]) == s]
            new = sum(1 for v in first.values() if v == s)
            c = sum(float(r.get("cost_usd") or 0) for r in ss)
            mm = ",".join(sorted({r["model"].split("/")[-1] for r in ss}))
            L.append(f"| {t} | {s} | {mm} | {len(ss)} | {new} | {c:.2f} | {c / new if new else float('nan'):.3f} |")
    # Lengths.
    L += ["", "## Reasoning length of usable replies", "",
          "| task | model | n | reasoning chars p50 | p90 | completion tokens (DeepSeek) p50 | p90 | max | Gemma tokens (prompt+reasoning+answer) p50 | p90 | max |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks + ["all"]:
        for m in models:
            ss = [r for r in rows if usable(r) and r["model"] == m and (t == "all" or r["task"] == t)]
            if not ss:
                continue
            ch = quantiles([len(r.get("reasoning") or "") for r in ss])
            ct = quantiles([int((r.get("usage") or {}).get("completion_tokens") or 0) for r in ss])
            gt = quantiles([gemma[(r["id"], int(r["sample_idx"]))]["total"] for r in ss
                            if (r["id"], int(r["sample_idx"])) in gemma])
            L.append(f"| {t} | {m.split('/')[-1]} | {len(ss)} | {ch['p50']} | {ch['p90']} | {ct['p50']} | {ct['p90']} | "
                     f"{ct['max']} | {gt.get('p50', '-')} | {gt.get('p90', '-')} | {gt.get('max', '-')} |")
    fin = collections.Counter(str(r.get("finish_reason")) for r in rows)
    dup = collections.Counter((r["id"], (r.get("completion") or "").strip(), (r.get("reasoning") or "").strip())
                              for r in rows if r.get("solved"))
    L += ["", f"Finish reasons over all reply slots: {dict(fin)}. Clean passing replies identical to another "
          f"reply of the same item: {sum(v - 1 for v in dup.values() if v > 1)}. Replies over the Gemma length "
          f"limit: {len(over)}.", ""]
    write_text(od / "report.md", "\n".join(L) + "\n")
    print("\n".join(L))
    # Sample of 20 usable traces, spread over tasks, hash order.
    pick = sorted((r for r in rows if usable(r)), key=lambda r: s4.h(cfg["seed"], "sample", r["id"], r["sample_idx"]))
    per_task: dict[str, list[dict]] = collections.defaultdict(list)
    for r in pick:
        per_task[r["task"]].append(r)
    sample, k = [], 0
    while len(sample) < 20 and any(k < len(v) for v in per_task.values()):
        for t in tasks:
            if k < len(per_task[t]) and len(sample) < 20:
                sample.append(per_task[t][k])
        k += 1
    S = ["# Sample of 20 usable teacher traces", "",
         "Chosen in hash order, spread over tasks. Reasoning is cut at 4,000 characters here; the run files hold it whole.", ""]
    for n, r in enumerate(sample, 1):
        it = item_batch[r["id"]][1]
        user = next((m["content"] for m in it["prompt"] if m["role"] == "user"), "")
        rs = r.get("reasoning") or ""
        S += [f"## {n}. {r['id']} (sample {r['sample_idx']}, {r['model']})", "",
              f"Gold: `{json.dumps(it.get('answer'))}`; score {r.get('score')}.", "",
              "Prompt (user turn, first 1,500 characters):", "", "```", user[:1500], "```", "",
              f"Reasoning ({len(rs)} characters):", "", "```", rs[:4000] + (" [...]" if len(rs) > 4000 else ""), "```", "",
              "Reply:", "", "```", (r.get("completion") or "").strip(), "```", ""]
    write_text(od / "sample_traces.md", "\n".join(S) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["select", "measure", "batch", "probe", "run", "repair", "export", "report"])
    p.add_argument("--variants", default="[{}]", help="probe: JSON list of extra request fields")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--runs", default="", help="select: sampling runs to read (default: all in the config)")
    p.add_argument("--select-dir", default="select", help="select, batch: list folder under out_dir")
    p.add_argument("--pilot-dir", default="$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/teacher_pilot")
    p.add_argument("--name", default="", help="batch name")
    p.add_argument("--tasks", default="", help="batch, run: comma-separated tasks")
    p.add_argument("--tier", default="never", choices=["never", "flagged_only"])
    p.add_argument("--max-items", type=int, default=0)
    p.add_argument("--per-task", default="", help="batch: 't14=14,t12=3' items per task")
    p.add_argument("--batch", default="")
    p.add_argument("--provider", default="nebius")
    p.add_argument("--model", default="flash", help="model key in the config")
    p.add_argument("--slot", default="0", help="sample_idx slot(s), comma-separated")
    p.add_argument("--only-unsolved", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--cost-cap", type=float, default=None, help="lower than the config cap only")
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--run-budget", type=float, default=0.0, help="run: stop this run after spending this much USD")
    p.add_argument("--max-retries", type=int, default=6, help="run: client retries per call (0: none)")
    p.add_argument("--stop-on-error", action="store_true", help="run: no new call after the first API error")
    p.add_argument("--max-errors", type=int, default=0, help="run: no new call after this many API errors (0: no limit)")
    p.add_argument("--max-rps", type=float, default=0.0, help="run: start at most this many calls per second (0: no cap)")
    p.add_argument("--stdout", default="", help="repair: job stdout files (comma-separated) to reconcile with")
    a = p.parse_args(argv)
    cfg = load_cfg(a.config)
    {"select": cmd_select, "measure": cmd_measure, "batch": cmd_batch, "probe": cmd_probe, "run": cmd_run, "repair": cmd_repair,
     "export": cmd_export, "report": cmd_report}[a.command](a, cfg)


if __name__ == "__main__":
    main()
