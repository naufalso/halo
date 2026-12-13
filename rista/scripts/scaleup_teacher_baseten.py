"""Scale-up v2 teacher traces on Baseten (Dec 10): counts, pilot batches and the pilot report.

Goal 1: regenerate the Nebius teacher rows of SFT Stage 2 v3 (source_api nebius) with the same
model on Baseten. Goal 2: teacher replies on t12, t14 and t20 items that Gemma and the earlier
teachers never solved (DeepSeek-V4.1-Flash with a gold hint and a decoy control, DeepSeek-V4-Pro
unhinted). The calls themselves go through scripts/stage4_teacher.py (probe, run) with
configs/scaleup_teacher_baseten.yaml, so every call is held against one ledger and one cap.

  pools           Phase 0 counts (no API): the Nebius rows and their items, the never-solved
                  pools per task with their strata, cost estimates; never-solved id lists per task
  prepare         pilot batches: bt_rp (replacement, flash slot 0) and bt_pro (never-solved, Pro)
  prepare-hint    hinted batch bt_hint (gold arm on every sampled item, decoys on the first ones),
                  after bt_pro has run (its replies screen the decoys)
  rewrite-prepare thinking-off rewrites of the passing hinted replies (batch bt_rw)
  analyze         pilot report (pilot/report.md, pilot/results.json)
  prepare-full    full replacement batch bt_rp_full (every Nebius item of v3)
  swap-candidates Baseten replies that pass the v3 builder's reply filters, as SFT rows (the
                  catalog check then runs on them)
  swap            v4 = v3 tok25 with only the Nebius rows swapped (or dropped), and the v3/v4 diff

Every output file is new; a step refuses to write over an existing one.

    python scripts/scaleup_teacher_baseten.py pools|prepare|prepare-hint|rewrite-prepare|analyze|
        prepare-full|swap-candidates|swap
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import stage4_hint_pilot as hp
import stage4_teacher as st

from cybercti.data import stage4 as s4

DEFAULT_CONFIG = ROOT / "configs" / "scaleup_teacher_baseten.yaml"
PRO_BATCH, RP_BATCH, HINT_BATCH, RW_BATCH = "bt_pro", "bt_rp", "bt_hint", "bt_rw"


# ---------------------------------------------------------------- helpers


def new_file(path: Path) -> Path:
    if path.exists():
        raise SystemExit(f"{path} exists; outputs are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def mean(v: list[float]) -> float | None:
    return round(statistics.fmean(v), 6) if v else None


def guard_lists(cfg: dict) -> tuple[set[str], set[str]]:
    inp = cfg["inputs"]
    rl_ids, _ = s4.load_id_lists(inp["rl_holdout"])
    bad = set()
    for p in inp.get("decontam") or []:
        bad |= {r["id"] for r in st.read_jsonl(Path(p))}
    return rl_ids, bad


def prompt_texts(msgs: list[dict]) -> list[tuple[str, str]]:
    return [(m["role"], m.get("content") or "") for m in msgs if m["role"] in ("system", "user")]


def largest_remainder(counts: dict[str, int], n: int) -> dict[str, int]:
    tot = sum(counts.values())
    raw = {t: n * c / tot for t, c in counts.items()}
    out = {t: int(v) for t, v in raw.items()}
    for t in sorted(raw, key=lambda t: (-(raw[t] - out[t]), t))[: n - sum(out.values())]:
        out[t] += 1
    return out


def teacher1_rows(run_dir: Path) -> tuple[dict[str, dict], dict[tuple[str, int], dict]]:
    """Items and slim replies of a teacher run in the sampling-run layout."""
    items: dict[str, dict] = {}
    for f in sorted(run_dir.glob("shard_??.jsonl")):
        for it in st.read_jsonl(f):
            items[it["id"]] = it
    preds: dict[tuple[str, int], dict] = {}
    keep = ("id", "task", "sample_idx", "provider", "model", "usage", "cost_usd", "passed", "solved", "finish_reason",
            "api_error", "completion", "reasoning")
    for f in sorted(run_dir.glob("shard_??-*/predictions_seed42.jsonl")):
        for r in st.read_jsonl(f):
            preds[(r["id"], int(r["sample_idx"]))] = {k: r.get(k) for k in keep}
    return items, preds


def gemma_run_names(cfg: dict) -> tuple[list[str], list[str]]:
    sft = cfg["_sft"]
    gem = [r["name"] for r in sft["runs"] if not r.get("teacher")]
    tea = [r["name"] for r in sft["runs"] if r.get("teacher")]
    return gem, tea


# ---------------------------------------------------------------- pools (Phase 0)


def cmd_pools(a: argparse.Namespace, cfg: dict) -> None:
    inp, od = cfg["inputs"], st.out_dir(cfg) / "phase0"
    report_path = new_file(od / "pools.json")
    rl_ids, bad_ids = guard_lists(cfg)

    # 1. The v3 file: sources, and the Nebius rows with their prompts.
    src = collections.Counter()
    neb: list[dict] = []
    with open(inp["sft_v3"], encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            src[(r.get("source"), r.get("source_api"))] += 1
            if r.get("source_api") == "nebius":
                neb.append({"id": r["id"], "task": r["task"], "sample_idx": int(r["sample_idx"]),
                            "source": r.get("source"), "prompt": prompt_texts(r["messages"]),
                            "reasoning_chars": len(r["messages"][-1].get("reasoning") or "")})
    items, preds = teacher1_rows(Path(inp["teacher1_run"]))
    join = collections.Counter()
    rp_items: dict[str, dict] = {}
    rp_rows = []
    for r in neb:
        it = items.get(r["id"])
        p = preds.get((r["id"], r["sample_idx"]))
        if it is None:
            join["no_item"] += 1
            continue
        if p is None:
            join["no_reply"] += 1
            continue
        if p.get("provider") != "nebius":
            join["reply_not_nebius"] += 1
        if prompt_texts(it["prompt"]) != r["prompt"]:
            join["prompt_mismatch"] += 1
            continue
        if it.get("split") != "train" or r["id"] in rl_ids or r["id"] in bad_ids:
            join["guard"] += 1
            continue
        join["ok"] += 1
        u = p.get("usage") or {}
        rp_rows.append({"id": r["id"], "task": r["task"], "sample_idx": r["sample_idx"],
                        "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"),
                        "cost_usd": p.get("cost_usd"), "reasoning_chars": r["reasoning_chars"]})
        rp_items[r["id"]] = it
    # teacher1 Flash on all its Nebius calls: pass rate and cost per call, per task (the cost of
    # one regeneration attempt, pass or fail).
    t1 = collections.defaultdict(lambda: {"calls": 0, "passed": 0, "solved": 0, "cost": [], "ct": [], "pt": []})
    for p in preds.values():
        if p.get("provider") != "nebius" or p.get("api_error"):
            continue
        d = t1[p["task"]]
        d["calls"] += 1
        d["passed"] += bool(p.get("passed"))
        d["solved"] += bool(p.get("solved"))
        d["cost"].append(float(p.get("cost_usd") or 0))
        u = p.get("usage") or {}
        d["ct"].append(int(u.get("completion_tokens") or 0))
        d["pt"].append(int(u.get("prompt_tokens") or 0))
    rp_task = collections.Counter(r["task"] for r in rp_rows)
    rp_item_task = collections.Counter(it["task"] for it in rp_items.values())
    rp_est = {}
    for t, n_items in sorted(rp_item_task.items()):
        d = t1[t]
        rr = [r for r in rp_rows if r["task"] == t]
        rp_est[t] = {"rows": rp_task[t], "items": n_items,
                     "nebius_reply_cost_mean": mean([float(r["cost_usd"] or 0) for r in rr]),
                     "nebius_reply_completion_tokens_mean": mean([int(r["completion_tokens"] or 0) for r in rr]),
                     "teacher1_nebius_calls": d["calls"], "teacher1_pass_rate": round(d["passed"] / d["calls"], 4) if d["calls"] else None,
                     "teacher1_cost_per_call_mean": mean(d["cost"]),
                     "one_attempt_usd_est": round(n_items * (mean(d["cost"]) or 0), 2)}

    # 2. Never-solved pools (v3 build: SFT pool, RL lists removed, every v3 run incl. teacher1).
    gem_runs, tea_runs = gemma_run_names(cfg)
    stats = {r["id"]: r for r in st.read_jsonl(Path(inp["v3_traces"]) / "item_stats.jsonl")}
    never = {it["id"]: it for it in st.read_jsonl(Path(inp["v3_traces"]) / "never_solved_all.jsonl")}
    no_clean = {r["id"] for r in st.read_jsonl(Path(inp["v3_traces"]) / "no_clean_trace.jsonl")}
    th1_kept = set()
    for f in Path(inp["teacher_hint1_run"]).glob("shard_??.jsonl"):
        th1_kept |= {it["id"] for it in st.read_jsonl(f)}
    th1_tried = {r["id"] for r in st.read_jsonl(Path(inp["teacher_hint1_attempts"]))
                 if r["arm"] == "gold" and r["call1"] not in ("none", "api_error")}
    pc = {}
    for r in st.read_jsonl(Path(inp["post_cutoff_exclusions"])):
        if r.get("exempt"):
            continue
        pc[r["id"]] = "post_cutoff_" + r["rule"]

    def per_run(s: dict, names: list[str], k: int) -> int:
        return sum(int((s.get("per_run") or {}).get(n, [0, 0, 0])[k]) for n in names)

    table: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    lists: dict[str, list[dict]] = collections.defaultdict(list)
    for i, s in stats.items():
        if s["pool"] != "sft":
            continue
        t = s["task"]
        c = table[t]
        c["sft_pool"] += 1
        g_n, g_pass = per_run(s, gem_runs, 0), per_run(s, gem_runs, 1)
        t_n, t_pass = per_run(s, tea_runs, 0), per_run(s, tea_runs, 1)
        if g_n and not g_pass:
            c["gemma_never"] += 1
            if t_pass:
                c["gemma_never_teacher1_solved"] += 1
        if i in no_clean:
            c["passing_but_no_clean_reply"] += 1
        if i not in never:
            continue
        it = never[i]
        c["never_all"] += 1
        rec = {"id": i, "task": t, "gemma_replies": g_n, "teacher1_replies": t_n,
               "teacher_hint1": "kept" if i in th1_kept else "failed" if i in th1_tried else "not_tried",
               "post_cutoff": pc.get(i), "split": it.get("split"),
               "guard": "rl" if i in rl_ids else "decontam" if i in bad_ids else
               None if it.get("split") == "train" else "split"}
        if rec["teacher_hint1"] == "kept":
            c["th1_kept"] += 1
            rec["stratum"] = "teacher_hint1_kept"
        elif rec["guard"]:
            c["guard_" + rec["guard"]] += 1
            rec["stratum"] = "guard"
        elif rec["post_cutoff"]:
            c[rec["post_cutoff"]] += 1
            rec["stratum"] = "post_cutoff"
        else:
            c["target"] += 1
            rec["stratum"] = ("target_th1_failed" if rec["teacher_hint1"] == "failed" else
                              "target_teacher1_failed" if t_n else "target_untried")
            c[rec["stratum"]] += 1
        lists[t].append(rec)
    nd = od / "never_solved"
    for t, recs in sorted(lists.items()):
        st.write_jsonl(new_file(nd / f"{t}.jsonl"), recs)
        (new_file(nd / f"{t}_target_ids.txt")).write_text(
            "".join(r["id"] + "\n" for r in recs if r["stratum"].startswith("target")), encoding="utf-8")
    targets = [never[r["id"]] for t in sorted(lists) for r in lists[t] if r["stratum"].startswith("target")]
    st.write_jsonl(new_file(od / "targets.jsonl"), targets)
    cc_never = collections.Counter(it["task"] for it in st.read_jsonl(Path(inp["v3_cc_traces"]) / "never_solved_all.jsonl"))

    # Goal 2 cost per attempt: teacher1 (unhinted Flash) and teacher_hint1 (hinted call 1 + rewrite)
    # per task; t20 has no teacher data (prompt size only).
    th1_cost = collections.defaultdict(list)
    for r in st.read_jsonl(Path(inp["teacher_hint1_attempts"])):
        if r["arm"] == "gold" and r["call1"] not in ("none", "api_error"):
            th1_cost[r["task"]].append(float(r["call1_cost"]) + float(r["rewrite_cost"]))
    target_chars = collections.defaultdict(list)
    for it in targets:
        target_chars[it["task"]].append(sum(len(m["content"]) for m in it["prompt"]))
    g2 = {t: {"targets": table[t]["target"], "teacher1_flash_pass_rate": rp_est.get(t, {}).get("teacher1_pass_rate")
              or (round(t1[t]["passed"] / t1[t]["calls"], 4) if t1[t]["calls"] else None),
              "teacher1_flash_cost_per_call": mean(t1[t]["cost"]),
              "teacher_hint1_cost_per_item": mean(th1_cost[t]),
              "prompt_chars_mean": mean(target_chars[t])} for t in sorted(table) if table[t]["target"]}

    rep = {"sft_v3": inp["sft_v3"], "sft_v3_sha256": st.sha256_file(Path(inp["sft_v3"])),
           "sources": {f"{k[0]}|{k[1]}": v for k, v in sorted(src.items(), key=lambda kv: -kv[1])},
           "nebius_rows": len(neb), "nebius_join": dict(join), "replace_items": len(rp_items),
           "replace_rows_by_task": dict(rp_task), "replace_items_by_task": dict(rp_item_task), "replace_est": rp_est,
           "gemma_runs": gem_runs, "teacher_runs": tea_runs, "never_solved": {t: dict(c) for t, c in sorted(table.items())},
           "cc_t20_never_solved": dict(cc_never), "goal2_est": g2, **st.provenance(cfg)}
    st.write_jsonl(new_file(od / "replace_rows.jsonl"), rp_rows)
    st.write_jsonl(new_file(od / "replace_items.jsonl"), [rp_items[i] for i in sorted(rp_items)])
    st.write_text(report_path, json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("replace_est", "goal2_est")}, indent=1))
    print(json.dumps({"replace_est": rp_est, "goal2_est": g2}, indent=1))


# ---------------------------------------------------------------- prepare (Phase 1)


def cmd_prepare(a: argparse.Namespace, cfg: dict) -> None:
    pc, od, seed = cfg["pilot"], st.out_dir(cfg), int(cfg["seed"])
    rp = st.read_jsonl(od / "phase0" / "replace_items.jsonl")
    want = largest_remainder(dict(collections.Counter(it["task"] for it in rp)), int(pc["replace_n"]))
    rp.sort(key=lambda it: s4.h(seed, "bt_replace", it["id"]))
    got: collections.Counter = collections.Counter()
    rp_pick = []
    for it in rp:
        if got[it["task"]] < want[it["task"]]:
            rp_pick.append(it)
            got[it["task"]] += 1
    targets = st.read_jsonl(od / "phase0" / "targets.jsonl")
    ns_pick = []
    for t, n in pc["hint_tasks"].items():
        pool = sorted((it for it in targets if it["task"] == t), key=lambda it: s4.h(seed, "bt_hint", it["id"]))
        if t == "t20":  # a decoy needs a non-empty gold; empty golds stay out of this pilot
            pool = [it for it in pool if json.loads(it["answer"])["entities"]]
        ns_pick += pool[:n]
    st.guard_items(cfg, rp_pick + ns_pick)
    st.write_jsonl(new_file(od / "batches" / f"{RP_BATCH}.jsonl"), rp_pick)
    st.write_jsonl(new_file(od / "batches" / f"{PRO_BATCH}.jsonl"), ns_pick)
    st.write_jsonl(new_file(od / "pilot" / "ns_sample.jsonl"), ns_pick)
    rep = {"replace": dict(got), "never_solved": dict(collections.Counter(it["task"] for it in ns_pick)),
           **st.provenance(cfg)}
    st.write_text(new_file(od / "pilot" / "prepare_report.json"), json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- full replacement and the v4 swap


def cmd_prepare_full(a: argparse.Namespace, cfg: dict) -> None:
    """Batch bt_rp_full: every item of a Nebius row of v3 (the pilot's 50 included; their slot 0
    already has a reply, so the runner skips it)."""
    sw, od = cfg["swap"], st.out_dir(cfg)
    items = st.read_jsonl(od / "phase0" / "replace_items.jsonl")
    if len({it["id"] for it in items}) != len(items):
        raise SystemExit("replace_items.jsonl has a repeated id")
    st.guard_items(cfg, items)
    st.write_jsonl(new_file(od / "batches" / f"{sw['batch']}.jsonl"), items)
    print(json.dumps({"batch": sw["batch"], "items": len(items),
                      "by_task": dict(sorted(collections.Counter(it["task"] for it in items).items()))}))


def model_sources(cfg: dict) -> dict[str, str]:
    """Model id -> row source, for the model keys of swap.sources."""
    return {cfg["models"][k]["baseten"]["name"]: v for k, v in cfg["swap"]["sources"].items()}


def replacement_replies(cfg: dict) -> dict[str, list[dict]]:
    """Baseten replies of the replacement items, by item id, lowest slot first (one per slot)."""
    sw = cfg["swap"]
    names = model_sources(cfg)
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for (i, _s), r in st.best_rows([r for r in st.load_calls(cfg) if r.get("batch") in sw["batches"]]).items():
        if r.get("model") not in names:
            raise SystemExit(f"{i}: replacement reply from {r.get('model')}, not one of {sorted(names)}")
        out[i].append(r)
    for v in out.values():
        v.sort(key=lambda r: int(r["sample_idx"]))
    return out


def swap_dirs(a: argparse.Namespace, sw: dict) -> tuple[Path, Path]:
    """Work dir and v4 dir; --swap-dir (a rehearsal) puts both under one other folder."""
    if a.swap_dir:
        return a.swap_dir, a.swap_dir / "v4"
    return Path(sw["work_dir"]), Path(sw["v4_dir"])


def cmd_prepare_fix(a: argparse.Namespace, cfg: dict) -> None:
    """Batch bt_rp_fix: items a swap rehearsal (--swap-dir) dropped although the runner counted one
    of their replies as solved. --only-unsolved gave them no retry slot, since the runner's solved
    flag does not apply the swap's filters (catalog v2.2 flags, post-cutoff, markers, rescan)."""
    if not a.swap_dir:
        raise SystemExit("prepare-fix needs --swap-dir (a rehearsal made after the full run)")
    od = st.out_dir(cfg)
    dropped = {r["id"] for r in st.read_jsonl(a.swap_dir / "dropped.jsonl")}
    reps = replacement_replies(cfg)
    fix = sorted(i for i in dropped if any(r.get("solved") for r in reps.get(i, [])))
    items = {it["id"]: it for it in st.read_jsonl(od / "phase0" / "replace_items.jsonl")}
    rows = [items[i] for i in fix]
    st.guard_items(cfg, rows)
    st.write_jsonl(new_file(od / "batches" / "bt_rp_fix.jsonl"), rows)
    used = collections.Counter(max(int(r["sample_idx"]) for r in reps[i]) for i in fix)
    print(json.dumps({"batch": "bt_rp_fix", "items": len(rows), "dropped_in_rehearsal": len(dropped),
                      "by_task": dict(collections.Counter(it["task"] for it in rows)),
                      "highest_slot_used": dict(sorted(used.items()))}))


def cmd_swap_candidates(a: argparse.Namespace, cfg: dict) -> None:
    """Rows (sft_row format) of every Baseten reply that passes the v3 builder's pass rule and has
    no post-cutoff label and no template marker; the catalog check runs on this file next."""
    sw, od, sft = cfg["swap"], st.out_dir(cfg), cfg["_sft"]
    wd, _ = swap_dirs(a, sw)
    items = {it["id"]: it for it in st.read_jsonl(od / "phase0" / "replace_items.jsonl")}
    pc = s4.load_post_cutoff(sft["post_cutoff_exclusions"])
    reps = replacement_replies(cfg)
    rows, why = [], collections.Counter()
    for i in sorted(items):
        for r in reps.get(i, []):
            if r.get("api_error"):
                why["api_error"] += 1
            elif not s4.passes(r, sft):
                why["not_passed"] += 1
            elif s4.post_cutoff_reason(pc.get(i), r):
                why["post_cutoff_label"] += 1
            elif s4.has_template_marker(r.get("reasoning")) or s4.has_template_marker(r.get("completion")):
                why["template_marker"] += 1
            else:
                why["candidate"] += 1
                rows.append(s4.sft_row(items[i], r, model_sources(cfg)[r["model"]]))
    st.write_jsonl(new_file(wd / "candidates.jsonl"), rows)
    rep = {"items": len(items), "items_with_reply": sum(1 for i in items if reps.get(i)),
           "replies": dict(why), "candidate_items": len({r["id"] for r in rows}), **st.provenance(cfg)}
    st.write_text(new_file(wd / "candidates_report.json"), json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def read_lines(path: Path) -> list[bytes]:
    """Lines of a JSONL file as bytes with their newline (split on b"\\n" only)."""
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise SystemExit(f"{path}: last line has no newline")
    return [x + b"\n" for x in data.split(b"\n")[:-1]]


def swap_row(old: dict, new: dict, sw: dict) -> dict:
    """The v3 Nebius row with the Baseten reply in its place, keys in the v3 row's order."""
    if set(old) != {"messages", "id", "task", "source", "sample_idx", "source_api"}:
        raise SystemExit(f"{old['id']}: unexpected keys {sorted(old)}")
    if [(m["role"], m["content"]) for m in old["messages"][:-1]] != \
            [(m["role"], m["content"]) for m in new["messages"][:-1]]:
        raise SystemExit(f"{old['id']}: prompt differs between v3 and the replacement item")
    vals = {"messages": new["messages"], "id": old["id"], "task": old["task"], "source": new["source"],
            "sample_idx": new["sample_idx"], "source_api": sw["source_api"]}
    return {k: vals[k] for k in old}


def cmd_swap(a: argparse.Namespace, cfg: dict) -> None:
    """v4 = v3 tok25 with only the Nebius rows swapped, then a byte diff of v3 against v4."""
    sw, od = cfg["swap"], st.out_dir(cfg)
    wd, v4_dir = swap_dirs(a, sw)
    # The base file (v3c): its own SHA256SUMS gives its sha256.
    v3_path = Path(sw["base"])
    flags = wd / "catalog" / "flags_bt.jsonl"
    wrong, seen = s4.load_catalog_flags(flags)
    late = s4.load_post_cutoff_content(flags)
    # Held-out CVE rescan of the candidates (scripts/scaleup_swap_rescan.py, the v3c rule).
    rescan_path = wd / "rescan_candidates.jsonl"
    heldout = {(f["id"], int(f["sample_idx"])) for f in st.read_jsonl(rescan_path) if f["drop"]}
    cands: dict[str, list[dict]] = collections.defaultdict(list)
    for r in st.read_jsonl(wd / "candidates.jsonl"):
        cands[r["id"]].append(r)
    replace_ids = {it["id"] for it in st.read_jsonl(od / "phase0" / "replace_items.jsonl")}
    v3_sha = st.sha256_file(v3_path)
    sums = dict(reversed(x.split(None, 1)) for x in (v3_path.parent / "SHA256SUMS").read_text().splitlines() if x.strip())
    if sums.get(v3_path.name) != v3_sha:
        raise SystemExit(f"{v3_path} does not match its SHA256SUMS")
    v3_lines = read_lines(v3_path)
    v3_rows = [json.loads(x) for x in v3_lines]
    neb = [r["id"] for r in v3_rows if r.get("source_api") == "nebius"]
    if any(r.get("source_api") == sw["source_api"] for r in v3_rows):
        raise SystemExit(f"the base already has {sw['source_api']} rows")
    if len(set(neb)) != len(neb) or not set(neb) <= replace_ids:
        raise SystemExit("the Nebius rows of the base are not distinct replacement items")
    if v4_dir.exists():
        raise SystemExit(f"{v4_dir} exists; outputs are never overwritten")
    out_lines, swapped, dropped = [], [], []
    rejected = collections.Counter()
    for line, row in zip(v3_lines, v3_rows, strict=True):
        if row.get("source_api") != "nebius":
            out_lines.append(line)  # byte for byte
            continue
        pick, why = None, collections.Counter()
        for c in sorted(cands.get(row["id"], []), key=lambda c: c["sample_idx"]):
            k = (c["id"], int(c["sample_idx"]))
            if k not in seen:
                raise SystemExit(f"{k}: candidate was not catalog-checked")
            if k in wrong:
                why["catalog_name"] += 1
            elif k in late:
                why["post_cutoff_content"] += 1
            elif k in heldout:
                why["held_out_cve_rescan"] += 1
            else:
                pick = c
                break
        rejected.update(why)
        if pick is None:
            dropped.append({"id": row["id"], "task": row["task"], "candidates_rejected": dict(why),
                            "reason": "held_out_cve_rescan" if why.get("held_out_cve_rescan")
                            else "rejected_by_flags" if why else "no_candidate"})
            continue
        new = swap_row(row, pick, sw)
        out_lines.append((json.dumps(new, ensure_ascii=False) + "\n").encode("utf-8"))
        swapped.append({"id": row["id"], "task": row["task"], "slot": new["sample_idx"], "source": new["source"]})
    # The diff runs on the lines in memory first; v4 is written only if it passes.
    diff, ok = diff_v3_v4(v3_lines, v3_rows, out_lines, sw["source_api"], len(dropped))
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    if not ok:
        st.write_text(new_file(wd / f"swap_failed_{stamp}.json"), json.dumps(dict(diff), indent=1))
        raise SystemExit(f"v3/v4 diff check failed, v4 not written: {dict(diff)}")
    v4_dir.mkdir(parents=True, exist_ok=False)
    v4_path = new_file(v4_dir / "sft_train.jsonl")
    v4_path.write_bytes(b"".join(out_lines))
    # The same diff again, on the file read back from disk.
    v4_lines = read_lines(v4_path)
    diff, ok = diff_v3_v4(v3_lines, v3_rows, v4_lines, sw["source_api"], len(dropped))
    if not ok or v4_lines != out_lines:
        raise SystemExit(f"v4 on disk differs from the checked lines: {dict(diff)}")

    # Cost of the replacement batches (ledger and list price).
    price = {cfg["models"][k]["baseten"]["name"]: cfg["models"][k]["baseten"]["price"] for k in sw["sources"]}
    cost = collections.defaultdict(lambda: {"calls": 0, "errors": 0, "ledger_usd": 0.0, "list_usd": 0.0})
    for r in st.load_calls(cfg):
        if r.get("batch") in sw["batches"]:
            c = cost[f"{r['batch']} {r.get('model')}"]
            pin, pout = price[r["model"]]
            u = r.get("usage") or {}
            c["calls"] += 1
            c["errors"] += bool(r.get("api_error"))
            c["ledger_usd"] += float(r.get("cost_usd") or 0)
            c["list_usd"] += (int(u.get("prompt_tokens") or 0) * pin + int(u.get("completion_tokens") or 0) * pout) / 1e6
    rep = {
        "base": {"path": str(v3_path), "sha256": v3_sha, "rows": len(v3_lines), "nebius_rows": len(neb)},
        "v4": {"path": str(v4_path), "sha256": st.sha256_file(v4_path), "rows": len(v4_lines)},
        "diff": dict(diff), "diff_ok": ok,
        "swapped": len(swapped), "dropped": len(dropped),
        "swapped_by_task": dict(sorted(collections.Counter(x["task"] for x in swapped).items())),
        "dropped_by_task": dict(sorted(collections.Counter(x["task"] for x in dropped).items())),
        "dropped_by_reason": dict(sorted(collections.Counter(x["reason"] for x in dropped).items())),
        "swapped_by_slot": dict(sorted(collections.Counter(x["slot"] for x in swapped).items())),
        "swapped_by_source": dict(sorted(collections.Counter(x["source"] for x in swapped).items())),
        "sources": model_sources(cfg),
        "candidates_rejected": dict(rejected),
        "rescan": {"path": str(rescan_path), "sha256": st.sha256_file(rescan_path), "candidates_dropped": len(heldout)},
        "catalog_flags": str(flags),
        "cost_by_batch": {b: {k: round(v, 4) if isinstance(v, float) else v for k, v in c.items()}
                          for b, c in sorted(cost.items())},
        **st.provenance(cfg),
    }
    st.write_jsonl(new_file(wd / "dropped.jsonl"), dropped)
    st.write_jsonl(new_file(wd / "swapped.jsonl"), swapped)
    st.write_text(new_file(v4_dir / "swap_report.json"), json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def diff_v3_v4(v3_lines: list[bytes], v3_rows: list[dict], v4_lines: list[bytes], api: str,
               n_dropped: int) -> tuple[collections.Counter, bool]:
    """Walk v3 and v4 in order: every non-Nebius v3 line must be the next v4 line byte for byte; a
    Nebius line is either the next v4 row (same id and task, same prompt, source_api api) or absent."""
    v4_rows = [json.loads(x) for x in v4_lines]
    j, diff = 0, collections.Counter()
    for line, row in zip(v3_lines, v3_rows, strict=True):
        nxt = v4_lines[j] if j < len(v4_lines) else None
        if row.get("source_api") != "nebius":
            diff["other_identical" if nxt == line else "other_changed"] += 1
            j += nxt == line
        elif nxt is not None and v4_rows[j]["id"] == row["id"] and v4_rows[j].get("source_api") == api:
            r4 = v4_rows[j]
            good = r4["messages"][:-1] == row["messages"][:-1] and r4["task"] == row["task"]
            diff["nebius_swapped" if good else "nebius_bad_swap"] += 1
            j += 1
        else:
            diff["nebius_dropped"] += 1
    diff["v4_rows_unread"] = len(v4_lines) - j
    v3_ids = collections.Counter(r["id"] for r in v3_rows)
    v4_ids = collections.Counter(r["id"] for r in v4_rows)
    diff["ids_v3_minus_v4"] = sum((v3_ids - v4_ids).values())
    diff["ids_v4_minus_v3"] = sum((v4_ids - v3_ids).values())
    ok = (diff["other_changed"] == diff["nebius_bad_swap"] == diff["v4_rows_unread"] == diff["ids_v4_minus_v3"] == 0
          and diff["ids_v3_minus_v4"] == diff["nebius_dropped"] == n_dropped)
    return diff, ok


def calls_by(cfg: dict, batch: str | None = None) -> list[dict]:
    return [r for r in st.load_calls(cfg) if batch is None or r.get("batch") == batch]


def cmd_prepare_hint(a: argparse.Namespace, cfg: dict) -> None:
    pc, od, seed = cfg["pilot"], st.out_dir(cfg), int(cfg["seed"])
    keys = hp.reply_keys()
    sc = hp.Scorer(cfg)
    sample = st.read_jsonl(od / "pilot" / "ns_sample.jsonl")
    best = st.best_rows(st.load_calls(cfg))
    _, t1 = teacher1_rows(Path(cfg["inputs"]["teacher1_run"]))
    screen: dict[str, list[dict]] = collections.defaultdict(list)
    for (i, _s), r in t1.items():
        if not r.get("api_error"):
            screen[i].append(r)
    for (i, s), r in best.items():
        if s == int(pc["pro_slot"]) and not r.get("api_error"):
            screen[i].append(r)
    suffix, tmpl = pc["id_suffix"], pc["hint_template"]
    rows, arms, decoys, rejects = [], [], [], collections.Counter()
    n_dec: collections.Counter = collections.Counter()
    for it in sample:
        t = it["task"]
        gold = hp.render(t, json.loads(it["answer"]), keys)
        gid = hp.arm_id(it["id"], suffix, "gold")
        rows.append({**it, "id": gid, "prompt": hp.hint_prompt(it["prompt"], gold, tmpl)})
        arms.append({"id": gid, "base_id": it["id"], "task": t, "arm": "gold", "suggestion": gold})
        if n_dec[t] >= int(pc["decoys_per_task"].get(t, 0)):
            continue
        chosen, reasons = hp.draw_decoy(it, sc, keys, screen.get(it["id"], []), seed)
        rejects.update(reasons)
        if chosen is None:
            continue
        dans, ditem, method, k = chosen
        dsug = hp.render(t, dans, keys)
        did = hp.arm_id(it["id"], suffix, "decoy")
        rows.append({**it, "id": did, "prompt": hp.hint_prompt(it["prompt"], dsug, tmpl)})
        arms.append({"id": did, "base_id": it["id"], "task": t, "arm": "decoy", "suggestion": dsug})
        decoys.append({"id": it["id"], "task": t, "gold": gold, "decoy": dsug, "method": method, "draw": k,
                       "redraws": reasons, "screen_replies": len(screen.get(it["id"], [])), "decoy_item": ditem})
        n_dec[t] += 1
    st.guard_items(cfg, rows)
    st.write_jsonl(new_file(od / "batches" / f"{HINT_BATCH}{a.hint_tag}.jsonl"), rows)
    st.write_jsonl(new_file(od / "pilot" / f"arms{a.hint_tag}.jsonl"), arms)
    st.write_jsonl(new_file(od / "pilot" / f"decoys{a.hint_tag}.jsonl"), decoys)
    rep = {"gold_rows": sum(r["arm"] == "gold" for r in arms), "decoys": dict(n_dec), "redraw_reasons": dict(rejects),
           "methods": dict(collections.Counter(d["method"] for d in decoys)), **st.provenance(cfg)}
    st.write_text(new_file(od / "pilot" / f"prepare_hint_report{a.hint_tag}.json"), json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    for d in decoys:
        print(f"{d['task']} {d['id'][:50]} gold {d['gold'][:90]} | decoy {d['decoy'][:90]}")


def cmd_rewrite_prepare(a: argparse.Namespace, cfg: dict) -> None:
    pc, od = cfg["pilot"], st.out_dir(cfg)
    arms = st.read_jsonl(od / "pilot" / f"arms{a.hint_tag}.jsonl")
    orig = {it["id"]: it for it in st.read_jsonl(od / "pilot" / "ns_sample.jsonl")}
    best = st.best_rows(st.load_calls(cfg))
    rows = []
    for r in arms:
        c1 = best.get((r["id"], 0))
        if not c1 or not c1.get("passed"):  # gold accepted, or decoy corrected to the gold
            continue
        it = orig[r["base_id"]]
        sys_c = "\n\n".join(m["content"] for m in it["prompt"] if m["role"] == "system")
        user_c = [m["content"] for m in it["prompt"] if m["role"] == "user"][-1]
        msg = pc["rewrite"]["template"].format(instructions=sys_c, input=user_c, reasoning=c1.get("reasoning") or "",
                                               answer=(c1.get("completion") or "").strip())
        rows.append({**it, "id": hp.arm_id(r["base_id"], pc["id_suffix"], f"rw_{r['arm']}"),
                     "prompt": [{"role": "user", "content": msg}]})
    st.guard_items(cfg, rows)
    st.write_jsonl(new_file(od / "batches" / f"{RW_BATCH}{a.hint_tag}.jsonl"), rows)
    print(f"{len(rows)} rewrites")


# ---------------------------------------------------------------- analyze


def wil(k: int, n: int) -> str:
    if not n:
        return "-"
    lo, hi = hp.wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}%, 95% {100 * lo:.1f} to {100 * hi:.1f})"


def cmd_analyze(a: argparse.Namespace, cfg: dict) -> None:
    import stage4_teacher_hint as th

    from cybercti.catalogs import CatalogBundle
    from cybercti.eval.runner import ChatReply, _score_row
    from cybercti.schema import Item

    pc, od, seed = cfg["pilot"], st.out_dir(cfg), int(cfg["seed"])
    out_md = new_file(od / "pilot" / f"report{a.tag}.md")
    keys = hp.reply_keys()
    sc = hp.Scorer(cfg)
    catalogs = CatalogBundle.load_default(cfg["catalog_dir"])
    checker = st.CatalogChecker(Path(cfg["catalog_dir"]))
    mre = re.compile("|".join(f"(?:{p})" for p in pc["mention_patterns"]), re.IGNORECASE)
    dre = re.compile(pc["rewrite"]["draft_pattern"], re.IGNORECASE)
    calls = st.load_calls(cfg)
    best = st.best_rows(calls)
    spend = st.provider_spent(cfg, "baseten")
    cost_by_batch = collections.defaultdict(float)
    n_by_batch = collections.Counter()
    for r in calls:
        cost_by_batch[r.get("batch")] += float(r.get("cost_usd") or 0)
        n_by_batch[r.get("batch")] += 1
    res: dict[str, Any] = {"spent_usd": round(spend, 4), "cost_by_batch": {k: round(v, 4) for k, v in cost_by_batch.items()},
                           "calls_by_batch": dict(n_by_batch)}
    L = ["# Baseten teacher pilot (Phase 1)", "", f"Spend in the ledger (call, probe and adjust logs): {spend:.4f} USD "
         f"(cap {cfg['providers']['baseten']['cap_usd']} USD).", ""]

    price = {m["baseten"]["name"]: m["baseten"]["price"] for m in cfg["models"].values()}

    def list_cost(r: dict) -> float:
        """Prompt and completion tokens at list price (Baseten docs: rejected draft tokens are not
        billed); the ledger's cost_usd also books rejected draft tokens."""
        u = r.get("usage") or {}
        pin, pout = price[r["model"]]
        return (int(u.get("prompt_tokens") or 0) * pin + int(u.get("completion_tokens") or 0) * pout) / 1e6

    def arm_table(rows: list[dict], title: str, key: str) -> None:
        L.extend([f"## {title}", "", "| task | replies | api err | stop | passed | solved (catalog clean) | "
                  "reasoning empty | completion tokens p50 | ledger USD | list-price USD | list USD per reply | "
                  "list USD per solved |", "|---|---|---|---|---|---|---|---|---|---|---|---|"])
        out = {}
        for t in sorted({r["task"] for r in rows}) + ["all"]:
            ss = [r for r in rows if t == "all" or r["task"] == t]
            ledger = sum(float(r.get("cost_usd") or 0) for r in ss)
            cost = sum(list_cost(r) for r in ss)
            solved = sum(bool(r.get("solved")) for r in ss)
            ct = sorted(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in ss)
            d = {"replies": len(ss), "api_error": sum(bool(r.get("api_error")) for r in ss),
                 "stop": sum(r.get("finish_reason") == "stop" for r in ss), "passed": sum(bool(r.get("passed")) for r in ss),
                 "solved": solved, "reasoning_empty": sum(not (r.get("reasoning") or "").strip() for r in ss
                                                          if not r.get("api_error")),
                 "ct_p50": ct[len(ct) // 2] if ct else None, "ledger_usd": round(ledger, 4), "list_usd": round(cost, 4)}
            out[t] = d
            L.append(f"| {t} | {d['replies']} | {d['api_error']} | {d['stop']} | {d['passed']} | {wil(solved, len(ss))} | "
                     f"{d['reasoning_empty']} | {d['ct_p50']} | {ledger:.4f} | {cost:.4f} | {cost / max(1, len(ss)):.5f} | "
                     f"{cost / solved if solved else float('nan'):.5f} |")
        L.append("")
        res[key] = out

    rp_ids = {it["id"] for it in st.read_jsonl(od / "batches" / f"{RP_BATCH}.jsonl")} \
        if (od / "batches" / f"{RP_BATCH}.jsonl").exists() else set()
    rp_rows = [best[(i, 0)] for i in sorted(rp_ids) if (i, 0) in best]
    if rp_rows:
        arm_table(rp_rows, "Goal 1: replacement (DeepSeek-V4.1-Flash-1017, teacher1 settings, slot 0)", "replace")
        old = {(r["id"]): r for r in st.read_jsonl(od / "phase0" / "replace_rows.jsonl")}
        ch_new = [len(r.get("reasoning") or "") for r in rp_rows if r.get("solved")]
        ch_old = [int(old[r["id"]]["reasoning_chars"]) for r in rp_rows if r.get("solved") and r["id"] in old]
        res["replace_reasoning_chars"] = {"baseten_solved_median": statistics.median(ch_new) if ch_new else None,
                                          "nebius_rows_same_items_median": statistics.median(ch_old) if ch_old else None}
        L += [f"Reasoning characters of solved replies: Baseten median {res['replace_reasoning_chars']['baseten_solved_median']}, "
              f"the Nebius v3 rows of the same items {res['replace_reasoning_chars']['nebius_rows_same_items_median']}.", ""]

    ns = st.read_jsonl(od / "pilot" / "ns_sample.jsonl") if (od / "pilot" / "ns_sample.jsonl").exists() else []
    orig = {it["id"]: it for it in ns}
    strata = {}
    for t in {it["task"] for it in ns}:
        p = od / "phase0" / "never_solved" / f"{t}.jsonl"
        strata.update({r["id"]: r["stratum"] for r in st.read_jsonl(p)})
    pro_rows = [best[(i, int(pc["pro_slot"]))] for i in orig if (i, int(pc["pro_slot"])) in best]
    if pro_rows:
        arm_table(pro_rows, "Goal 2: unhinted DeepSeek-V4-Pro-0813 on the never-solved sample", "pro")
        by_st = collections.Counter((strata.get(r["id"]), bool(r.get("solved"))) for r in pro_rows)
        res["pro_by_stratum"] = {f"{k[0]}|{k[1]}": v for k, v in by_st.items()}
        L += ["Pro solved by stratum: " + json.dumps(res["pro_by_stratum"]), ""]

    arms_p = od / "pilot" / f"arms{a.hint_tag}.jsonl"
    if arms_p.exists():
        arms = st.read_jsonl(arms_p)
        dec = {d["id"]: d for d in st.read_jsonl(od / "pilot" / f"decoys{a.hint_tag}.jsonl")}
        g = collections.defaultdict(collections.Counter)
        rw_rec = []
        for r in arms:
            c1 = best.get((r["id"], 0))
            t, base = r["task"], r["base_id"]
            if not c1 or c1.get("api_error"):
                g[t][r["arm"] + "_unanswered"] += 1
                continue
            g[t][r["arm"] + "_answered"] += 1
            g[t][r["arm"] + "_mentions"] += bool(mre.search(c1.get("reasoning") or ""))
            if r["arm"] == "gold":
                g[t]["gold_accepted"] += bool(c1.get("passed"))
                g[t]["gold_solved"] += bool(c1.get("solved"))
            else:
                d = dec[base]
                adopted = sc.passes(d["decoy_item"], c1.get("completion") or "", "x",
                                    c1.get("finish_reason") or "")
                g[t]["decoy_adopted"] += adopted
                g[t]["decoy_corrected"] += bool(c1.get("passed"))
                gp = best.get((hp.arm_id(base, pc["id_suffix"], "gold"), 0)) or {}
                g[t]["paired_gold_passed"] += bool(gp.get("passed"))
                g[t]["paired_gold_passed_and_adopted"] += bool(gp.get("passed")) and adopted
            rw = best.get((hp.arm_id(base, pc["id_suffix"], f"rw_{r['arm']}"), 0))
            if c1.get("passed") and rw and not rw.get("api_error"):
                it = orig[base]
                deriv, ans = hp.split_rewrite(rw.get("completion") or "")
                reply = ChatReply(content=ans or "", reasoning=deriv, finish_reason=rw.get("finish_reason"),
                                  usage=rw.get("usage") or {}, provider=rw.get("provider"))
                row = _score_row(Item.model_validate(it), seed, 0, reply, catalogs)
                passed = st.passes(row, cfg["_sft"])
                n1 = th.answer_norm(t, c1.get("completion"), keys)
                same = n1 is not None and n1 == th.answer_norm(t, ans, keys)
                wrong = checker.wrong(deriv, ans or "")
                drop = th.keep_rewrite(passed, same, bool(mre.search(deriv + "\n" + (ans or ""))), bool(dre.search(deriv)),
                                       len(wrong))
                rw_rec.append({"id": base, "task": t, "arm": r["arm"], "drop": drop, "deriv_chars": len(deriv),
                               "call1_reasoning_chars": len(c1.get("reasoning") or ""),
                               "rewrite_had_thinking": bool((rw.get("reasoning") or "").strip()),
                               "mentions_after": bool(mre.search(deriv + "\n" + (ans or "")))})
        st.write_jsonl(new_file(od / "pilot" / f"rewrites{a.tag}.jsonl"), rw_rec)
        L += ["## Goal 2: hinted DeepSeek-V4.1-Flash-1017 (hint_pilot1 wording) with decoy control", "",
              "Decoy adopted = the decoy-arm reply passes the decision 1 rule against the decoy. Gold accepted = the "
              "gold-arm reply passes against the gold. Mentions = the hint_pilot1 suggestion patterns in the call-1 reasoning.",
              "", "| task | gold answered | gold accepted | gold solved | gold mentions | decoys answered | decoy adopted | "
              "decoy corrected | paired: gold passed and decoy adopted |", "|---|---|---|---|---|---|---|---|---|"]
        tot: collections.Counter = collections.Counter()
        for t in sorted(g):
            c = g[t]
            tot.update(c)
            L.append(f"| {t} | {c['gold_answered']} | {wil(c['gold_accepted'], c['gold_answered'])} | {c['gold_solved']} | "
                     f"{c['gold_mentions']} | {c['decoy_answered']} | {wil(c['decoy_adopted'], c['decoy_answered'])} | "
                     f"{c['decoy_corrected']} | {c['paired_gold_passed_and_adopted']} of {c['paired_gold_passed']} |")
        c = tot
        L.append(f"| all | {c['gold_answered']} | {wil(c['gold_accepted'], c['gold_answered'])} | {c['gold_solved']} | "
                 f"{c['gold_mentions']} | {c['decoy_answered']} | {wil(c['decoy_adopted'], c['decoy_answered'])} | "
                 f"{c['decoy_corrected']} | {c['paired_gold_passed_and_adopted']} of {c['paired_gold_passed']} |")
        res["hint"] = {t: dict(v) for t, v in g.items()}
        res["hint_all"] = dict(tot)
        kept = [r for r in rw_rec if not r["drop"]]
        drops = collections.Counter(x for r in rw_rec for x in r["drop"])
        res["rewrite"] = {"rewritten": len(rw_rec), "kept": len(kept), "drops": dict(drops),
                          "mentions_after": sum(r["mentions_after"] for r in rw_rec),
                          "had_thinking": sum(r["rewrite_had_thinking"] for r in rw_rec),
                          "kept_by_task": dict(collections.Counter(r["task"] for r in kept)),
                          "kept_deriv_chars_median": statistics.median([r["deriv_chars"] for r in kept]) if kept else None,
                          "call1_reasoning_chars_median": statistics.median([r["call1_reasoning_chars"] for r in kept]) if kept else None}
        L += ["", f"Rewrites: {json.dumps(res['rewrite'])}", ""]
        gold_solved = {r["base_id"] for r in arms if r["arm"] == "gold" and (best.get((r["id"], 0)) or {}).get("passed")}
        pro_solved = {r["id"] for r in pro_rows if r.get("solved")}
        kept_ids = {r["id"] for r in kept}
        res["union"] = {"pro_solved": len(pro_solved), "hint_gold_accepted": len(gold_solved),
                        "hint_kept_after_rewrite": len(kept_ids), "pro_or_hint_kept": len(pro_solved | kept_ids),
                        "items": len(orig)}
        L += [f"Items solved by either arm: {json.dumps(res['union'])}", ""]
    L += ["## Cost by batch", "", "| batch | calls | USD |", "|---|---|---|"]
    L += [f"| {b} | {n_by_batch[b]} | {cost_by_batch[b]:.4f} |" for b in sorted(cost_by_batch, key=str)]
    st.write_text(new_file(od / "pilot" / f"results{a.tag}.json"), json.dumps(res, indent=1))
    st.write_text(out_md, "\n".join(L) + "\n")
    print("\n".join(L))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["pools", "prepare", "prepare-hint", "rewrite-prepare", "analyze",
                                       "prepare-full", "prepare-fix", "swap-candidates", "swap"])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--tag", default="", help="analyze: suffix of the report files (a new report each time)")
    p.add_argument("--hint-tag", default="", help="prepare-hint, rewrite-prepare, analyze: suffix of the hinted "
                   "batch, arms and decoys files (bt_hint without one has a faulty t20 decoy and was never run)")
    p.add_argument("--swap-dir", type=Path, default=None,
                   help="swap-candidates, swap: work dir and v4 dir under this folder instead (a rehearsal)")
    a = p.parse_args(argv)
    cfg = st.load_cfg(a.config)
    {"pools": cmd_pools, "prepare": cmd_prepare, "prepare-hint": cmd_prepare_hint,
     "rewrite-prepare": cmd_rewrite_prepare, "analyze": cmd_analyze, "prepare-full": cmd_prepare_full,
     "swap-candidates": cmd_swap_candidates, "swap": cmd_swap, "prepare-fix": cmd_prepare_fix}[a.command](a, cfg)


if __name__ == "__main__":
    main()
