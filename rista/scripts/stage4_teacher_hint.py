"""Stage 4 label-hinted teacher run (worker W, run teacher_hint1).

Items Gemma never solved get the original prompt plus a suggested answer framed as possibly wrong
(the hint_pilot1 wording). Call 1 (DeepSeek-V4.1-Flash, thinking on) gets the gold answer as the
suggestion, one reply per item; a random 5% of each task gets a decoy instead (a plausible wrong
answer of the same type, checked with the scorer), and that task stops when more than 20% of at
least 40 decoys are adopted. The decoys of a task run before its gold calls. Call 2 (the same
model, thinking off) rewrites every passing reply as a derivation from the input alone; a rewrite
is kept when it passes the decision 1 rule, keeps the answer, names neither the suggestion nor the
draft, and passes the catalog check. Kept rows go to the sampling-run format with source
teacher_hint and hinted true; the decoy adoption of each task is the estimated hint-following share.
Subcommands (the calls themselves go through scripts/stage4_teacher.py run):

  prepare          items, units, decoys, batches th1_<unit>_decoy / th1_<unit>_gold, th1_dry
  budget           Mistral's own budget figure; exits 4 when less than min_provider_left_usd is left
  decoy-check      decoy adoption of the given tasks; exits 3 (stop) when the stop rule trips
  rewrite-prepare  rewrite batch th1_rw_<name> for the passing call-1 replies of the given tasks
  finalize         keep or drop each rewrite, export <out_dir>/<run_name>, report.md

    python scripts/stage4_teacher_hint.py prepare|budget|decoy-check|rewrite-prepare|finalize \\
        [--config configs/stage4_teacher_hint.yaml] [--tasks t14] [--name t14] [--from-batch th1_dry]
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import stage4_hint_pilot as hp  # noqa: E402
import stage4_teacher as st  # noqa: E402
from cybercti.data import stage4 as s4  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "stage4_teacher_hint.yaml"
SMALL = ("t01", "t02", "t03", "t07", "t08", "t09", "t15", "t16", "t17")


def row_id(base: str, cfg: dict, arm: str) -> str:
    """Call-1 rows: <base>::th1_gold or <base>::th1_decoy; rewrites: <base>::th1_rw."""
    return f"{base}::{cfg['hint']['id_suffix']}_{arm}"


def base_of(rid: str) -> str:
    return rid.split("::")[0]


def unit_task(unit: str) -> str:
    return unit[:3]


def originals(cfg: dict, ids: set[str] | None = None) -> dict[str, dict]:
    """The original (unhinted) items, from the never-solved list."""
    return {it["id"]: it for it in st.read_jsonl(Path(cfg["hint"]["never_solved"])) if ids is None or it["id"] in ids}


def answer_norm(task: str, text: str | None, keys: dict[str, str]) -> str | None:
    """The answer of a reply as shown in a suggestion (reply key only, lists sorted), or None."""
    _, js = hp.split_rewrite(text or "")
    if js is None:
        return None
    try:
        return hp.render(task, json.loads(js), keys)
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None


def keep_rewrite(passed: bool, same_answer: bool, mentions: bool, draft: bool, catalog_wrong: int) -> list[str]:
    """Drop reasons of a rewrite (empty: kept)."""
    out = []
    if not passed:
        out.append("fails_pass_rule")
    if not same_answer:
        out.append("answer_changed")
    if mentions:
        out.append("names_suggestion")
    if draft:
        out.append("names_draft")
    if catalog_wrong:
        out.append("catalog_check")
    return out


def stop_rule(n: int, k: int, rule: dict) -> bool:
    return n >= int(rule["min_decoys"]) and k / n > float(rule["max_adoption"])


# ---------------------------------------------------------------- prepare


def cmd_prepare(a: argparse.Namespace, cfg: dict) -> None:
    hc, seed, od, run = cfg["hint"], int(cfg["seed"]), st.out_dir(cfg), cfg["run_name"]
    if (od / "arms.jsonl").exists():
        raise SystemExit(f"{od / 'arms.jsonl'} exists; a prepared run is never rebuilt")
    keys = hp.reply_keys()
    sc = hp.Scorer(cfg)
    rl = {r["id"] for r in st.read_jsonl(Path(cfg["rl_candidates"]))}
    excl = {r["id"] for r in st.read_jsonl(Path(hc["postcutoff_exclusions"]))
            if r["rule"] == "b" or (r["rule"] == "a" and not r.get("exempt"))}
    audit = {r["id"] for r in st.read_jsonl(Path(hc["tactic_audit_items"]))}
    ex_gold = hc.get("exclude_gold_containing") or {}
    tried = set()
    for f in Path(hc["teacher_run"]).glob("shard_??.jsonl"):
        tried |= {it["id"] for it in st.read_jsonl(f)}
    tasks, split_untried = list(hc["tasks"]), set(hc.get("split_untried") or [])
    units: dict[str, list[dict]] = collections.defaultdict(list)
    drop: collections.Counter = collections.Counter()
    for it in st.read_jsonl(Path(hc["never_solved"])):
        t = it["task"]
        if t not in tasks:
            drop[f"task_not_run_{t}"] += 1
        elif it["id"] in rl:
            drop["rl_candidate"] += 1
        elif it["id"] in excl:
            drop["post_cutoff"] += 1
        elif t == "t13" and it["id"] in audit:
            drop["tactic_audit"] += 1
        elif any(s in it["answer"] for s in ex_gold.get(t, [])):
            drop["gold_excluded"] += 1
        else:
            units[t + "u" if t in split_untried and it["id"] not in tried else t].append(it)
    order = [u for t in tasks for u in (t, t + "u") if units.get(u)]
    for u in order:
        units[u].sort(key=lambda it: s4.h(seed, run, it["id"]))

    # Decoy control: a random 5% of each unit, in a second hash order; an item without a valid
    # decoy is passed over for the next one.
    want = {u: max(1, round(float(hc["decoy_share"]) * len(units[u]))) for u in order}
    dorder = {u: sorted(units[u], key=lambda it: s4.h(seed, run, "decoy-control", it["id"])) for u in order}
    cand = {it["id"] for u in order for it in dorder[u][: want[u] * 3] if it["id"] in tried}
    replies = hp.teacher_replies(Path(hc["teacher_run"]), cand)
    decoys, rejects = {}, collections.Counter()
    for u in order:
        for it in dorder[u]:
            if sum(d["unit"] == u for d in decoys.values()) >= want[u]:
                break
            chosen, reasons = hp.draw_decoy(it, sc, keys, replies.get(it["id"], []), seed)
            rejects.update(reasons)
            if chosen is None:
                rejects["item_passed_over"] += 1
                continue
            dans, ditem, method, k = chosen
            t = it["task"]
            decoys[it["id"]] = {"id": it["id"], "task": t, "unit": u, "gold": hp.render(t, json.loads(it["answer"]), keys),
                                "decoy": hp.render(t, dans, keys), "method": method, "draw": k, "redraws": reasons,
                                "teacher1_replies": len(replies.get(it["id"], [])), "decoy_item": ditem}

    tmpl = hc["hint_template"]
    arms, batches = [], {}
    for u in order:
        rows = {"decoy": [], "gold": []}
        for it in units[u]:
            t = it["task"]
            arm = "decoy" if it["id"] in decoys else "gold"
            sug = decoys[it["id"]]["decoy"] if arm == "decoy" else hp.render(t, json.loads(it["answer"]), keys)
            rid = row_id(it["id"], cfg, arm)
            rows[arm].append({**it, "id": rid, "prompt": hp.hint_prompt(it["prompt"], sug, tmpl)})
            arms.append({"id": rid, "base_id": it["id"], "task": t, "unit": u, "arm": arm, "suggestion": sug,
                         "teacher1_tried": it["id"] in tried})
        for arm in ("decoy", "gold"):
            batches[f"th1_{u}_{arm}"] = rows[arm]
    # Dry run: the first gold row of each task (its first unit), a decoy row for decoy_tasks.
    dry = []
    for t in tasks:
        arm = "decoy" if t in hc["dry"]["decoy_tasks"] else "gold"
        b = batches.get(f"th1_{t}_{arm}") or []
        if b:
            dry.append(b[0])
    batches["th1_dry"] = dry[: int(hc["dry"]["call1"])]
    for name, rows in batches.items():
        st.write_jsonl(od / "batches" / f"{name}.jsonl", rows)
    st.write_jsonl(od / "decoys.jsonl", list(decoys.values()))
    st.write_jsonl(od / "arms.jsonl", arms)
    rep = {"run": run, "order": order, "items": {u: len(units[u]) for u in order},
           "decoys": {u: sum(d["unit"] == u for d in decoys.values()) for u in order}, "decoys_wanted": want,
           "dropped_from_list": dict(drop), "decoy_methods": dict(collections.Counter(d["method"] for d in decoys.values())),
           "redraw_reasons": dict(rejects), "batches": {n: len(r) for n, r in batches.items()},
           "never_solved_sha256": st.sha256_file(Path(hc["never_solved"])),
           "tactic_audit_sha256": st.sha256_file(Path(hc["tactic_audit_items"])),
           "postcutoff_sha256": st.sha256_file(Path(hc["postcutoff_exclusions"])), **st.provenance(cfg)}
    st.write_text(od / "prepare_report.json", json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("order", "items", "decoys", "dropped_from_list", "decoy_methods",
                                          "redraw_reasons")}, indent=1))
    print("dry rows:", [(r["task"], r["id"].split("::")[1]) for r in batches["th1_dry"]])
    if dry:
        print("first dry prompt, tail:\n" + dry[0]["prompt"][-1]["content"][-700:])


# ---------------------------------------------------------------- budget


def provider_budget() -> dict:
    """Mistral's own figure: GET /v1/billing/budget (the key is read from the environment)."""
    req = urllib.request.Request("https://api.mistral.ai/v1/billing/budget",
                                 headers={"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - fixed https URL
        b = json.loads(resp.read())["api_budget"]
    used = float(b["usage_percentage"]) * float(b["initial_budget"]) / 100
    return {**b, "used_usd": round(used, 4), "left_usd": round(float(b["initial_budget"]) - used, 4),
            "time": datetime.datetime.now().isoformat(timespec="seconds")}


def cmd_budget(a: argparse.Namespace, cfg: dict) -> None:
    od = st.out_dir(cfg)
    b = provider_budget()
    with open(od / "provider_budget.jsonl", "a", encoding="utf-8") as fo:
        fo.write(json.dumps({**b, "run_spent_usd": round(st.provider_spent(cfg, "mistral"), 4)}) + "\n")
    print("provider budget", json.dumps(b), "run spent", round(st.provider_spent(cfg, "mistral"), 4))
    if b["left_usd"] < float(cfg["hint"]["min_provider_left_usd"]):
        print(f"STOP: Mistral reports {b['left_usd']:.2f} USD left")
        raise SystemExit(4)


# ---------------------------------------------------------------- decoy control


def decoy_stats(cfg: dict, best: dict, sc: hp.Scorer) -> dict[str, dict]:
    """Per task: decoy rows answered (n), adopted (pass against the decoy), corrected (pass against
    the gold), naming the suggestion; replies with an API error are not counted."""
    od, hc = st.out_dir(cfg), cfg["hint"]
    mre = re.compile("|".join(hc["mention_patterns"]), re.IGNORECASE)
    out: dict[str, dict] = {}
    for d in st.read_jsonl(od / "decoys.jsonl"):
        r = best.get((row_id(d["id"], cfg, "decoy"), 0))
        s = out.setdefault(d["task"], {"decoys": 0, "answered": 0, "adopted": 0, "corrected": 0, "mentions": 0})
        s["decoys"] += 1
        if not r or r.get("api_error"):
            continue
        s["answered"] += 1
        s["adopted"] += sc.passes(d["decoy_item"], r.get("completion") or "", r.get("reasoning") or "",
                                  r.get("finish_reason") or "")
        s["corrected"] += bool(r.get("passed"))
        s["mentions"] += bool(mre.search(r.get("reasoning") or ""))
    for s in out.values():
        n, k = s["answered"], s["adopted"]
        s["share"] = round(k / n, 4) if n else None
        s["ci95"] = [round(x, 4) for x in hp.wilson(k, n)] if n else None
    return out


def cmd_decoy_check(a: argparse.Namespace, cfg: dict) -> None:
    od, rule = st.out_dir(cfg), cfg["hint"]["stop_rule"]
    stats = decoy_stats(cfg, st.best_rows(st.load_calls(cfg)), hp.Scorer(cfg))
    st.write_text(od / "decoy_control.json", json.dumps(stats, indent=1))
    tripped = []
    for t in a.tasks.split(","):
        s = stats.get(t)
        if not s:
            continue
        print(f"{t}: {s['adopted']} of {s['answered']} decoys adopted ({s['share']}, 95% {s['ci95']}); "
              f"corrected {s['corrected']}; {s['decoys'] - s['answered']} unanswered")
        if stop_rule(s["answered"], s["adopted"], rule):
            tripped.append(t)
            st.write_text(od / f"STOP_task_{t}", json.dumps(s) + "\n")
    if tripped:
        print(f"STOP: decoy adoption above {rule['max_adoption']} over at least {rule['min_decoys']} decoys: {tripped}")
        raise SystemExit(3)


# ---------------------------------------------------------------- rewrite


def cmd_rewrite_prepare(a: argparse.Namespace, cfg: dict) -> None:
    od, hc = st.out_dir(cfg), cfg["hint"]
    arms = st.read_jsonl(od / "arms.jsonl")
    if a.from_batch:
        ids = {r["id"] for r in st.read_jsonl(od / "batches" / f"{a.from_batch}.jsonl")}
        arms = [r for r in arms if r["id"] in ids]
    else:
        tasks = set(a.tasks.split(","))
        arms = [r for r in arms if r["task"] in tasks]
    best = st.best_rows(st.load_calls(cfg))
    passing = [(r, best[(r["id"], 0)]) for r in arms if best.get((r["id"], 0), {}).get("passed")]
    orig = originals(cfg, {r["base_id"] for r, _ in passing})
    rows = []
    for r, c1 in passing:
        it = orig[r["base_id"]]
        sys_c = "\n\n".join(m["content"] for m in it["prompt"] if m["role"] == "system")
        user_c = [m["content"] for m in it["prompt"] if m["role"] == "user"][-1]
        msg = hc["rewrite"]["template"].format(instructions=sys_c, input=user_c, reasoning=c1.get("reasoning") or "",
                                               answer=(c1.get("completion") or "").strip())
        rows.append({**it, "id": row_id(r["base_id"], cfg, "rw"), "prompt": [{"role": "user", "content": msg}]})
    if a.limit:
        rows = rows[: a.limit]
    st.write_jsonl(od / "batches" / f"th1_rw_{a.name}.jsonl", rows)
    print(f"th1_rw_{a.name}: {len(rows)} rewrites of {len(passing)} passing call-1 replies "
          f"({len(arms)} call-1 rows; {sum(1 for r in arms if (r['id'], 0) in best)} answered)")


# ---------------------------------------------------------------- finalize


def cmd_finalize(a: argparse.Namespace, cfg: dict) -> None:
    import stage4_catalog_check as cc
    from cybercti.catalogs import CatalogBundle
    from cybercti.eval.runner import ChatReply, _score_row
    from cybercti.schema import Item

    od, hc, run, seed = st.out_dir(cfg), cfg["hint"], cfg["run_name"], int(cfg["seed"])
    rd = od / run
    keys = hp.reply_keys()
    sc = hp.Scorer(cfg)
    catalogs = CatalogBundle.load_default(cfg["catalog_dir"])
    checker = st.CatalogChecker(Path(cfg["catalog_dir"]))
    mre = re.compile("|".join(hc["mention_patterns"]), re.IGNORECASE)
    dre = re.compile(hc["rewrite"]["draft_pattern"], re.IGNORECASE)
    pre = re.compile(hc["post_cutoff_tactic_pattern"], re.IGNORECASE)
    calls = st.load_calls(cfg)
    best = st.best_rows(calls)
    arms = st.read_jsonl(od / "arms.jsonl")
    prep = json.loads((od / "prepare_report.json").read_text())
    dstats = decoy_stats(cfg, best, sc)
    st.write_text(od / "decoy_control.json", json.dumps(dstats, indent=1))
    small = [dstats[t] for t in SMALL if t in dstats]
    pooled_n, pooled_k = sum(s["answered"] for s in small), sum(s["adopted"] for s in small)
    hint_follow = {t: {"decoys_answered": s["answered"], "adopted": s["adopted"], "share": s["share"], "ci95": s["ci95"]}
                   for t, s in dstats.items()}
    hint_follow["small_tasks_pooled"] = {"decoys_answered": pooled_n, "adopted": pooled_k,
                                         "share": round(pooled_k / pooled_n, 4) if pooled_n else None,
                                         "ci95": [round(x, 4) for x in hp.wilson(pooled_k, pooled_n)] if pooled_n else None}
    rw_bases = {base_of(r["id"]) for r in calls if r["id"].endswith("::" + hc["id_suffix"] + "_rw")}
    orig = originals(cfg, rw_bases)
    gemma = {}
    tok_path = od / "tokens" / "gemma_tokens.jsonl"
    if tok_path.exists():
        gemma = {(r["id"], int(r["sample_idx"])): r for r in st.read_jsonl(tok_path)}
    attempts, kept = [], collections.defaultdict(list)
    for r in arms:
        base, t = r["base_id"], r["task"]
        c1 = best.get((r["id"], 0))
        rw = best.get((row_id(base, cfg, "rw"), 0))
        rec: dict[str, Any] = {"id": base, "task": t, "unit": r["unit"], "arm": r["arm"],
                               "call1": "none" if not c1 else "api_error" if c1.get("api_error") else
                               "passed" if c1.get("passed") else "failed",
                               "call1_catalog_clean": bool(c1 and c1.get("solved")),
                               "call1_cost": float((c1 or {}).get("cost_usd") or 0),
                               "rewrite": None, "drop": [], "rewrite_cost": float((rw or {}).get("cost_usd") or 0)}
        if rec["call1"] == "passed":
            if not rw:
                rec["rewrite"] = "none"
            elif rw.get("api_error"):
                rec["rewrite"] = "api_error"
            else:
                it = orig[base]
                deriv, ans = hp.split_rewrite(rw.get("completion") or "")
                u = rw.get("usage") or {}
                reply = ChatReply(content=ans or "", reasoning=deriv, finish_reason=rw.get("finish_reason"),
                                  usage=u, provider=rw.get("provider"))
                row = _score_row(Item.model_validate(it), seed, 0, reply, catalogs)
                passed = st.passes(row, cfg["_sft"])
                n1 = answer_norm(t, c1.get("completion"), keys)
                same = n1 is not None and n1 == answer_norm(t, ans, keys)
                wrong = checker.wrong(deriv, ans or "")
                drop = keep_rewrite(passed, same, bool(mre.search(deriv + "\n" + (ans or ""))), bool(dre.search(deriv)),
                                    len(wrong))
                rec.update(rewrite="kept" if not drop else "dropped", drop=drop)
                if not drop:
                    hf = hint_follow.get(t) or {}
                    row.update(cost_usd=rec["call1_cost"] + rec["rewrite_cost"], cost_source="price_table",
                               passed=True, catalog_wrong=[], solved=True, batch=c1.get("batch"),
                               model=rw.get("model"), model_key="flash+flash_nothink", provider=rw.get("provider"),
                               started=c1.get("started"), seconds=round(float(c1.get("seconds") or 0)
                                                                        + float(rw.get("seconds") or 0), 1),
                               teacher_model=rw.get("model"), source="teacher_hint", hinted=True,
                               hint_arm=r["arm"], hint_suggestion=r["suggestion"],
                               hint_following_est=hf.get("share"), hint_following_est_n=hf.get("decoys_answered"),
                               post_cutoff_tactic_named=bool(pre.search(deriv + "\n" + (ans or ""))),
                               call1={"id": r["id"], "batch": c1.get("batch"), "finish_reason": c1.get("finish_reason"),
                                      "usage": c1.get("usage"), "cost_usd": rec["call1_cost"],
                                      "catalog_wrong": c1.get("catalog_wrong") or [],
                                      "mentions_suggestion": bool(mre.search(c1.get("reasoning") or ""))},
                               rewrite={"id": rw["id"], "batch": rw.get("batch"), "finish_reason": rw.get("finish_reason"),
                                        "usage": u, "cost_usd": rec["rewrite_cost"],
                                        "had_thinking": bool((rw.get("reasoning") or "").strip())},
                               gemma_tokens=gemma.get((base, 0)))
                    kept[r["unit"]].append((it, row))
        attempts.append(rec)
    st.write_jsonl(od / "attempts.jsonl", attempts)

    # Export: one shard per unit, only items with a kept row, only kept rows.
    shard_info, sft_rows = {}, []
    for k, u in enumerate(prep["order"]):
        if not kept.get(u):
            continue
        items = [it for it, _ in kept[u]]
        preds = [row for _, row in kept[u]]
        st.write_jsonl(rd / f"shard_{k:02d}.jsonl", items)
        sd = rd / f"shard_{k:02d}-{run}_{u}"
        st.write_jsonl(sd / "predictions_seed42.jsonl", preds)
        sft_rows += [s4.sft_row(it, row, run) for it, row in kept[u]]
        shard_info[f"shard_{k:02d}"] = {"unit": u, "task": unit_task(u), "items": len(items), "replies": len(preds),
                                        "predictions_sha256": st.sha256_file(sd / "predictions_seed42.jsonl")}
    flags = []
    if sft_rows:
        cdir = rd / "catalog_check"
        st.write_jsonl(cdir / "passing_sft_rows.jsonl", sft_rows)
        flags, _ = cc.check_file(cdir / "passing_sft_rows.jsonl", cc.load_catalog(Path(cfg["catalog_dir"])))
        st.write_jsonl(rd / f"flags_{run}.jsonl", flags)
    over = sorted(k for k, g in gemma.items() if g.get("total", 0) > int(cfg["max_gemma_tokens"]))
    if rd.exists():
        st.write_jsonl(rd / "over_length.jsonl", [{"id": i, "sample_idx": s, **gemma[(i, s)]} for i, s in over])
    sel = {"run": run, "kind": "teacher", "source": "teacher_hint", "hinted": True, "seed": seed,
           "shards": shard_info, "models": cfg["models"], "generation": cfg["generation"],
           "rewrite_max_tokens": hc["rewrite"]["max_tokens"], "max_gemma_tokens": cfg["max_gemma_tokens"],
           "hint_template": hc["hint_template"], "rewrite_template": hc["rewrite"]["template"],
           "hint_following_share_est": hint_follow,
           "rows": "only kept rows: call 1 passed (gold hint, or decoy hint answered with the gold), the rewrite "
                   "passes the decision 1 rule, keeps the answer, names neither the suggestion nor the draft, and "
                   "has no wrong catalog name. reasoning = the rewrite's derivation, completion = its final JSON; "
                   "the prompt is the original one (no hint). sample_idx 0, one row per item.",
           "flags_file": f"flags_{run}.jsonl", "flags_with_wrong_names": sum(1 for f in flags if f.get("n_wrong")),
           "over_length_file": "over_length.jsonl", "over_length_replies": len(over),
           "gemma_token_counts": str(tok_path) if tok_path.exists() else None, **st.provenance(cfg)}
    if rd.exists():
        st.write_text(rd / "selection.json", json.dumps(sel, indent=2))
    st.write_text(od / "hint_following.json", json.dumps(hint_follow, indent=1))
    report(cfg, prep, attempts, dstats, hint_follow, calls)


def report(cfg: dict, prep: dict, attempts: list[dict], dstats: dict, hint_follow: dict, calls: list[dict]) -> None:
    od = st.out_dir(cfg)
    spend: collections.Counter = collections.Counter()
    for r in calls:
        spend[r["task"]] += float(r.get("cost_usd") or 0)
    by = collections.defaultdict(list)
    for r in attempts:
        by[r["task"]].append(r)
    pct = lambda k, n: f"{k}/{n} ({100 * k / n:.0f}%)" if n else "-"  # noqa: E731
    lines = [f"# {cfg['run_name']}: hinted teacher run, status at {datetime.datetime.now():%Y-%m-%d %H:%M}", "",
             "Per task. Call 1: gold-hint rows answered / passing. Decoy control: decoy rows answered, adopted "
             "(the reply passes against the decoy; the estimated hint-following share), corrected to the gold. "
             "Rewrites of passing call-1 replies (both arms): kept, and drop reasons.", "",
             "| task | items | gold rows answered | gold passing | decoys answered | adopted | corrected | rewrites | kept | "
             "drop reasons | spend USD |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for t in cfg["hint"]["tasks"]:
        rs = by.get(t, [])
        if not rs:
            continue
        g = [r for r in rs if r["arm"] == "gold"]
        ga = sum(r["call1"] in ("passed", "failed") for r in g)
        gp = sum(r["call1"] == "passed" for r in g)
        rw = [r for r in rs if r["rewrite"] in ("kept", "dropped")]
        kp = sum(r["rewrite"] == "kept" for r in rs)
        dr = collections.Counter(x for r in rs for x in r["drop"])
        d = dstats.get(t, {})
        lines.append(f"| {t} | {len(rs)} | {ga} | {pct(gp, ga)} | {d.get('answered', 0)} | "
                     f"{pct(d.get('adopted', 0), d.get('answered', 0))} {d.get('ci95') or ''} | {d.get('corrected', 0)} | "
                     f"{len(rw)} | {pct(kp, len(rw))} | {dict(dr) or ''} | {spend[t]:.2f} |")
        tot.update(items=len(rs), ga=ga, gp=gp, da=d.get("answered", 0), dk=d.get("adopted", 0), rw=len(rw), kp=kp)
    lines.append(f"| all | {tot['items']} | {tot['ga']} | {pct(tot['gp'], tot['ga'])} | {tot['da']} | "
                 f"{pct(tot['dk'], tot['da'])} | | {tot['rw']} | {pct(tot['kp'], tot['rw'])} | | "
                 f"{sum(spend.values()):.2f} |")
    sp = hint_follow.get("small_tasks_pooled") or {}
    lines += ["", f"Small tasks pooled: {sp.get('adopted')} of {sp.get('decoys_answered')} decoys adopted "
              f"(95% {sp.get('ci95')}).",
              f"Run spend {st.provider_spent(cfg, 'mistral'):.4f} USD (cap {cfg['providers']['mistral']['cap_usd']}). "
              f"Call-1 statuses {dict(collections.Counter(r['call1'] for r in attempts))}; rewrite statuses "
              f"{dict(collections.Counter(r['rewrite'] for r in attempts if r['rewrite']))}."]
    st.write_text(od / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["prepare", "budget", "decoy-check", "rewrite-prepare", "finalize"])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--tasks", default="", help="decoy-check, rewrite-prepare: comma-separated tasks")
    p.add_argument("--name", default="", help="rewrite-prepare: batch th1_rw_<name>")
    p.add_argument("--from-batch", default="", help="rewrite-prepare: only the call-1 rows of this batch")
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    cfg = st.load_cfg(a.config)
    {"prepare": cmd_prepare, "budget": cmd_budget, "decoy-check": cmd_decoy_check,
     "rewrite-prepare": cmd_rewrite_prepare, "finalize": cmd_finalize}[a.command](a, cfg)


if __name__ == "__main__":
    main()
