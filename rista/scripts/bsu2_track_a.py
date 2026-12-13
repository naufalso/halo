"""Benchmark v2 track A (t01 to t03, CVE to ATT&CK, CTID method): build steps.

Run every step on a compute node (srun, prod partition) with PYTHONPATH=src.
Outputs go under --out (the track folder); no step overwrites an existing file.

Steps:
  select        KEV and NVD tier 3 candidate tables and keys-only candidate rows
  prefix        the static judge prompt prefix, frozen to a file with its sha256
  check-frozen  rebuild the frozen t01 to t03 test prompts with the item builder
  known-limits  known_limits.jsonl for the assembler (frozen t03 items with T1685 gold)
  draw          tier 3 subset (cap per CNA), KEV pilot sample, calibration samples
  requests      kit request rows for a list of CVEs
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from cybercti.data.config import GenContext, load_data_config
from cybercti.data.ctid_judge import (
    PROMPT_VERSION,
    PROMPT_VERSIONS,
    PROMPT_V3,
    FEWSHOT,
    examples_text,
    build_request,
    item_excerpt,
    method_ids,
    sha256_text,
    system_prefix,
    build_item,
    task_prompt,
)
from cybercti.benchlabel.review import anchor_ids, draw_anchors
from cybercti.data.nvd import load_ctid, load_nvd, load_technique_resolver
from cybercti.data.ctid_judge_eval import (
    calibration_agreement,
    call_stats,
    check_rules,
    cost_projection,
    cve_labels,
    label_minutes,
    is_content_refusal,
    latest_votes,
    majority_stats,
    review_rows,
    refusal_rows,
    rules_1_to_4,
    voter_calibration,
)
from cybercti.benchlabel.config import load_config
from cybercti.benchlabel.ledger import Ledger

ROOT = Path("$PROJECT_DIR/workspace/CyberCTI")
FROZEN = ROOT / "data/processed/stage3/2025-07-01/tasks"
AUDIT = ROOT / "outputs/benchmark_scaleup/audit"
CUTOFF = "2025-07-01"
SEED = 20261210
TIER3_TARGET = 300
TASKS = ("t01", "t02", "t03")


def log(*a: Any) -> None:
    print(*a, file=sys.stderr, flush=True)


def git_head() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def now_utc() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(text)
    log("wrote", path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    write_new(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_json(path: Path, obj: Any) -> None:
    write_new(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def make_ctx() -> GenContext:
    return GenContext.from_config(load_data_config(), cutoff_date=CUTOFF, raw_dir=ROOT / "data/raw")


def cve_key(c: str) -> tuple[int, int]:
    _, y, n = c.split("-", 2)
    return int(y), int(n)


def load_kev() -> dict[str, dict]:
    data = json.loads((ROOT / "data/raw/sources/cisa_kev/known_exploited_vulnerabilities.json").read_text())
    return {v["cveID"]: v for v in data["vulnerabilities"]}


def frozen_items(task: str, split: str = "test") -> list[dict]:
    return read_jsonl(FROZEN / f"{task}_{split}.jsonl")


def frozen_cves_all_splits() -> dict[str, set[str]]:
    out: dict[str, set[str]] = collections.defaultdict(set)
    for task in ("t01", "t02", "t03", "t04", "t05", "t06"):
        for split in ("train", "dev", "test"):
            for r in frozen_items(task, split):
                out[r["meta"]["source_id"]].add(f"{task}_{split}")
    return out


def candidate_rows(cve: str, source: str, date: str, notes: str) -> list[dict]:
    """Keys-only rows in the Phase 1 candidate format, one per task."""
    return [
        {
            "track": "A",
            "task": task,
            "source": source,
            "candidate_id": f"A2_{task}_{cve}",
            "date": date,
            "date_basis": "nvd_published",
            "subject": {"cve": [cve], "ghsa": [], "advisory": [], "attack_id": [], "capec": [], "names": [], "strings": []},
            "label_source": "ai_majority_pending_human",
            "in_frozen_split": "test",
            "notes": notes,
        }
        for task in TASKS
    ]


# --------------------------------------------------------------------------------------


def cmd_select(args: argparse.Namespace) -> None:
    out = args.out / "select"
    ctx = make_ctx()
    nvd = load_nvd(ctx).records
    ctid = load_ctid(ctx)
    kev = load_kev()
    frozen = frozen_cves_all_splits()
    join = [
        r
        for r in read_jsonl(AUDIT / "join_final/out/per_candidate.jsonl")
        if r.get("track") == "A" and r.get("task") == "t01"
    ]
    phase1 = {
        r["candidate_id"]: r
        for r in read_jsonl(AUDIT / "track_A/candidates.jsonl")
        if r["task"] == "t01"
    }
    counts: dict[str, Any] = collections.defaultdict(collections.Counter)
    drops: list[dict] = []
    kev_rows: list[dict] = []
    t3_rows: list[dict] = []
    for r in join:
        cve = r["candidate_id"].split("_", 2)[2]
        src = r["source"]
        if src not in ("cisa_kev", "nvd_well_documented"):
            continue
        counts[src]["phase1_rows"] += 1
        reason = None
        rec = nvd.get(cve)
        splits = frozen.get(cve, set())
        if not r["survivor_and_not_in_train_dev"]:
            reason = "phase1_join:" + ",".join(r.get("hit_sets") or []) + (
                ";frozen_train_dev" if r.get("key_hit_frozen_train_dev") else ""
            )
        elif rec is None:
            reason = "nvd_not_eligible"
        elif rec.published < CUTOFF:
            reason = "published_before_cutoff"
        elif cve in ctid.labels:
            reason = "ctid_mapped"
        elif any(not s.endswith("_test") for s in splits):
            reason = "in_frozen_train_or_dev"
        elif src == "nvd_well_documented" and cve in kev:
            reason = "in_kev"
        if reason:
            counts[src]["drop:" + reason.split(":")[0]] += 1
            drops.append({"cve": cve, "source": src, "reason": reason, "hits": r.get("hits")})
            continue
        counts[src]["kept"] += 1
        row = {
            "cve": cve,
            "published": rec.published,
            "month": rec.published[:7],
            "cna": rec.source_identifier,
            "nvd_status": rec.status,
            "frozen": sorted(splits),
            "phase1_notes": phase1.get(f"A_t01_{cve}", {}).get("notes", ""),
            "words": len(item_excerpt(rec.description).split()),
        }
        if src == "cisa_kev":
            k = kev[cve]
            row.update(
                vendor=k.get("vendorProject", ""),
                product=k.get("product", ""),
                kev_date_added=k.get("dateAdded", "")[:10],
            )
            kev_rows.append(row)
        else:
            t3_rows.append(row)
    kev_rows.sort(key=lambda x: cve_key(x["cve"]))
    t3_rows.sort(key=lambda x: cve_key(x["cve"]))
    write_jsonl(out / "kev_cves.jsonl", kev_rows)
    write_jsonl(out / "tier3_pool_cves.jsonl", t3_rows)
    write_jsonl(out / "select_drops.jsonl", drops)
    cand: list[dict] = []
    for x in kev_rows:
        cand += candidate_rows(x["cve"], "cisa_kev", x["published"], f"kev_added={x['kev_date_added']}; vendor={x['vendor']}")
    write_jsonl(out / "candidates_kev.jsonl", cand)
    cand = []
    for x in t3_rows:
        cand += candidate_rows(x["cve"], "nvd_tier3", x["published"], f"cna={x['cna']}")
    write_jsonl(out / "candidates_tier3_pool.jsonl", cand)
    summary = {
        "created_utc": now_utc(),
        "git": git_head(),
        "inputs": {
            "join": str(AUDIT / "join_final/out/per_candidate.jsonl"),
            "phase1_candidates": str(AUDIT / "track_A/candidates.jsonl"),
            "nvd_stats": {k: v for k, v in load_nvd(ctx).stats.items() if k != "feeds_sha256"},
            "kev_catalog": "data/raw/sources/cisa_kev/known_exploited_vulnerabilities.json",
            "ctid": ctid.info.get("mappings_explorer_file"),
        },
        "counts": {k: dict(v) for k, v in counts.items()},
        "kev_kept": len(kev_rows),
        "tier3_pool_kept": len(t3_rows),
        "tier3_pool_cna_top": collections.Counter(x["cna"] for x in t3_rows).most_common(15),
        "kev_vendor_top": collections.Counter(x["vendor"] for x in kev_rows).most_common(15),
        "kev_month": dict(sorted(collections.Counter(x["month"] for x in kev_rows).items())),
    }
    write_json(out / "select_summary.json", summary)
    log(json.dumps(summary["counts"]))


def v3_examples(out: Path) -> tuple[str, dict]:
    """The v3 worked examples from frozen TRAIN rows, after checking that no example CVE is a
    test or calibration CVE of any task, or a track A candidate."""
    cves = [x[0] for x in FEWSHOT]
    train: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for task in TASKS:
        for it in frozen_items(task, "train"):
            if it["meta"]["source_id"] in cves:
                train[it["meta"]["source_id"]][task] = it
    test = {it["meta"]["source_id"] for t in ("t01", "t02", "t03", "t04", "t05", "t06") for it in frozen_items(t, "test")}
    cands = {x["cve"] for x in read_jsonl(out / "select" / "kev_cves.jsonl")} | {
        x["cve"] for x in read_jsonl(out / "select" / "tier3_pool_cves.jsonl")
    }
    bad = [c for c in cves if c in test or c in cands or "t01" not in train[c] or "t02" not in train[c]]
    if bad:
        sys.exit(f"few-shot CVEs fail the checks: {bad}")
    rec = {c: {t: train[c][t]["id"] for t in train[c]} for c in cves}
    return examples_text(train), {"cves": cves, "train_items": rec, "checked": "not in any t01 to t06 test split, not a candidate"}


def cmd_prefix(args: argparse.Namespace) -> None:
    ctx = make_ctx()
    resolver = load_technique_resolver(ctx)
    examples, fewshot = None, None
    if args.prompt_version == PROMPT_V3:
        examples, fewshot = v3_examples(args.out)
    prefix = system_prefix(resolver, args.prompt_version, examples)
    d = args.out / "prompt"
    write_new(d / f"prefix_{args.prompt_version}.txt", prefix)
    info = {
        "prompt_version": args.prompt_version,
        "sha256": sha256_text(prefix),
        "chars": len(prefix),
        "approx_tokens_chars_div_4": len(prefix) // 4,
        "active_techniques_listed": sum(1 for t in resolver.names if resolver.status.get(t) == "active"),
        "method_ids": method_ids(),
        "fewshot": fewshot,
        "catalog": str(ctx.catalog_dir / "attack" / "enterprise-attack.json"),
        "created_utc": now_utc(),
        "git": git_head(),
    }
    write_json(d / f"prefix_{args.prompt_version}.json", info)


def frozen_description(item: dict) -> str:
    user = item["prompt"][1]["content"]
    line = next(x for x in user.split("\n") if x.startswith("Description: "))
    return line[len("Description: ") :]


def cmd_check_frozen(args: argparse.Namespace) -> None:
    """The builder must rebuild every frozen t01 to t03 test prompt byte for byte."""
    ctx = make_ctx()
    nvd = load_nvd(ctx).records
    names = load_technique_resolver(ctx).names
    res: dict[str, Any] = {}
    bad: list[dict] = []
    for task in TASKS:
        n_ok = n = 0
        for it in frozen_items(task):
            n += 1
            cve = it["meta"]["source_id"]
            rec = nvd[cve]
            primary = it["meta"]["extra"].get("primary_impact")
            msgs = task_prompt(task, cve, item_excerpt(rec.description), names, primary)
            got = [m.model_dump() for m in msgs]
            if got == it["prompt"]:
                n_ok += 1
            else:
                bad.append({"task": task, "id": it["id"]})
        res[task] = {"items": n, "prompt_equal": n_ok}
    res["mismatches"] = bad
    res["created_utc"] = now_utc()
    res["git"] = git_head()
    write_json(args.out / "checks" / f"frozen_prompt_rebuild_{args.tag}.json", res)
    log(json.dumps(res))
    if bad:
        sys.exit(1)


def cmd_known_limits(args: argparse.Namespace) -> None:
    rows = []
    for it in frozen_items("t03"):
        gold = json.loads(it["answer"])["technique"]
        if gold.split(".")[0] == "T1685":
            rows.append(
                {
                    "item_id": it["id"],
                    "task": "t03",
                    "known_limit": "t1685_in_midtraining",
                    "gold": gold,
                    "note": "Gold technique created after the cutoff; mid-training v1 and v2 carry T1685 through pre-cutoff relationships (user decision 8).",
                }
            )
    write_jsonl(args.out / "known_limits.jsonl", rows)
    log(len(rows), "known-limit rows")


# --------------------------------------------------------------------------------------


def gate_pass_set(path: Path | None) -> set[str] | None:
    """CVE IDs whose t01, t02 and t03 candidate rows all passed the subject gate."""
    if path is None:
        return None
    by_cve: dict[str, list[bool]] = collections.defaultdict(list)
    for r in read_jsonl(path):
        cid = r.get("candidate_id") or r.get("item_id")
        cve = cid.rsplit("_", 1)[-1]
        by_cve[cve].append(bool(r.get("pass")))
    return {c for c, v in by_cve.items() if v and all(v)}


def draw_tier3(pool: list[dict], ok: set[str] | None, seed: int, target: int) -> list[dict]:
    """Seeded order over the pool; greedy fill with no CNA above a third of the target."""
    cap = target // 3
    order = sorted(pool, key=lambda x: cve_key(x["cve"]))
    random.Random(seed).shuffle(order)
    taken: collections.Counter[str] = collections.Counter()
    out = []
    n_sel = 0
    for rank, x in enumerate(order):
        status = "reserve"
        if ok is not None and x["cve"] not in ok:
            status = "gate_drop"
        elif n_sel < target and taken[x["cna"]] < cap:
            status = "selected"
            taken[x["cna"]] += 1
            n_sel += 1
        elif taken[x["cna"]] >= cap:
            status = "cna_cap"
        out.append({"rank": rank, "cve": x["cve"], "cna": x["cna"], "status": status})
    return out


def draw_pilot(kev: list[dict], seed: int, n: int) -> list[dict]:
    """n KEV CVEs stratified by published month (largest remainder) and spread over vendors."""
    rng = random.Random(seed)
    by_month: dict[str, list[dict]] = collections.defaultdict(list)
    for x in sorted(kev, key=lambda x: cve_key(x["cve"])):
        by_month[x["month"]].append(x)
    total = len(kev)
    quota = {m: n * len(v) / total for m, v in by_month.items()}
    alloc = {m: int(q) for m, q in quota.items()}
    rest = n - sum(alloc.values())
    for m in sorted(quota, key=lambda m: (-(quota[m] - alloc[m]), m))[:rest]:
        alloc[m] += 1
    picked = []
    vendor_used: collections.Counter[str] = collections.Counter()
    for m in sorted(by_month):
        pool = list(by_month[m])
        rng.shuffle(pool)
        for _ in range(alloc[m]):
            # least-used vendor first (over the whole pilot), then the shuffled order
            best = min(range(len(pool)), key=lambda i: (vendor_used[pool[i]["vendor"]], i))
            x = pool.pop(best)
            vendor_used[x["vendor"]] += 1
            picked.append(x)
    return picked


def cmd_draw(args: argparse.Namespace) -> None:
    sel = args.out / "select"
    kev = read_jsonl(sel / "kev_cves.jsonl")
    pool = read_jsonl(sel / "tier3_pool_cves.jsonl")
    ok_kev = gate_pass_set(args.gate_kev)
    ok_t3 = gate_pass_set(args.gate_tier3)
    if ok_kev is None or ok_t3 is None:
        if not args.no_gate:
            sys.exit("give --gate-kev and --gate-tier3 (subject gate results), or --no-gate for a dry run")
    d = args.out / "draw" / args.tag
    kev_ok = [x for x in kev if ok_kev is None or x["cve"] in ok_kev]
    t3 = draw_tier3(pool, ok_t3, SEED, TIER3_TARGET)
    pilot = draw_pilot(kev_ok, SEED, args.pilot_n)
    pilot_set = {x["cve"] for x in pilot}
    cal_all = sorted({it["meta"]["source_id"] for it in frozen_items("t01")}, key=cve_key)
    rng = random.Random(SEED)
    cal_order = list(cal_all)
    rng.shuffle(cal_order)
    write_jsonl(d / "kev_gated.jsonl", kev_ok)
    write_jsonl(d / "kev_pilot.jsonl", pilot)
    write_jsonl(d / "kev_scale.jsonl", [x for x in kev_ok if x["cve"] not in pilot_set])
    write_jsonl(d / "tier3_order.jsonl", t3)
    write_jsonl(
        d / "calibration_order.jsonl",
        [{"rank": i, "cve": c, "set": "calibration_50" if i < 50 else "calibration_rest"} for i, c in enumerate(cal_order)],
    )
    sel3 = [x for x in t3 if x["status"] == "selected"]
    summary = {
        "created_utc": now_utc(),
        "git": git_head(),
        "seed": SEED,
        "gated": ok_kev is not None,
        "gate_kev": str(args.gate_kev),
        "gate_tier3": str(args.gate_tier3),
        "kev_total": len(kev),
        "kev_gated": len(kev_ok),
        "kev_gate_drops": sorted(x["cve"] for x in kev if x not in kev_ok),
        "pilot_n": len(pilot),
        "pilot_month": dict(sorted(collections.Counter(x["month"] for x in pilot).items())),
        "pilot_vendor": collections.Counter(x["vendor"] for x in pilot).most_common(),
        "tier3_pool": len(pool),
        "tier3_status": dict(collections.Counter(x["status"] for x in t3)),
        "tier3_selected_cna": collections.Counter(x["cna"] for x in sel3).most_common(),
        "tier3_cap_per_cna": TIER3_TARGET // 3,
        "calibration_frozen_t01_test_cves": len(cal_all),
    }
    write_json(d / "draw_summary.json", summary)
    log(json.dumps({k: summary[k] for k in ("kev_gated", "pilot_n", "tier3_status")}))


def cmd_requests(args: argparse.Namespace) -> None:
    """Kit request rows for the CVEs in --cves (a jsonl with a 'cve' field)."""
    prefix = (args.out / "prompt" / f"prefix_{args.prompt_version}.txt").read_text(encoding="utf-8")
    info = json.loads((args.out / "prompt" / f"prefix_{args.prompt_version}.json").read_text())
    if sha256_text(prefix) != info["sha256"]:
        sys.exit("prefix sha256 does not match its record")
    rows = read_jsonl(args.cves)
    if args.status:
        rows = [r for r in rows if r.get("status") == args.status]
    if args.set:
        rows = [r for r in rows if r.get("set") == args.set]
    if args.limit:
        rows = rows[: args.limit]
    reqs = []
    if args.subset == "calibration":
        frozen = {it["meta"]["source_id"]: it for it in frozen_items("t01")}
        for r in rows:
            cve = r["cve"]
            reqs.append(
                build_request(item_id=f"cal-{cve}", cve_id=cve, excerpt=frozen_description(frozen[cve]), prefix=prefix, subset="calibration_frozen_t01", prompt_version=args.prompt_version)
            )
    else:
        nvd = load_nvd(make_ctx()).records
        for r in rows:
            cve = r["cve"]
            reqs.append(
                build_request(item_id=f"v2p-A-{cve}", cve_id=cve, excerpt=item_excerpt(nvd[cve].description), prefix=prefix, subset=args.subset, prompt_version=args.prompt_version)
            )
    write_jsonl(args.out / "requests" / f"{args.name}.jsonl", reqs)
    log(len(reqs), "requests")


def ctid_gold_by_cve() -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = collections.defaultdict(dict)
    for task in TASKS:
        for it in frozen_items(task):
            gold = json.loads(it["answer"])["technique"]
            out[it["meta"]["source_id"]][task] = [gold, *it["meta"]["extra"].get("valid_techniques", [])]
    return out


def rename_subset(req: dict, subset: str | None) -> dict:
    """The request with its subset renamed (calibration requests keep theirs)."""
    if not subset or req["subset"].startswith("calibration"):
        return req
    return {**req, "subset": subset}


def cmd_labels(args: argparse.Namespace) -> None:
    """Per-CVE labels and review rows from the votes of the given requests."""
    reqs = [rename_subset(r, args.subset_as) for p in args.requests for r in read_jsonl(p)]
    rows = slot_filter([v for p in args.votes for v in read_jsonl(p)], args.slot_model)
    votes = latest_votes(rows, args.prompt_version)
    names = load_technique_resolver(make_ctx()).names
    anchors = anchor_ids(args.anchors_dir or args.out)
    labels, rrows, pending, incomplete = [], [], [], []
    for r in reqs:
        lab = cve_labels(r, votes.get(r["item_id"], {}))
        if lab is None:
            incomplete.append(r["item_id"])
            continue
        if args.expect_models and lab["models"] != args.expect_models:
            sys.exit(f"{r['item_id']}: models {lab['models']} are not {args.expect_models}")
        labels.append(lab)
        if r["subset"].startswith("calibration"):
            continue
        for row in review_rows(lab, r, votes[r["item_id"]], names, anchors):
            rrows.append(row)
            if row["majority_label"] is None:
                pending.append({"item_id": row["item_id"], "task": row["task"], "subset": row["subset"], "agreement": row["agreement"]})
    d = args.out / args.dir
    write_jsonl(d / "cve_labels.jsonl", labels)
    write_jsonl(d / "review_rows.jsonl", rrows)
    write_jsonl(d / "pending_no_majority.jsonl", pending)
    summary = {
        "created_utc": now_utc(),
        "git": git_head(),
        "requests": [str(p) for p in args.requests],
        "votes": [str(p) for p in args.votes],
        "slot_models": args.slot_model,
        "subset_as": args.subset_as,
        "cves": len(reqs),
        "complete": len(labels),
        "incomplete": incomplete,
        "by_subset": {
            s: majority_stats([lab for lab in labels if lab["subset"] == s])
            for s in sorted({lab["subset"] for lab in labels})
        },
        "review_rows": dict(collections.Counter(f"{r['subset']}:{r['task']}" for r in rrows)),
        "pending_no_majority": dict(collections.Counter(f"{r['subset']}:{r['task']}" for r in pending)),
    }
    write_json(d / "labels_summary.json", summary)
    log(json.dumps({k: summary[k] for k in ("cves", "complete", "review_rows", "pending_no_majority")}))


def cmd_draft_items(args: argparse.Namespace) -> None:
    """Draft items (gate pending) for every task majority that is a technique.

    Items without a majority (pending a person) and "none" majorities make no item; both
    are counted. t03 items exist only when rule (a) let t03 go (--t03-go).
    """
    ctx = make_ctx()
    names = load_technique_resolver(ctx).names
    reqs = {r["item_id"]: rename_subset(r, args.subset_as) for p in args.requests for r in read_jsonl(p)}
    card = json.loads(args.extra_file.read_text(encoding="utf-8")) if args.extra_file else {}
    kev = {x["cve"]: x for x in read_jsonl(args.out / "select" / "kev_cves.jsonl")}
    t3 = {x["cve"]: x for x in read_jsonl(args.out / "select" / "tier3_pool_cves.jsonl")}
    items, counts = [], collections.Counter()
    for lab in read_jsonl(args.labels):
        req = reqs.get(lab["item_id"])
        if req is None or req["subset"].startswith("calibration"):
            continue
        cve = lab["cve"]
        meta = kev.get(cve) or t3[cve]
        for task in TASKS:
            t = lab["tasks"][task]
            key = f"{req['subset']}:{task}"
            if task == "t03" and not args.t03_go:
                counts[key + ":t03_no_go"] += 1
                continue
            if t["agreement"] == "no_primary_majority":
                counts[key + ":no_primary_majority"] += 1
                continue
            if t["majority"] is None:
                counts[key + ":no_majority_pending_human"] += 1
                continue
            if t["majority"] == "none":
                counts[key + ":majority_none"] += 1
                continue
            extra = {**card, "votes": dict(zip(lab["voters"], t["labels"], strict=True))}
            if t["majority"].split(".")[0] == "T1685":
                extra["known_limit"] = "t1685_in_midtraining"
            it = build_item(
                task=task,
                cve_id=cve,
                excerpt=req["excerpt"],
                published=meta["published"],
                kev_date_added=meta.get("kev_date_added"),
                subset=req["subset"],
                gold=t["majority"],
                valid_techniques=t["valid_techniques"],
                primary=t["shown_primary"] or None,
                names=names,
                agreement=t["agreement"],
                drafting_models=lab["models"],
                gate={"subject": "pending", "text": "pending", "gate_version": None},
                cutoff_date=CUTOFF,
                seed=SEED,
                extra=extra,
                prompt_version=args.prompt_version,
            )
            items.append(json.loads(it.to_jsonl_line()))
            counts[key + ":item"] += 1
    d = args.out / args.dir
    write_jsonl(d / "draft_items.jsonl", items)
    write_json(d / "draft_items_summary.json", {"created_utc": now_utc(), "git": git_head(), "labels": str(args.labels), "t03_go": args.t03_go, "counts": dict(sorted(counts.items()))})
    log(json.dumps(dict(sorted(counts.items()))))


def cmd_anchors(args: argparse.Namespace) -> None:
    """Blind anchors through the kit (orchestrator decision, Dec 10): t01 and t02 once over
    every gated CVE of both subsets; t03 over the t03 draft items that exist after the votes."""
    cands = []
    if args.task in ("t01", "t02"):
        d = args.out / "draw" / args.draw
        for x in read_jsonl(d / "kev_gated.jsonl"):
            cands.append({"item_id": f"v2p-{args.task}_test_{x['cve']}", "task": args.task, "subset": "new_kev_ai"})
        for x in read_jsonl(d / "tier3_order.jsonl"):
            if x["status"] == "selected":
                cands.append({"item_id": f"v2p-{args.task}_test_{x['cve']}", "task": args.task, "subset": "new_nvd_tier3_ai"})
    else:
        for p in args.items:
            for it in read_jsonl(p):
                if it["task"] == "t03":
                    cands.append({"item_id": it["id"], "task": "t03", "subset": it["meta"]["extra"]["subset"]})
    res = draw_anchors(cands, args.out)
    log(json.dumps({args.task: res["tasks"].get(args.task, {}).get("n")}))


def parse_caps(vals: list[str]) -> dict[str, float]:
    return {k: float(v) for k, v in (x.split("=", 1) for x in vals)}


def slot_filter(rows: list[dict], slot_models: list[str] | None) -> list[dict]:
    """Keep only the rows of the named model in a slot (for example V2=gpt-6.1-terra), so one
    model fills each slot for every item (orchestrator decision, Dec 10)."""
    want = dict(x.split("=", 1) for x in (slot_models or []))
    return [r for r in rows if r.get("voter") not in want or r.get("model_id") == want[r["voter"]]]


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Pilot verdict per rule of pilot_rules.md."""
    kev_reqs = read_jsonl(args.kev_requests)
    cal_reqs = read_jsonl(args.cal_requests)
    ids = {r["item_id"] for r in kev_reqs + cal_reqs}
    every_row = [r for p in args.votes for r in read_jsonl(p) if r.get("item_id") in ids and r.get("prompt_version") == args.prompt_version]
    all_rows = slot_filter(every_row, args.slot_model)
    votes = latest_votes(all_rows, args.prompt_version)
    errs = [
        e
        for p in args.votes
        if (p.parent / "call_errors.jsonl").exists()
        for e in read_jsonl(p.parent / "call_errors.jsonl")
        if e.get("item_id") in ids
    ]
    labs_kev = [x for r in kev_reqs if (x := cve_labels(r, votes.get(r["item_id"], {})))]
    labs_cal = [x for r in cal_reqs if (x := cve_labels(r, votes.get(r["item_id"], {})))]
    if len(labs_kev) != len(kev_reqs) or len(labs_cal) != len(cal_reqs):
        sys.exit(f"incomplete: kev {len(labs_kev)}/{len(kev_reqs)}, calibration {len(labs_cal)}/{len(cal_reqs)}")
    rows = [v for r in kev_reqs + cal_reqs for v in votes[r["item_id"]].values()]
    calls = call_stats(rows, slot_filter(errs, args.slot_model), refusal_rows(all_rows, args.prompt_version))
    # every route, the Meta record before its exit included (not used for labels)
    routes = collections.Counter(
        (r.get("voter"), r.get("model_id"), "refused" if r.get("refused") else ("vote" if r.get("parse_ok") is not None else "?"))
        for r in every_row
    )
    routes.update((e.get("voter"), e.get("model_id"), "refused_logged_as_error") for e in errs if is_content_refusal(e))
    kev_major = majority_stats(labs_kev)
    cal_major = majority_stats(labs_cal)
    calib = calibration_agreement(labs_cal, ctid_gold_by_cve())
    # Spend per provider over every paid row (votes, refusals, substitutes, failed calls),
    # and the projection unit is one pilot CVE (so refusal and substitute overhead is in it).
    prov_of_model = {r.get("model_id"): r.get("provider") for r in every_row}
    per_prov: dict[str, dict[str, float]] = collections.defaultdict(lambda: {"spent": 0.0, "calls": len(ids)})
    # spend over every row, Meta rows from before its exit included; cost per CVE only from
    # the rows of the voters that go on
    for v in every_row:
        per_prov[str(v.get("provider"))]["spent"] += float(v.get("cost_usd") or 0)
    going: dict[str, float] = collections.defaultdict(float)
    for v in all_rows:
        going[str(v.get("provider"))] += float(v.get("cost_usd") or 0)
    for prov, s in per_prov.items():
        s["per_call"] = going.get(prov, 0.0) / len(ids)
    for e in errs:
        if e.get("outcome") != "refused":
            per_prov[str(prov_of_model.get(e.get("model_id")))]["spent"] += float(e.get("cost_usd") or 0)
    if args.ledger_spend:
        # all track A spend so far (v1 pilot, Meta refusal reservations, V2 candidates), not
        # only the rows passed (pilot_rules_v3.md rule 7)
        for prov, usd in ledger_track_spend("A").items():
            if prov in per_prov or usd:
                per_prov[prov]["spent"] = usd
                per_prov[prov].setdefault("per_call", 0.0)  # no voter of this provider goes on
    caps = parse_caps(args.subcap)
    proj = cost_projection(dict(per_prov), args.remaining_kev, args.remaining_tier3, caps)
    verdict = check_rules(calls=calls, kev_major=kev_major, calib=calib, n_calibration=len(cal_reqs), cost_projection=proj)
    # Orchestrator decision (Dec 10): content refusals are not API errors; stop and ask when
    # refusals pass about 30% of V2 calls or substitutes are refused for more than 5% of items.
    v2 = calls["per_voter"].get("V2", {})
    primary_v2 = "muse-spark-1.3"
    sub_refused = {e["item_id"] for e in refusal_rows(all_rows, args.prompt_version) if e.get("voter") == "V2" and e.get("model_id") != primary_v2}
    orch = {
        "v2_content_refusal_rate": v2.get("content_refusal_rate"),
        "v2_max": 0.30,
        "items_with_substitute_refused": len(sub_refused),
        "items_with_substitute_refused_share": round(len(sub_refused) / len(ids), 4) if ids else None,
        "substitute_max": 0.05,
    }
    orch["pass"] = (orch["v2_content_refusal_rate"] or 0) <= 0.30 and (orch["items_with_substitute_refused_share"] or 0) <= 0.05
    verdict["orchestrator_refusal_rule"] = orch
    verdict["pass"] = verdict["pass"] and orch["pass"]
    res = {
        "created_utc": now_utc(),
        "git": git_head(),
        "pilot_rules": str(args.out / args.rules),
        "calls": calls,
        "slot_models": args.slot_model,
        "rows_by_route": {f"{v}|{m}|{k}": n for (v, m, k), n in sorted(routes.items(), key=str)},
        "kev_pilot_majority": kev_major,
        "calibration_majority": cal_major,
        "calibration_agreement_with_ctid": calib,
        "label_minutes_estimate": label_minutes(kev_major),
        "verdict": verdict,
    }
    write_json(args.out / args.dir / "pilot_evaluation.json", res)
    log(json.dumps(verdict, indent=1))


def ledger_track_spend(track: str = "A") -> dict[str, float]:
    """Settled plus open track spend per provider, from the kit ledger (read only)."""
    cfg = load_config()
    out = {}
    for prov in cfg["providers"]:
        st = Ledger.from_config(cfg, prov).status()["tracks"].get(track)
        if st:
            out[prov] = round(st["settled"] + st["open"], 6)
    return out


def final_rows_by_model(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """model_id -> item_id -> its last vote row, or its last refusal row when it has no vote."""
    out: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for r in rows:
        cur = out[r.get("model_id")].get(r["item_id"])
        if r.get("refused") and cur is not None and not cur.get("refused"):
            continue
        out[r.get("model_id")][r["item_id"]] = r
    return out


def cmd_select_v2(args: argparse.Namespace) -> None:
    """V2 selection of pilot_rules_v3.md: per-voter calibration on the tuning and held-out
    sets, rules 1 to 4 per candidate, and the chosen V2."""
    sets = {"kev_pilot": read_jsonl(args.kev_requests), "tuning": read_jsonl(args.tuning_requests), "heldout": read_jsonl(args.heldout_requests)}
    ids = {r["item_id"] for reqs in sets.values() for r in reqs}
    rows = [r for p in args.votes for r in read_jsonl(p) if r.get("item_id") in ids and r.get("prompt_version") == args.prompt_version]
    errs = [
        e
        for p in args.votes
        if (p.parent / "call_errors.jsonl").exists()
        for e in read_jsonl(p.parent / "call_errors.jsonl")
        if e.get("item_id") in ids
    ]
    final = final_rows_by_model(rows)
    gold = ctid_gold_by_cve()
    voters = {}
    for model, by_item in sorted(final.items(), key=lambda kv: str(kv[0])):
        mrows = list(by_item.values())
        stats = call_stats(
            mrows,
            [e for e in errs if e.get("model_id") == model],
            [r for r in rows if r.get("model_id") == model and r.get("refused")],
        )["all"]
        cal = {}
        for name in ("tuning", "heldout"):
            answers = {}
            for req in sets[name]:
                v = by_item.get(req["item_id"])
                answers[req["cve_id"]] = v.get("answer") if v and not v.get("refused") and v.get("parse_ok") else None
            cal[name] = voter_calibration(answers, gold)
        voters[model] = {
            "slot": sorted({r.get("voter") for r in mrows}),
            "votes_of_168": sum(1 for r in mrows if not r.get("refused")),
            "calls": stats,
            "rules_1_to_4": rules_1_to_4(stats),
            "calibration": cal,
        }
    cand = []
    for m in args.candidates:
        v = voters.get(m)
        if v is None:
            cand.append({"model": m, "qualifies": False, "why": "no votes"})
            continue
        share = v["calibration"]["heldout"]["t01"]["in_ctid_set_share"] or 0
        ok = share >= 0.40 and v["rules_1_to_4"]["pass"] and v["votes_of_168"] == len(ids)
        cand.append({"model": m, "heldout_t01_share": share, "cost_per_vote": v["calls"]["cost_per_vote"], "qualifies": ok})
    q = [c for c in cand if c["qualifies"]]
    chosen = max(q, key=lambda c: (c["heldout_t01_share"], -(c["cost_per_vote"] or 0)))["model"] if q else args.fallback
    res = {
        "created_utc": now_utc(),
        "git": git_head(),
        "pilot_rules": str(args.out / "pilot_rules_v3.md"),
        "prompt_version": args.prompt_version,
        "rule": "V2 is the qualifying candidate (held-out t01 own calibration >= 40%, rules 1 to 4, all votes) with the higher held-out t01; tie: lower cost per vote; none: the fallback",
        "candidates": cand,
        "fallback": args.fallback,
        "chosen_v2": chosen,
        "voters": voters,
    }
    write_json(args.out / args.dir / "v2_selection.json", res)
    log(json.dumps({"candidates": cand, "chosen_v2": chosen}, indent=1))


# --------------------------------------------------------------------------------------
# Subset new_kev_ai_human_verified (user decision Dec 10 19:20, rules_hv.md)
# --------------------------------------------------------------------------------------


def month_stratified_order(rows: list[dict], seed: int) -> list[dict]:
    """Seeded order in which every prefix is close to proportional by NVD published month:
    within a month the CVEs are shuffled; the i-th of n in month m gets key (i + 0.5) / n."""
    by_month: dict[str, list[dict]] = collections.defaultdict(list)
    for x in sorted(rows, key=lambda x: cve_key(x["cve"])):
        by_month[x["month"]].append(x)
    keyed = []
    for m in sorted(by_month):
        lst = by_month[m]
        random.Random(f"{seed}:order:{m}").shuffle(lst)
        for i, x in enumerate(lst):
            keyed.append(((i + 0.5) / len(lst), random.Random(f"{seed}:tie:{x['cve']}").random(), x))
    return [x for *_, x in sorted(keyed, key=lambda k: (k[0], k[1]))]


def cmd_hv_order(args: argparse.Namespace) -> None:
    """Labelling order: the 50 KEV pilot CVEs first (their v3b votes are reused), then the other
    subject-gated KEV CVEs in a seeded month-stratified order."""
    ok = gate_pass_set(args.gate)
    kev = [x for x in read_jsonl(args.out / "select" / "kev_cves.jsonl") if x["cve"] in ok]
    pilot = [x["cve"] for x in read_jsonl(args.pilot)]
    if any(c not in ok for c in pilot):
        sys.exit("a pilot CVE fails the subject gate")
    rest = month_stratified_order([x for x in kev if x["cve"] not in set(pilot)], SEED)
    byc = {x["cve"]: x for x in kev}
    rows = [{**byc[c], "rank": i, "status": "pilot"} for i, c in enumerate(pilot)]
    rows += [{**x, "rank": len(pilot) + i, "status": "rest"} for i, x in enumerate(rest)]
    d = args.out / "draw" / args.tag
    write_jsonl(d / "kev_order.jsonl", rows)
    write_json(d / "order_summary.json", {"created_utc": now_utc(), "git": git_head(), "seed": SEED, "gate": str(args.gate),
                                         "kev_gated": len(kev), "pilot": len(pilot), "rest": len(rest),
                                         "rest_first_100_by_month": dict(sorted(collections.Counter(x["month"] for x in rest[:100]).items())),
                                         "rest_by_month": dict(sorted(collections.Counter(x["month"] for x in rest).items()))})
    log(len(rows), "in order")


def frozen_test_ids() -> set[str]:
    return {it["id"] for t in TASKS for it in frozen_items(t)}


def cmd_finalize_items(args: argparse.Namespace) -> None:
    """Draft items plus the full gate result: passing items get the gate record (and any
    text_overlap_minor) and go through the kit writer; failing items are dropped with reasons."""
    from cybercti.benchlabel.items import write_provisional

    gate = {r["item_id"]: r for r in read_jsonl(args.gate_result)}
    keep, drops = [], []
    for it in read_jsonl(args.drafts):
        g = gate.get(it["id"])
        if g is None:
            sys.exit(f"{it['id']}: no gate row")
        if not g.get("pass"):
            drops.append({"item_id": it["id"], "task": it["task"], "reasons": [r for r in g.get("reasons", []) if r.get("counted")]})
            continue
        ex = it["meta"]["extra"]
        ex["gate"] = {"subject": "pass", "text": "pass", "gate_version": g.get("gate_version")}
        if g.get("text_overlap_minor"):
            ex["text_overlap_minor"] = g["text_overlap_minor"]
        keep.append(it)
    subsets = {it["meta"]["extra"]["subset"] for it in keep}
    if args.subset and subsets - {args.subset}:
        sys.exit(f"items carry subsets {subsets}")
    path = args.out / args.dir / "items.jsonl"
    n = write_provisional(keep, path, frozen_test_ids())
    write_jsonl(args.out / args.dir / "gate_drops.jsonl", drops)
    summary = {"created_utc": now_utc(), "git": git_head(), "drafts": str(args.drafts), "gate_result": str(args.gate_result),
               "written": n, "by_task": dict(sorted(collections.Counter(it["task"] for it in keep).items())),
               "agreement_by_task": {t: dict(collections.Counter(it["meta"]["extra"]["agreement"] for it in keep if it["task"] == t)) for t in TASKS},
               "known_limit": sum(1 for it in keep if it["meta"]["extra"].get("known_limit")),
               "gate_drops_by_task": dict(collections.Counter(d["task"] for d in drops)),
               "text_overlap_minor": sum(1 for it in keep if it["meta"]["extra"].get("text_overlap_minor"))}
    write_json(args.out / args.dir / "items_summary.json", summary)
    log(json.dumps(summary))


def cmd_hv_anchors(args: argparse.Namespace) -> None:
    """Anchors over the subset's items, drawn once with the kit (fixed seed) in their own folder:
    about 30 for t01 and t02; for t03 a third of its items, at least 3 and at most 10."""
    items = read_jsonl(args.items)
    cands = {t: [{"item_id": it["id"], "task": t, "subset": it["meta"]["extra"]["subset"]} for it in items if it["task"] == t] for t in TASKS}
    n3 = min(10, max(3, round(len(cands["t03"]) / 3)))
    res1 = draw_anchors(cands["t01"] + cands["t02"], args.anchors_dir, n_per_task=30)
    res2 = draw_anchors(cands["t03"], args.anchors_dir, n_per_task=n3) if cands["t03"] else {"added": []}
    added = res1["added"] + res2["added"]
    if sorted(added) != sorted(t for t in TASKS if cands[t]):
        sys.exit(f"anchors: added {added}; a task was drawn before")
    log(json.dumps({t: (res2 if t == "t03" else res1)["tasks"][t]["n"] for t in added}))


def cmd_hv_review(args: argparse.Namespace) -> None:
    """Review rows of the subset for the sheet: rows whose item passed the full gate, plus
    rows without a majority (a person decides); anchor flags from the subset's anchors."""
    items = {it["id"]: it for it in read_jsonl(args.items)}
    anchors = anchor_ids(args.anchors_dir)
    rows, skipped = [], collections.Counter()
    for r in read_jsonl(args.review_rows):
        if r["item_id"] in items or r["majority_label"] is None:
            r = {**r, "anchor": r["item_id"] in anchors}
            if args.subset and r["subset"] != args.subset:
                sys.exit(f"{r['item_id']}: subset {r['subset']}")
            rows.append(r)
        else:
            skipped[f"{r['task']}:gate_drop"] += 1
    missing = set(items) - {r["item_id"] for r in rows}
    if missing:
        sys.exit(f"items without a review row: {sorted(missing)[:5]}")
    from cybercti.benchlabel.sheets import export_review

    write_jsonl(args.out / "review" / f"{args.build}_rows" / "review_rows.jsonl", rows)
    res = export_review(rows, args.out, args.build, "A")
    res["rows_by_task"] = dict(collections.Counter(f"{r['task']}:{'anchor' if r['anchor'] else ('no_majority' if r['majority_label'] is None else 'item')}" for r in rows))
    res["skipped"] = dict(skipped)
    write_json(args.out / "review" / f"{args.build}_rows" / "export_summary.json", res)
    log(json.dumps(res, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="track folder")
    ap.add_argument("--prompt-version", default=PROMPT_VERSION, choices=PROMPT_VERSIONS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("select")
    sub.add_parser("prefix")
    p = sub.add_parser("check-frozen")
    p.add_argument("--tag", default="run1")
    sub.add_parser("known-limits")
    p = sub.add_parser("draw")
    p.add_argument("--tag", required=True)
    p.add_argument("--gate-kev", type=Path)
    p.add_argument("--gate-tier3", type=Path)
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--pilot-n", type=int, default=50)
    p = sub.add_parser("requests")
    p.add_argument("--cves", type=Path, required=True)
    p.add_argument("--subset", required=True, choices=["new_kev_ai", "new_nvd_tier3_ai", "new_kev_ai_human_verified", "calibration"])
    p.add_argument("--name", required=True)
    p.add_argument("--status", help="keep rows with this status (tier3_order: selected)")
    p.add_argument("--set", help="keep rows with this set (calibration_order)")
    p.add_argument("--limit", type=int)
    p = sub.add_parser("labels")
    p.add_argument("--requests", type=Path, nargs="+", required=True)
    p.add_argument("--votes", type=Path, nargs="+", required=True)
    p.add_argument("--slot-model", nargs="*", help="slot=model_id; other models in that slot are dropped")
    p.add_argument("--subset-as", help="subset name for every non-calibration request")
    p.add_argument("--expect-models", nargs="*", help="model IDs in voter order that every label must have")
    p.add_argument("--anchors-dir", type=Path, help="folder whose anchors.json flags anchor rows (default --out)")
    p.add_argument("--dir", required=True, help="output subfolder, for example labels/pilot")
    p = sub.add_parser("anchors")
    p.add_argument("--task", required=True, choices=["t01", "t02", "t03"])
    p.add_argument("--draw", default="gated_v1")
    p.add_argument("--items", type=Path, nargs="*", default=[])
    p = sub.add_parser("draft-items")
    p.add_argument("--requests", type=Path, nargs="+", required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--t03-go", action="store_true")
    p.add_argument("--subset-as", help="subset name for every non-calibration request")
    p.add_argument("--extra-file", type=Path, help="JSON object merged into every item's meta.extra (the item card)")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--kev-requests", type=Path, required=True)
    p.add_argument("--cal-requests", type=Path, required=True)
    p.add_argument("--votes", type=Path, nargs="+", required=True, help="votes.jsonl files; call_errors.jsonl next to each is read")
    p.add_argument("--remaining-kev", type=int, required=True)
    p.add_argument("--remaining-tier3", type=int, required=True)
    p.add_argument("--subcap", nargs="+", required=True, help="provider=USD, for example openai=62")
    p.add_argument("--slot-model", nargs="*", help="slot=model_id, for example V2=gpt-6.1-terra")
    p.add_argument("--ledger-spend", action="store_true", help="settled spend per provider from the ledger (track A)")
    p.add_argument("--rules", default="pilot_rules.md")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("hv-order")
    p.add_argument("--gate", type=Path, required=True, help="subject gate_result.jsonl")
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--tag", required=True)
    p = sub.add_parser("finalize-items")
    p.add_argument("--drafts", type=Path, required=True)
    p.add_argument("--gate-result", type=Path, required=True)
    p.add_argument("--subset")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("hv-anchors")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--anchors-dir", type=Path, required=True)
    p = sub.add_parser("hv-review")
    p.add_argument("--review-rows", type=Path, required=True)
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--anchors-dir", type=Path, required=True)
    p.add_argument("--subset")
    p.add_argument("--build", required=True)
    p = sub.add_parser("select-v2")
    p.add_argument("--kev-requests", type=Path, required=True)
    p.add_argument("--tuning-requests", type=Path, required=True)
    p.add_argument("--heldout-requests", type=Path, required=True)
    p.add_argument("--votes", type=Path, nargs="+", required=True)
    p.add_argument("--candidates", nargs="+", required=True, help="model IDs")
    p.add_argument("--fallback", required=True)
    p.add_argument("--dir", required=True)
    args = ap.parse_args()
    {
        "select": cmd_select,
        "prefix": cmd_prefix,
        "check-frozen": cmd_check_frozen,
        "known-limits": cmd_known_limits,
        "draw": cmd_draw,
        "requests": cmd_requests,
        "labels": cmd_labels,
        "evaluate": cmd_evaluate,
        "select-v2": cmd_select_v2,
        "hv-order": cmd_hv_order,
        "finalize-items": cmd_finalize_items,
        "hv-anchors": cmd_hv_anchors,
        "hv-review": cmd_hv_review,
        "draft-items": cmd_draft_items,
        "anchors": cmd_anchors,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
