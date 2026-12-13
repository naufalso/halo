"""Track E (benchmark scale-up Phase 2 and 3): t07 growth from KQL hunting queries.

Run only through Slurm (``prod``). Steps, each writing a new folder:

    build    items from the Phase 1 candidates, with licence records and copy checks
    pool     keep the rows that pass both gates; draw anchors and the pilot; write requests
    votes    three-voter tag check through the kit (paid; ledger track E)
    analyze  rates, agreement, cost and the pilot verdict against pilot_rules.md
    items    provisional test items (yes majority) and held items (the rest), review rows
    export   review sheets through the kit
    apply    human decisions applied to the items
    assemble t07 provisional build (frozen test plus new items)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cybercti.benchlabel.items import BENCHMARK_VERSION, write_provisional
from cybercti.benchlabel.majority import agreement_shares, majorities, slot_rows
from cybercti.benchlabel.votes import read_jsonl
from cybercti.catalogs.attack import AttackCatalog
from cybercti.data import t07_hunting as th
from cybercti.data.detections import (
    all_technique_ids,
    load_revoked_technique_info,
    precompute_sentinel_dates,
)
from cybercti.schema import Item

CUTOFF = "2025-07-01"
SEED = 20261210
PILOT_N = 50
V3_MAX_TOKENS = 32768
ROOT = Path("$PROJECT_DIR/workspace/CyberCTI")
CATALOGS = ROOT / "data/raw/catalogs"
AZ = ROOT / "data/raw/sources/azure_sentinel/repo"
AZ_PIN = "8edae659b20d978cfe90f4d059b78766f910db89"
AUDIT = ROOT / "outputs/benchmark_scaleup/audit/track_E"
REPOS = AUDIT / "fetched_20261210/repos"
AZ_FILES = AUDIT / "fetched_20261210/azure_hunting_files"
FROZEN = ROOT / "data/processed/stage3/2025-07-01/tasks"
PHASE2 = ROOT / "outputs/benchmark_scaleup/phase2"
LEDGER = PHASE2 / "ledger"
BLOCKLIST = PHASE2 / "blocklist/post_cutoff_technique_rows.summary.json"
SUB_CAPS = {"openai": 14.0, "meta": 14.0, "baseten": 6.0}
REPORTING_RE = re.compile(r"\b(trend|top|summary|volume|total|count|report)s?\b", re.IGNORECASE)

# source key -> (clone folder, licence SPDX, marker that must be in the licence file)
OTHER_SOURCES = {
    "a2awais": ("a2awais__Threat-Hunting", "MIT", "Permission is hereby granted"),
    "ridgelinecyberdefence": (
        "ridgelinecyberdefence__Enterprise-Detection-Engineering", "Apache-2.0", "Apache License"),
    "NVISOsecurity": (
        "NVISOsecurity__Detection-and-Hunting-Queries", "MIT", "Permission is hereby granted"),
    "alexverboon": (
        "alexverboon__Hunting-Queries-Detection-Rules", "MIT", "Permission is hereby granted"),
    "azurebeard": ("azurebeard__kql-library", "MIT", "Permission is hereby granted"),
    "Aamir-Muhammad": ("Aamir-Muhammad__KQL-Queries", "MIT", "Permission is hereby granted"),
    "Bert-JanP": (
        "Bert-JanP__Hunting-Queries-Detection-Rules", "BSD-3-Clause",
        "Redistribution and use in source and binary forms"),
}
# Cloned KQL repositories whose pre-cutoff files are checked for copies.
COPY_REPOS = [folder for folder, _, _ in OTHER_SOURCES.values()] + [
    "FalconForceTeam__FalconFriday", "Cyb3r-Monk__Threat-Hunting-and-Detection",
    "SlimKQL__Hunting-Queries-Detection-Rules", "cyb3rmik3__KQL-threat-hunting-queries",
    "reprise99__Sentinel-Queries", "francoisfried__Defender-Advanced-Hunting-Queries",
    "samikroy__ms-defender-scout", "lorisAmbrozzo__KQL-Queries",
    "gh-andrem__DefenderXDR-AdvancedHunting-KQL", "lawndoc__AdvancedHuntingQueries",
]
GIT_ENV = {**os.environ, "GIT_ALLOW_PROTOCOL": "none", "GIT_NO_LAZY_FETCH": "1"}


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "gc.auto=0", "-c", "core.quotePath=false", "-C", str(repo), *args],
        text=True, errors="replace", env=GIT_ENV,
    )


def git_commit() -> str:
    head = git(REPO, "rev-parse", "HEAD").strip()
    dirty = git(REPO, "status", "--porcelain", "--", "src", "scripts").strip()
    return head + ("+dirty" if dirty else "")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path: Path, rows) -> int:
    rows = list(rows)
    with open(path, "x", encoding="utf-8") as fh:
        fh.writelines((r.to_jsonl_line() if isinstance(r, Item) else json.dumps(r, ensure_ascii=False)) + "\n"
                      for r in rows)
    return len(rows)


def write_json(path: Path, obj) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)


def new_dir(path: str) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=False)
    return out


def load_catalog():
    attack = AttackCatalog.from_stix_file(CATALOGS / "attack/enterprise-attack.json")
    revoked, inactive = load_revoked_technique_info(CATALOGS)
    return attack, revoked, inactive


def items_of(path: str | Path) -> list[Item]:
    return [Item.model_validate(r) for r in read_jsonl(Path(path))]


# ------------------------------------------------------------------ build


def first_dates(repo: Path) -> dict[str, str]:
    """Current path -> oldest of: path or exact-rename history, same blob (as Phase 1)."""
    out = git(repo, "log", "--reverse", "--format=COMMIT %as", "--raw", "--no-abbrev", "-M100%")
    path_date, blob_date, date = {}, {}, None
    for line in out.splitlines():
        if line.startswith("COMMIT "):
            date = line[7:].strip()
        elif line.startswith(":"):
            fields = line.split("\t")
            meta = fields[0].split()
            blob, status, path = meta[3], meta[4], fields[-1]
            if status == "D":
                continue
            prior = path_date.get(fields[1], date) if status[0] == "R" else date
            path_date[path] = min(prior, path_date.get(path, prior))
            if blob != "0" * 40:
                blob_date[blob] = min(date, blob_date.get(blob, date))
    dates = {}
    for line in git(repo, "ls-tree", "-r", "HEAD").splitlines():
        meta, path = line.split("\t", 1)
        found = [d for d in (path_date.get(path), blob_date.get(meta.split()[2])) if d]
        if found:
            dates[path] = min(found)
    return dates


def pre_cutoff_index(pre_hunting: str | None) -> tuple[th.TwinIndex, dict, dict[str, str]]:
    """Queries that existed before the cutoff, and the rule IDs of the Sentinel ones."""
    ids: dict[str, str] = {}
    index, counts = th.TwinIndex(), Counter()
    for path, date in precompute_sentinel_dates(AZ).items():
        f = AZ / path
        if date < CUTOFF and f.is_file() and (ex := th.extract_azure(f.read_text(errors="replace"))):
            index.add(f"azure_analytic:{path}", ex.query)
            ids.setdefault(ex.rule_id, f"azure_analytic:{path}")
            counts["azure_analytic_rules"] += 1
    for folder in COPY_REPOS:
        repo = REPOS / folder
        for path, date in first_dates(repo).items():
            f = repo / path
            if date >= CUTOFF or f.is_symlink() or not f.is_file():
                continue
            if f.suffix.lower() == ".md":
                queries = th.kql_blocks(f.read_text(errors="replace"))
            elif f.suffix.lower() in (".kql", ".kusto", ".csl"):
                queries = [f.read_text(errors="replace")]
            else:
                continue
            for q in queries:
                index.add(f"{folder}:{path}", q)
                counts["other_repo_queries"] += 1
    if pre_hunting:
        for f in sorted(Path(pre_hunting).rglob("*.y*ml")):
            if ex := th.extract_azure(f.read_text(errors="replace")):
                index.add(f"azure_hunting_pre:{f.relative_to(pre_hunting)}", ex.query)
                ids.setdefault(ex.rule_id, f"azure_hunting_pre:{f.relative_to(pre_hunting)}")
                counts["azure_hunting_pre_cutoff"] += 1
    ids.pop("", None)
    return index, dict(counts), ids


def frozen_index() -> tuple[th.TwinIndex, set[str]]:
    index, ids = th.TwinIndex(), set()
    for split in ("train", "dev", "test"):
        for item in items_of(FROZEN / f"t07_{split}.jsonl"):
            ids.add(item.meta.source_id.lower())
            index.add(item.id, th.query_of(item) if "```kql" in item.prompt[-1].content else "")
    return index, ids


def source_records() -> list[dict]:
    recs = [{
        "source": th.AZURE_SOURCE, "repo": "https://github.com/Azure/Azure-Sentinel", "commit": AZ_PIN,
        "license": "MIT", "license_file": str(AZ / "LICENSE"), "license_sha256": sha256(AZ / "LICENSE"),
    }]
    if "Permission is hereby granted" not in (AZ / "LICENSE").read_text(errors="replace"):
        raise SystemExit("Azure-Sentinel LICENSE does not read as MIT")
    for key, (folder, spdx, marker) in OTHER_SOURCES.items():
        repo = REPOS / folder
        lic = next(p for p in sorted(repo.iterdir()) if p.name.lower().startswith("licen"))
        text = lic.read_text(errors="replace")
        if marker not in text or "GNU GENERAL PUBLIC" in text:
            raise SystemExit(f"{lic}: does not read as {spdx}")
        recs.append({
            "source": key, "repo": "https://github.com/" + folder.replace("__", "/"),
            "commit": git(repo, "rev-parse", "HEAD").strip(), "license": spdx,
            "license_file": str(lic), "license_sha256": sha256(lic),
        })
    return recs


def _copy_drops(drops: list[dict]) -> dict:
    """Drops by the pre-cutoff rules, by pool and by similarity band."""
    out: Counter = Counter()
    for d in drops:
        if d["reason"] == "same_id_as_pre_cutoff_query":
            out[f"same_id|{d['detail'].split(':')[0]}"] += 1
        elif d["reason"] == "copy_of_pre_cutoff_query":
            share, label = d["detail"].split(" ", 1)
            band = "1.00" if float(share) >= 0.995 else "0.80-0.99" if float(share) >= 0.8 else "0.50-0.79"
            pool = label.split(":")[0]
            pool = pool if pool.startswith("azure_") else "other_repo"
            out[f"13gram_containment_{band}|{pool}"] += 1
    return dict(sorted(out.items()))


def cmd_build(args: argparse.Namespace) -> None:
    attack, revoked, inactive = load_catalog()
    known_ids = all_technique_ids(attack, revoked, inactive)
    sources = source_records()
    commits = {r["source"]: r["commit"] for r in sources}
    licences = {r["source"]: r["license"] for r in sources}
    candidates = [r for r in read_jsonl(AUDIT / "run2/candidates.jsonl") if r["task"] == "t07"]
    frozen, frozen_ids = frozen_index()
    older, older_counts, older_ids = pre_cutoff_index(args.pre_hunting)
    out = new_dir(args.out)
    seen, seen_ids = th.TwinIndex(), set()
    items: list[Item] = []
    drops: list[dict] = []
    stats: dict[str, Counter] = defaultdict(Counter)
    for c in sorted(candidates, key=lambda r: (r["date"], r["source"], r["candidate_id"])):
        source, path = c["source"], c["subject"]["strings"][1]
        stats[source]["candidates"] += 1

        def drop(reason: str, detail: str = "", _c=c, _s=source, _p=path) -> None:
            stats[_s][f"drop_{reason}"] += 1
            drops.append({"source": _s, "path": _p, "candidate_id": _c["candidate_id"],
                          "reason": reason, "detail": detail})

        if c["date"] < CUTOFF:
            drop("pre_cutoff", c["date"])
            continue
        if source == th.AZURE_SOURCE:
            ex = th.extract_azure((AZ_FILES / path).read_text(errors="replace"))
            source_id = (ex.rule_id or path) if ex else path
        elif source in OTHER_SOURCES:
            folder = OTHER_SOURCES[source][0]
            ex = th.extract_other((REPOS / folder / path).read_text(errors="replace"), path)
            source_id = f"{folder.replace('__', '/')}:{path}"
        else:
            drop("licence_or_source_not_allowed")
            continue
        if ex is None or not ex.name or not ex.query:
            drop("no_name_or_query")
            continue
        techniques, remapped, reason = th.resolve_tags(ex.raw_tags, attack, revoked)
        if reason:
            drop(reason, ",".join(ex.raw_tags))
            continue
        if source_id.lower() in frozen_ids:
            drop("same_id_as_frozen_t07")
            continue
        share, label = frozen.best(ex.query)
        if share >= 0.5:
            drop("near_twin_of_frozen_t07", f"{share:.2f} {label}")
            continue
        if ex.rule_id and ex.rule_id in older_ids:
            drop("same_id_as_pre_cutoff_query", older_ids[ex.rule_id])
            continue
        share, label = older.best(ex.query)
        if share >= 0.5:
            drop("copy_of_pre_cutoff_query", f"{share:.2f} {label}")
            continue
        share, label = seen.best(ex.query)
        if share >= 0.5 or source_id.lower() in seen_ids:
            drop("duplicate_candidate", f"{share:.2f} {label}")
            continue
        item = th.build_item(
            ex, source=source, source_id=source_id, rel_path=path, date=c["date"],
            license_id=licences[source], techniques=techniques, remapped=remapped, attack=attack,
            inactive_names=inactive, known_ids=known_ids,
            extra={"cutoff_date": CUTOFF, "seed": SEED, "source_commit": commits[source],
                   "tag_basis": ex.tag_basis, "date_basis": "first_commit",
                   "reporting_name": bool(REPORTING_RE.search(ex.name))},
        )
        seen.add(item.id, ex.query)
        seen_ids.add(source_id.lower())
        items.append(item)
        stats[source]["built"] += 1
    if len({i.id for i in items}) != len(items):
        raise SystemExit("repeated item IDs")
    write_new(out / "items_pre.jsonl", items)
    write_new(out / "drops.jsonl", drops)
    write_new(out / "gate_candidates.jsonl", ({
        "track": "E", "task": "t07", "source": i.meta.source, "candidate_id": i.id,
        "subject": i.meta.extra["subject"], "in_frozen_split": "none",
    } for i in items))
    control = []
    for item in items_of(FROZEN / "t07_train.jsonl")[:5]:
        name = item.prompt[-1].content.split("Rule name: ", 1)[1].split("\n", 1)[0]
        control.append({"track": "E", "task": "t07", "source": "control", "candidate_id": item.id,
                        "subject": {"strings": [item.meta.source_id, name]}, "in_frozen_split": "train"})
    write_new(out / "gate_positive_control.jsonl", control)
    write_json(out / "sources.json", sources)
    summary = {
        "git_commit": git_commit(), "seed": SEED, "cutoff": CUTOFF, "attack": "20.1",
        "candidates_t07_phase1": len(candidates), "built": len(items),
        "per_source": {k: dict(v) for k, v in sorted(stats.items())},
        "pre_cutoff_copy_pool": older_counts, "pre_hunting_dir": args.pre_hunting,
        "pre_cutoff_copy_drops": _copy_drops(drops),
        "masked": sum(i.meta.extra["masked"] for i in items),
        "gold_name_in_text": sum(i.meta.extra["gold_name_in_text"] for i in items),
        "query_truncated": sum(i.meta.extra["query_truncated"] for i in items),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------ pool


def gate_rows(gate_dir: str) -> tuple[dict[str, dict], dict]:
    d = Path(gate_dir)
    summary = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    return {r["item_id"] if "item_id" in r else r["id"]: r for r in read_jsonl(d / "gate_result.jsonl")}, summary


def known_limit_of(item: Item, post_ids: set[str]) -> str | None:
    post = sorted(set(item.meta.extra["valid_techniques"]) & post_ids)
    if not post:
        return None
    return "t1685_in_midtraining" if "T1685" in post else "post_cutoff_technique_gold"


def cmd_pool(args: argparse.Namespace) -> None:
    from cybercti.benchlabel.review import anchor_ids, draw_anchors

    attack, _, _ = load_catalog()
    items = items_of(Path(args.build) / "items_pre.jsonl")
    subject, s_sum = gate_rows(args.gate_subject)
    full, f_sum = gate_rows(args.gate_full)
    if s_sum["mode"] != "subject" or f_sum["mode"] != "full":
        raise SystemExit(f"gate modes are {s_sum['mode']} and {f_sum['mode']}, need subject and full")
    if f_sum["inputs"][0]["sha256"] != sha256(Path(args.build) / "items_pre.jsonl"):
        raise SystemExit("the full gate did not run on this items_pre.jsonl")
    post_ids = set(json.loads(BLOCKLIST.read_text(encoding="utf-8"))["ids_created_on_or_after_cutoff"])
    out = new_dir(args.out)
    gated, limits, failed = [], [], []
    for item in items:
        s, f = subject[item.id], full[item.id]
        if not (s["pass"] and f["pass"]):
            failed.append({"item_id": item.id, "source": item.meta.source, "subject_gate": s["pass"],
                           "full_gate": f["pass"], "reasons": [r for r in s["reasons"] + f["reasons"]
                                                               if r.get("counted", True)][:6]})
            continue
        extra = dict(item.meta.extra)
        extra["gate"] = {"subject": "pass", "text": "pass", "gate_version": f["gate_version"]}
        if f.get("text_overlap_minor"):
            extra["text_overlap_minor"] = f["text_overlap_minor"]
        if limit := known_limit_of(item, post_ids):
            extra["known_limit"] = limit
            limits.append({"task": "t07", "item_id": item.id, "known_limit": limit,
                           "gold": item.parsed_answer()["technique"]})
        gated.append(item.model_copy(update={"meta": item.meta.model_copy(update={"extra": extra})}, deep=True))
    write_new(out / "gated_items.jsonl", gated)
    write_new(out / "gate_failed.jsonl", failed)
    write_new(out / "known_limits.jsonl", limits)
    drawn = draw_anchors([{"item_id": i.id, "task": "t07", "subset": i.meta.extra["subset"]} for i in gated],
                         args.track_dir)
    pilot = set(th.stratified_draw([(i.id, th.stratum(i)) for i in gated], PILOT_N, SEED))
    reqs = [th.voter_request(i, attack) for i in gated]
    write_new(out / "pilot_requests.jsonl", [r for r in reqs if r["item_id"] in pilot])
    write_new(out / "scale_requests.jsonl", [r for r in reqs if r["item_id"] not in pilot])
    anchors = anchor_ids(args.track_dir)
    summary = {
        "git_commit": git_commit(), "seed": SEED, "built": len(items), "gated": len(gated),
        "gate_failed": len(failed), "gate_failed_by_source": dict(Counter(r["source"] for r in failed)),
        "gated_by_source": dict(Counter(i.meta.source for i in gated)),
        "pilot": len(pilot), "pilot_by_stratum": dict(Counter(th.stratum(i) for i in gated if i.id in pilot)),
        "gated_by_stratum": dict(Counter(th.stratum(i) for i in gated)),
        "anchors": len(anchors), "anchors_added_now": drawn.get("added"),
        "anchors_in_pilot": len(anchors & pilot), "known_limit": len(limits),
        "gate_dirs": [args.gate_subject, args.gate_full],
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------ votes


def cmd_votes(args: argparse.Namespace) -> None:
    from cybercti.benchlabel.config import load_config
    from cybercti.benchlabel.votes import EvidenceChecker, run_votes

    cfg = load_config()
    cfg["substitutes"] = {"V2": ["V2_terra"]}  # Dec 10 decision: muse-wonder-1.0 dropped
    # Coordinator msg_05c4f99b699b: DeepSeek V4 Pro was cut off at 8192 while reasoning.
    cfg["voters"]["V3"]["max_tokens"] = V3_MAX_TOKENS
    summary = run_votes(
        args.requests, track_dir=args.dir, track="E", parser=th.parse_vote,
        evidence_checker=EvidenceChecker(source_field="query_text"), cfg=cfg,
        voters=args.voters.split(","), limit=args.limit,
    )
    print(json.dumps(summary, indent=1))


# ------------------------------------------------------------------ analyze


def load_votes(dirs: list[str], v2_dirs: list[str]) -> tuple[list[dict], list[dict]]:
    """Vote rows and call errors; V2 rows come only from ``v2_dirs`` when given (one model per
    slot, no mixing)."""
    rows, errors = [], []
    for d in dirs:
        r = read_jsonl(Path(d) / "votes/votes.jsonl")
        rows += [x for x in r if not (v2_dirs and x["voter"] == "V2")]
        errors += read_jsonl(Path(d) / "votes/call_errors.jsonl")
    for d in v2_dirs:
        rows += read_jsonl(Path(d) / "votes/votes.jsonl")
        errors += read_jsonl(Path(d) / "votes/call_errors.jsonl")
    return rows, errors


def ledger_spend() -> dict[str, dict]:
    out = {}
    for provider, sub_cap in SUB_CAPS.items():
        settled, by_model, open_ids = 0.0, defaultdict(float), {}
        for r in read_jsonl(LEDGER / f"{provider}.jsonl"):
            if r.get("track") != "E":
                continue
            if r["event"] == "reserve":
                open_ids[r["rid"]] = r["usd"]
            elif r["event"] == "settle":
                open_ids.pop(r["rid"], None)
                settled += r["usd"]
                by_model[r["model"]] += r["usd"]
        out[provider] = {"settled": round(settled, 4), "open": round(sum(open_ids.values()), 4),
                         "sub_cap": sub_cap, "by_model": {k: round(v, 4) for k, v in by_model.items()}}
    return out


def cmd_analyze(args: argparse.Namespace) -> None:
    attack, revoked, _ = load_catalog()
    reqs = {r["item_id"]: r for f in args.requests for r in read_jsonl(Path(f))}
    rows, errors = load_votes(args.dirs, args.v2_dirs)
    all_rows = [r for d in args.dirs + args.v2_dirs for r in read_jsonl(Path(d) / "votes/votes.jsonl")]
    rows = [r for r in rows if r["item_id"] in reqs]
    chosen = slot_rows(rows)
    maj = {m["item_id"]: m for m in majorities(rows, lambda a: a["supported"])}
    out = new_dir(args.out)

    per_voter: dict[str, Counter] = defaultdict(Counter)
    for (item_id, slot), r in chosen.items():
        c = per_voter[slot]
        if r.get("refused"):
            c["slot_refused_on_every_route"] += 1
            continue
        c["votes"] += 1
        c["parse_ok"] += r["parse_ok"]
        c["evidence_ok"] += r["evidence_ok"]
        c["reasked"] += r["reasked"]
        c[f"model:{r['model_id']}"] += 1
        if r["parse_ok"]:
            c[f"says_{r['answer']['supported']}"] += 1
            level = th.match_level(r["answer"]["technique"], reqs[item_id]["tags"], attack, revoked)
            c[f"own_{level}"] += 1
    votes_n = sum(c["votes"] for c in per_voter.values())
    attempts = sum(len(r.get("raw_paths") or []) for r in all_rows)
    api_errors = sum(e.get("outcome") not in ("refused",) for e in errors)
    v2_calls = [r for r in all_rows if r["voter"] == "V2" and r["model_id"] == "muse-spark-1.3"]
    v2_refused = sum(bool(r.get("refused")) for r in v2_calls)

    own = Counter()
    for item_id, req in reqs.items():
        levels = Counter()
        picks = Counter()
        for slot in ("V1", "V2", "V3"):
            r = chosen.get((item_id, slot))
            if r and r.get("parse_ok"):
                tid = r["answer"]["technique"]
                resolved, _, _, _ = th.resolve_techniques([tid], attack, revoked)
                if resolved:
                    picks[resolved[0]] += 1
                    levels[th.match_level(tid, req["tags"], attack, revoked)] += 1
        if picks and picks.most_common(1)[0][1] >= 2:
            tid = picks.most_common(1)[0][0]
            own[th.match_level(tid, req["tags"], attack, revoked)] += 1
        else:
            own["no_majority_on_own_technique"] += 1

    verdicts = Counter(th.verdict_of(maj.get(i)) for i in reqs)
    routes = Counter(th.route_of(maj.get(i)) for i in reqs)
    spend = ledger_spend()
    n = len(reqs)
    rates = {
        "api_error_share": round(api_errors / max(1, attempts + api_errors), 4),
        "parse_failure_share": round(1 - sum(c["parse_ok"] for c in per_voter.values()) / max(1, votes_n), 4),
        "evidence_ok_share": round(sum(c["evidence_ok"] for c in per_voter.values()) / max(1, votes_n), 4),
        "majority_share": round(sum(bool(maj.get(i, {}).get("has_majority")) for i in reqs) / max(1, n), 4),
        "majority_yes_share": round(verdicts["yes"] / max(1, n), 4),
        "v2_muse_refusal_share": round(v2_refused / max(1, len(v2_calls)), 4),
        "items_with_three_slots": sum(all((i, s) in chosen for s in ("V1", "V2", "V3")) for i in reqs),
    }
    result = {
        "git_commit": git_commit(), "items": n, "dirs": args.dirs, "v2_dirs": args.v2_dirs,
        "rates": rates, "call_attempts": attempts, "api_errors": api_errors,
        "error_outcomes": dict(Counter(e.get("outcome") for e in errors)),
        "verdicts": dict(verdicts), "routes": dict(routes),
        "agreement": agreement_shares([m for i, m in maj.items() if i in reqs]),
        "per_voter": {k: dict(v) for k, v in sorted(per_voter.items())},
        "own_technique_majority_vs_tag": dict(own),
        "ledger_track_E": spend,
    }
    if args.pilot:
        stopped = sorted(p.name for p in LEDGER.glob("STOPPED_*") if not p.name.endswith(".cleared"))
        projection = {}
        for provider, s in spend.items():
            per_item = s["settled"] / max(1, n)
            total = s["settled"] + per_item * args.remaining
            projection[provider] = {"pilot_spend": s["settled"], "per_item": round(per_item, 5),
                                    "projected_total": round(total, 3), "sub_cap": s["sub_cap"],
                                    "fits": total <= s["sub_cap"]}
        checks = {
            "1_usage_every_call_no_stopped_provider": not stopped,
            "2_api_errors_at_most_5pct": rates["api_error_share"] <= 0.05,
            "3_parse_failures_at_most_5pct": rates["parse_failure_share"] <= 0.05,
            "4_evidence_ok_at_least_90pct": rates["evidence_ok_share"] >= 0.90,
            "5_yes_no_majority_at_least_70pct": rates["majority_share"] >= 0.70,
            "6_majority_yes_at_least_50pct": rates["majority_yes_share"] >= 0.50,
            "7_projection_fits_sub_caps": all(p["fits"] for p in projection.values()),
            "8_all_items_have_three_slots": rates["items_with_three_slots"] == n,
        }
        result.update(pilot_checks=checks, pilot_passes=all(checks.values()), projection=projection,
                      remaining_items=args.remaining, stopped_providers=stopped,
                      v2_switch_to_terra=rates["v2_muse_refusal_share"] > 0.30)
    write_json(out / "analysis.json", result)
    write_new(out / "majorities.jsonl", (maj[i] for i in sorted(maj) if i in reqs))
    print(json.dumps(result, indent=1))


# ------------------------------------------------------------------ items and review


def cmd_items(args: argparse.Namespace) -> None:
    from cybercti.benchlabel.review import anchor_ids

    attack, revoked, _ = load_catalog()
    gated = items_of(args.gated)
    rows, _ = load_votes(args.dirs, args.v2_dirs)
    chosen = slot_rows(rows)
    maj = {m["item_id"]: m for m in majorities(rows, lambda a: a["supported"])}
    anchors = anchor_ids(args.track_dir)
    out = new_dir(args.out)
    test, held, review, missing = [], [], [], []
    for item in gated:
        votes = [chosen[(item.id, s)] for s in ("V1", "V2", "V3") if (item.id, s) in chosen]
        if len(votes) < 3:
            missing.append(item.id)
            continue
        m = maj[item.id]
        tags = item.meta.extra["valid_techniques"]
        check = {"verdict_on_primary_tag": th.verdict_of(m), "route": th.route_of(m), "votes": {}}
        for v in votes:
            a = v.get("answer") or {}
            check["votes"][v["voter"]] = {
                "model_id": v["model_id"], "provider": v["provider"], "date_utc": v["date_utc"],
                "supported": a.get("supported"), "verdicts": a.get("verdicts"),
                "technique": a.get("technique"),
                "technique_match": th.match_level(a.get("technique"), tags, attack, revoked),
                "evidence": v.get("evidence"), "evidence_ok": v.get("evidence_ok"),
                "refused": v.get("refused"),
            }
        extra = dict(item.meta.extra)
        extra.update(benchmark_version=BENCHMARK_VERSION, label_source="source_original",
                     drafting_models=[], prompt_version=th.PROMPT_VERSION, agreement=m["agreement"],
                     human_review="pending", tag_check=check)
        new = item.model_copy(update={"meta": item.meta.model_copy(update={"extra": extra})}, deep=True)
        (test if th.route_of(m) == "quick_accept" else held).append(new)
        review.append(th.review_row(new, m, votes, item.id in anchors, attack))
    frozen_ids = {i.id for i in items_of(FROZEN / "t07_test.jsonl")}
    write_provisional(test, out / "items_test.jsonl", frozen_ids)
    write_provisional(held, out / "items_held.jsonl", frozen_ids)
    order = {"full_review": 0, "quick_accept": 1}
    # Anchors sort by ID only, so the blind sheet's row order says nothing about the votes.
    review.sort(key=lambda r: ((0, "", r["item_id"]) if r["anchor"]
                               else (order[r["route"]], r["subset"], r["item_id"])))
    write_new(out / "review_rows.jsonl", review)
    summary = {
        "git_commit": git_commit(), "gated": len(gated), "voted": len(review), "missing_votes": len(missing),
        "missing_ids": missing, "test": len(test), "held": len(held),
        "test_by_source": dict(Counter(i.meta.source for i in test)),
        "held_by_source": dict(Counter(i.meta.source for i in held)),
        "verdicts_by_source": {s: dict(c) for s, c in sorted(_by_source(test + held).items())},
        "test_by_agreement": dict(Counter(i.meta.extra["agreement"] for i in test)),
        "test_known_limit": sum("known_limit" in i.meta.extra for i in test),
        "test_gold_name_in_text": sum(i.meta.extra["gold_name_in_text"] for i in test),
        "anchors_in_review_rows": sum(r["anchor"] for r in review),
        "frozen_t07_test": len(frozen_ids), "t07_total_with_frozen": len(frozen_ids) + len(test),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))


def _by_source(items: list[Item]) -> dict[str, Counter]:
    out: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        out[i.meta.source][i.meta.extra["tag_check"]["verdict_on_primary_tag"]] += 1
    return out


def cmd_export(args: argparse.Namespace) -> None:
    from cybercti.benchlabel.sheets import export_review

    rows = read_jsonl(Path(args.rows))
    if args.ids_from:
        keep = {r["item_id"] for r in read_jsonl(Path(args.ids_from))}
        rows = [r for r in rows if r["item_id"] in keep]
    res = export_review(rows, args.track_dir, build=args.build, track="E")
    write_new(Path(args.track_dir) / "review" / args.build / "review_rows.jsonl", rows)
    print(json.dumps(res, indent=1, default=str))


def cmd_apply(args: argparse.Namespace) -> None:
    attack, revoked, _ = load_catalog()
    run = Path(args.items_dir)
    decisions = th.track_decisions(read_jsonl(Path(args.decisions)), read_jsonl(run / "review_rows.jsonl"),
                                   attack, revoked)
    items = th.apply_decisions(items_of(run / "items_test.jsonl"), items_of(run / "items_held.jsonl"), decisions)
    out = new_dir(args.out)
    write_new(out / "decisions.jsonl", decisions)
    n = write_provisional(items, out / "items_test.jsonl")
    print(json.dumps({"decisions": len(decisions), "test_items": n}))


def cmd_assemble(args: argparse.Namespace) -> None:
    from cybercti.benchlabel.assemble import assemble

    manifest = assemble(args.build_id, [args.items], tasks=["t07"],
                        known_limits_files=[args.known_limits], out_root=args.out_root)
    print(json.dumps(manifest["tasks"], indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def cmd(name, fn, *flags, **many):
        p = sub.add_parser(name)
        for f in flags:
            p.add_argument(f, required=True)
        p.set_defaults(fn=fn)
        return p

    cmd("build", cmd_build, "--out").add_argument("--pre-hunting")
    cmd("pool", cmd_pool, "--build", "--gate-subject", "--gate-full", "--track-dir", "--out")
    p = cmd("votes", cmd_votes, "--requests", "--dir")
    p.add_argument("--voters", default="V1,V2,V3")
    p.add_argument("--limit", type=int)
    p = cmd("analyze", cmd_analyze, "--out")
    p.add_argument("--requests", nargs="+", required=True)
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--v2-dirs", nargs="*", default=[])
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--remaining", type=int, default=0)
    p = cmd("items", cmd_items, "--gated", "--track-dir", "--out")
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--v2-dirs", nargs="*", default=[])
    cmd("export", cmd_export, "--rows", "--track-dir", "--build").add_argument("--ids-from")
    cmd("apply", cmd_apply, "--items-dir", "--decisions", "--out")
    cmd("assemble", cmd_assemble, "--build-id", "--items", "--known-limits", "--out-root")
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
