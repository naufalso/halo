"""Source-derived labels for the CVE tasks (benchmark scale-up Phase 2, srcgt_cve).

Subcommands (run through srun on prod, from a git-archive snapshot on /dpc):

* ``sources``: part a. CTID CVE labels (every Mappings Explorer KEV set and attack_to_cve)
  that are in no frozen t01 to t03 split, per mapping type, with the reason.
* ``table``: the frozen TRAIN and DEV CTID rows of t01 to t03 per CVE, joined with the NVD
  features the rules read. TRAIN Mappings Explorer CVEs are cut into a fit part and a check
  slice (the 40 with the latest KEV dateAdded); only the fit part is read to write rules.
  Every test CVE of t01 to t03 is excluded and the overlap is asserted to be zero.
* ``fit``: the rules on the fit part (per-CVE rows to read), with baselines and coverage.
  ``--with-check`` adds the check slice and dev (aggregate numbers only), once, before freeze.
* ``freeze``: rule version, sha256 of the rules module, commit, NVD feed hashes, the bar.
* ``score``: the frozen rules on the 68 held-out CTID CVEs, once (refuses a second run).
* ``kev``: the frozen rules on the 120 KEV CVEs of the subset new_kev_ai_human_verified,
  against the AI majority (after the freeze only).

Outputs go to ``outputs/benchmark_scaleup/phase2/srcgt_cve/`` and are never overwritten.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from cybercti.data.config import GenContext, load_data_config
from cybercti.data import ctid_rules as R
from cybercti.data.ctid_judge_eval import voter_calibration
from cybercti.data.nvd import (
    MAPPING_TYPES,
    load_corpus,
    load_technique_resolver,
    mapping_explorer_sets,
    _read_me_file,
    nvd_feed_paths,
    parse_nvd_cve,
    _meta_sha256,
)

ROOT = Path("$PROJECT_DIR/workspace/CyberCTI")
FROZEN = ROOT / "data/processed/stage3/2025-07-01/tasks"
TRACK_A = ROOT / "outputs/benchmark_scaleup/phase2/track_A"
OUT = ROOT / "outputs/benchmark_scaleup/phase2/srcgt_cve"
NVD_DIR = ROOT / "data/raw/sources/nvd"
CUTOFF = "2025-07-01"
TASKS = ("t01", "t02", "t03")
TASK_MTYPE = {"t01": "exploitation_technique", "t02": "primary_impact", "t03": "secondary_impact"}
CHECK_N = 40
BAR = 0.70


def log(*a: Any) -> None:
    print(*a, file=sys.stderr, flush=True)


def now_utc() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(text)
    log("wrote", path)


def write_json(path: Path, obj: Any) -> None:
    write_new(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    write_new(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_commit() -> str:
    """The commit of the snapshot (COMMIT file written by the run wrapper) or of the checkout."""
    here = Path(__file__).resolve().parents[1]
    f = here / "COMMIT"
    if f.exists():
        return f.read_text().strip()
    try:
        return subprocess.run(["git", "-C", str(here), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def make_ctx() -> GenContext:
    return GenContext.from_config(load_data_config(), cutoff_date=CUTOFF, raw_dir=ROOT / "data/raw")


def frozen(task: str, split: str) -> list[dict]:
    return read_jsonl(FROZEN / f"{task}_{split}.jsonl")


def test_cves() -> set[str]:
    return {it["meta"]["source_id"] for t in TASKS for it in frozen(t, "test")}


def cve_key(c: str) -> tuple[int, int]:
    _, y, n = c.split("-", 2)
    return int(y), int(n)


# --------------------------------------------------------------------------------------
# NVD features
# --------------------------------------------------------------------------------------


def nvd_features(cves: set[str]) -> tuple[dict[str, R.NvdFeatures], dict[str, str]]:
    """Features of the given CVEs from the raw yearly feeds (sha256 checked)."""
    want = set(cves)
    out: dict[str, R.NvdFeatures] = {}
    feeds: dict[str, str] = {}
    paths = nvd_feed_paths(NVD_DIR)
    years = {c.split("-")[1] for c in want}
    first = [p for p in paths if p.name.split("-")[-1].split(".")[0] in years]
    rest = [p for p in paths if p not in first]
    for group in (first, rest):
        for path in group:
            if not (want - set(out)):
                break
            raw = gzip.decompress(path.read_bytes())
            digest = hashlib.sha256(raw).hexdigest()
            if digest != _meta_sha256(path.with_name(path.name.replace(".json.gz", ".meta"))):
                raise ValueError(f"sha256 mismatch for {path.name}")
            feeds[path.name] = digest
            for v in json.loads(raw).get("vulnerabilities", []):
                cve = v.get("cve", {})
                cid = cve.get("id")
                if cid in want and cid not in out:
                    f = R.extract_features(cve)
                    if f is not None:
                        out[cid] = f
            del raw
    return out, feeds


# --------------------------------------------------------------------------------------
# sources (part a)
# --------------------------------------------------------------------------------------


def cmd_sources(args: argparse.Namespace) -> None:
    ctx = make_ctx()
    resolver = load_technique_resolver(ctx)
    repo = ctx.source_dir("ctid_mappings_explorer") / "repo"
    in_split: dict[str, dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for t in TASKS:
        for sp in ("train", "dev", "test"):
            for it in frozen(t, sp):
                in_split[t][sp].add(it["meta"]["source_id"])
    frozen_any = {t: set().union(*in_split[t].values()) for t in TASKS}
    sets = []
    me_cves: dict[str, dict[str, set[str]]] = {}
    for created, path in mapping_explorer_sets(repo):
        meta, per, _raw = _read_me_file(path, resolver, collections.Counter())
        name = str(path.relative_to(repo))
        me_cves[name] = {m: {c for c in per if per[c].get(m)} for m in MAPPING_TYPES}
        sets.append(
            {
                "file": name,
                "creation_date": created,
                "attack_version": meta.get("attack_version"),
                "last_update": meta.get("last_update"),
                "cves": len(per),
                "cves_per_type": {m: len(me_cves[name][m]) for m in MAPPING_TYPES},
            }
        )
    corpus = load_corpus(ctx)
    labels = corpus.ctid.labels
    # NVD drop reasons for CTID CVEs without an eligible record
    need = {c for c in labels if c not in corpus.nvd.records}
    for name in me_cves:
        for m in MAPPING_TYPES:
            need |= {c for c in me_cves[name][m] if c not in corpus.nvd.records}
    reasons: dict[str, str] = {}
    for path in nvd_feed_paths(NVD_DIR):
        if not (need - set(reasons)):
            break
        for v in json.loads(gzip.decompress(path.read_bytes())).get("vulnerabilities", []):
            cve = v.get("cve", {})
            if cve.get("id") in need:
                rec, why = parse_nvd_cve(cve)
                reasons[cve["id"]] = why or "eligible"
    per_task: dict[str, Any] = {}
    detail: list[dict] = []
    for t in TASKS:
        m = TASK_MTYPE[t]
        cnt: collections.Counter[str] = collections.Counter()
        for cve in sorted(labels, key=cve_key):
            if m not in labels[cve] or cve in frozen_any[t]:
                continue
            rec = corpus.nvd.records.get(cve)
            src = corpus.ctid.source[cve]
            if rec is None:
                why = "nvd_" + reasons.get(cve, "no_record")
                # no NVD record: the label's public-day bound from the CTID sets and KEV only
                floor = labels[cve][m].date_floor
                date = max([floor, corpus.kev.get(cve) or ""]) if floor else None
            else:
                if t == "t03" and "primary_impact" not in labels[cve]:
                    why = "no_primary_impact"
                else:
                    prim = set(labels[cve].get("primary_impact").techniques) if "primary_impact" in labels[cve] else set()
                    shown = prim | {x.split(".")[0] for x in prim}
                    left = [x for x in labels[cve][m].techniques if x not in shown]
                    if t == "t03" and not left:
                        why = "no_secondary_left"
                    else:
                        why = "other"
                date = corpus.ctid_label_date(cve, m)
                if why == "other":
                    cve_date = corpus.cve_date(cve)
                    split = ctx.split_for(cve, cve_date)
                    why = "test_label_public_before_cutoff" if split == "test" and date < CUTOFF else f"unexplained_split_{split}"
            cnt[f"{src}:{why}"] += 1
            post = date is not None and date >= CUTOFF
            if post:
                cnt[f"{src}:label_date_on_or_after_cutoff"] += 1
            detail.append({"task": t, "cve": cve, "source": src, "reason": why, "label_date": date, "label_post_cutoff": post})
        per_task[t] = {"ctid_cves_with_this_type_not_in_any_frozen_split": sum(1 for d in detail if d["task"] == t), "by_source_reason": dict(sorted(cnt.items()))}
    # CVEs in an older ME set only (the loader takes labels from the newest set)
    newest = sets[-1]["file"]
    older_only = {}
    for name in me_cves:
        if name == newest:
            continue
        for m in MAPPING_TYPES:
            t = {v: k for k, v in TASK_MTYPE.items()}[m]
            only = {c for c in me_cves[name][m] if c not in me_cves[newest][m] and c not in frozen_any[t] and corpus.ctid.source.get(c) != "ctid_attack_to_cve"}
            older_only[f"{name}:{m}"] = len(only)
    res = {
        "made_utc": now_utc(),
        "code_commit": code_commit(),
        "mappings_explorer_sets": sets,
        "loader_info": corpus.ctid.info,
        "frozen_cves_per_task": {t: {sp: len(in_split[t][sp]) for sp in ("train", "dev", "test")} for t in TASKS},
        "per_task": per_task,
        "older_set_only_not_frozen": older_only,
    }
    write_json(args.out / "sources" / "ctid_not_in_frozen.json", res)
    write_jsonl(args.out / "sources" / "ctid_not_in_frozen_rows.jsonl", detail)


# --------------------------------------------------------------------------------------
# table
# --------------------------------------------------------------------------------------


def gold_rows(split: str) -> dict[str, dict]:
    """cve -> {source, kev_date_added, tasks: {t01: [gold, *valid], ..., t03_primary: [...]}}."""
    out: dict[str, dict] = {}
    for t in TASKS:
        for it in frozen(t, split):
            c = it["meta"]["source_id"]
            ex = it["meta"]["extra"]
            row = out.setdefault(c, {"cve": c, "split": split, "source": it["meta"]["source"], "kev_date_added": ex.get("kev_date_added"), "gold": {}})
            row["gold"][t] = [json.loads(it["answer"])["technique"], *ex.get("valid_techniques", [])]
            if t == "t03":
                row["t03_primary"] = ex.get("primary_impact", [])
    return out


def cmd_table(args: argparse.Namespace) -> None:
    excl = test_cves()
    heldout = {r["cve_id"] for r in read_jsonl(TRACK_A / "requests" / "heldout68_v3b.jsonl")}
    assert heldout <= excl, "held-out CVEs must be frozen test CVEs"
    train = gold_rows("train")
    dev = gold_rows("dev")
    assert not (set(train) & excl) and not (set(dev) & excl), "train or dev overlaps the test CVEs"
    me = [c for c, r in train.items() if r["source"] == "ctid_mappings_explorer"]
    me.sort(key=lambda c: (train[c]["kev_date_added"] or "", cve_key(c)), reverse=True)
    check = set(me[:CHECK_N])
    feats, feeds = nvd_features(set(train) | set(dev))
    rows = {"fit": [], "check": [], "dev": []}
    for c in sorted(train, key=cve_key):
        r = dict(train[c])
        r["features"] = R.features_to_dict(feats[c]) if c in feats else None
        rows["check" if c in check else "fit"].append(r)
    for c in sorted(dev, key=cve_key):
        r = dict(dev[c])
        r["features"] = R.features_to_dict(feats[c]) if c in feats else None
        rows["dev"].append(r)
    for name, rs in rows.items():
        write_jsonl(args.out / "table" / f"{name}.jsonl", rs)
    stats = table_stats(rows["fit"])
    stats.update(
        {
            "made_utc": now_utc(),
            "code_commit": code_commit(),
            "excluded_test_cves": len(excl),
            "heldout_cves": len(heldout),
            "train_cves": len(train),
            "dev_cves": len(dev),
            "check_slice": {"n": len(check), "rule": f"the {CHECK_N} Mappings Explorer train CVEs with the latest kev_date_added", "kev_date_added_min": min(train[c]["kev_date_added"] or "" for c in check)},
            "fit_cves": len(rows["fit"]),
            "nvd_feeds_sha256": feeds,
        }
    )
    write_json(args.out / "table" / "fit_stats.json", stats)


def table_stats(rows: list[dict]) -> dict[str, Any]:
    """Counts on the fit part only: gold by source, CVSS and CWE coverage, gold by AV/PR/UI and CWE."""
    out: dict[str, Any] = {}
    cov = collections.Counter()
    for r in rows:
        f = r["features"]
        cov["rows"] += 1
        if f is None:
            cov["no_nvd_features"] += 1
            continue
        cov[f"cvss_{f['cvss_version']}"] += 1
        cov[f"cwe_source_{f['cwe_source']}"] += 1
    out["coverage"] = dict(cov)
    for t in TASKS:
        by_src = collections.defaultdict(collections.Counter)
        by_vec = collections.defaultdict(collections.Counter)
        by_cwe = collections.defaultdict(collections.Counter)
        for r in rows:
            g = r["gold"].get(t)
            if not g:
                continue
            by_src[r["source"]][g[0]] += 1
            f = r["features"] or {}
            if r["source"] == "ctid_mappings_explorer":
                by_vec[f"AV:{f.get('av')}/PR:{f.get('pr')}/UI:{f.get('ui')}"][g[0]] += 1
                for cw in (f.get("cwes") or ["none"])[:1]:
                    by_cwe[cw][g[0]] += 1
        out[t] = {
            "gold_first_by_source": {k: dict(v.most_common()) for k, v in by_src.items()},
            "me_gold_first_by_vector": {k: dict(v.most_common()) for k, v in sorted(by_vec.items(), key=lambda kv: -sum(kv[1].values()))},
            "me_gold_first_by_first_cwe": {k: dict(v.most_common()) for k, v in sorted(by_cwe.items(), key=lambda kv: -sum(kv[1].values()))},
        }
    return out


# --------------------------------------------------------------------------------------
# fit / score
# --------------------------------------------------------------------------------------


def apply_rules(rows: list[dict], resolver) -> tuple[dict[str, dict | None], dict[str, dict[str, Any]]]:
    answers: dict[str, dict | None] = {}
    fired: dict[str, dict[str, Any]] = {}
    for r in rows:
        f = r.get("features")
        if f is None:
            answers[r["cve"]] = None
            fired[r["cve"]] = {}
            continue
        out = R.label(R.features_from_dict(f) if isinstance(f, dict) else f)
        answers[r["cve"]] = R.as_answer(out, resolver)
        fired[r["cve"]] = {m: {"rule": o.rule, "tag": o.tag, "techniques": answers[r["cve"]][m]["techniques"]} for m, o in out.items()}
    return answers, fired


def gold_map(rows: list[dict]) -> dict[str, dict[str, list[str]]]:
    return {r["cve"]: {t: g for t, g in r["gold"].items()} for r in rows}


def coverage(rows: list[dict], fired: dict[str, dict], gold: dict[str, dict[str, list[str]]]) -> dict[str, Any]:
    """Per mapping type: how many CVEs (with a gold label of the task) each rule fires on and its hits."""
    out: dict[str, Any] = {}
    for t in TASKS:
        m = TASK_MTYPE[t]
        per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for r in rows:
            g = gold[r["cve"]].get(t)
            if not g:
                continue
            fr = fired[r["cve"]].get(m) or {}
            rule = fr.get("rule") or "ABSTAIN"
            techs = fr.get("techniques") or []
            if t == "t03":
                prim = (fired[r["cve"]].get("primary_impact") or {}).get("techniques") or []
                shown = set(prim) | {x.split(".")[0] for x in prim}
                techs = [x for x in techs if x not in shown]
            lab = techs[0] if techs else ("none" if fr.get("rule") else None)
            per[rule]["fires"] += 1
            per[rule]["tag_" + str(fr.get("tag"))] += 1
            per[rule]["first_equals_gold_first"] += lab == g[0]
            per[rule]["in_gold_set"] += lab in g
        out[t] = {k: dict(v) for k, v in sorted(per.items(), key=lambda kv: -kv[1]["fires"])}
    return out


def baselines(rows: list[dict], gold: dict[str, dict[str, list[str]]]) -> dict[str, Any]:
    """Constant answers (the most common first gold label of the fit part)."""
    out = {}
    consts = {"t01": ["T1190", "T1068", "T1203"], "t02": ["T1059", "T1068", "T1005"], "t03": ["T1005", "T1059", "T1083"]}
    for t in TASKS:
        g = [gold[r["cve"]][t] for r in rows if gold[r["cve"]].get(t)]
        out[t] = {c: {"in_set": sum(c in x for x in g), "first": sum(c == x[0] for x in g), "n": len(g)} for c in consts[t]}
    return out


def evaluate(rows: list[dict], resolver, with_rows: bool) -> dict[str, Any]:
    answers, fired = apply_rules(rows, resolver)
    gold = gold_map(rows)
    res: dict[str, Any] = {
        "n_cves": len(rows),
        "calibration": voter_calibration(answers, gold),
        "coverage": coverage(rows, fired, gold),
        "baselines": baselines(rows, gold),
    }
    by_src: dict[str, Any] = {}
    for src in sorted({r["source"] for r in rows}):
        sub = [r for r in rows if r["source"] == src]
        a = {r["cve"]: answers[r["cve"]] for r in sub}
        by_src[src] = voter_calibration(a, gold_map(sub))
    res["calibration_by_source"] = by_src
    if with_rows:
        res["rows"] = [
            {"cve": r["cve"], "source": r["source"], "gold": r["gold"], "fired": fired[r["cve"]],
             "features": {k: v for k, v in (r["features"] or {}).items() if k != "description"},
             "description": (r["features"] or {}).get("description")}
            for r in rows
        ]
    return res


def cmd_fit(args: argparse.Namespace) -> None:
    resolver = load_technique_resolver(make_ctx())
    tab = args.out / "table"
    res: dict[str, Any] = {"made_utc": now_utc(), "code_commit": code_commit(), "rule_version": R.RULE_VERSION,
                           "rules_sha256": sha256_file(Path(R.__file__))}
    res["fit"] = evaluate(read_jsonl(tab / "fit.jsonl"), resolver, with_rows=True)
    if args.with_check:
        res["check"] = evaluate(read_jsonl(tab / "check.jsonl"), resolver, with_rows=False)
        res["dev"] = evaluate(read_jsonl(tab / "dev.jsonl"), resolver, with_rows=False)
    write_json(args.out / "fit" / f"{args.name}.json", res)


def cmd_freeze(args: argparse.Namespace) -> None:
    stats = json.loads((args.out / "table" / "fit_stats.json").read_text())
    res = {
        "made_utc": now_utc(),
        "rule_version": R.RULE_VERSION,
        "rules_module": "src/cybercti/data/ctid_rules.py",
        "rules_sha256": sha256_file(Path(R.__file__)),
        "driver_sha256": sha256_file(Path(__file__)),
        "code_commit": code_commit(),
        "nvd_feeds_sha256": stats["nvd_feeds_sha256"],
        "heldout_file": str(TRACK_A / "requests" / "heldout68_v3b.jsonl"),
        "heldout_sha256": sha256_file(TRACK_A / "requests" / "heldout68_v3b.jsonl"),
        "metric": "ctid_judge_eval.voter_calibration on the held-out CVEs with a CTID label of the task; abstentions count as misses",
        "bar": {"task": "t01", "share": BAR, "applies_to": "in_ctid_set_share (the metric of the judges' 44% and 38%); equals_ctid_first reported next to it"},
    }
    write_json(args.out / "freeze" / f"freeze_{R.RULE_VERSION}.json", res)


def heldout_rows() -> list[dict]:
    held = [r["cve_id"] for r in read_jsonl(TRACK_A / "requests" / "heldout68_v3b.jsonl")]
    gold: dict[str, dict] = {}
    for t in TASKS:
        for it in frozen(t, "test"):
            c = it["meta"]["source_id"]
            if c in held:
                gold.setdefault(c, {})[t] = [json.loads(it["answer"])["technique"], *it["meta"]["extra"].get("valid_techniques", [])]
    feats, _ = nvd_features(set(held))
    return [{"cve": c, "source": "ctid_mappings_explorer", "gold": gold.get(c, {}),
             "features": R.features_to_dict(feats[c]) if c in feats else None} for c in held]


def check_freeze(out: Path) -> dict:
    fz = json.loads((out / "freeze" / f"freeze_{R.RULE_VERSION}.json").read_text())
    if fz["rules_sha256"] != sha256_file(Path(R.__file__)):
        raise SystemExit("rules module differs from the frozen hash")
    return fz


def cmd_score(args: argparse.Namespace) -> None:
    fz = check_freeze(args.out)
    target = args.out / "score" / f"heldout68_{R.RULE_VERSION}.json"
    if target.exists():
        raise SystemExit(f"{target} exists: the held-out set is scored once")
    resolver = load_technique_resolver(make_ctx())
    rows = heldout_rows()
    res = evaluate(rows, resolver, with_rows=False)
    answers, fired = apply_rules(rows, resolver)
    res.update({"made_utc": now_utc(), "freeze": fz, "code_commit": code_commit(), "n_heldout": len(rows),
                "no_nvd_features": sum(1 for r in rows if r["features"] is None)})
    c1 = res["calibration"]["t01"]
    res["bar_check"] = {"in_ctid_set_share": c1["in_ctid_set_share"], "equals_ctid_first_share": round(c1["equals_ctid_first"] / c1["cves_with_ctid_label"], 4),
                        "bar": BAR, "pass_in_set": (c1["in_ctid_set_share"] or 0) >= BAR}
    # fired rule per CVE without descriptions (no test text is printed)
    res["fired"] = {c: {m: v.get("rule") for m, v in fr.items()} for c, fr in fired.items()}
    write_json(target, res)


def cmd_kev(args: argparse.Namespace) -> None:
    check_freeze(args.out)
    if not list((args.out / "score").glob(f"heldout68_{R.RULE_VERSION}.json")):
        raise SystemExit("score the held-out set first")
    labs = read_jsonl(TRACK_A / "hv" / "b1" / "labels" / "cve_labels.jsonl")
    feats, _ = nvd_features({x["cve"] for x in labs})
    resolver = load_technique_resolver(make_ctx())
    rows = [{"cve": x["cve"], "source": "kev_hv", "gold": {}, "features": R.features_to_dict(feats[x["cve"]]) if x["cve"] in feats else None} for x in labs]
    answers, fired = apply_rules(rows, resolver)
    res: dict[str, Any] = {"made_utc": now_utc(), "rule_version": R.RULE_VERSION, "n": len(labs)}
    for t in TASKS:
        m = TASK_MTYPE[t]
        cnt = collections.Counter()
        for x in labs:
            maj = x["tasks"][t]["majority"]
            a = answers[x["cve"]]
            if a is None:
                lab = None
            elif t == "t03":
                from cybercti.data.ctid_judge import secondary_after_primary
                lab, _ = secondary_after_primary(a, x["tasks"][t].get("shown_primary") or [])
            else:
                from cybercti.data.ctid_judge import vote_label
                lab = vote_label(a, m)
            cnt["rule_abstains" if lab is None else ("rule_none" if lab == "none" else "rule_technique")] += 1
            if maj is None:
                cnt["ai_no_majority"] += 1
                continue
            if maj == "none":
                cnt["ai_none"] += 1
            if lab is None:
                continue
            cnt["both_labelled"] += 1
            cnt["equal"] += lab == maj
            cnt["same_parent"] += lab != "none" and maj != "none" and lab.split(".")[0] == maj.split(".")[0]
            cnt["in_ai_valid_set"] += lab == maj or lab in (x["tasks"][t].get("valid_techniques") or [])
        res[t] = dict(cnt)
    res["fired"] = fired
    write_json(args.out / "kev" / f"kev120_{R.RULE_VERSION}.json", res)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sources")
    sub.add_parser("table")
    f = sub.add_parser("fit")
    f.add_argument("--name", required=True)
    f.add_argument("--with-check", action="store_true")
    sub.add_parser("freeze")
    sub.add_parser("score")
    sub.add_parser("kev")
    args = p.parse_args()
    {"sources": cmd_sources, "table": cmd_table, "fit": cmd_fit, "freeze": cmd_freeze, "score": cmd_score, "kev": cmd_kev}[args.cmd](args)


if __name__ == "__main__":
    main()
