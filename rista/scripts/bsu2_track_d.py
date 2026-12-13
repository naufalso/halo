"""Benchmark scale-up Phase 2 and 3, task D: new t19 test items.

Steps (each writes new files, never overwrites; run through Slurm only):

    source      build the items the deterministic translator can make (new log sources)
    draft       write draft requests for a list of detections and have V1 draft the rules
    build       check the drafts and build the passing ones with the t19 item checks
    fidelity    three votes on whether each gated drafted rule expresses the search
    check       measure a run against the pilot pass rules
    finalize    majorities, provisional item files, review sheets
    human       apply an imported review to the item files

The full gate (scripts/benchmark_scaleup_gate.py --items) runs between build and
fidelity, and between source and finalize.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from cybercti.benchlabel.config import load_config
from cybercti.benchlabel.items import make_provisional_item, write_provisional
from cybercti.benchlabel.majority import agreement_shares, majorities, refusal_counts, review_rows
from cybercti.benchlabel.review import anchor_ids, draw_anchors
from cybercti.benchlabel.votes import read_jsonl, run_votes
from cybercti.data import t19_ai
from cybercti.data.config import GenContext
from cybercti.data.t19_categories import SYSMON_NEW, WINDOWS_B2, EventCategory
from cybercti.schema import Item
from cybercti.tasks import t19

TRACK = "D"
SEED = 42
CATEGORY_SETS = {"none": (), "sysmon_new": SYSMON_NEW, "windows_b2": WINDOWS_B2}
AI_SUBSETS = ("new_ai_translated", "new_category_ai_translated")
SUBCAPS = {"openai": 6.0, "meta": 6.0, "baseten": 6.0}  # baseten raised by msg_5d791e170dd9
GENERATOR_VERSION = f"{t19.GENERATOR_VERSION}+t19-v2p"
SOURCE_PROMPT_VERSION = f"t19-generator-{t19.GENERATOR_VERSION}"
SOURCE_QUESTION = (
    "Spot check: the gold rule was translated from this search by the t19 translator. "
    "Accept or reject the item."
)


def item_id(det_id: str) -> str:
    return f"v2p-t19_test_{det_id}_seed{SEED}"


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)


def candidates(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in read_jsonl(path)}


def sources(ctx: GenContext) -> tuple[dict[str, t19.Detection], dict[str, t19.Macro]]:
    repo = ctx.source_dir(t19.DETECTIONS_SOURCE) / "repo"
    return {d.id: d for d in t19.load_detections(repo)}, t19.load_macros(repo / "macros")


def pregate(item: Item, cand: dict) -> dict:
    """The generator's item under its provisional ID with the subject block the gate reads."""
    if item.split != "test":
        raise ValueError(f"{item.id}: split {item.split}; no train or dev item moves to test")
    row = json.loads(item.to_jsonl_line())
    row["id"] = item_id(item.meta.source_id)
    row["meta"]["generator_version"] = GENERATOR_VERSION
    row["meta"]["extra"]["subset"] = cand["subset"]
    row["meta"]["extra"]["subject"] = {
        "cve": cand["cve"], "ghsa": [], "advisory": [], "attack_id": [], "capec": [], "names": [],
        "strings": [item.meta.source_id, cand["name"]],
    }
    return row


def build_items(ctx: GenContext, args: argparse.Namespace, **kw) -> list[Item]:
    return t19.generate(ctx, content_channel=True, any_declared_source=True, extra_log_roots=args.log_root,
                        extra_categories=CATEGORY_SETS[args.categories], **kw)


# source -------------------------------------------------------------------------------


def cmd_source(args: argparse.Namespace) -> None:
    ctx = GenContext.from_config()
    cands = {k: v for k, v in candidates(args.candidates).items() if v["subset"] != "new_ai_translated"}
    items = build_items(ctx, args, only_ids=set(cands))
    write_jsonl(args.run / "pregate_items.jsonl", [pregate(i, cands[i.meta.source_id]) for i in items])
    built = {i.meta.source_id for i in items}
    summary = {
        "candidates": len(cands), "built": len(items),
        "built_by_subset": dict(Counter(cands[i]["subset"] for i in built)),
        "dropped": {cands[i]["path"]: t19.LAST_DROPS.by_detection.get(cands[i]["path"]) for i in cands if i not in built},
        "log_roots": [str(p) for p in args.log_root],
    }
    write_json(args.run / "source_summary.json", summary)
    print(json.dumps(summary, indent=1))


# draft --------------------------------------------------------------------------------


def excerpt_of(det: t19.Detection, macros: dict[str, t19.Macro], lookup_dir: Path | None) -> tuple[str, str]:
    """The search excerpt the models see, and the prompt version suffix it needs."""
    lookups = t19_ai.lookup_block(det.search, lookup_dir) if lookup_dir else ""
    return t19_ai.spl_excerpt(det.name, det.description, det.search, macros, lookups), "+lookup" if lookups else ""


def draft_requests(ctx: GenContext, ids: list[str], lookup_dir: Path | None,
                   extra: tuple[EventCategory, ...] = ()) -> list[dict]:
    dets, macros = sources(ctx)
    out = []
    for det_id in ids:
        det = dets[det_id]
        excerpt, suffix = excerpt_of(det, macros, lookup_dir)
        suffix += "+categories" if extra else ""
        out.append({
            "item_id": item_id(det_id), "detection_id": det_id, "task": t19.TASK_ID,
            "prompt_version": t19_ai.DRAFT_PROMPT_VERSION + suffix, "source_excerpt": excerpt,
            "messages": t19_ai.draft_messages(excerpt, extra),
        })
    return out


def cmd_draft(args: argparse.Namespace) -> None:
    ctx = GenContext.from_config()
    cands = candidates(args.candidates)
    ids = json.loads(args.ids.read_text())
    bad = [i for i in ids if cands.get(i, {}).get("subset") not in AI_SUBSETS]
    if bad:
        raise SystemExit(f"not AI-translation candidates: {bad}")
    path = args.run / "draft_requests.jsonl"
    if not path.exists():
        write_jsonl(path, draft_requests(ctx, ids, args.lookup_dir, CATEGORY_SETS[args.categories]))
    if args.dry_run:
        print(read_jsonl(path)[0]["messages"][1]["content"])
        return
    summary = run_votes(path, args.run / "draft", TRACK, t19_ai.draft_parser, t19_ai.draft_evidence_ok,
                        voters=["V1"])
    print(json.dumps(summary, indent=1))


# build --------------------------------------------------------------------------------


def cmd_build(args: argparse.Namespace) -> None:
    ctx = GenContext.from_config()
    cands = candidates(args.candidates)
    dets, _ = sources(ctx)
    requests = read_jsonl(args.run / "draft_requests.jsonl")
    votes = {v["item_id"]: v for v in read_jsonl(args.run / "draft" / "votes" / "votes.jsonl")}
    drafts: dict[str, t19.Draft] = {}
    results: dict[str, dict] = {}
    for req in requests:
        det_id = req["detection_id"]
        vote = votes.get(req["item_id"])
        res = results[det_id] = {"detection_id": det_id, "item_id": req["item_id"], "name": dets[det_id].name,
                                 "model_id": vote and vote["model_id"], "passed": False, "reason": None,
                                 "model_reason": None, "rule": None}
        if vote is None:
            res["reason"] = "no draft reply (API error)"
        elif vote.get("refused"):
            res["reason"] = "draft refused"
        elif not vote["parse_ok"]:
            res["reason"] = "draft reply did not parse"
        else:
            answer = vote["answer"]
            res["model_reason"], res["rule"] = answer.get("reason"), answer.get("rule")
            if not answer["expressible"]:
                res["reason"] = "drafter: not expressible"
            else:
                try:
                    drafts[det_id] = t19_ai.check_draft(str(answer["rule"]), CATEGORY_SETS[args.categories])
                except t19_ai.DraftRejected as exc:
                    res["reason"] = f"draft check: {exc}"
    items = build_items(ctx, args, drafts=drafts) if drafts else []
    built = {i.meta.source_id: i for i in items}
    for det_id in drafts:
        if det_id in built:
            results[det_id]["passed"] = True
        else:
            results[det_id]["reason"] = "pipeline: " + str(t19.LAST_DROPS.by_detection.get(dets[det_id].path))
    write_jsonl(args.run / "draft_results.jsonl", list(results.values()))
    write_jsonl(args.run / "pregate_items.jsonl", [pregate(i, cands[i.meta.source_id]) for i in items])
    print(json.dumps({"drafted": len(requests), "passed": len(items),
                      "pass_rate": round(len(items) / len(requests), 4),
                      "reasons": dict(Counter(r["reason"] for r in results.values() if r["reason"]))}, indent=1))


# fidelity -----------------------------------------------------------------------------


def gate_rows(path: Path) -> dict[str, dict]:
    return {r["item_id"]: r for r in read_jsonl(path / "gate_result.jsonl")}


def fidelity_requests(ctx: GenContext, run: Path, gate: Path, lookup_dir: Path | None,
                      extra: tuple[EventCategory, ...] = ()) -> list[dict]:
    dets, macros = sources(ctx)
    gated = gate_rows(gate)
    out = []
    for row in read_jsonl(run / "pregate_items.jsonl"):
        if not gated[row["id"]]["pass"]:
            continue
        det = dets[row["meta"]["source_id"]]
        spl, suffix = excerpt_of(det, macros, lookup_dir)
        suffix += "+categories" if extra else ""
        sigma = t19_ai.sigma_excerpt(json.loads(row["answer"])["rule"])
        out.append({
            "item_id": row["id"], "task": t19.TASK_ID, "subset": row["meta"]["extra"]["subset"],
            "prompt_version": t19_ai.FIDELITY_PROMPT_VERSION + suffix, "spl_part": spl, "sigma_part": sigma,
            "source_excerpt": f"{spl}\n\n{sigma}", "question": t19_ai.FIDELITY_QUESTION,
            "messages": t19_ai.fidelity_messages(spl, sigma, extra),
        })
    return out


def cmd_fidelity(args: argparse.Namespace) -> None:
    ctx = GenContext.from_config()
    path = args.run / f"{args.votes_dir}_requests.jsonl"
    if not path.exists():
        write_jsonl(path, fidelity_requests(ctx, args.run, args.gate, args.lookup_dir,
                                            CATEGORY_SETS[args.categories]))
    cfg = load_config()
    # Dec 10 decision: muse-wonder-1.0 is out of the substitute chain.
    cfg["substitutes"] = {"V2": ["V2_terra"]}
    cfg["voters"]["V3"]["max_tokens"] = t19_ai.V3_MAX_TOKENS
    voters = ["V1", "V2_terra", "V3"] if args.v2_terra else ["V1", "V2", "V3"]
    summary = run_votes(path, args.run / args.votes_dir, TRACK, t19_ai.fidelity_parser,
                        t19_ai.fidelity_evidence_ok, cfg=cfg, voters=voters)
    print(json.dumps(summary, indent=1))


# check --------------------------------------------------------------------------------


def cmd_check(args: argparse.Namespace) -> None:
    results = read_jsonl(args.run / "draft_results.jsonl")
    dvotes = read_jsonl(args.run / "draft" / "votes" / "votes.jsonl")
    fdir = args.run / args.votes_dir / "votes"
    fvotes = read_jsonl(fdir / "votes.jsonl")
    errors = read_jsonl(args.run / "draft" / "votes" / "call_errors.jsonl") + read_jsonl(fdir / "call_errors.jsonl")
    answered = [v for v in dvotes + fvotes if not v.get("refused")]
    refused = [v for v in dvotes + fvotes if v.get("refused")]
    n_calls = len(answered) + len(refused) + len(errors)
    parse_fail = [v for v in answered if not v["parse_ok"]]
    fanswered = [v for v in fvotes if not v.get("refused")]
    maj = majorities(fvotes, t19_ai.fidelity_label)
    v2_muse = [v for v in fvotes if v["voter"] == "V2" and v["model_id"] == "muse-spark-1.3"]
    cost: dict[str, float] = {p: 0.0 for p in SUBCAPS}
    for row in dvotes + fvotes:
        cost[row["provider"]] += row["cost_usd"]
    for row in errors:
        provider = "meta" if str(row.get("model_id", "")).startswith("muse") else (
            "baseten" if "deepseek" in str(row.get("model_id", "")) else "openai")
        cost[provider] += row.get("cost_usd") or 0.0
    earlier = {p: 0.0 for p in SUBCAPS}  # spend of vote folders that are not part of this check
    for name in args.also_spent:
        for row in read_jsonl(args.run / name / "votes" / "votes.jsonl"):
            earlier[row["provider"]] += row["cost_usd"]
    projected = {p: round(earlier[p] + c + c / len(results) * args.remaining, 4) for p, c in cost.items()}

    def share(k: int, n: int) -> float:
        return round(k / n, 4) if n else 0.0

    rules = {
        "usage_on_every_answered_call": all(v["usage"]["input_tokens"] > 0 for v in answered),
        "api_errors_share": share(len(errors), n_calls),
        "parse_failure_share": share(len(parse_fail), len(answered)),
        "evidence_ok_share": share(sum(v["evidence_ok"] for v in fanswered), len(fanswered)),
        "majority_share": share(sum(m["has_majority"] for m in maj), len(maj)),
        "translation_pass_rate": share(sum(r["passed"] for r in results), len(results)),
        "cost_usd": {p: round(c, 4) for p, c in cost.items()},
        "earlier_cost_usd": {p: round(c, 4) for p, c in earlier.items()},
        "projected_usd": projected,
    }
    verdict = {
        "usage": rules["usage_on_every_answered_call"],
        "api_errors": rules["api_errors_share"] <= 0.05,
        "parse_failures": rules["parse_failure_share"] <= 0.05,
        "evidence": bool(fanswered) and rules["evidence_ok_share"] >= 0.90,
        "majority": bool(maj) and rules["majority_share"] >= 0.70,
        "translation_pass_rate": rules["translation_pass_rate"] >= 0.30,
        "cost": all(projected[p] <= SUBCAPS[p] for p in SUBCAPS),
    }
    out = {
        "counts": {"detections": len(results), "calls": n_calls, "answered": len(answered),
                   "content_refused": len(refused), "errors": len(errors), "fidelity_votes": len(fanswered),
                   "items_voted": len(maj)},
        "measured": rules, "verdict": verdict, "passed": all(verdict.values()),
        "v2_muse_refused_share": share(sum(bool(v.get("refused")) for v in v2_muse), len(v2_muse)),
        "agreement": agreement_shares(maj) if maj else {},
        "refusals": refusal_counts(fvotes),
    }
    write_json(args.run / f"check_{args.votes_dir}.json", out)
    print(json.dumps(out, indent=1))


# finalize -----------------------------------------------------------------------------


def provisional(row: dict, gate: dict, *, label_source: str, agreement: str, drafting: list[str],
                prompt_version: str, extra: dict | None = None) -> Item:
    ex = dict(row["meta"]["extra"])
    subset, subject = ex.pop("subset"), ex.pop("subject")
    ex.update(extra or {})
    if gate.get("text_overlap_minor"):
        ex["text_overlap_minor"] = gate["text_overlap_minor"]
    return make_provisional_item(
        item_id=row["id"], task=row["task"], prompt=row["prompt"], answer=row["answer"],
        source=row["meta"]["source"], source_id=row["meta"]["source_id"], license=row["meta"]["license"],
        generator_version=row["meta"]["generator_version"], date=row["meta"]["date"], subset=subset,
        subject=subject, drafting_models=drafting, prompt_version=prompt_version, agreement=agreement,
        gate={"subject": "pass", "text": "pass", "gate_version": gate["gate_version"]},
        label_source=label_source, extra=ex,
    )


def cmd_finalize(args: argparse.Namespace) -> None:
    ctx = GenContext.from_config()
    dets, macros = sources(ctx)
    cands = candidates(args.candidates)
    draw_anchors(
        [{"item_id": item_id(i), "task": t19.TASK_ID, "subset": c["subset"]}
         for i, c in cands.items() if c["subset"] == "new_ai_translated"],
        args.track_dir,
    )
    test, held, rows = [], [], []

    source_rows = [(row, gate_rows(Path(gate_dir))[row["id"]])
                   for run, gate_dir in args.source for row in read_jsonl(Path(run) / "pregate_items.jsonl")]
    for row, gate in source_rows:
        if not gate["pass"]:
            continue
        test.append(provisional(row, gate, label_source="source_original", agreement="source_original",
                                drafting=[], prompt_version=SOURCE_PROMPT_VERSION))
        det = dets[row["meta"]["source_id"]]
        spl = t19_ai.spl_excerpt(det.name, det.description, det.search, macros)
        sigma = t19_ai.sigma_excerpt(json.loads(row["answer"])["rule"])
        rows.append({"item_id": row["id"], "task": t19.TASK_ID, "subset": row["meta"]["extra"]["subset"],
                     "source_excerpt": f"{spl}\n\n{sigma}", "question": SOURCE_QUESTION, "votes": [],
                     "majority_label": "", "agreement": "source_original", "label_source": "source_original",
                     "anchor": False})

    shares, all_votes, all_maj = [], [], []
    for run, gate_dir, votes_dir in args.ai:
        run, gate_dir = Path(run), Path(gate_dir)
        gate = gate_rows(gate_dir)
        requests = read_jsonl(run / f"{votes_dir}_requests.jsonl")
        votes = read_jsonl(run / votes_dir / "votes" / "votes.jsonl")
        maj = majorities(votes, t19_ai.fidelity_label)
        by_id = {m["item_id"]: m for m in maj}
        all_votes += votes
        all_maj += maj
        draft_model = {r["item_id"]: r["model_id"] for r in read_jsonl(run / "draft_results.jsonl")}
        draft_version = {r["item_id"]: r["prompt_version"] for r in read_jsonl(run / "draft_requests.jsonl")}
        vote_version = {r["item_id"]: r["prompt_version"] for r in requests}
        for row in read_jsonl(run / "pregate_items.jsonl"):
            m = by_id.get(row["id"])
            if m is None or not gate[row["id"]]["pass"]:
                continue
            judges = sorted({v["model_id"] for v in votes if v["item_id"] == row["id"] and not v.get("refused")})
            item = provisional(
                row, gate[row["id"]], label_source="ai_majority_pending_human", agreement=m["agreement"],
                drafting=[draft_model[row["id"]]],
                prompt_version=f"{draft_version[row['id']]}+{vote_version[row['id']]}",
                extra={"judge_models": judges, "fidelity_majority": m["majority_label"]},
            )
            yes = m["majority_label"] == "YES" and m["agreement"] in ("unanimous", "2_of_3")
            (test if yes else held).append(item)
        rows += review_rows(requests, votes, maj, anchor_item_ids=anchor_ids(args.track_dir))
    shares = agreement_shares(all_maj) if all_maj else {}

    out = args.track_dir / "builds" / args.build
    write_provisional(test, out / "t19_new_test.jsonl")
    write_provisional(held, out / "t19_held_not_in_test.jsonl")
    write_jsonl(out / "review_rows.jsonl", rows)
    from cybercti.benchlabel.sheets import export_review

    export_review(rows, args.track_dir, build=args.build, track=TRACK)
    summary = {
        "build": args.build,
        "test_items": len(test), "test_by_subset": dict(Counter(i.meta.extra["subset"] for i in test)),
        "held_items": len(held), "held_by_agreement": dict(Counter(
            f"{i.meta.extra['fidelity_majority']}:{i.meta.extra['agreement']}" for i in held)),
        "review_rows": len(rows), "anchor_rows": sum(r["anchor"] for r in rows),
        "agreement": shares, "refusals": refusal_counts(all_votes) if all_votes else {},
        "t19_total_with_frozen": 53 + len(test),
    }
    write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))


# human --------------------------------------------------------------------------------


def cmd_human(args: argparse.Namespace) -> None:
    """Turn the importer's decisions into the test file a person approved, and assembler decisions."""
    rows = {r["item_id"]: r for r in read_jsonl(args.build_dir / "review_rows.jsonl")}
    items = {json.loads(x)["id"]: json.loads(x)
             for name in ("t19_new_test.jsonl", "t19_held_not_in_test.jsonl")
             for x in (args.build_dir / name).read_text(encoding="utf-8").splitlines() if x}
    in_test = {json.loads(x)["id"]
               for x in (args.build_dir / "t19_new_test.jsonl").read_text(encoding="utf-8").splitlines() if x}
    decisions = []
    for d in read_jsonl(args.decisions):
        row = rows[d["item_id"]]
        outcome = t19_ai.human_outcome({**d, "majority_label": row["majority_label"]}, row["label_source"])
        decisions.append({**d, "decision": outcome, "corrected_label": "", "sheet_decision": d["decision"],
                          "sheet_corrected_label": d.get("corrected_label")})
    accepted = {d["item_id"] for d in decisions if d["decision"] == "accept"}
    keep = [items[i] for i in sorted(in_test | accepted)]
    write_provisional(keep, args.out / "t19_items_for_assembly.jsonl")
    write_jsonl(args.out / "assembler_decisions.jsonl", decisions)
    print(json.dumps({"items_for_assembly": len(keep), "decisions": dict(Counter(d["decision"] for d in decisions))}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        return p

    for name, fn in (("source", cmd_source), ("draft", cmd_draft), ("build", cmd_build),
                     ("fidelity", cmd_fidelity), ("check", cmd_check)):
        p = add(name, fn)
        p.add_argument("--run", type=Path, required=True)
        if name in ("source", "draft", "build"):
            p.add_argument("--candidates", type=Path, required=True)
        if name in ("source", "draft", "build", "fidelity"):
            p.add_argument("--categories", choices=sorted(CATEGORY_SETS), default="none")
        if name in ("draft", "fidelity"):
            p.add_argument("--lookup-dir", type=Path)
        if name in ("source", "build"):
            p.add_argument("--log-root", type=Path, action="append", default=[])
        if name == "draft":
            p.add_argument("--ids", type=Path, required=True)
            p.add_argument("--dry-run", action="store_true")
        if name == "fidelity":
            p.add_argument("--gate", type=Path, required=True)
            p.add_argument("--v2-terra", action="store_true")
        if name in ("fidelity", "check"):
            p.add_argument("--votes-dir", default="fidelity")
        if name == "check":
            p.add_argument("--remaining", type=int, required=True, help="detections left after this run")
            p.add_argument("--also-spent", action="append", default=[], help="earlier vote folder of this run")
    p = add("finalize", cmd_finalize)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--track-dir", type=Path, required=True)
    p.add_argument("--build", required=True)
    p.add_argument("--source", nargs=2, action="append", default=[], metavar=("RUN", "GATE"))
    p.add_argument("--ai", nargs=3, action="append", default=[], metavar=("RUN", "GATE", "VOTES_DIR"))
    p = add("human", cmd_human)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--decisions", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
