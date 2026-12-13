"""Behavioural cross-check of the AI-translated t19 items (benchmark scale-up, task D, part 2).

A model that did not draft translates the same search with the stored draft request. Both
rules (the item's gold draft and the new one) run on the same events with the t19 matcher.
An item is accepted when both match exactly the same events.

The events are the ones the t19 generator evaluates for the item, recorded by wrapping its
matcher while the item is rebuilt: every event of the item's category in its attack logs,
and every normal candidate before gold hits are removed (a superset of the stored 500).

Steps (never overwrite; run through Slurm only):

    estimate    cost estimate and ledger status, no paid call
    translate   one translation per item through the kit's runner (--limit for a first batch)
    compare     rebuild the events, run both rules, write results.jsonl and summary.json

Test material only, never training data.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

from cybercti.benchlabel.config import load_config
from cybercti.benchlabel.ledger import Ledger, utc_now
from cybercti.benchlabel.votes import read_jsonl, run_votes
from cybercti.data import t19_ai
from cybercti.data.attack_data import SOURCE_NAME as ATTACK_DATA_SOURCE
from cybercti.data.attack_data import load_sysmon_events
from cybercti.data.config import GenContext
from cybercti.data.t19_categories import SYSMON_NEW, WINDOWS_B2, load_category_events
from cybercti.tasks import t19

TRACK = "D"
PHASE2 = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2")
TD = PHASE2 / "track_D"
OUT = TD / "behavioural_v1"
BUILD = TD / "builds" / "full3" / "t19_new_test.jsonl"
RUNS = {"pilot": (), "scale": (), "run_a": (), "b1_pilot2": SYSMON_NEW, "b1_scale": SYSMON_NEW,
        "b2_pilot": WINDOWS_B2, "b2_scale": WINDOWS_B2}
LOG_ROOTS = [TD / f"fetched_2026-12-10{s}" for s in ("", "_b", "_c", "_d", "_e")]
MAX_TOKENS = 32768  # pilot_rules_v2.md; the drafts used 8192 with gpt-6.2-sol
MAX_RUN_USD = 5.0
NORMAL_MATCH_ITEMS = ("3ffbd4d4", "10c3850e", "26f86252", "d7369bf5", "64d5263e", "c2998141")
LOOK_TWICE_ITEMS = ("f52b55ce", "d6dc231e", "6962e59a")
FALLBACK = "V2_glm"


def items_and_drafts() -> dict[str, dict]:
    """The 61 AI items of the build, each with its stored draft request and draft result."""
    build = {r["id"]: r for r in read_jsonl(BUILD)}
    ai = {i for i, r in build.items() if r["meta"]["extra"]["label_source"] == "ai_majority_pending_human"}
    out: dict[str, dict] = {}
    for run, extra in RUNS.items():
        requests = {r["item_id"]: r for r in read_jsonl(TD / run / "draft_requests.jsonl")}
        for res in read_jsonl(TD / run / "draft_results.jsonl"):
            if res["passed"] and res["item_id"] in ai:
                if res["item_id"] in out:
                    raise SystemExit(f"{res['item_id']} drafted in two runs")
                out[res["item_id"]] = {"run": run, "extra": extra, "item": build[res["item_id"]],
                                       "request": requests[res["item_id"]], "draft": res}
    if set(out) != ai or len(ai) != 61:
        raise SystemExit(f"expected 61 AI items, build has {len(ai)}, drafts cover {len(out)}")
    return out


def run_config() -> tuple[dict, float]:
    """The kit config with this run's V3 output limit and a Track D cap of spent + 5 USD."""
    cfg = load_config()
    cfg["substitutes"] = {}
    cfg["voters"]["V3"]["max_tokens"] = MAX_TOKENS
    cfg["alternates"][FALLBACK]["max_tokens"] = MAX_TOKENS
    spent = Ledger.from_config(cfg, "baseten").status()["tracks"][TRACK]["settled"]
    start = OUT / "baseten_track_D_spent_at_start.json"
    if start.exists():
        spent = json.loads(start.read_text())["spent_usd"]
    caps = cfg["providers"]["baseten"]["track_caps"]
    caps[TRACK] = min(caps[TRACK], spent + MAX_RUN_USD)
    return cfg, spent


def cmd_estimate(args: argparse.Namespace) -> None:
    cfg = load_config()
    rows = items_and_drafts()
    price = cfg["models"][cfg["voters"]["V3"]["model"]]
    seen = []
    for path in sorted(TD.glob("*/fidelity*/votes/votes.jsonl")):
        seen += [v for v in read_jsonl(path) if v["voter_name"] == "V3" and not v.get("refused")]
    out_tokens = sorted(v["usage"]["output_tokens"] for v in seen)
    in_tokens = sum(sum(len(m["content"]) for m in r["request"]["messages"]) / 3 for r in rows.values())

    def usd(per_call_out: float) -> float:
        return round((in_tokens * price["input"] + len(rows) * per_call_out * price["output"]) / 1e6, 4)

    mean = sum(out_tokens) / len(out_tokens)
    p90 = out_tokens[int(0.9 * len(out_tokens))]
    print(json.dumps({
        "items": len(rows), "input_tokens_est": int(in_tokens), "v3_votes_measured": len(seen),
        "v3_output_tokens_mean": int(mean), "v3_output_tokens_p90": p90,
        "estimate_usd_mean": usd(mean), "estimate_usd_p90": usd(p90),
        "ledger": Ledger.from_config(cfg, "baseten").status(),
    }, indent=1))


def cmd_translate(args: argparse.Namespace) -> None:
    rows = items_and_drafts()
    cfg, spent = run_config()
    voter = FALLBACK if args.fallback else "V3"
    folder = OUT / ("translate_fallback" if args.fallback else "translate")
    folder.mkdir(parents=True, exist_ok=True)
    start = OUT / "baseten_track_D_spent_at_start.json"
    if not start.exists():
        with open(start, "x", encoding="utf-8") as fh:
            json.dump({"spent_usd": spent, "date_utc": utc_now()}, fh)
    requests = [r["request"] for r in rows.values()]
    if args.fallback:  # only items DeepSeek gave no answer for (API error or content refusal)
        answered = {v["item_id"] for v in read_jsonl(OUT / "translate" / "votes" / "votes.jsonl")
                    if not v.get("refused")}
        requests = [r for r in requests if r["item_id"] not in answered]
    path = folder / "requests.jsonl"
    if not path.exists():
        with open(path, "x", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in requests)
    summary = run_votes(path, folder, TRACK, t19_ai.draft_parser, t19_ai.draft_evidence_ok, cfg=cfg,
                        voters=[voter], limit=args.limit)
    total = Ledger.from_config(cfg, "baseten").status()["tracks"][TRACK]["settled"]
    print(json.dumps({"run": summary, "track_D_spent_now": total, "this_task_usd": round(total - spent, 4)},
                     indent=1))


def category_filter(category: str, extra: tuple) -> object:
    for c in extra:
        if c.name == category:
            return lambda ev: ev["EventID"] in c.event_ids
    return t19._category_filter(category)


def rebuild_events(ctx: GenContext, rows: dict[str, dict]) -> dict[str, tuple[list, list]]:
    """item_id -> (attack log events, normal candidates), recorded from the generator itself."""
    log_roots = [ctx.source_dir(ATTACK_DATA_SOURCE) / "logs", *LOG_ROOTS]
    real = t19.compile_rule
    out: dict[str, tuple[list, list]] = {}
    for extra in (RUNS["pilot"], SYSMON_NEW, WINDOWS_B2):
        group = {r["item"]["meta"]["source_id"]: r for r in rows.values() if r["extra"] == extra}
        drafts = {d: t19_ai.check_draft(r["draft"]["rule"], extra) for d, r in group.items()}
        calls: dict[str, list] = {}

        def recording(rule_yaml: str, calls: dict[str, list] = calls):
            match = real(rule_yaml)
            reference = yaml.safe_load(rule_yaml)["references"][0]
            log = calls[reference] = []

            def f(event):
                log.append(event)
                return match(event)

            return f

        t19.compile_rule = recording
        try:
            built = t19.generate(ctx, content_channel=True, any_declared_source=True, extra_log_roots=LOG_ROOTS,
                                 extra_categories=extra, drafts=drafts)
        finally:
            t19.compile_rule = real
        by_source = {i.meta.source_id: i for i in built}
        for det_id, r in group.items():
            stored, item = r["item"], by_source[det_id]
            ex = stored["meta"]["extra"]
            for key in ("attack_events", "normal_events", "attack_logs", "normal_gold_hits_dropped"):
                if item.meta.extra[key] != ex[key]:
                    raise SystemExit(f"{stored['id']}: rebuilt {key} differs from the stored item")
            events = []
            for p in ex["attack_logs"]:
                file = next(root / p for root in log_roots if (root / p).is_file())
                events += load_sysmon_events(file) + load_category_events(file, tuple(extra))
            n_attack = sum(map(category_filter(drafts[det_id].category, extra), events))
            reference = f"https://github.com/splunk/security_content/blob/develop/{ex['detection_path']}"
            log = calls[reference]
            attack, normal = log[:n_attack], log[n_attack:]
            gold = real(json.loads(stored["answer"])["rule"])
            if sum(map(gold, normal)) != ex["normal_gold_hits_dropped"]:
                raise SystemExit(f"{stored['id']}: recorded normal candidates do not reproduce the gold hits")
            out[stored["id"]] = (attack, normal)
    return out


def short(event: dict) -> dict:
    return {k: str(v)[:200] for k, v in event.items()}


def diff(events: list, gold, new) -> dict:
    """Distinct events and which of the two rules matches each."""
    distinct = {t19._event_key(e): e for e in events}
    hits = {k: (bool(gold(e)), bool(new(e))) for k, e in distinct.items()}
    only_gold = [k for k, (g, n) in hits.items() if g and not n]
    only_new = [k for k, (g, n) in hits.items() if n and not g]
    return {
        "events": len(distinct), "gold_matches": sum(g for g, _ in hits.values()),
        "new_matches": sum(n for _, n in hits.values()), "only_gold": len(only_gold), "only_new": len(only_new),
        "only_gold_examples": [short(distinct[k]) for k in sorted(only_gold)[:3]],
        "only_new_examples": [short(distinct[k]) for k in sorted(only_new)[:3]],
    }


def regate_flags(path: Path | None) -> dict[str, list]:
    out: dict[str, list] = {}
    for f in read_jsonl(path) if path else []:
        out.setdefault(f["item_id"], []).append({k: f.get(k) for k in ("severity", "rule", "set", "reason")})
    return out


def cmd_compare(args: argparse.Namespace) -> None:
    if args.regate and not args.regate.is_file():
        raise SystemExit(f"no re-gate flags file at {args.regate}")
    ctx = GenContext.from_config()
    rows = items_and_drafts()
    events = rebuild_events(ctx, rows)
    votes = {v["item_id"]: v for v in read_jsonl(OUT / "translate" / "votes" / "votes.jsonl") if not v.get("refused")}
    for v in read_jsonl(OUT / "translate_fallback" / "votes" / "votes.jsonl"):
        if not v.get("refused"):
            votes.setdefault(v["item_id"], v)
    regate = regate_flags(args.regate)
    results = []
    for item_id, r in rows.items():
        ex = r["item"]["meta"]["extra"]
        short_id = r["item"]["meta"]["source_id"][:8]
        flags = []
        if short_id in NORMAL_MATCH_ITEMS:
            flags.append("gold_matched_normal_events")
        if short_id in LOOK_TWICE_ITEMS:
            flags.append("track_d_look_twice")
        if item_id in regate:
            flags.extend(sorted({f"regate_{f['severity']}" for f in regate[item_id]}))
        vote = votes.get(item_id)
        gold_draft = t19_ai.check_draft(r["draft"]["rule"], r["extra"])
        res = {"item_id": item_id, "name": ex["detection_name"], "run": r["run"], "outcome": "translator_failed",
               "reason": None, "flags": flags, "regate": regate.get(item_id, []),
               "translator_model": vote and vote["model_id"], "prompt_version": vote and vote["prompt_version"],
               "translated_utc": vote and vote["date_utc"], "gold_category": gold_draft.category,
               "new_category": None, "gold_rule": r["draft"]["rule"], "new_rule": None, "new_reason": None,
               "attack": None, "normal": None, "stored_attack_matched": None, "stored_normal_matched": None}
        results.append(res)
        if vote is None:
            res["reason"] = "no reply"
            continue
        if not vote["parse_ok"]:
            res["reason"] = "reply did not parse"
            continue
        answer = vote["answer"]
        res["new_rule"], res["new_reason"] = answer.get("rule"), answer.get("reason")
        if not answer["expressible"]:
            res["reason"] = "translator: not expressible"
            continue
        try:
            new_draft = t19_ai.check_draft(str(answer["rule"]), r["extra"])
            match_new = t19.compile_rule(yaml.safe_dump({"detection": new_draft.detection}, sort_keys=False))
            for e in events[item_id][0] + events[item_id][1]:
                match_new(e)
        except Exception as exc:  # noqa: BLE001 - any check or matcher error is a conversion failure
            res["reason"] = f"rule did not convert: {type(exc).__name__}: {exc}"[:300]
            continue
        res["new_category"] = new_draft.category
        in_category = category_filter(new_draft.category, r["extra"])

        def new(e, match=match_new, keep=in_category):
            return keep(e) and match(e)

        gold = t19.compile_rule(json.loads(r["item"]["answer"])["rule"])
        if not all(map(gold, ex["attack_events"])) or any(map(gold, ex["normal_events"])):
            raise SystemExit(f"{item_id}: gold rule does not reproduce its stored events")
        attack, normal = events[item_id]
        res["attack"], res["normal"] = diff(attack, gold, new), diff(normal, gold, new)
        res["stored_attack_matched"] = f"{sum(map(new, ex['attack_events']))}/{len(ex['attack_events'])}"
        res["stored_normal_matched"] = f"{sum(map(new, ex['normal_events']))}/{len(ex['normal_events'])}"
        different = sum(res[v][k] for v in ("attack", "normal") for k in ("only_gold", "only_new"))
        if t19._base_cat(new_draft.category) != t19._base_cat(gold_draft.category):
            res["outcome"], res["reason"] = "disagree", "different log source"
        elif different:
            res["outcome"], res["reason"] = "disagree", "different event sets"
        else:
            res["outcome"] = "accept"
    outcomes = Counter(x["outcome"] for x in results)
    review = outcomes["disagree"] + outcomes["translator_failed"]
    summary = {
        "date_utc": utc_now(), "items": len(results), "outcomes": dict(outcomes),
        "disagree_reasons": dict(Counter(x["reason"] for x in results if x["outcome"] == "disagree")),
        "translator_failed_reasons": dict(Counter(x["reason"].split(":")[0] if x["reason"].startswith("rule did not")
                                                  else x["reason"]
                                                  for x in results if x["outcome"] == "translator_failed")),
        "translator_models": dict(Counter(str(x["translator_model"]) for x in results)),
        "stored_events_only_disagree": sum(
            1 for x in results if x["attack"] and (
                x["stored_attack_matched"].split("/")[0] != x["stored_attack_matched"].split("/")[1]
                or x["stored_normal_matched"].split("/")[0] != "0")),
        "flags": dict(Counter(f for x in results for f in x["flags"])),
        "accept_with_flag": sum(1 for x in results if x["outcome"] == "accept" and x["flags"]),
        "accept_to_check": sum(1 for x in results if x["outcome"] == "accept"
                               and {"gold_matched_normal_events", "regate_fail"} & set(x["flags"])),
        "review_items": review, "review_hours": [round(review * 8 / 60, 2), round(review * 10 / 60, 2)],
        "regate_flags_file": str(args.regate) if args.regate else None,
        "draft_prompt_version": t19_ai.DRAFT_PROMPT_VERSION, "max_tokens": MAX_TOKENS,
    }
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=False)
    with open(out / "results.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in results)
    with open(out / "summary.json", "x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))
    for x in results:
        if x["outcome"] != "accept" or x["flags"]:
            a, n = x["attack"] or {}, x["normal"] or {}
            print(x["item_id"].split("_")[2][:8], x["outcome"], x["reason"], x["flags"],
                  f"attack -{a.get('only_gold')} +{a.get('only_new')}",
                  f"normal -{n.get('only_gold')} +{n.get('only_new')}", x["name"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("estimate").set_defaults(fn=cmd_estimate)
    p = sub.add_parser("translate")
    p.set_defaults(fn=cmd_translate)
    p.add_argument("--limit", type=int)
    p.add_argument("--fallback", action="store_true")
    p = sub.add_parser("compare")
    p.set_defaults(fn=cmd_compare)
    p.add_argument("--regate", type=Path)
    p.add_argument("--name", required=True)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
