#!/usr/bin/env python
"""Accept the new Track B items (Attribution t15, Actor profile t18) on their ATT&CK source labels.

User decision of Dec 11: no human review sheet for Track B. Every new item runs the automatic
checks; a re-gate fail or a failed check drops the item, everything else is accepted without
review. Nothing is changed in the build or in earlier outputs; every output is a new file.

    check  --out DIR   verdicts for all new items (no files written when --dry-run)
    spot   --out DIR   optional seeded spot-check sheet of 10 accepted items per task

Run through srun on the prod partition.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchmark_scaleup_track_b as tb

from cybercti.benchlabel.items import validate_provisional, write_provisional
from cybercti.benchlabel.review import sha256_file
from cybercti.schema import Item

PHASE2 = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2")
TRACK = PHASE2 / "track_B"
ITEM_FILES = [TRACK / "run3/provisional_3/t15_new.jsonl", TRACK / "run3/provisional_3/t18_new.jsonl",
              TRACK / "run4/provisional/t18_new.jsonl", TRACK / "run5/provisional/t18_new.jsonl"]
BUILD = PHASE2 / "benchmark_v2_provisional/rv_abd_20261210e/tasks"
FLAGS = PHASE2 / "regate_v5/20261211T044413Z/flags.jsonl"
STIX = Path(tb.RAW_DIR) / "catalogs/attack/enterprise-attack.json"
WORDS = "/usr/share/dict/words"
UNNAMEABLE = ("G1056", "G1058", "G1050")
SPOT_SEED = 20261211
SPOT_N = 10
VERSION = "srcgt_v1"
# Software run3 left out because the gate found the names in training.
SEEN_SOFTWARE = ["Havoc", "BOOKWORM", "Embargo", "LAMEHUG", "PROMPTSTEAL", "CRASHPAD"]


def new_items() -> list[Item]:
    return [Item.model_validate(r) for f in ITEM_FILES for r in tb.read_jsonl(f)]


def technique_created() -> dict[str, str]:
    out = {}
    for o in json.loads(STIX.read_text(encoding="utf-8"))["objects"]:
        if o.get("type") != "attack-pattern":
            continue
        for ref in o.get("external_references", []):
            if ref.get("source_name") == "mitre-attack":
                out[ref["external_id"]] = o["created"][:10]
    return out


def dossier_lines(item: Item) -> dict[str, str]:
    body = item.prompt[1].content.split("Dossier:\n", 1)[1]
    return dict(line.split(": ", 1) for line in body.split("\n") if line)


def target_names(item: Item, attack) -> list[str]:
    ex = item.meta.extra
    kind = ex["target_kind"]
    if kind == "group":
        return tb.group_names(attack, set(tb.t15.associated_group_ids(attack, ex["target_group_id"])))
    if kind == "software":
        return tb.entity_names(attack, [ex["target_software_id"]])
    names = tb.entity_names(attack, [ex["target_campaign_id"]])
    for g in ex.get("attributed_group_ids", []):
        names += tb.group_names(attack, set(tb.t15.associated_group_ids(attack, g)))
    return names


def extra_checks(item: Item, attack, users, post_soft) -> tuple[list[str], dict]:
    """Automatic forms of the sheet columns that ``check_item`` does not cover."""
    ex = item.meta.extra
    fails: list[str] = []
    info: dict = {}
    user = item.prompt[1].content
    shown = user.split("\n\nReply format:", 1)[0] if item.task == "t15" else user.split("Dossier:\n", 1)[1]
    ids = sorted(set(tb.re.findall(r"\bT\d{4}(?:\.\d{3})?\b", shown)))
    if ids:
        fails.append("technique_id_in_text")
        info["technique_ids_in_text"] = ids
    if ex.get("known_limit") or ex.get("unique_software_mentioned"):
        fails.append("unique_software_leaks_answer")
    if item.task == "t15":
        # software_name_leak. Software bundles mask solo and post-cutoff software (check_item
        # covers that). The other subsets keep the frozen format, where only software that the
        # answer group alone uses gives the answer away (unique_software_leaks_answer).
        gids = frozenset(ex["masked_group_ids"])
        solo = tb.solo_software(users, gids)
        protected = tb.group_names(attack, gids)
        bad, _ = tb.mask_violations(shown, tb.entity_names(attack, solo) + solo, protected)
        if bad:
            fails.append("software_name_leak")
            info["solo_software_leaks"] = bad
        shared = sorted(set(post_soft) - set(solo))
        named, _ = tb.mask_violations(shown, tb.entity_names(attack, shared), protected)
        if named:
            info["names_post_cutoff_software_shared_by_groups"] = named
        return fails, info
    lines = dossier_lines(item)
    targets = {s for s, t in ex["sentence_techniques"].items() if t}
    names = target_names(item, attack)
    hits = {}
    for sid, text in lines.items():
        if sid in targets:
            continue
        bad, _ = tb.mask_violations(text, names, [])
        if bad:
            hits[sid] = bad
    if hits:
        fails.append("distractor_names_target")
        info["distractor_names_target"] = hits
    dup = sorted(s for s in lines if s not in targets and lines[s] in {lines[t] for t in targets})
    if dup:
        fails.append("distractor_equals_target")
        info["distractor_equals_target"] = dup
    info["target_lines_without_target_name"] = sum(
        1 for s in targets if not tb.mask_violations(lines[s], names, [])[0])
    if ex["target_kind"] != "software":
        seen, _ = tb.mask_violations("\n".join(lines[s] for s in targets), SEEN_SOFTWARE, [])
        if seen:
            info["target_lines_name_seen_software"] = seen
    return fails, info


def cmd_check(args: argparse.Namespace) -> None:
    out = Path(args.out)
    ctx = tb.load_ctx()
    attack = tb.require_attack(ctx)
    users = tb.t15.software_users(attack)
    post_soft = tb.post_cutoff_software(attack)
    words = {w.strip().lower() for w in Path(WORDS).read_text(encoding="utf-8").splitlines() if w.strip()}
    frozen = {t: tb.read_jsonl(Path(tb.FROZEN_DIR) / f"{t}_test.jsonl") for t in ("t15", "t18")}
    frozen_ids = {r["id"] for rows in frozen.values() for r in rows}
    items = new_items()
    assert len(items) == 213 and len({i.id for i in items}) == 213, len(items)
    built = {r["id"]: r for t in ("t15", "t18") for r in tb.read_jsonl(BUILD / f"{t}_test.jsonl")
             if r["meta"]["extra"]["subset"] != "frozen_v1"}
    assert set(built) == {i.id for i in items}, "item files differ from the build"
    assert all(built[i.id]["answer"] == i.answer
               and built[i.id]["prompt"] == [m.model_dump() for m in i.prompt] for i in items), "build differs"
    prompts = Counter(r["prompt"][1]["content"] for rows in frozen.values() for r in rows)
    prompts.update(i.prompt[1].content for i in items)

    regate: dict[str, list[dict]] = defaultdict(list)
    for f in tb.read_jsonl(FLAGS):
        if f["task"] in ("t15", "t18"):
            regate[f["item_id"]].append(f)
    assert set(regate) <= set(built)
    created = technique_created()

    verdicts, checks = [], []
    for item in items:
        ex = item.meta.extra
        res = tb.check_item(item, attack, ctx.catalogs, users, frozen_ids, post_soft, words)
        fails = list(res["fails"])
        try:
            validate_provisional(item, frozen_ids)
        except Exception as exc:  # noqa: BLE001
            fails.append(f"provisional: {exc}")
        more, info = extra_checks(item, attack, users, post_soft)
        fails += more
        if prompts[item.prompt[1].content] > 1:
            fails.append("duplicate_prompt")
        checks.append({**res, **info, "fails": fails, "ok": not fails})

        mine = regate.get(item.id, [])
        failed = [f for f in mine if f["severity"] == "fail"]
        flags: list[str] = []
        if item.task == "t15" and ex["cluster"] in UNNAMEABLE:
            flags.append("unnameable_group")
        if any(f["severity"] == "minor" for f in mine):
            flags.append("regate_text_overlap_minor")
        if any(f["severity"] == "reported_not_counted" for f in mine):
            flags.append("regate_bare_id_reported")
        if ex.get("text_overlap_minor"):
            flags.append("gate_text_overlap_minor")
        if ex["subset"] == "new_attack_t18_leftover":
            flags.append(f"leftover_dossier_targets_{len(ex['target_rel_ids'])}")
        for key, flag in (("names_post_cutoff_software_shared_by_groups", "names_shared_software"),
                          ("target_lines_without_target_name", "target_sentence_without_target_name"),
                          ("target_lines_name_seen_software", "target_sentence_names_software_seen_in_training")):
            if info.get(key):
                flags.append(flag)
        late = []
        if item.task == "t18":
            gold = sorted({c["technique"] for c in json.loads(item.answer)["claims"]})
            late = [t for t in gold if created.get(t, "") >= tb.CUT]
            if late:
                flags.append("gold_technique_created_after_cutoff")

        if failed:
            outcome = "drop"
            reason = "regate_fail: " + ", ".join(sorted({f"{f['rule']} {f['key']} in {f['set']}" for f in failed}))
        elif fails:
            outcome, reason = "drop", "check_fail: " + ", ".join(fails)
        else:
            outcome, reason = "accept", "all automatic checks pass"
        row = {"item_id": item.id, "task": item.task, "subset": ex["subset"], "cluster": ex["cluster"],
               "outcome": outcome, "reason": reason, "flags": flags, "label_source": ex["label_source"],
               "regate": sorted({f"{f['severity']}:{f['rule']}:{f['set']}:{f['key']}" for f in mine})}
        if late:
            row["gold_techniques_after_cutoff"] = late
            row["n_gold_techniques"] = len(json.loads(item.answer)["claims"])
        verdicts.append(row)

    count = {t: dict(Counter(v["outcome"] for v in verdicts if v["task"] == t)) for t in ("t15", "t18")}
    late_rows = [v for v in verdicts if "gold_techniques_after_cutoff" in v]
    report = {
        "counts": count,
        "drops": {v["item_id"]: v["reason"] for v in verdicts if v["outcome"] == "drop"},
        "check_fails": {c["item_id"]: c["fails"] for c in checks if c["fails"]},
        "flags": {t: dict(Counter(f for v in verdicts if v["task"] == t for f in v["flags"])) for t in ("t15", "t18")},
        "weak_names_hit": sum(1 for c in checks if c.get("weak_names_hit")),
        "target_lines_without_target_name": {c["item_id"]: c["target_lines_without_target_name"] for c in checks
                                             if c.get("target_lines_without_target_name")},
        "post_cutoff_gold": {"items": len(late_rows),
                             "all_gold_post_cutoff": sorted(
                                 v["item_id"] for v in late_rows
                                 if len(v["gold_techniques_after_cutoff"]) == v["n_gold_techniques"]),
                             "techniques": dict(Counter(t for v in late_rows
                                                        for t in v["gold_techniques_after_cutoff"]))},
        "T1680_created": created.get("T1680"),
    }
    print(json.dumps(report, indent=1))
    if args.dry_run:
        return

    out.mkdir(parents=True, exist_ok=False)
    tb.write_jsonl(out / "verdicts.jsonl", verdicts)
    tb.write_jsonl(out / "check_items.jsonl", checks)
    # Only rejects: an accept row would make the assembler record a human review that did not happen.
    tb.write_jsonl(out / "decisions.jsonl",
                   ({"item_id": v["item_id"], "task": v["task"], "decision": "reject", "corrected_label": None,
                     "reviewer": f"auto:{VERSION}", "note": v["reason"]}
                    for v in verdicts if v["outcome"] == "drop"))
    by_id = {v["item_id"]: v for v in verdicts}
    kept: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        v = by_id[item.id]
        if v["outcome"] == "drop":
            continue
        row = json.loads(item.model_dump_json())
        row["meta"]["extra"]["review_status"] = "accepted_without_review"
        if v["flags"]:
            row["meta"]["extra"]["srcgt_flags"] = v["flags"]
        if regate.get(item.id):
            row["meta"]["extra"]["regate_flag"] = "; ".join(v["regate"])
        kept[item.task].append(row)
    written = {t: write_provisional(rows, out / "items" / f"{t}_new.jsonl", frozen_ids)
               for t, rows in sorted(kept.items())}
    limits = [{"task": v["task"], "item_id": v["item_id"], "known_limit": "unnameable_group",
               "detail": "answer group not nameable from training; report Attribution with and without"}
              for v in verdicts if v["outcome"] != "drop" and "unnameable_group" in v["flags"]]
    limits += [{"task": v["task"], "item_id": v["item_id"], "known_limit": "gold_technique_created_after_cutoff",
                "detail": "every gold technique ATT&CK created after the cutoff: "
                          + ", ".join(v["gold_techniques_after_cutoff"])}
               for v in verdicts if v["outcome"] != "drop" and v["item_id"] in report["post_cutoff_gold"][
                   "all_gold_post_cutoff"]]
    tb.write_jsonl(out / "known_limits_new.jsonl", limits)
    inputs = ITEM_FILES + [FLAGS, STIX, BUILD / "t15_test.jsonl", BUILD / "t18_test.jsonl",
                           TRACK / "known_limits.jsonl"]
    summary = {"version": VERSION, "git_commit": tb.git_commit(), "items": len(items), "written": written,
               "inputs": {str(p): sha256_file(p) for p in inputs}, **report}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


def cmd_spot(args: argparse.Namespace) -> None:
    from cybercti.benchlabel.sheets import export_review

    out = TRACK / "review" / args.build
    items = [r for t in ("t15", "t18") for r in tb.read_jsonl(Path(args.out) / "items" / f"{t}_new.jsonl")]
    by_id = {r["id"]: r for r in items}
    rows = []
    for task in ("t15", "t18"):
        pool = sorted(i for i, r in by_id.items() if r["task"] == task)
        chosen = sorted(random.Random(f"{SPOT_SEED}:{task}").sample(pool, SPOT_N))
        # review_row with anchor=False: the label is shown (source labels, nothing is blind)
        rows += [tb.review_row(by_id[i], False) for i in chosen]
    out.mkdir(parents=True, exist_ok=False)
    tb.write_jsonl(out / "review_rows.jsonl", rows)
    res = {"git_commit": tb.git_commit(), "seed": SPOT_SEED, "n_per_task": SPOT_N,
           "rule": "Random(f'{seed}:{task}').sample(sorted accepted ids, 10)", "from": args.out,
           "item_ids": [r["item_id"] for r in rows], "exports": {}}
    for task in ("t15", "t18"):
        res["exports"][task] = export_review([r for r in rows if r["task"] == task], TRACK, build=args.build,
                                             track=f"B_{task}")
    (out / "export_summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("seed", "item_ids")}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--out", default=str(TRACK / VERSION))
    c.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("spot")
    s.add_argument("--out", default=str(TRACK / VERSION))
    s.add_argument("--build", default="spot10_v1")
    args = ap.parse_args(argv)
    {"check": cmd_check, "spot": cmd_spot}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
