"""Reduced review sheets and the step after import (Dec 11). CPU only, no API calls.

    variants  counts and hours of the rule as written and of the two smaller variants
    export    the reduced sheets (``--out-root`` for a dry run, ``--final`` next to the full sheets)
    assign    after ``python -m cybercti.benchlabel import``: put every new item in one bucket,
              write the assembler inputs and, with ``--build-id``, assemble

Every output is a new file or folder; nothing is overwritten.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import subprocess
from collections import Counter
from pathlib import Path

from cybercti.benchlabel import reduced
from cybercti.benchlabel.sheets import export_review, read_csv
from cybercti.benchlabel.votes import read_jsonl

REPO = Path(__file__).resolve().parents[1]
P2 = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2")
FROZEN_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks")
SUFFIX = "_reduced_v1"
# (track, full sheet build, review rows of the full build)
SOURCES = [
    ("A", "new_kev_ai_human_verified", "track_A/review/new_kev_ai_human_verified_rows/review_rows.jsonl"),
    ("B", "scale", "track_B/review/scale/review_rows.jsonl"),
    ("B", "t18_ext", "track_B/review/t18_ext/review_rows.jsonl"),
    ("B", "t18_new_evidence", "track_B/review/t18_new_evidence/review_rows.jsonl"),
    ("D", "full3", "track_D/review/review_rows_full3.jsonl"),
]
ITEM_FILES = {
    "A": ["track_A/hv/b1/final/items.jsonl"],
    "B": ["track_B/run3/provisional_3/t15_new.jsonl", "track_B/run3/provisional_3/t18_new.jsonl",
          "track_B/run4/provisional/t18_new.jsonl", "track_B/run5/provisional/t18_new.jsonl"],
    "D": ["track_D/builds/full3/t19_new_test.jsonl"],
}
KNOWN_LIMITS = ["track_A/known_limits.jsonl", "track_B/known_limits.jsonl"]
MINUTES = {"A": (6, 6), "B": (3, 3), "D": (8, 10)}  # A: per CVE; B, D: per row
VARIANTS = {"rules": (None, 30), "V1": (10, 30), "V2": (10, 15)}  # anchor cap, unanimous sample


def track_b():
    spec = importlib.util.spec_from_file_location("bsu2_track_b", REPO / "scripts" / "benchmark_scaleup_track_b.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def git_head() -> str:
    return subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=12"],
                          capture_output=True, text=True, check=False).stdout.strip()


def now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def load_rows() -> list[tuple[str, str, list[dict]]]:
    return [(t, b, read_jsonl(P2 / f)) for t, b, f in SOURCES]


def load_items() -> dict[str, dict]:
    items: dict[str, dict] = {}
    for files in ITEM_FILES.values():
        for f in files:
            for it in read_jsonl(P2 / f):
                if it["id"] in items:
                    raise ValueError(f"{it['id']} is in two item files")
                items[it["id"]] = it
    return items


def minutes(track: str, rows: list[dict]) -> tuple[float, float]:
    n = len({reduced.cve_of(r["item_id"]) for r in rows}) if track == "A" else len(rows)
    lo, hi = MINUTES[track]
    return n * lo / 60, n * hi / 60


def check_universe(sources, items) -> None:
    ids = [r["item_id"] for _, _, rows in sources for r in rows]
    pending = {r["item_id"] for t, _, rows in sources for r in rows if t == "A" and r["majority_label"] is None}
    if len(ids) != len(set(ids)) or set(ids) != set(items) | pending:
        raise ValueError(f"full sheets and items differ: {len(set(ids))} row ids, {len(items)} items, "
                         f"{len(pending)} without a majority")


# ------------------------------------------------------------------ variants


def variant_stats(sources, items, cap: int | None, n_unanimous: int) -> dict:
    rows = [r for _, _, rs in sources for r in rs]
    sel = reduced.select(rows, anchor_cap=cap, n_unanimous=n_unanimous)
    out: dict = {"anchor_cap": cap, "n_unanimous": n_unanimous, "tracks": {}}
    for track in "ABD":
        trs = [r for t, _, rs in sources if t == track for r in rs if r["item_id"] in sel]
        lo, hi = minutes(track, trs)
        anchors = sum("anchor" in sel[r["item_id"]] for r in trs)
        out["tracks"][track] = {"rows": len(trs), "anchor_rows": anchors, "review_rows": len(trs) - anchors,
                                "reasons": reduced.reason_counts(trs, sel, {}), "hours": [round(lo, 1), round(hi, 1)]}
        if track == "A":
            out["tracks"][track]["distinct_cves"] = len({reduced.cve_of(r["item_id"]) for r in trs})
    out["hours_total"] = [round(sum(v["hours"][k] for v in out["tracks"].values()), 1) for k in (0, 1)]
    a_items = [it for it in items.values() if it["task"] in reduced.CVE_TASKS]
    unrev = Counter(it["task"] for it in a_items if it["id"] not in sel)
    total = Counter(it["task"] for it in a_items)
    sampled = Counter(r["task"] for r in rows if sel.get(r["item_id"]) == ["random_unanimous"])
    out["track_a_unreviewed"] = {
        **{t: f"{unrev[t]} of {total[t]}" for t in sorted(total)},
        "all": f"{sum(unrev.values())} of {len(a_items)}",
        "share": round(sum(unrev.values()) / len(a_items), 3),
    }
    # t03 has no unreviewed items when its sample takes its whole pool, so it is not pooled.
    pooled = sum(sampled[t] for t in total if unrev[t])
    out["upper95_if_0_errors"] = {
        **{t: {"sampled": sampled[t], "bound": round(reduced.zero_error_upper(sampled[t]), 3)}
           for t in sorted(total) if unrev[t]},
        "pooled": {"sampled": pooled, "bound": round(reduced.zero_error_upper(pooled), 3) if pooled else None},
    }
    return out


def cmd_variants(args) -> None:
    sources, items = load_rows(), load_items()
    check_universe(sources, items)
    res = {"created_utc": now(), "git": git_head(), "seed": reduced.SEED,
           **{k: variant_stats(sources, items, *v) for k, v in VARIANTS.items()}}
    write_json(args.out, res)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ export


def selection_for(path: Path, rows: list[dict], cap: int | None, n_unanimous: int) -> dict[str, list[str]]:
    """The selection file: written once, read afterwards, so samples are drawn once."""
    params = {"seed": reduced.SEED, "anchor_cap": cap, "n_unanimous": n_unanimous, "n_spot": 30}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["params"] != params:
            raise ValueError(f"{path} was drawn with {saved['params']}, not {params}")
        return saved["selection"]
    sel = reduced.select(rows, anchor_cap=cap, n_unanimous=n_unanimous)
    write_json(path, {"created_utc": now(), "git": git_head(), "params": params,
                      "selection": dict(sorted(sel.items()))})
    return sel


def prepared(track: str, rows: list[dict], sel: dict, items: dict, tb) -> list[dict]:
    """Rows of the full build, with anchors that were cut turned into ordinary review rows."""
    out = []
    for r in rows:
        if r.get("anchor") and "anchor" not in sel.get(r["item_id"], []):
            r = tb.review_row(items[r["item_id"]], False) if track == "B" else {**r, "anchor": False}
        out.append(r)
    return out


def check_anchor_csv(old: Path, new: Path, kept: set[str]) -> None:
    """The blind sheet is the old one: same rows, same cells (new columns aside)."""
    before = [r for r in read_csv(old) if r["item_id"] in kept]
    after = read_csv(new)
    if [r["item_id"] for r in before] != [r["item_id"] for r in after]:
        raise ValueError(f"{new}: anchor rows differ from {old}")
    for a, b in zip(before, after, strict=True):
        diff = [c for c in a if a[c] != b.get(c)]
        if diff:
            raise ValueError(f"{new}: {a['item_id']} anchor cells changed: {diff}")


def cmd_export(args) -> None:
    sources, items = load_rows(), load_items()
    check_universe(sources, items)
    flags = reduced.load_flags(args.flags) if args.flags else {}
    all_rows = [r for _, _, rs in sources for r in rs]
    missing = sorted(set(flags) - {r["item_id"] for r in all_rows})
    if missing:
        raise ValueError(f"{len(missing)} flagged ids are on no full sheet: {missing[:5]}")
    sel = selection_for(args.selection, all_rows, args.anchor_cap, args.unanimous)
    root = P2 if args.final else args.out_root
    summary_path = args.summary or root / f"export_summary{args.suffix}.json"
    if summary_path.exists():
        raise FileExistsError(summary_path)
    tb = track_b()
    sheets = []
    for track, build, rows_file in SOURCES:
        full = read_jsonl(P2 / rows_file)
        rows = reduced.sheet_rows(prepared(track, full, sel, items, tb), sel, flags)
        track_dir = root / f"track_{track}"
        new_build = build + args.suffix
        folder = track_dir / "review" / new_build
        if (folder / "review_rows.jsonl").exists():
            raise FileExistsError(folder)
        labels = [("A", None)] if track == "A" else [("D", None)] if track == "D" else [("B_t15", "t15"), ("B_t18", "t18")]
        entry = {"track": track, "build": new_build, "folder": str(folder), "files": []}
        for label, task in labels:
            trs = [r for r in rows if task is None or r["task"] == task]
            if not trs:
                continue
            res = export_review(trs, track_dir, new_build, label)
            old_anchor = P2 / f"track_{track}" / "review" / build / f"review_{label}_anchors.csv"
            kept = {r["item_id"] for r in trs if r.get("anchor")}
            check_anchor_csv(old_anchor, Path(res["anchors_csv"]), kept)
            lo, hi = minutes(track, trs)
            entry["files"].append({"xlsx": res["xlsx"], "review_rows": res["review_rows"],
                                   "anchor_rows": res["anchor_rows"],
                                   "by_task": dict(sorted(Counter(r["task"] for r in trs).items())),
                                   "reasons": reduced.reason_counts(trs, sel, flags),
                                   "hours": [round(lo, 2), round(hi, 2)],
                                   **({"distinct_cves": len({reduced.cve_of(r['item_id']) for r in trs})}
                                      if track == "A" else {})})
        write_jsonl(folder / "review_rows.jsonl", rows)
        write_json(folder / "summary.json", entry)
        sheets.append(entry)
    files = [f for s in sheets for f in s["files"]]
    on_sheet = {r["item_id"] for s in sheets for r in read_jsonl(Path(s["folder"]) / "review_rows.jsonl")}
    if set(flags) - on_sheet:
        raise RuntimeError(f"flagged ids missing from the sheets: {sorted(set(flags) - on_sheet)[:5]}")
    res = {"created_utc": now(), "git": git_head(), "final": args.final, "selection": str(args.selection),
           "flags": str(args.flags) if args.flags else None, "flagged_items": len(flags),
           "flagged_anchor_items": sum("anchor" in sel.get(i, []) for i in flags),
           "flagged_added_only_by_flag": sum(i not in sel for i in flags),
           "rows": len(on_sheet), "hours_total": [round(sum(f["hours"][k] for f in files), 1) for k in (0, 1)],
           "sheets": sheets}
    write_json(summary_path, res)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ assign


def collect_decisions(imports: list[Path], sheets: list[dict]) -> dict[str, dict]:
    """Kit decisions of the imports, converted per track (Track B anchors never replace a gold;
    Track D yes or no becomes accept or reject)."""
    from cybercti.data.t19_ai import human_outcome

    by_folder = {Path(s["folder"]).resolve(): s for s in sheets}
    tb, attack = None, None
    out: dict[str, dict] = {}
    for imp in imports:
        sheet = by_folder.get(imp.resolve().parent)
        if sheet is None:
            raise ValueError(f"{imp} is not inside a folder of the export summary")
        n_err = len(read_jsonl(imp / "errors.jsonl"))
        if n_err:
            raise ValueError(f"{imp}: {n_err} import errors; fix the sheet and import again")
        rows = read_jsonl(Path(sheet["folder"]) / "review_rows.jsonl")
        decisions = read_jsonl(imp / "decisions.jsonl")
        if sheet["track"] == "B":
            if tb is None:
                tb = track_b()
                attack = tb.require_attack(tb.load_ctx(tb.RAW_DIR))
            decisions = tb.track_b_decisions(decisions, rows, attack)
        elif sheet["track"] == "D":
            rec = {r["item_id"]: r for r in rows}
            decisions = [{**d, "corrected_label": None, "sheet_decision": d["decision"],
                          "decision": human_outcome({**d, "majority_label": rec[d["item_id"]]["majority_label"]},
                                                    rec[d["item_id"]]["label_source"])} for d in decisions]
        for d in decisions:
            old = out.get(d["item_id"])
            if old and (old["decision"], old.get("corrected_label")) != (d["decision"], d.get("corrected_label")):
                raise ValueError(f"{d['item_id']}: two imports disagree")
            out[d["item_id"]] = d
    return out


def subset_cards(items: dict[str, dict]) -> dict[str, dict]:
    card = json.loads((P2 / "track_A/hv/subset_card.json").read_text(encoding="utf-8"))["subset_card"]

    def share(golds: list[str]) -> str:
        n = sum(json.loads(a)["technique"] == "T1190" for a in golds)
        return f"{n} of {len(golds)} ({round(100 * n / len(golds))}%)"

    new = share([it["answer"] for it in items.values() if it["task"] == "t01"])
    frozen = share([it["answer"] for it in read_jsonl(FROZEN_DIR / "t01_test.jsonl")])
    gap = (f"T1190 is the AI majority label of {new} of the new CVE→Technique (t01) items before review, "
           f"against the gold of {frozen} of the frozen CTID items")
    reviewed = {**card, "t1190_convention_gap": gap,
                "label_method": card["label_method"] + " (reduced review, Dec 11: items without a unanimous vote, "
                                "a random sample of unanimous items and the blind anchors)"}
    unreviewed = {**card, "name": reduced.UNREVIEWED_A, "t1190_convention_gap": gap,
                  "label_method": card["label_method"].replace(
                      "; every gold label is a human decision",
                      "; unanimous vote, accepted without human review (reduced review, Dec 11)"),
                  "score_reporting": "scores are always given with and without this subset"}
    if "every gold label is a human decision" in unreviewed["label_method"]:
        raise ValueError("the unreviewed card still claims a human decision")
    return {card["name"]: reviewed, reduced.UNREVIEWED_A: unreviewed}


def human_label_items(assignment: list[dict], pending: dict[str, dict], gate_result: Path | None,
                      out: Path) -> dict[str, dict]:
    """Items for rows without a majority that a person labelled. They need the full gate: without
    a gate row for each, the drafts are written to ``to_gate.jsonl`` and the step stops."""
    from cybercti.data.ctid_judge import build_item
    from cybercti.data.nvd import load_technique_resolver

    todo = [a for a in assignment if a["human_label"]]
    if not todo:
        return {}
    bsa_spec = importlib.util.spec_from_file_location("bsu2_track_a", REPO / "scripts" / "bsu2_track_a.py")
    bsa = importlib.util.module_from_spec(bsa_spec)
    bsa_spec.loader.exec_module(bsa)
    names = load_technique_resolver(bsa.make_ctx()).names
    labels = {x["cve"]: x for x in read_jsonl(P2 / "track_A/hv/b1/labels/cve_labels.jsonl")}
    kev = {x["cve"]: x for x in read_jsonl(P2 / "track_A/select/kev_cves.jsonl")}
    card = json.loads((P2 / "track_A/hv/subset_card.json").read_text(encoding="utf-8"))
    gate = {r["item_id"]: r for r in read_jsonl(gate_result)} if gate_result else {}
    built, drafts = {}, []
    for a in todo:
        i, task = a["item_id"], a["task"]
        cve = reduced.cve_of(i)
        lab, t = labels[cve], labels[cve]["tasks"][task]
        g = gate.get(i)
        record = ({"subject": "pass", "text": "pass", "gate_version": g.get("gate_version")} if g and g.get("pass")
                  else {"subject": "pending", "text": "pending", "gate_version": None})
        extra = {**card, "votes": dict(zip(lab["voters"], t["labels"], strict=True))}
        if a["human_label"].split(".")[0] == "T1685":
            extra["known_limit"] = "t1685_in_midtraining"
        if g and g.get("text_overlap_minor"):
            extra["text_overlap_minor"] = g["text_overlap_minor"]
        it = build_item(task=task, cve_id=cve, excerpt=pending[i]["source_excerpt"], published=kev[cve]["published"],
                        kev_date_added=kev[cve].get("kev_date_added"), subset=pending[i]["subset"],
                        gold=a["human_label"], valid_techniques=[], primary=t["shown_primary"] or None, names=names,
                        agreement="split", drafting_models=lab["models"], gate=record, cutoff_date=bsa.CUTOFF,
                        seed=bsa.SEED, extra=extra, prompt_version="trackA-ctid-v3b")
        row = json.loads(it.to_jsonl_line())
        if g is None:
            drafts.append(row)
        elif g.get("pass"):
            built[i] = row
        else:
            a.update(bucket="dropped", reason="gate_failed", subset=None, decision=None, human_label=None)
    if drafts:
        write_jsonl(out / "to_gate.jsonl", drafts)
        raise SystemExit(
            f"{len(drafts)} human-labelled rows without a majority need the full gate. Run\n"
            f"  scripts/benchmark_scaleup_gate.py --items {out}/to_gate.jsonl --track A --rule strict --out <new dir>\n"
            "and rerun assign with --gate-result <new dir>/gate_result.jsonl and a new --out.")
    return built


def cmd_assign(args) -> None:
    from cybercti.benchlabel.assemble import assemble
    from cybercti.benchlabel.items import write_provisional

    if args.out.exists():
        raise FileExistsError(args.out)
    summary = json.loads(args.export_summary.read_text(encoding="utf-8"))
    saved = json.loads(Path(summary["selection"]).read_text(encoding="utf-8"))["selection"]
    flags = reduced.load_flags(summary["flags"]) if summary["flags"] else {}
    sources, items = load_rows(), load_items()
    check_universe(sources, items)
    pending = {r["item_id"]: r for t, _, rs in sources for r in rs if t == "A" and r["majority_label"] is None}
    rows = {r["item_id"]: r for s in summary["sheets"] for r in read_jsonl(Path(s["folder"]) / "review_rows.jsonl")}
    decisions = collect_decisions(args.imports, summary["sheets"])
    order = [x["cve"] for x in sorted(read_jsonl(P2 / "track_A/draw/hv_v1/kev_order.jsonl"), key=lambda x: x["rank"])]
    assignment = reduced.assign(items, pending, set(rows), decisions, flags=flags,
                                allow_incomplete=args.allow_incomplete, order=order,
                                trim=reduced.TRIM if args.trim else None)
    args.out.mkdir(parents=True)
    built = human_label_items(assignment, pending, args.gate_result, args.out)
    cards = subset_cards(items)
    keep, assembler_decisions = reduced.final_items(assignment, items, built, cards)
    write_provisional(keep, args.out / "items_for_assembly.jsonl")
    write_jsonl(args.out / "assembler_decisions.jsonl", assembler_decisions)
    write_jsonl(args.out / "assignment.jsonl", assignment)
    write_json(args.out / "subset_cards.json", cards)
    res = {"created_utc": now(), "git": git_head(), "export_summary": str(args.export_summary),
           "imports": [str(p) for p in args.imports], "allow_incomplete": args.allow_incomplete, "trim": args.trim,
           "new_rows": len(assignment),
           "by_bucket": dict(Counter(a["bucket"] for a in assignment)),
           "by_task_bucket_reason": dict(sorted(Counter(
               f"{a['task']}:{a['bucket']}:{a['reason']}" for a in assignment).items())),
           "subsets": dict(sorted(Counter(f"{a['task']}:{a['subset']}" for a in assignment if a["subset"]).items())),
           "random_sample_errors": reduced.error_rates(saved, assignment, rows)}
    if args.build_id:
        kw = {"out_root": args.build_root} if args.build_root else {}
        manifest = assemble(args.build_id, [args.out / "items_for_assembly.jsonl"],
                            decisions_files=[args.out / "assembler_decisions.jsonl"],
                            known_limits_files=[P2 / f for f in KNOWN_LIMITS], apply_label=reduced.apply_label, **kw)
        res["build"] = {k: manifest[k] for k in ("build_id", "total_items", "decisions_applied",
                                                  "decisions_not_matching_a_build_item")}
    write_json(args.out / "assign_summary.json", res)
    print(json.dumps(res, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("variants")
    v.add_argument("--out", type=Path, required=True)
    v.set_defaults(fn=cmd_variants)
    e = sub.add_parser("export")
    where = e.add_mutually_exclusive_group(required=True)
    where.add_argument("--out-root", type=Path, help="dry run: write the sheets under this folder")
    where.add_argument("--final", action="store_true", help="write next to the full sheets")
    e.add_argument("--selection", type=Path, required=True, help="written if missing, else read")
    e.add_argument("--flags", type=Path, help="re-gate flags.jsonl")
    e.add_argument("--anchor-cap", type=int, help="seeded anchors per task (default: all)")
    e.add_argument("--unanimous", type=int, default=30, help="random unanimous items per CVE task")
    e.add_argument("--summary", type=Path)
    e.add_argument("--suffix", default=SUFFIX, help="folder suffix; use a new one after a partial export")
    e.set_defaults(fn=cmd_export)
    a = sub.add_parser("assign")
    a.add_argument("--export-summary", type=Path, required=True)
    a.add_argument("--imports", type=Path, nargs="+", required=True, help="import_<time> folders")
    a.add_argument("--out", type=Path, required=True, help="new folder")
    a.add_argument("--gate-result", type=Path)
    a.add_argument("--allow-incomplete", action="store_true", help="drop sheet rows without a decision")
    a.add_argument("--trim", action="store_true", help="trim t01 and t02 to 82 and 83 new items")
    a.add_argument("--build-id")
    a.add_argument("--build-root", type=Path)
    a.set_defaults(fn=cmd_assign)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
