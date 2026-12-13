"""Final provisional build of Dec 11, its checks, the 11-item Sigma sheet and the score table.
CPU only, no API calls. Every output is a new file or folder; nothing is overwritten.

    build         prepare the new items (subsets, provenance, subset cards), assemble with the kit,
                  check the build against the earlier one and write the report variants
    sheet         export the Sigma rule writing items that still need a person
    import-check  fill a copy of the sheet with test decisions and import it
    table         the score table of a build, from existing score folders
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

from cybercti.benchlabel.assemble import assemble
from cybercti.benchlabel.items import write_provisional
from cybercti.benchlabel.reduced import load_flags
from cybercti.benchlabel.review import import_review
from cybercti.benchlabel.sheets import TASK_NAMES, export_review
from cybercti.benchlabel.votes import read_jsonl

P2 = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2")
BUILDS = P2 / "benchmark_v2_provisional"
OLD_BUILD = BUILDS / "rv_abd_20261210e"
FROZEN_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks")
REGATE = P2 / "regate_v5/20261211T044413Z/flags.jsonl"
BEHAVIOUR = P2 / "track_D/behavioural_v1"
SEED = 20261211
CVE_TASKS = ("t01", "t02", "t03")
KNOWN_LIMITS = [P2 / "track_A/known_limits.jsonl", P2 / "track_B/known_limits.jsonl",
                P2 / "track_B/srcgt_v1/known_limits_new.jsonl"]
CVE_SUBSET = "new_kev_ai_experimental"
CHECKED = "new_ai_translated_behaviour_checked"
PENDING = "new_ai_translated_pending_review"
VERIFIED = "new_ai_translated_user_approved_ai_assisted"
VERIFIED_LABEL_SOURCE = "ai_translated_user_approved_ai_assisted"
VERIFIED_HUMAN_REVIEW = "user_approved_ai_assisted"
FULL3_ROWS = P2 / "track_D/review/review_rows_full3.jsonl"
OUT_OF_MEANS = (CVE_SUBSET, PENDING)
HTTPTROY = {"v2p-t15_test_G0094_soft_b0", "v2p-t15_test_G0094_soft_b1", "v2p-t18_test_S9007_d1_seed42"}


def write_new(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(text)


# ------------------------------------------------------------------ subsets


def behaviour_split(results: list[dict]) -> tuple[set[str], dict[str, str]]:
    """(accepted and not flagged for normal-event matches, {id to review: why})."""
    checked, review = set(), {}
    for r in results:
        normal = "gold_matched_normal_events" in r["flags"]
        if r["outcome"] == "accept" and not normal:
            checked.add(r["item_id"])
        else:
            why = [] if r["outcome"] == "accept" else [f"{r['outcome']}: {r.get('reason')}"]
            review[r["item_id"]] = "; ".join(why + (["gold rule matched normal events"] if normal else []))
    return checked, review


def t1190_share(items: list[dict]) -> str:
    n = sum(json.loads(it["answer"])["technique"] == "T1190" for it in items)
    return f"{n} of {len(items)} ({round(100 * n / len(items))}%)"


def cve_card(old: dict, new_t01: list[dict], frozen_t01: list[dict]) -> dict:
    method = old["label_method"].split("; every gold label")[0]
    return {
        **old,
        "name": CVE_SUBSET,
        "label_method": f"{method}; no person decided these labels",
        "constant_answers": "on the same 68 held-out CVEs the constant answer T1068 is in the CTID set for 19 of 68 "
                            "(CVE→Technique); for CVE→Primary impact the constant T1059 gets 30 of 67, above the "
                            "judge majority's 25",
        "t1190_convention_gap": f"T1190 is the AI label of {t1190_share(new_t01)} of the CVE→Technique items of this "
                                f"subset, against the gold of {t1190_share(frozen_t01)} of the frozen CTID items",
        "accepted_by": "user and coordinator decision Dec 11 2026 (CVE option c)",
        "score_reporting": "experimental: reported apart, never in CVE task means or suite means",
    }


def sigma_cards(sens: dict) -> dict[str, dict]:
    s = sens["summary"]
    blind = (f"median accepted gold rule matches {s['attack_matched_median']} event; "
             f"{s['or_value']['undetected']} of {s['or_value']['mutants']} value removals and "
             f"{s['and_field']['undetected']} of {s['and_field']['mutants']} field removals leave the matched events "
             f"unchanged; {s['same_leaf_conditions']} of {s['accepted']} accepts have the same conditions as the "
             "second translation")
    method = "Splunk detection translated to Sigma by one model, fidelity voted by three models"
    return {
        CHECKED: {"name": CHECKED, "label_method": f"{method}; a second translation by DeepSeek V4 Pro matches the "
                  "same events; no person decided these labels", "blind_spot": blind,
                  "score_reporting": "inside the task mean; reported with and without"},
        PENDING: {"name": PENDING, "label_method": f"{method}; the second translation failed, or the gold rule "
                  "matched normal events; awaiting a person", "blind_spot": blind,
                  "score_reporting": "outside the task mean until the review decisions are imported"},
        VERIFIED: {"name": VERIFIED, "label_method": f"{method}; the second translation failed or the gold rule "
                   "matched normal events; review decisions written with an AI assistant and approved by the user",
                   "score_reporting": "inside the task mean"},
    }


def verified_card(card: dict, decisions: dict[str, dict], full3_rows: list[dict], caveats: str) -> dict:
    """The card of the reviewed Sigma items: AI-assisted decisions, approved by the user (Dec 11 decision).
    The reviewer field is kept verbatim; items that were blind anchors on full3 are named, since the
    pending sheet showed their votes."""
    anchors = {r["item_id"] for r in full3_rows if r.get("anchor")}
    accepted = sorted(i for i, d in decisions.items() if d["decision"] == "accept")
    was_anchor = sorted(i for i in accepted if i in anchors)
    return {**card,
            "review": "AI-assisted; approved by the user on Dec 11; not a human-only review",
            "reviewer_verbatim": sorted({d.get("reviewer") or "" for d in decisions.values()}),
            "accepted": len(accepted),
            "earlier_blind_anchors_judged_non_blind": {"count": len(was_anchor), "items": was_anchor,
                                                       "note": "blind anchors on full3; judged here with the "
                                                               "AI votes on the sheet"},
            "reviewer_caveats": caveats}


def relabel(it: dict, subset: str, **extra) -> dict:
    """A copy of an item with a new subset name; prompt and answer are untouched."""
    out = json.loads(json.dumps(it))
    ex = out["meta"]["extra"]
    if ex["subset"] != subset:
        ex["subset_before_review"] = ex["subset"]
        ex["subset"] = subset
    ex.update(extra)
    ex["in_task_mean"] = subset not in OUT_OF_MEANS
    return out


# ------------------------------------------------------------------ build


def sigma_review(path: Path, to_review: dict[str, str], rows_file: Path) -> dict[str, dict]:
    """Importer decisions of the pending Sigma sheet as assembler decisions (accept or reject)."""
    from cybercti.data.t19_ai import human_outcome

    if read_jsonl(path.parent / "errors.jsonl"):
        raise SystemExit(f"{path.parent}: the import has errors; fix the sheet and import again")
    rows = {r["item_id"]: r for r in read_jsonl(rows_file)}
    out = {}
    for d in read_jsonl(path):
        i = d["item_id"]
        if i not in to_review:
            raise SystemExit(f"{i}: a decision for an item that is not pending review")
        decision = human_outcome({**d, "majority_label": rows[i]["majority_label"]}, rows[i]["label_source"])
        # The decisions were written with an AI assistant and approved by the user (Dec 11): the items say
        # so, rather than ai_majority_human_verified (PR #11 review, finding 6).
        out[i] = {**d, "decision": decision, "corrected_label": None, "sheet_decision": d["decision"],
                  "label_source": VERIFIED_LABEL_SOURCE, "human_review": VERIFIED_HUMAN_REVIEW}
    return out


def prepare(args) -> tuple[list[Path], dict, dict[str, dict]]:
    """Item files for the assembler, manifest keys and Sigma review decisions."""
    results = read_jsonl(BEHAVIOUR / "results.jsonl")
    by_id = {r["item_id"]: r for r in results}
    checked, to_review = behaviour_split(results)
    decisions = sigma_review(args.sigma_decisions, to_review, args.sigma_rows) if args.sigma_decisions else {}
    cards = sigma_cards(json.loads((BEHAVIOUR / "compare_1/sensitivity.json").read_text(encoding="utf-8")))
    if decisions:
        readme = args.sigma_decisions.parent.parent / "README.md"
        cards[VERIFIED] = verified_card(cards[VERIFIED], decisions, read_jsonl(FULL3_ROWS),
                                        f"see {readme}" if readme.exists() else "none recorded")

    cve = read_jsonl(P2 / "track_A/hv/b1/final/items.jsonl")
    old_card = json.loads((P2 / "track_A/hv/subset_card.json").read_text(encoding="utf-8"))["subset_card"]
    cards[CVE_SUBSET] = cve_card(old_card, [i for i in cve if i["task"] == "t01"],
                                 read_jsonl(FROZEN_DIR / "t01_test.jsonl"))
    cve = [relabel(i, CVE_SUBSET, subset_card=cards[CVE_SUBSET]) for i in cve]
    review_a = read_jsonl(P2 / "track_A/review/new_kev_ai_human_verified_rows/review_rows.jsonl")
    no_majority = dict(sorted(Counter(r["task"] for r in review_a if r["majority_label"] is None).items()))

    attack = [relabel(i, i["meta"]["extra"]["subset"])
              for t in ("t15", "t18") for i in read_jsonl(P2 / f"track_B/srcgt_v1/items/{t}_new.jsonl")]

    sigma = []
    for it in read_jsonl(P2 / "track_D/builds/full2/t19_new_test.jsonl"):
        ex = it["meta"]["extra"]
        if ex["label_source"] == "source_original":
            sigma.append(relabel(it, ex["subset"]))
            continue
        r = by_id[it["id"]]
        subset = CHECKED if it["id"] in checked else PENDING
        if decisions.get(it["id"], {}).get("decision") == "accept":
            subset = VERIFIED
        sigma.append(relabel(it, subset, subset_card=cards[subset], behaviour_check={
            "outcome": r["outcome"], "flags": r["flags"], "translator_model": r["translator_model"],
            "review_reason": to_review.get(it["id"])}))

    files = []
    for name, rows in (("cve_new.jsonl", cve), ("attack_new.jsonl", attack), ("sigma_new.jsonl", sigma)):
        path = args.inputs_dir / name
        write_provisional(rows, path)
        files.append(path)
    extra = {
        "seed": SEED,
        "subsets_out_of_task_means": list(OUT_OF_MEANS),
        "subset_cards": {k: v for k, v in cards.items() if k != VERIFIED or decisions},
        "cve_rows_without_majority_left_out": no_majority,
        "dropped_regate_fail": sorted(HTTPTROY),
    }
    return files, extra, decisions


def means_map(manifest_tasks: dict) -> dict:
    return {t: {"in_task_mean": {s: n for s, n in c["per_subset"].items() if s not in OUT_OF_MEANS},
                "outside_task_mean": {s: n for s, n in c["per_subset"].items() if s in OUT_OF_MEANS},
                "task_mean_items": sum(n for s, n in c["per_subset"].items() if s not in OUT_OF_MEANS)}
            for t, c in manifest_tasks.items()}


def check_build(build: Path, old: Path, rejected: set[str]) -> dict:
    """Frozen lines byte-identical to the earlier build; carried items keep id, prompt and answer;
    the only items that left are the re-gate fails and the rejected ones."""
    res: dict = {"frozen_lines_identical": {}, "carried_new_items": 0}
    left = set()
    for old_file in sorted((old / "tasks").glob("*.jsonl")):
        old_lines = {json.loads(x)["id"]: x for x in old_file.read_bytes().splitlines()}
        new_lines = {json.loads(x)["id"]: x for x in (build / "tasks" / old_file.name).read_bytes().splitlines()}
        if set(new_lines) - set(old_lines):
            raise SystemExit(f"{old_file.name}: items that the earlier build did not hold")
        left |= set(old_lines) - set(new_lines)
        frozen = [i for i, x in old_lines.items() if json.loads(x)["meta"]["extra"]["subset"] == "frozen_v1"]
        bad = [i for i in frozen if new_lines.get(i) != old_lines[i]]
        if bad:
            raise SystemExit(f"{old_file.name}: frozen lines differ: {bad[:5]}")
        res["frozen_lines_identical"][old_file.name.split("_")[0]] = len(frozen)
        for i, x in new_lines.items():
            if i not in frozen:
                a, b = json.loads(x), json.loads(old_lines[i])
                if (a["prompt"], a["answer"]) != (b["prompt"], b["answer"]):
                    raise SystemExit(f"{i}: prompt or answer changed")
                res["carried_new_items"] += 1
    if left != HTTPTROY | rejected:
        raise SystemExit(f"unexpected items left the build: {sorted(left ^ (HTTPTROY | rejected))[:5]}")
    res["items_left"] = sorted(left)
    return res


def variants_lines() -> list[str]:
    unnameable = [r["item_id"] for r in read_jsonl(KNOWN_LIMITS[2]) if r["known_limit"] == "unnameable_group"]
    if len(unnameable) != 20:
        raise SystemExit(f"expected 20 unnameable-group items, found {len(unnameable)}")
    return ([f"main:{t}:subset:{CVE_SUBSET}" for t in CVE_TASKS]
            + [f"main:{t}:subset:{PENDING}" for t in ("t15", "t18", "t19")]
            + [f"no_behaviour_checked:t19:subset:{CHECKED},{PENDING}",
               f"no_unnameable_new:t15:id:{','.join(sorted(unnameable))}"])


def cmd_build(args) -> None:
    out = args.out_root / args.build_id
    if out.exists() or args.inputs_dir.exists():
        raise FileExistsError(f"{out} or {args.inputs_dir} exists")
    if args.variants and args.variants.exists():
        raise FileExistsError(args.variants)
    files, extra, decisions = prepare(args)
    decision_files = []
    if decisions:
        path = args.inputs_dir / "assembler_decisions.jsonl"
        write_new(path, "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in decisions.values()))
        decision_files = [path]
    # The task-mean map needs the counts, so it is worked out from the inputs and the frozen files.
    counts: dict[str, Counter] = {}
    for f in files:
        for it in read_jsonl(f):
            if decisions.get(it["id"], {}).get("decision") != "reject":
                counts.setdefault(it["task"], Counter())[it["meta"]["extra"]["subset"]] += 1
    for t, c in counts.items():
        c["frozen_v1"] = len(read_jsonl(FROZEN_DIR / f"{t}_test.jsonl"))
    extra["task_means"] = means_map({t: {"per_subset": dict(c)} for t, c in sorted(counts.items())})
    man = assemble(args.build_id, files, decisions_files=decision_files, known_limits_files=KNOWN_LIMITS,
                   out_root=args.out_root, manifest_extra=extra)
    if man["decisions_not_matching_a_build_item"]:
        raise SystemExit(f"stray decisions: {man['decisions_not_matching_a_build_item']}")
    if means_map(man["tasks"]) != extra["task_means"]:
        raise SystemExit("the task-mean map does not match the built counts")
    check = check_build(out, OLD_BUILD, {i for i, d in decisions.items() if d["decision"] == "reject"})
    write_new(args.inputs_dir / "check.json", json.dumps(check, indent=1) + "\n")
    if args.variants:
        write_new(args.variants, "\n".join(variants_lines()) + "\n")
    print(json.dumps({"build_id": man["build_id"], "total_items": man["total_items"], "git": man.get("git_commit"),
                      "dirty": man.get("git_dirty"), "task_means": man["task_means"],
                      "cve_no_majority": man["cve_rows_without_majority_left_out"], "check": check}, indent=1))


# ------------------------------------------------------------------ sheet


def cmd_sheet(args) -> None:
    _, to_review = behaviour_split(read_jsonl(BEHAVIOUR / "results.jsonl"))
    flags = load_flags(REGATE)
    full = read_jsonl(P2 / "track_D/review/review_rows_full3.jsonl")
    rows = [r for r in full if r["item_id"] in to_review]
    if len(rows) != len(to_review) or len(rows) != 11:
        raise SystemExit(f"expected 11 rows, found {len(rows)} of {len(to_review)}")
    # One sheet with a decision column: earlier blind anchors become ordinary review rows.
    rows = [{**r, "anchor": False, "regate_flag": flags.get(r["item_id"], "")} for r in rows]
    res = export_review(rows, args.track_dir, args.name, "D")
    folder = args.track_dir / "review" / args.name
    write_new(folder / "review_rows.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    res["earlier_anchors"] = sorted(r["item_id"] for r in full if r["item_id"] in to_review and r["anchor"])
    res["review_reason"] = to_review
    write_new(folder / "summary.json", json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=1, ensure_ascii=False))


def cmd_import_check(args) -> None:
    """Fill a copy (never the real sheet): the first row reject, one correct with yes, the rest accept."""
    import openpyxl

    from cybercti.data.t19_ai import human_outcome

    sheet = args.folder / "review_D.xlsx"
    ws = openpyxl.load_workbook(sheet)["review"]
    header = [c.value for c in ws[1]]
    dv = [(d.formula1, str(d.sqref)) for d in ws.data_validations.dataValidation]
    if not dv or "accept,correct,reject" not in dv[0][0] or not {"task_name", "regate_flag"} <= set(header):
        raise SystemExit(f"sheet lacks the decision list or a column: {dv} {header}")
    args.scratch.mkdir(parents=True, exist_ok=False)
    copy = args.scratch / "TEST_FILLED_not_a_review.xlsx"
    shutil.copyfile(sheet, copy)
    wb = openpyxl.load_workbook(copy)
    ws = wb["review"]
    col = {h: n for n, h in enumerate(header, start=1)}
    for row in range(2, ws.max_row + 1):
        ws.cell(row, col["reviewer"], "TEST")
        ws.cell(row, col["decision"], {2: "reject", 3: "correct"}.get(row, "accept"))
        if row == 3:
            ws.cell(row, col["corrected_label"], "yes")
    wb.save(copy)
    rows = {r["item_id"]: r for r in read_jsonl(args.folder / "review_rows.jsonl")}
    summary = import_review(copy, args.folder / "review_rows.jsonl", args.scratch)
    decisions = read_jsonl(Path(summary["out"]) / "decisions.jsonl")
    outcomes = Counter(human_outcome({**d, "majority_label": rows[d["item_id"]]["majority_label"]},
                                     rows[d["item_id"]]["label_source"]) for d in decisions)
    res = {"rows": ws.max_row - 1, "decisions": summary["decisions"], "errors": summary["errors"],
           "outcomes": dict(outcomes), "validation": dv, "import": summary["out"]}
    if res["decisions"] != 11 or res["errors"] or dict(outcomes) != {"accept": 10, "reject": 1}:
        raise SystemExit(f"import check failed: {res}")
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ table

MAIN_MODELS = ["gemma_base", "r3_midtrain", "su_midtrain_1ep", "r9", "rl_ck60", "su_v3a_ep2", "su_v3a", "su_v3b",
               "su_v4", "gptoss120b", "nemotron35super", "dsv41flash", "glm53flash"]
TASKS = ["t01", "t02", "t03", "t15", "t18", "t19"]


def cmd_table(args) -> None:
    import bsu_reeval as rv  # scripts/ is on sys.path when this file is run as a script

    data = json.loads((args.scores / "results.json").read_text(encoding="utf-8"))
    res, meta = data["results"], data["meta"]
    capec = json.loads((args.capec / "results.json").read_text(encoding="utf-8"))["results"]
    missing = {m: {t: c["missing"] for t, c in v.items() if c["missing"]} for m, v in meta["coverage"].items()}
    missing = {m: v for m, v in missing.items() if v}

    # Cross-check: frozen items and prompts are unchanged, so their statistics must equal the earlier ones.
    compared, differences = 0, []
    for folder in args.old:
        old = json.loads((folder / "results.json").read_text(encoding="utf-8"))["results"]
        for m, tasks in old.items():
            for t in TASKS:
                new_key = "all|main" if t in CVE_TASKS else "subset:frozen_v1"
                a, b = tasks.get(t, {}).get("subset:frozen_v1"), res.get(m, {}).get(t, {}).get(new_key)
                if a and b:
                    compared += 1
                    if any(abs(a[k] - b[k]) > 1e-9 for k in ("mean", "lo", "hi")) or a["n"] != b["n"]:
                        differences.append((m, t, a["mean"], b["mean"]))
    if differences or not compared:
        raise SystemExit(f"frozen cross-check failed ({compared} compared): {differences[:5]}")

    models = [m for m in MAIN_MODELS if m in res]
    if len(models) != len(MAIN_MODELS):
        raise SystemExit(f"models without scores: {sorted(set(MAIN_MODELS) - set(models))}")
    names = [rv.MODEL_ALIASES[m] for m in models]

    def cell(s: dict | None, interval: bool = True) -> str:
        if not s:
            return ""
        return f"{100 * s['mean']:.1f}" + (f" ({100 * s['lo']:.1f}-{100 * s['hi']:.1f})" if interval else "")

    def table(rows: list[tuple[str, str, str]], interval: bool = True) -> list[str]:
        out = ["| Task | Group | n | " + " | ".join(names) + " |",
               "| --- | --- | ---: |" + " ---: |" * len(models)]
        for task, label, key in rows:
            stats = [res[m][task].get(key) for m in models]
            n = next((s["n"] for s in stats if s), None)
            if n is None:  # an empty group, for example no item left pending after the review
                continue
            out.append(f"| {TASK_NAMES[task]} | {label} | {n} | " + " | ".join(cell(s, interval) for s in stats) + " |")
        return out

    main = [(t, "task mean", "all|main") for t in TASKS]
    capec_cells = [capec[m]["capec_family"]["frozen_v1 t16+t17"] for m in models]
    main_means = table(main, interval=False)
    main_means.append("| CAPEC family | frozen, unchanged | 70 | " + " | ".join(cell(s, False) for s in capec_cells) + " |")
    main_ci = table(main)
    main_ci.append("| CAPEC family | frozen, unchanged | 70 | " + " | ".join(cell(s) for s in capec_cells) + " |")

    sigma = [("t19", "task mean (with behaviour-checked)", "all|main"),
             ("t19", "task mean without behaviour-checked", "all|no_behaviour_checked"),
             ("t19", "frozen only", "subset:frozen_v1"),
             ("t19", "behaviour-checked alone", f"subset:{CHECKED}"),
             ("t19", "user-approved, AI-assisted review alone", f"subset:{VERIFIED}"),
             ("t19", "pending review alone (outside the mean)", f"subset:{PENDING}")]
    reviewed = any(f"subset:{VERIFIED}" in res[m]["t19"] for m in models)
    pending = any(f"subset:{PENDING}" in res[m]["t19"] for m in models)
    actor = [("t15", "task mean", "all|main"), ("t15", "without known limits", "all|no_known_limit"),
             ("t15", "without the 20 unnameable-group items", "all|no_unnameable_new"),
             ("t15", "the 20 unnameable-group items alone", "only|no_unnameable_new"),
             ("t15", "frozen only", "subset:frozen_v1"),
             ("t18", "task mean", "all|main"), ("t18", "without known limits", "all|no_known_limit"),
             ("t18", "frozen only", "subset:frozen_v1")]
    cve = [x for t in CVE_TASKS for x in ((t, "task mean (frozen only)", "all|main"),
                                          (t, "experimental subset alone", f"subset:{CVE_SUBSET}"))]
    cve.insert(1, ("t03", "task mean without known limits", "all|no_known_limit|main"))
    cve.sort(key=lambda x: x[0])

    everyone = ["| Model | " + " | ".join(TASK_NAMES[t] for t in TASKS) + " |", "| --- |" + " ---: |" * len(TASKS)]
    for m in sorted(res, key=lambda m: rv.MODEL_ALIASES.get(m, m).lower()):
        everyone.append(f"| {rv.model_label(m)} | " + " | ".join(cell(res[m][t]["all|main"], False) for t in TASKS) + " |")

    fails = ["| Model | Items | Parse failures | Truncations | API errors | Scorer errors |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in models:
        counts = [sum(res[m][t]["all"][k] for t in TASKS)
                  for k in ("n", "parse_failures", "truncated", "api_errors", "scorer_errors")]
        fails.append(f"| {rv.MODEL_ALIASES[m]} | " + " | ".join(map(str, counts)) + " |")

    lines = [
        f"# Build {meta['build_id']}: task means and report variants", "",
        ("Points (our scorer's mean per item x 100), one sampling seed (42), 95% percentile bootstrap "
        f"({rv.BOOT_N} resamples, seed {rv.BOOT_SEED}; cluster bootstrap for Attribution, Actor profile and the "
        "CAPEC family). No reply was generated for this build."),
        (("A task mean leaves out the experimental CVE subset and the Sigma items pending review. " if pending
          else "A task mean leaves out the experimental CVE subset; no item is pending review. ")
         + "The SFT-v3 candidates are for reporting only and do not select a model. "
         + (f"The reviewed Sigma items are the subset {VERIFIED}: the review decisions were written with an AI "
            "assistant and approved by the user; they are not a human-only review. No other new label was decided "
            "by a person." if reviewed else "No new label was decided by a person.")),
        "", f"Score folders: `{args.scores}`, `{args.capec}`. Scoring commit: `{meta['git'].get('commit')}`.",
        (f"Models scored: {len(res)}. Items without a reply: {missing or 'none'}. Frozen-item statistics equal the "
        f"earlier score folders in all {compared} comparisons."),
        "", "## Task means", ""] + main_means + ["", "## Task means with intervals", ""] + main_ci + [
        "", "## Sigma rule writing, with and without the behaviour-checked items", ""] + table(sigma) + [
        "", "## Attribution and Actor profile", "",
        ("\"Without known limits\" now also leaves out the 20 unnameable-group items (Attribution) and the 6 "
        "post-cutoff-gold dossiers (Actor profile), so n differs from the Dec 10 tables."), ""] + table(actor) + [
        "", "## CVE tasks and the experimental subset (never in a task mean)", ""] + table(cve) + [
        "", "## Task means, every scored model", ""] + everyone + [
        "", "## Reply counts over the build (items outside task means included)", ""] + fails
    write_new(args.out, "\n".join(lines) + "\n")
    print("\n".join(main_means))
    print(f"compared {compared} frozen groups; missing {missing or 'none'}; wrote {args.out}")


# ------------------------------------------------------------------ cli


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--build-id", required=True)
    b.add_argument("--inputs-dir", type=Path, required=True, help="new folder for the prepared item files")
    b.add_argument("--out-root", type=Path, default=BUILDS)
    b.add_argument("--variants", type=Path, help="new variants file for rescore.sh")
    b.add_argument("--sigma-decisions", type=Path, help="decisions.jsonl of an import of the pending sheet")
    b.add_argument("--sigma-rows", type=Path, default=P2 / "track_D/review/pending11_v1/review_rows.jsonl")
    b.set_defaults(fn=cmd_build)
    s = sub.add_parser("sheet")
    s.add_argument("--track-dir", type=Path, default=P2 / "track_D")
    s.add_argument("--name", default="pending11_v1")
    s.set_defaults(fn=cmd_sheet)
    c = sub.add_parser("import-check")
    c.add_argument("--folder", type=Path, default=P2 / "track_D/review/pending11_v1")
    c.add_argument("--scratch", type=Path, required=True, help="new folder under outputs")
    c.set_defaults(fn=cmd_import_check)
    t = sub.add_parser("table")
    t.add_argument("--scores", type=Path, required=True)
    t.add_argument("--capec", type=Path, required=True)
    t.add_argument("--old", type=Path, nargs="+", required=True, help="score folders of the earlier build")
    t.add_argument("--out", type=Path, required=True)
    t.set_defaults(fn=cmd_table)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
