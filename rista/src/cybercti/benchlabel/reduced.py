"""Reduced human review (Dec 11): which rows go on the sheets, and where every new item goes
after the sheets are imported.

Selection works on the review rows of the full sheets, unchanged. Anchors stay anchors (blind
sheet only). Random samples are drawn from the non-anchor rows with a fixed seed, without looking
at the re-gate flags; flagged rows are added on top.

Assignment puts every new item in exactly one bucket: ``reviewed`` (a human decision, original
subset), ``unreviewed`` (accepted without review, subset renamed to ``..._unreviewed``) or
``dropped``. An item on a sheet never becomes ``unreviewed``.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from cybercti.benchlabel.assemble import label_answer
from cybercti.benchlabel.review import label_key
from cybercti.benchlabel.votes import read_jsonl

SEED = 20261211
CVE_TASKS = ("t01", "t02", "t03")
UNNAMEABLE_GROUPS = ("G1056", "G1058", "G1050")
LEFTOVER_SUBSET = "new_attack_t18_leftover"
NORMAL_MATCH = ("3ffbd4d4", "10c3850e", "26f86252", "d7369bf5", "64d5263e", "c2998141")
UNREVIEWED_A = "new_kev_ai_unanimous_unreviewed"
TRIM = {"t01": 82, "t02": 83}
_TECHNIQUE = re.compile(r"^T\d{4}(\.\d{3})?$")


def cve_of(item_id: str) -> str:
    return item_id.split("_test_", 1)[1]


def known_limit_b(row: dict) -> bool:
    """Track B known limits among the new items (no item carries a known_limit field)."""
    if row["task"] == "t15":
        return cve_of(row["item_id"]).split("_")[0] in UNNAMEABLE_GROUPS
    return row.get("subset") == LEFTOVER_SUBSET


def sample(ids: list[str], n: int, seed: int, key: str) -> list[str]:
    return sorted(random.Random(f"{seed}:{key}").sample(sorted(ids), min(n, len(ids))))


def cut_anchors(rows: list[dict], cap: int | None, seed: int = SEED) -> set[str]:
    """The anchors kept: all of them, or a seeded ``cap`` per task out of the existing anchors."""
    by_task: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        if r.get("anchor"):
            by_task[r["task"]].append(r["item_id"])
    kept: set[str] = set()
    for task, ids in by_task.items():
        kept |= set(ids if cap is None else sample(ids, cap, seed, f"{task}:anchor"))
    return kept


def select(rows: list[dict], *, anchor_cap: int | None = None, n_unanimous: int = 30, n_spot: int = 30,
           seed: int = SEED) -> dict[str, list[str]]:
    """``{item_id: [reasons]}`` of the rows that go on a sheet, over all tracks."""
    kept = cut_anchors(rows, anchor_cap, seed)
    out: dict[str, list[str]] = {i: ["anchor"] for i in kept}
    pools: dict[tuple[str, str], list[str]] = defaultdict(list)
    normal_hits: Counter = Counter()
    for r in rows:
        i, task = r["item_id"], r["task"]
        prefix = next((p for p in NORMAL_MATCH if task == "t19" and cve_of(i).startswith(p)), None)
        if prefix:
            normal_hits[prefix] += 1
        if i in kept:
            continue
        if task in CVE_TASKS:
            if r["majority_label"] is None:
                out[i] = ["no_majority"]
            elif r["agreement"] != "unanimous":
                out[i] = ["two_of_three"]
            else:
                pools[task, "random_unanimous"].append(i)
        elif task in ("t15", "t18"):
            if known_limit_b(r):
                out[i] = ["known_limit"]
            else:
                pools[task, "spot_check"].append(i)
        elif task == "t19":
            reasons = []
            if r["agreement"] == "2_of_3":
                reasons.append("two_of_three")
            elif r["agreement"] not in ("unanimous", "source_original"):
                raise ValueError(f"{i}: unexpected agreement {r['agreement']!r}")
            if prefix:
                reasons.append("normal_event_match")
            if reasons:
                out[i] = reasons
        else:
            raise ValueError(f"{i}: no rule for task {task}")
    if any(r["task"] == "t19" for r in rows) and (sorted(normal_hits) != sorted(NORMAL_MATCH)
                                                  or set(normal_hits.values()) != {1}):
        raise ValueError(f"normal-event ids do not match one item each: {dict(normal_hits)}")
    for (task, reason), ids in sorted(pools.items()):
        n = n_unanimous if reason == "random_unanimous" else n_spot
        for i in sample(ids, n, seed, f"{task}:{reason}"):
            out[i] = [reason]
    return out


def load_flags(path: str | Path) -> dict[str, str]:
    """``{item_id: "rule:set:family; ..."}`` from a re-gate flags.jsonl (several lines per item)."""
    per: dict[str, set[str]] = defaultdict(set)
    for f in read_jsonl(Path(path)):
        per[f["item_id"]].add(":".join(str(f.get(k) or "-") for k in ("rule", "set", "family")))
    return {i: "; ".join(sorted(v)) for i, v in sorted(per.items())}


def sheet_rows(rows: list[dict], selection: dict[str, list[str]], flags: dict[str, str]) -> list[dict]:
    """The rows of one reduced sheet, in the order of the full sheet. Every flagged row is kept.
    A row selected only by its flag, and not an anchor, goes to the review sheet."""
    out = []
    for r in rows:
        i = r["item_id"]
        if i not in selection and i not in flags:
            continue
        row = dict(r)
        if i in flags:
            row["regate_flag"] = flags[i]
        out.append(row)
    return out


def reason_counts(rows: list[dict], selection: dict[str, list[str]], flags: dict[str, str]) -> dict[str, int]:
    """Items per reason; an item with two reasons counts in both."""
    c: Counter = Counter()
    for r in rows:
        c.update(selection.get(r["item_id"], []))
        if r["item_id"] in flags:
            c["regate_flag"] += 1
    return dict(sorted(c.items()))


# ------------------------------------------------------------------ assignment


def unreviewed_subset(task: str, subset: str, agreement: str) -> str:
    if task in CVE_TASKS:
        return UNREVIEWED_A
    if task == "t19" and agreement == "unanimous":
        return f"{subset}_unanimous_unreviewed"
    return f"{subset}_unreviewed"


def _human_technique(item_id: str, label: str) -> str | None:
    """A technique ID a person typed, or None for "none". Anything else is an error."""
    s = (label or "").strip()
    if s[:1] == "{":
        s = str(json.loads(s)["technique"]).strip()
    if s.lower() == "none":
        return None
    if not _TECHNIQUE.match(s.upper()):
        raise ValueError(f"{item_id}: {label!r} is not a technique ID or none")
    return s.upper()


def assign(items: dict[str, dict], pending: dict[str, dict], on_sheet: set[str], decisions: dict[str, dict],
           *, flags: dict[str, str] | None = None, allow_incomplete: bool = False,
           order: list[str] | None = None, trim: dict[str, int] | None = None) -> list[dict]:
    """One row per new item and per row without a majority.

    ``items``: ``{id: item dict}`` of every new item. ``pending``: ``{id: review row}`` of the CVE
    rows without a majority (no item exists). ``on_sheet``: ids on the reduced sheets.
    ``decisions``: per id, after the Track B and Track D conversions. ``order``: CVE labelling
    order, with ``trim`` the number of new items kept per task.

    Each result: item_id, task, bucket, reason, subset, decision (for the assembler, or None),
    judged (what the person did to the label, kept even if the item is later dropped by the
    primary-impact rule or the trim),
    human_label (a labelled row without a majority) and regate_flag.
    """
    flags = flags or {}
    problems: list[str] = []
    stray = sorted(set(decisions) - on_sheet)
    if stray:
        problems.append(f"decisions for items that were on no sheet: {stray[:5]}")
    unknown = sorted((on_sheet | set(flags)) - set(items) - set(pending))
    if unknown:
        problems.append(f"sheet or flag ids that are not new items: {unknown[:5]}")
    skipped = sorted((set(flags) | set(pending)) - on_sheet)
    if skipped:
        problems.append(f"flagged or no-majority rows missing from the sheets: {skipped[:5]}")
    out: dict[str, dict] = {}

    def put(i: str, task: str, bucket: str, reason: str, subset: str | None = None,
            decision: dict | None = None, human_label: str | None = None) -> None:
        judged = {"accepted": "unchanged", "corrected": "changed", "rejected": "changed",
                  "human_label_none": "changed"}.get(reason)
        out[i] = {"item_id": i, "task": task, "bucket": bucket, "reason": reason, "subset": subset, "judged": judged,
                  "decision": decision, "human_label": human_label, "regate_flag": flags.get(i)}

    for i, it in sorted(items.items()):
        task, ex = it["task"], it["meta"]["extra"]
        d = decisions.get(i)
        if i not in on_sheet:
            if ex["agreement"] not in ("unanimous", "source_original"):
                problems.append(f"{i}: agreement {ex['agreement']} cannot be accepted without review")
                continue
            put(i, task, "unreviewed", "not_selected", unreviewed_subset(task, ex["subset"], ex["agreement"]))
        elif d is None:
            if not allow_incomplete:
                problems.append(f"{i}: on a sheet but without a decision")
            put(i, task, "dropped", "selected_not_reviewed")
        elif d["decision"] == "reject":
            put(i, task, "dropped", "rejected")
        elif d["decision"] == "accept":
            put(i, task, "reviewed", "accepted", ex["subset"], d)
        elif d["decision"] == "correct" and task in CVE_TASKS:
            label = _human_technique(i, d["corrected_label"])
            if label is None:
                put(i, task, "dropped", "human_label_none")
            elif label == json.loads(it["answer"])["technique"].upper():
                put(i, task, "reviewed", "accepted", ex["subset"], {**d, "decision": "accept", "corrected_label": None})
            else:
                put(i, task, "reviewed", "corrected", ex["subset"], {**d, "corrected_label": label})
        elif d["decision"] == "correct":
            put(i, task, "reviewed", "corrected", ex["subset"], d)
        else:
            problems.append(f"{i}: unknown decision {d['decision']!r}")
    for i, row in sorted(pending.items()):
        d = decisions.get(i)
        if d is None:
            put(i, row["task"], "dropped", "no_majority_no_label")
        elif d["decision"] == "reject":
            put(i, row["task"], "dropped", "rejected")
        elif d["decision"] == "accept":
            problems.append(f"{i}: accept on a row without a majority; give a corrected_label or reject")
        else:
            label = _human_technique(i, d["corrected_label"])
            if label is None:
                put(i, row["task"], "dropped", "human_label_none")
            else:
                put(i, row["task"], "reviewed", "human_label", row["subset"], d, human_label=label)
    if problems:
        raise ValueError(f"{len(problems)} problems:\n" + "\n".join(problems[:40]))
    # A CVE→Secondary impact prompt shows the primary impact: a changed or lost primary drops it.
    for a in out.values():
        if a["task"] != "t03" or a["bucket"] == "dropped":
            continue
        primary = out.get(a["item_id"].replace("v2p-t03_", "v2p-t02_"))
        if primary is None or primary["bucket"] == "dropped" or primary["reason"] == "corrected":
            a.update(bucket="dropped", reason="primary_impact_changed", subset=None, decision=None, human_label=None)
    if trim:
        rank = {cve: n for n, cve in enumerate(order or [])}
        for task, keep in trim.items():
            alive = sorted((a for a in out.values() if a["task"] == task and a["bucket"] != "dropped"),
                           key=lambda a: rank[cve_of(a["item_id"])])
            for a in alive[keep:]:
                a.update(bucket="dropped", reason="trimmed", subset=None, decision=None, human_label=None)
    return [out[i] for i in sorted(out)]


def final_items(assignment: list[dict], items: dict[str, dict], built: dict[str, dict], cards: dict[str, dict],
                ) -> tuple[list[dict], list[dict]]:
    """Items and decisions for the assembler. Prompt and answer are copied unchanged (the
    assembler applies corrections). ``built`` holds the items made from human labels of rows
    without a majority. ``cards`` maps a CVE subset name to its subset card."""
    keep, decisions = [], []
    for a in assignment:
        if a["bucket"] == "dropped":
            continue
        i = a["item_id"]
        it = json.loads(json.dumps(built[i] if a["human_label"] else items[i]))
        ex = it["meta"]["extra"]
        if ex["subset"] != a["subset"]:
            ex["subset_before_review"] = ex["subset"]
        ex["subset"] = a["subset"]
        ex["review_status"] = "accepted_without_review" if a["bucket"] == "unreviewed" else "human_reviewed"
        if a["regate_flag"]:
            ex["regate_flag"] = a["regate_flag"]
        if a["task"] in CVE_TASKS:
            ex["subset_card"] = cards[a["subset"]]
        if a["human_label"]:
            # No AI majority exists, so the answer is set here and the assembler gets no decision.
            ex.update(label_source="ai_majority_human_verified", human_review="corrected",
                      no_majority_human_label=True, reviewer=a["decision"].get("reviewer"),
                      review_anchor=bool(a["decision"].get("anchor")))
        elif a["decision"]:
            if a["reason"] == "corrected" and ex.get("valid_techniques"):
                ex["ai_valid_techniques"], ex["valid_techniques"] = ex["valid_techniques"], []
            decisions.append(a["decision"])
        keep.append(it)
    return keep, decisions


def apply_label(item, corrected_label: str) -> str:
    """Assembler ``apply_label`` for all three tracks."""
    if item.task in CVE_TASKS:
        return label_answer("technique")(item, corrected_label)
    from cybercti.benchlabel.assemble import default_apply_label

    return default_apply_label(item, corrected_label)


def error_rates(selection: dict[str, list[str]], assignment: list[dict], rows: dict[str, dict]) -> dict:
    """Per task: how often the human changed the label in each random sample (the error rate
    stated for the unreviewed items). A label dropped as rejected or none counts as changed."""
    out: dict[str, dict] = {}
    for a in assignment:
        for reason in selection.get(a["item_id"], []):
            if reason not in ("random_unanimous", "spot_check"):
                continue
            s = out.setdefault(f"{a['task']}:{reason}", {"sampled": 0, "judged": 0, "changed": 0})
            s["sampled"] += 1
            s["judged"] += a["judged"] is not None
            s["changed"] += a["judged"] == "changed"
    return out


def zero_error_upper(n: int, alpha: float = 0.05) -> float | None:
    """One-sided 95% upper bound on an error rate when 0 of ``n`` sampled items are wrong."""
    return None if n == 0 else 1 - alpha ** (1 / n)


__all__ = ["SEED", "apply_label", "assign", "cut_anchors", "error_rates", "final_items", "label_key", "load_flags",
           "reason_counts", "select", "sheet_rows", "zero_error_upper"]
