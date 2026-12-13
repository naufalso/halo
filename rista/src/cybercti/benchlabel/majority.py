"""Majority labels and agreement over the votes of a track.

A track gives ``label_fn(answer) -> label``: a hashable value for single-label tasks (for
example the technique ID) or an iterable of elements for set-valued tasks (tactics, CWE list,
sentence IDs). Labels are normalised (strings stripped and upper-cased) before counting.

Single label: the majority is the label of at least 2 of the 3 votes; agreement is
``unanimous`` (all 3 votes give it), ``2_of_3`` or ``split`` (no majority).
Set-valued: the majority set holds the elements chosen by at least 2 votes; agreement is
``unanimous`` when all 3 votes equal it, ``2_of_3`` when exactly two do, ``split`` otherwise.
A vote that did not parse, or a voter without a vote, counts as a vote that agrees with
nothing. Majorities are recomputed from ``votes.jsonl`` each time, so votes added later (a late
voter) change them.

Content refusals: a slot whose vote is a content refusal and that no substitute filled
(``refused`` in its only rows) leaves the item with two votes; its agreement is
``two_votes_only`` (full review, never a quick accept), and the majority label is shown only when
the two votes agree. A substitute row fills its slot like any vote.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from cybercti.benchlabel.votes import read_jsonl

AGREEMENTS = ("unanimous", "2_of_3", "split", "two_votes_only")


def norm_element(x: Any) -> Any:
    if isinstance(x, str):
        return x.strip().upper()
    if isinstance(x, (list, tuple)):
        return tuple(norm_element(v) for v in x)
    if isinstance(x, dict):
        return json.dumps(x, sort_keys=True)
    return x


def single_majority(labels: list[Any], n_voters: int = 3) -> tuple[Any, str]:
    """Majority label (None when there is none) and agreement of single-label votes.
    ``labels`` holds one entry per voter; None is a missing or unparsed vote."""
    vals = [norm_element(x) for x in labels if x is not None]
    if not vals:
        return None, "split"
    lab, c = Counter(vals).most_common(1)[0]
    if c < 2:
        return None, "split"
    return lab, ("unanimous" if c == n_voters and len(labels) == n_voters else "2_of_3")


def set_majority(labels: list[Iterable[Any] | None], n_voters: int = 3) -> tuple[frozenset, str]:
    """Majority set and agreement of set-valued votes (None is a missing or unparsed vote)."""
    sets = [None if x is None else frozenset(norm_element(v) for v in x) for x in labels]
    counts = Counter(e for s in sets if s is not None for e in s)
    maj = frozenset(e for e, c in counts.items() if c >= 2)
    equal = sum(1 for s in sets if s is not None and s == maj)
    if equal == n_voters and len(sets) == n_voters:
        return maj, "unanimous"
    if equal == 2:
        return maj, "2_of_3"
    return maj, "split"


def label_to_json(label: Any) -> Any:
    """A JSON-friendly form of a label (sets become sorted lists)."""
    if isinstance(label, (set, frozenset)):
        return sorted(label_to_json(x) for x in label)
    if isinstance(label, tuple):
        return [label_to_json(x) for x in label]
    return label


def slot_rows(votes: list[dict], voters: tuple[str, ...] = ("V1", "V2", "V3")) -> dict[tuple[str, str], dict]:
    """The row that fills each (item_id, slot): the last vote that is not a content refusal,
    else the last refusal. Raises on a voter outside ``voters``."""
    out: dict[tuple[str, str], dict] = {}
    for r in votes:
        if r.get("voter") not in voters:
            raise ValueError(f"vote of {r.get('item_id')} has voter {r.get('voter')!r}, not one of {voters}")
        k = (r["item_id"], r["voter"])
        if r.get("refused") and k in out and not out[k].get("refused"):
            continue
        out[k] = r
    return out


def majorities(votes: list[dict] | str | Path, label_fn: Callable[[Any], Any], kind: str = "single",
               voters: tuple[str, ...] = ("V1", "V2", "V3")) -> list[dict]:
    """One row per item: item_id, task, labels per voter, majority_label, agreement, n_votes,
    refused_slots and substitutes (slot -> model ID)."""
    rows = read_jsonl(Path(votes)) if isinstance(votes, (str, Path)) else votes
    chosen = slot_rows(rows, voters)
    by_item: dict[str, dict[str, dict]] = defaultdict(dict)
    for (item_id, slot), r in chosen.items():
        by_item[item_id][slot] = r
    out = []
    for item_id in sorted(by_item):
        per = by_item[item_id]
        labels: list[Any] = []
        for v in voters:
            r = per.get(v)
            if r is None or not r.get("parse_ok") or r.get("answer") is None:
                labels.append(None)
                continue
            try:
                labels.append(label_fn(r["answer"]))
            except (KeyError, TypeError, ValueError):
                labels.append(None)
        if kind == "set":
            maj, agr = set_majority(labels, len(voters))
        elif kind == "single":
            maj, agr = single_majority(labels, len(voters))
        else:
            raise ValueError(f"kind must be single or set, not {kind!r}")
        has_majority = agr != "split"
        refused = [v for v in voters if per.get(v, {}).get("refused")]
        if refused:
            agr = "two_votes_only"
        out.append({"item_id": item_id, "task": next(iter(per.values())).get("task"), "kind": kind,
                    "labels": {v: label_to_json(lab) for v, lab in zip(voters, labels, strict=True)},
                    "majority_label": label_to_json(maj), "agreement": agr, "has_majority": has_majority,
                    "n_votes": sum(1 for x in labels if x is not None), "refused_slots": refused,
                    "substitutes": {v: per[v].get("model_id") for v in voters
                                    if v in per and per[v].get("substitute_for")}})
    return out


def agreement_shares(rows: list[dict]) -> dict[str, dict]:
    """Per task (and ``all``): item count and the share of each agreement class, plus the share
    with a majority."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[r["task"]].append(r)
        groups["all"].append(r)
    out = {}
    for t, rs in sorted(groups.items()):
        c = Counter(r["agreement"] for r in rs)
        n = len(rs)
        out[t] = {"items": n, **{a: c.get(a, 0) for a in AGREEMENTS},
                  **{f"share_{a}": round(c.get(a, 0) / n, 4) for a in AGREEMENTS},
                  "share_majority": round(sum(1 for r in rs if r.get("has_majority")) / n, 4),
                  "items_with_refused_slot": sum(1 for r in rs if r.get("refused_slots")),
                  "items_with_substitute": sum(1 for r in rs if r.get("substitutes"))}
    return out


def review_rows(requests: list[dict], votes: list[dict] | str | Path, majority_rows: list[dict], *,
                anchor_item_ids: set[str] = frozenset(), excerpt_field: str = "source_excerpt",
                question_field: str = "question", subset_field: str = "subset",
                voters: tuple[str, ...] = ("V1", "V2", "V3"), extra_columns: list[str] | None = None,
                anchor_columns: list[str] | None = None) -> list[dict]:
    """Review rows in the common format (input of ``sheets.export_review``), one per request
    that has a majority row. ``anchor_item_ids`` (from ``review.anchor_ids``) mark the anchors."""
    vrows = read_jsonl(Path(votes)) if isinstance(votes, (str, Path)) else votes
    last = slot_rows(vrows, voters)
    maj = {m["item_id"]: m for m in majority_rows}
    out = []
    for r in requests:
        m = maj.get(r["item_id"])
        if m is None:
            continue
        vs = []
        for voter in voters:
            v = last.get((r["item_id"], voter))
            if v is not None:
                answer = v.get("answer") if v.get("parse_ok") else None
                if v.get("refused"):
                    answer = f"refused: {v['refused']} (no substitute answered)"
                vs.append({"voter": voter, "model_id": v.get("model_id"), "answer": answer,
                           "evidence": v.get("evidence") or [],
                           **({"substitute_for": v["substitute_for"]} if v.get("substitute_for") else {})})
        row = {"item_id": r["item_id"], "task": r["task"], "subset": r.get(subset_field),
               "source_excerpt": r.get(excerpt_field), "question": r.get(question_field), "votes": vs,
               "majority_label": m["majority_label"], "agreement": m["agreement"],
               "label_source": "ai_majority_pending_human", "anchor": r["item_id"] in anchor_item_ids}
        if extra_columns:
            row["extra_columns"] = list(extra_columns)
        if anchor_columns:
            row["anchor_columns"] = list(anchor_columns)
        out.append(row)
    return out


def refusal_counts(votes: list[dict] | str | Path) -> dict[str, dict]:
    """Per task (and ``all``): content refusals per model, substitute votes per model, and slots
    refused on every route. Reported apart from API errors (those are in call_errors.jsonl)."""
    rows = read_jsonl(Path(votes)) if isinstance(votes, (str, Path)) else votes
    out: dict[str, dict] = defaultdict(lambda: {"content_refused": Counter(), "substitute_votes": Counter(),
                                                 "slots_refused_on_every_route": 0})
    filled: dict[tuple[str, str], bool] = {}
    task_of: dict[str, str] = {}
    for r in rows:
        k = (r["item_id"], r["voter"])
        task_of[r["item_id"]] = r.get("task")
        filled[k] = filled.get(k, False) or not r.get("refused")
        for t in (r.get("task"), "all"):
            if r.get("refused"):
                out[t]["content_refused"][r.get("model_id")] += 1
            elif r.get("substitute_for"):
                out[t]["substitute_votes"][r.get("model_id")] += 1
    for (item_id, _slot), ok in filled.items():
        if not ok:
            for t in (task_of[item_id], "all"):
                out[t]["slots_refused_on_every_route"] += 1
    return {t: {"content_refused": dict(v["content_refused"]), "substitute_votes": dict(v["substitute_votes"]),
                "slots_refused_on_every_route": v["slots_refused_on_every_route"]} for t, v in sorted(out.items())}
