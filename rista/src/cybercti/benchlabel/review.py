"""Reading filled review sheets back, the anchor draw, and agreement with people.

``import_review`` reads a filled ``review_<track>.xlsx`` (both sheets) or the two csv files and
writes, into a new folder ``<track>/review/<build>/import_<time>/``:
- ``decisions.jsonl``: item_id, task, sheet, reviewer, decision, corrected_label, note, the
  extra columns, source file and its sha256. A blind anchor label becomes the decision: accept
  when it equals the AI majority, correct with the blind label when it differs;
- ``errors.jsonl``: every row that fails validation, with the reason (never dropped silently);
- ``anchor_differences.jsonl``: anchors whose blind label differs from the AI majority, for a
  second look;
- ``summary.json``: counts, Cohen's kappa per task (AI majority against the human label) and
  the anchor agreement per task (blind label against the AI majority).

Labels are compared after normalisation (``label_key``): JSON is parsed when possible, strings
are stripped and upper-cased, lists compare as sets. A track can pass its own ``label_key``.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cybercti.benchlabel.sheets import BASE_COLUMNS, DECISIONS, read_csv, read_xlsx
from cybercti.benchlabel.votes import read_jsonl


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm(x: Any) -> Any:
    if isinstance(x, str):
        return x.strip().upper()
    if isinstance(x, (list, tuple, set, frozenset)):
        return frozenset(_norm(v) for v in x)
    if isinstance(x, dict):
        return tuple(sorted((k, _norm(v)) for k, v in x.items()))
    return x


def label_key(label: Any) -> Any:
    """A comparable form of a label given as JSON text, a string, a list or a dict."""
    if isinstance(label, str):
        s = label.strip()
        if s[:1] in "[{\"":
            try:
                return _norm(json.loads(s))
            except json.JSONDecodeError:
                pass
        if "," in s and s[:1] not in "[{":  # "T1059, T1566" typed by a person
            return frozenset(_norm(p) for p in s.split(",") if p.strip())
        return _norm(s)
    return _norm(label)


def _equal(a: Any, b: Any, key: Callable[[Any], Any]) -> bool:
    ka, kb = key(a), key(b)
    if isinstance(ka, frozenset) and not isinstance(kb, frozenset):
        kb = frozenset([kb])
    if isinstance(kb, frozenset) and not isinstance(ka, frozenset):
        ka = frozenset([ka])
    return ka == kb


# ------------------------------------------------------------------ anchors


def draw_anchors(candidates: list[dict], track_dir: str | Path, n_per_task: int = 30, seed: int = 20261210) -> dict:
    """Draw about ``n_per_task`` anchors per task, once per task, stratified by subset
    (proportional, largest remainder, at least one per subset when the count allows).
    ``candidates``: every gated candidate of the task, ``{item_id, task, subset}``. Tasks already
    in ``<track>/anchors.json`` keep their draw; a new task is added (the previous file is kept
    as ``anchors.json.<time>.prev``)."""
    path = Path(track_dir) / "anchors.json"
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"tasks": {}}
    by_task: dict[str, list[dict]] = defaultdict(list)
    for c in candidates:
        by_task[c["task"]].append(c)
    added = []
    for task in sorted(by_task):
        if task in current["tasks"]:
            continue
        pool = sorted(by_task[task], key=lambda c: c["item_id"])
        ids = [c["item_id"] for c in pool]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{task}: candidate item_ids repeat")
        rng = random.Random(f"{seed}:{task}")
        subsets: dict[str, list[str]] = defaultdict(list)
        for c in pool:
            subsets[c.get("subset") or "-"].append(c["item_id"])
        n = min(n_per_task, len(pool))
        quota = {s: n * len(v) / len(pool) for s, v in subsets.items()}
        take = {s: int(q) for s, q in quota.items()}
        if n >= len(subsets):
            for s in take:
                take[s] = max(take[s], 1)
        while sum(take.values()) > n:
            s = max((s for s in take if take[s] > 1), key=lambda s: take[s] - quota[s])
            take[s] -= 1
        for s in sorted(quota, key=lambda s: (-(quota[s] - int(quota[s])), s)):
            if sum(take.values()) >= n:
                break
            if take[s] < len(subsets[s]):
                take[s] += 1
        chosen = []
        for s in sorted(subsets):
            chosen += rng.sample(sorted(subsets[s]), min(take[s], len(subsets[s])))
        current["tasks"][task] = {"seed": seed, "n_candidates": len(pool), "n": len(chosen),
                                  "per_subset": {s: sum(1 for i in chosen if i in set(subsets[s])) for s in subsets},
                                  "candidates_per_subset": {s: len(v) for s, v in subsets.items()},
                                  "drawn_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                                  "item_ids": sorted(chosen)}
        added.append(task)
    if added:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            prev = path.with_name(f"anchors.json.{datetime.datetime.now().strftime('%Y%m%dT%H%M%S')}.prev")
            prev.write_bytes(path.read_bytes())
        tmp = path.with_name("anchors.json.tmp")
        tmp.write_text(json.dumps(current, indent=1), encoding="utf-8")
        tmp.replace(path)
    current["added"] = added
    return current


def anchor_ids(track_dir: str | Path) -> set[str]:
    path = Path(track_dir) / "anchors.json"
    if not path.exists():
        return set()
    return {i for t in json.loads(path.read_text(encoding="utf-8"))["tasks"].values() for i in t["item_ids"]}


# ------------------------------------------------------------------ agreement


def cohen_kappa(a: list[Any], b: list[Any]) -> float | None:
    """Cohen's kappa of two label lists (hashable labels). None when undefined (no items, or
    both raters use one and the same label)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    if pe >= 1.0:
        return None
    return round((po - pe) / (1 - pe), 4)


# ------------------------------------------------------------------ import


def _rows_from(path: Path, anchors_csv: Path | None) -> tuple[list[tuple[str, dict]], list[str]]:
    files = [str(path)]
    if path.suffix == ".xlsx":
        rows = [("review", r) for r in read_xlsx(path, "review")]
        rows += [("anchor_blind", r) for r in read_xlsx(path, "anchor_blind")]
    else:
        rows = [("review", r) for r in read_csv(path)]
        if anchors_csv is not None:
            rows += [("anchor_blind", r) for r in read_csv(anchors_csv)]
            files.append(str(anchors_csv))
    return rows, files


def import_review(filled: str | Path, review_rows: str | Path | list[dict], out_dir: str | Path, *,
                  anchors_csv: str | Path | None = None,
                  label_key_fn: Callable[[Any], Any] = label_key) -> dict:
    """Validate a filled sheet against the review rows it was exported from and write the
    decisions. ``out_dir`` is the build folder; a new ``import_<time>`` folder is made in it."""
    filled = Path(filled)
    rr = read_jsonl(Path(review_rows)) if isinstance(review_rows, (str, Path)) else list(review_rows)
    known = {r["item_id"]: r for r in rr}
    rows, files = _rows_from(filled, Path(anchors_csv) if anchors_csv else None)
    shas = {f: sha256_file(f) for f in files}
    decisions, errors, diffs = [], [], []
    seen: set[str] = set()
    for sheet, r in rows:
        item_id = (r.get("item_id") or "").strip()
        src = {"sheet": sheet, "source_file": files[0] if sheet == "review" or len(files) == 1 else files[-1]}
        src["file_sha256"] = shas[src["source_file"]]

        def err(reason: str, _r: dict = r, _id: str = item_id, _src: dict = src) -> None:
            errors.append({"item_id": _id, "reason": reason, **_src, "row": _r})

        if item_id not in known:
            err("item_id not in the review rows")
            continue
        if item_id in seen:
            err("item_id appears twice")
            continue
        seen.add(item_id)
        rec = known[item_id]
        if bool(rec.get("anchor")) != (sheet == "anchor_blind"):
            err(f"item is {'an anchor' if rec.get('anchor') else 'not an anchor'} but sits in sheet {sheet}")
            continue
        reviewer = (r.get("reviewer") or "").strip()
        note = r.get("note") or ""
        base = {"item_id": item_id, "task": rec.get("task"), "reviewer": reviewer, "note": note, **src}
        if sheet == "review":
            decision = (r.get("decision") or "").strip().lower()
            corrected = (r.get("corrected_label") or "").strip()
            extra = {c: r.get(c, "") for c in (rec.get("extra_columns") or [])}
            if not decision:
                if reviewer or corrected or any(str(v).strip() for v in extra.values()):
                    err("row is filled in but has no decision")
                continue  # not reviewed yet
            if decision not in DECISIONS:
                err(f"decision {decision!r} is not accept, correct or reject")
                continue
            if not reviewer:
                err("decision without a reviewer")
                continue
            if decision == "correct" and not corrected:
                err("decision correct without a corrected_label")
                continue
            if decision != "correct" and corrected:
                err(f"corrected_label given with decision {decision}")
                continue
            decisions.append({**base, "decision": decision, "corrected_label": corrected or None,
                              "ai_majority": rec.get("majority_label"), "agreement": rec.get("agreement"),
                              "extra": extra, "anchor": False})
        else:
            blind_cols = rec.get("anchor_columns") or ["blind_label"]
            blind = {c: (r.get(c) or "").strip() for c in blind_cols}
            label = blind[blind_cols[0]]
            if not label:
                if reviewer or any(blind.values()):
                    err(f"anchor row is filled in but {blind_cols[0]} is empty")
                continue
            if not reviewer:
                err("blind label without a reviewer")
                continue
            maj = rec.get("majority_label")
            same = maj is not None and _equal(label, maj, label_key_fn)
            d = {**base, "decision": "accept" if same else "correct", "corrected_label": None if same else label,
                 "blind": blind, "ai_majority": maj, "agreement": rec.get("agreement"), "anchor": True,
                 "anchor_match": same}
            decisions.append(d)
            if not same:
                diffs.append({"item_id": item_id, "task": rec.get("task"), "blind_label": label, "ai_majority": maj,
                              "agreement": rec.get("agreement"), "reviewer": reviewer, "note": note})
    # agreement with people, per task
    per_task: dict[str, dict] = {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for d in decisions:
        groups[d["task"]].append(d)
    for task, ds in sorted(groups.items()):
        rated = [d for d in ds if d["decision"] in ("accept", "correct") and d["ai_majority"] is not None]
        ai = [repr(label_key_fn(d["ai_majority"])) for d in rated]
        human = [repr(label_key_fn(d["ai_majority"] if d["decision"] == "accept" else d["corrected_label"]))
                 for d in rated]
        anchors = [d for d in ds if d["anchor"]]
        c = Counter(d["decision"] for d in ds)
        per_task[task] = {"decisions": len(ds), **{k: c.get(k, 0) for k in DECISIONS},
                          "kappa_ai_vs_human": cohen_kappa(ai, human), "kappa_n": len(rated),
                          "anchors_labelled": len(anchors),
                          "anchor_agreement": round(sum(d["anchor_match"] for d in anchors) / len(anchors), 4)
                          if anchors else None}
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    out = Path(out_dir) / f"import_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (("decisions.jsonl", decisions), ("errors.jsonl", errors),
                       ("anchor_differences.jsonl", diffs)):
        with open(out / name, "x", encoding="utf-8") as fh:
            for d in data:
                fh.write(json.dumps(d, ensure_ascii=False, default=str) + "\n")
    summary = {"filled": [str(f) for f in files], "sha256": shas, "rows_read": len(rows),
               "review_rows_known": len(known), "decisions": len(decisions), "errors": len(errors),
               "anchor_differences": len(diffs), "not_reviewed": len(known) - len(decisions) - len(
                   {e["item_id"] for e in errors if e["item_id"] in known}),
               "per_task": per_task, "out": str(out)}
    with open(out / "summary.json", "x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    return summary


__all__ = ["BASE_COLUMNS", "anchor_ids", "cohen_kappa", "draw_anchors", "import_review", "label_key"]
