"""Assembler of the provisional benchmark (v2-provisional).

``assemble`` builds ``phase2/benchmark_v2_provisional/<build_id>/tasks/tNN_test.jsonl`` per task
from:
- the frozen Stage 3 test file of the task, copied (never changed in place); every copy gets
  ``meta.extra`` benchmark_version ``v2-provisional``, label_source ``source_original``, subset
  ``frozen_v1``, and the ``known_limit`` a track lists for it (a Stage 3 label_source or subset is
  kept as ``stage3_label_source`` or ``stage3_subset``);
- every new item of the task from the given provisional item files (validated again: v2p- ID,
  gate pass record, no collision with a frozen ID);
- human decisions, when decisions files are given: a rejected item leaves, a corrected label
  replaces the AI majority, and accepted or corrected items get label_source
  ``ai_majority_human_verified`` (human_review ``accepted`` or ``corrected``), or the label_source and
  human_review a decision row names (an AI-assisted review approved by the user). Items without a
  decision stay ``ai_majority_pending_human``.
Known limits come from the tracks' ``known_limits.jsonl`` rows ``{task, item_id, known_limit}``.
``manifest.json`` records counts per task and subset, every input file with its sha256, and the
decisions applied. A build folder that exists is never written again.
"""

from __future__ import annotations

import datetime
import json
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cybercti.benchlabel.items import (
    BENCHMARK_VERSION,
    ProvisionalItemError,
    validate_provisional,
)
from cybercti.benchlabel.review import sha256_file
from cybercti.benchlabel.votes import read_jsonl
from cybercti.schema import Item, load_items

FROZEN_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks")
OUT_ROOT = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/benchmark_v2_provisional")
MANIFEST_KEYS = {"build_id", "benchmark_version", "built_utc", "git_commit", "git_dirty", "tasks", "total_items",
                 "inputs", "decisions_applied", "decisions_not_matching_a_build_item", "note"}


def default_apply_label(item: Item, corrected_label: str) -> str:
    """A corrected label must be the full answer JSON object of the task."""
    try:
        obj = json.loads(corrected_label)
    except json.JSONDecodeError as exc:
        raise ProvisionalItemError(f"{item.id}: corrected_label is not a JSON answer object: {exc}") from None
    if not isinstance(obj, dict):
        raise ProvisionalItemError(f"{item.id}: corrected_label is not a JSON object")
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def label_answer(key: str, kind: str = "single") -> Callable[[Item, str], str]:
    """The inverse of a track's ``label_fn`` for answers of one field: a corrected label as a
    person types it (``T1133``; ``TA0001, TA0002`` or a JSON list for sets; or a full JSON answer
    object) becomes the answer JSON ``{key: label}``. Labels are stripped and upper-cased."""

    def apply(item: Item, corrected_label: str) -> str:
        s = (corrected_label or "").strip()
        val: object = s
        if s[:1] in "[{\"":
            try:
                val = json.loads(s)
            except json.JSONDecodeError:
                raise ProvisionalItemError(f"{item.id}: corrected_label {s!r} is not valid JSON") from None
        if isinstance(val, dict):
            return json.dumps(val, sort_keys=True, ensure_ascii=False)
        if kind == "set":
            parts = val if isinstance(val, list) else [p for p in str(val).split(",")]
            out = sorted({str(p).strip().upper() for p in parts if str(p).strip()})
            return json.dumps({key: out}, sort_keys=True, ensure_ascii=False)
        if isinstance(val, list):
            raise ProvisionalItemError(f"{item.id}: a list is not a single label")
        if not str(val).strip():
            raise ProvisionalItemError(f"{item.id}: empty corrected_label")
        return json.dumps({key: str(val).strip().upper()}, sort_keys=True, ensure_ascii=False)

    return apply


def _git() -> dict:
    try:
        from cybercti.provenance import git_info

        commit, dirty = git_info()
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:  # noqa: BLE001
        return {}


def assemble(build_id: str, new_item_files: list[str | Path], *, tasks: list[str] | None = None,
             decisions_files: list[str | Path] = (), known_limits_files: list[str | Path] = (),
             frozen_dir: str | Path = FROZEN_DIR, out_root: str | Path = OUT_ROOT,
             apply_label: Callable[[Item, str], str] = default_apply_label,
             manifest_extra: dict | None = None) -> dict:
    """``manifest_extra`` adds keys to ``manifest.json`` (for example which subsets are in task
    means); a key the assembler writes itself is refused."""
    out = Path(out_root) / build_id
    if out.exists():
        raise FileExistsError(f"{out} exists; a build is never overwritten")
    clash = sorted(set(manifest_extra or {}) & MANIFEST_KEYS)
    if clash:
        raise ValueError(f"manifest_extra repeats manifest keys: {clash}")
    inputs: list[dict] = []

    def record(p: Path, role: str) -> None:
        inputs.append({"role": role, "path": str(p), "sha256": sha256_file(p)})

    # known limits
    limits: dict[tuple[str, str], str] = {}
    for f in known_limits_files:
        record(Path(f), "known_limits")
        for r in read_jsonl(Path(f)):
            limits[(r["task"], r["item_id"])] = r["known_limit"]
    # new items
    new_by_task: dict[str, list[Item]] = defaultdict(list)
    for f in new_item_files:
        record(Path(f), "new_items")
        for it in load_items(f):
            new_by_task[it.task].append(it)
    # decisions
    decisions: dict[str, dict] = {}
    for f in decisions_files:
        record(Path(f), "decisions")
        for d in read_jsonl(Path(f)):
            old = decisions.get(d["item_id"])
            if old and (old["decision"], old.get("corrected_label")) != (d["decision"], d.get("corrected_label")):
                raise ValueError(f"{d['item_id']}: conflicting decisions in the decisions files")
            decisions[d["item_id"]] = d
    task_list = sorted(set(tasks or new_by_task))
    unknown = sorted(set(new_by_task) - set(task_list))
    if unknown:
        raise ValueError(f"new items for tasks outside the build: {unknown}")
    built: dict[str, list[Item]] = {}
    applied: dict[str, Counter] = defaultdict(Counter)
    used_decisions: set[str] = set()
    for task in task_list:
        fpath = Path(frozen_dir) / f"{task}_test.jsonl"
        record(fpath, "frozen_test")
        frozen = load_items(fpath)
        frozen_ids = {i.id for i in frozen}
        items: list[Item] = []
        for it in frozen:
            ex = dict(it.meta.extra)
            for k in ("label_source", "subset"):
                if k in ex:
                    ex[f"stage3_{k}"] = ex[k]  # keep the Stage 3 value next to the v2 one
            ex.update(benchmark_version=BENCHMARK_VERSION, label_source="source_original", subset="frozen_v1")
            if (task, it.id) in limits:
                ex["known_limit"] = limits[(task, it.id)]
            items.append(it.model_copy(update={"meta": it.meta.model_copy(update={"extra": ex})}, deep=True))
        for it in new_by_task.get(task, []):
            it = validate_provisional(it, frozen_ids)
            ex = dict(it.meta.extra)
            if (task, it.id) in limits:
                ex["known_limit"] = limits[(task, it.id)]
            answer = it.answer
            d = decisions.get(it.id)
            if d is not None:
                used_decisions.add(it.id)
                if d["decision"] == "reject":
                    applied[task]["reject"] += 1
                    continue
                if d["decision"] == "correct":
                    ex["ai_majority_answer"] = it.answer
                    answer = apply_label(it, d["corrected_label"])
                    ex["human_review"] = "corrected"
                elif d["decision"] == "accept":
                    ex["human_review"] = "accepted"
                else:
                    raise ValueError(f"{it.id}: unknown decision {d['decision']!r}")
                applied[task][d["decision"]] += 1
                if ex.get("label_source") != "source_original":
                    ex["label_source"] = d.get("label_source") or "ai_majority_human_verified"
                # A review that was not a person's own says so (for example user_approved_ai_assisted).
                if d.get("human_review"):
                    ex["human_review"] = d["human_review"]
                ex["reviewer"] = d.get("reviewer")
                ex["review_anchor"] = bool(d.get("anchor"))
            new = it.model_copy(update={"answer": answer, "meta": it.meta.model_copy(update={"extra": ex})}, deep=True)
            items.append(validate_provisional(Item.model_validate(new.model_dump()), frozen_ids))
        ids = [i.id for i in items]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{task}: repeated item IDs in the build")
        built[task] = [Item.model_validate(i.model_dump()) for i in items]
    stray = sorted(set(decisions) - used_decisions)
    (out / "tasks").mkdir(parents=True, exist_ok=False)
    counts: dict[str, dict] = {}
    for task, items in built.items():
        with open(out / "tasks" / f"{task}_test.jsonl", "x", encoding="utf-8") as fh:
            for it in items:
                fh.write(it.to_jsonl_line() + "\n")
        sub = Counter(i.meta.extra.get("subset") for i in items)
        src = Counter(i.meta.extra.get("label_source") for i in items)
        counts[task] = {"items": len(items), "per_subset": dict(sorted(sub.items())),
                        "per_label_source": dict(sorted(src.items())),
                        "known_limit": sum(1 for i in items if i.meta.extra.get("known_limit"))}
    manifest = {"build_id": build_id, "benchmark_version": BENCHMARK_VERSION,
                "built_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"), **_git(),
                "tasks": counts, "total_items": sum(c["items"] for c in counts.values()), "inputs": inputs,
                "decisions_applied": {t: dict(c) for t, c in applied.items()},
                "decisions_not_matching_a_build_item": stray,
                "note": "Benchmark test items. Never training data."}
    manifest.update(manifest_extra or {})
    with open(out / "manifest.json", "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
    return manifest


def load_known_limits(path: str | Path) -> list[dict[str, Any]]:
    return read_jsonl(Path(path))
