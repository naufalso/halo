"""Provisional benchmark items (common.md format): validation and writing.

A provisional item is a Stage 3 ``cybercti.schema.Item`` with split ``test``, an ID prefixed
``v2p-``, and ``meta.extra`` holding at least: benchmark_version ``v2-provisional``,
label_source, subset, subject (cve, ghsa, advisory, attack_id, capec, names, strings),
drafting_models, prompt_version, agreement, human_review, and a gate pass record
``gate: {subject: pass, text: pass, gate_version}``. An item without a gate pass is refused.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from cybercti.schema import Item

BENCHMARK_VERSION = "v2-provisional"
ID_PREFIX = "v2p-"
# ai_translated_user_approved_ai_assisted: review decisions written with an AI assistant and approved by the
# user (Sigma rule writing, Dec 11); not a human-only review.
LABEL_SOURCES = ("source_original", "ai_majority_pending_human", "ai_majority_human_verified",
                 "ai_translated_user_approved_ai_assisted")
AGREEMENTS = ("unanimous", "2_of_3", "split", "two_votes_only", "source_original")
HUMAN_REVIEW = ("pending", "accepted", "corrected", "user_approved_ai_assisted")
SUBJECT_KEYS = ("cve", "ghsa", "advisory", "attack_id", "capec", "names", "strings")
REQUIRED_EXTRA = ("benchmark_version", "label_source", "subset", "subject", "drafting_models", "prompt_version",
                  "agreement", "human_review", "gate")


class ProvisionalItemError(ValueError):
    pass


def check_gate(gate: Any) -> None:
    if not isinstance(gate, dict):
        raise ProvisionalItemError("no gate pass record (meta.extra.gate)")
    if gate.get("subject") != "pass" or gate.get("text") != "pass":
        raise ProvisionalItemError(f"gate did not pass: {gate}")
    if not gate.get("gate_version"):
        raise ProvisionalItemError("gate record without gate_version")


def validate_provisional(item: Item | dict, frozen_ids: set[str] | None = None, check_registry: bool = True) -> Item:

    it = item if isinstance(item, Item) else Item.model_validate(item)
    if it.split != "test":
        raise ProvisionalItemError(f"{it.id}: split must be test")
    if not it.id.startswith(ID_PREFIX):
        raise ProvisionalItemError(f"{it.id}: ID must start with {ID_PREFIX}")
    if frozen_ids and it.id in frozen_ids:
        raise ProvisionalItemError(f"{it.id}: ID collides with a frozen item")
    ex = it.meta.extra
    missing = [k for k in REQUIRED_EXTRA if k not in ex]
    if missing:
        raise ProvisionalItemError(f"{it.id}: meta.extra lacks {missing}")
    if ex["benchmark_version"] != BENCHMARK_VERSION:
        raise ProvisionalItemError(f"{it.id}: benchmark_version must be {BENCHMARK_VERSION}")
    if ex["label_source"] not in LABEL_SOURCES:
        raise ProvisionalItemError(f"{it.id}: label_source {ex['label_source']!r}")
    if ex["agreement"] not in AGREEMENTS:
        raise ProvisionalItemError(f"{it.id}: agreement {ex['agreement']!r}")
    if ex["human_review"] not in HUMAN_REVIEW:
        raise ProvisionalItemError(f"{it.id}: human_review {ex['human_review']!r}")
    if not isinstance(ex["subset"], str) or not ex["subset"] or ex["subset"] == "frozen_v1":
        raise ProvisionalItemError(f"{it.id}: subset must name the new subset (frozen_v1 is for copied items)")
    subj = ex["subject"]
    if not isinstance(subj, dict) or any(k not in subj for k in SUBJECT_KEYS):
        raise ProvisionalItemError(f"{it.id}: subject must have the keys {SUBJECT_KEYS}")
    if not isinstance(ex["drafting_models"], list):
        raise ProvisionalItemError(f"{it.id}: drafting_models must be a list")
    if ex["label_source"] != "source_original" and not ex["drafting_models"]:
        raise ProvisionalItemError(f"{it.id}: an AI-labelled item needs its drafting_models")
    check_gate(ex["gate"])
    if check_registry:
        from cybercti.tasks.registry import validate_item

        try:
            validate_item(it)  # task registered, split allowed, answer in the task's reply format
        except Exception as exc:  # noqa: BLE001
            raise ProvisionalItemError(f"{it.id}: {exc}") from None
    return it


def make_provisional_item(*, item_id: str, task: str, prompt: list[dict], answer: dict | str, source: str,
                          source_id: str, license: str, generator_version: str, date: str | None, subset: str,
                          subject: dict, drafting_models: list[str], prompt_version: str, agreement: str,
                          gate: dict, label_source: str = "ai_majority_pending_human",
                          cluster: str | None = None, known_limit: str | None = None,
                          extra: dict | None = None) -> Item:
    """Build and validate one provisional item. ``item_id`` gets the v2p- prefix if it lacks it."""
    ex: dict[str, Any] = {"benchmark_version": BENCHMARK_VERSION, "label_source": label_source, "subset": subset,
                          "subject": {k: subject.get(k, []) for k in SUBJECT_KEYS},
                          "drafting_models": list(drafting_models), "prompt_version": prompt_version,
                          "agreement": agreement, "human_review": "pending", "gate": gate, **(extra or {})}
    if cluster is not None:
        ex["cluster"] = cluster
    if known_limit:
        ex["known_limit"] = known_limit
    ans = answer if isinstance(answer, str) else json.dumps(answer, sort_keys=True, ensure_ascii=False)
    it = Item.model_validate({
        "id": item_id if item_id.startswith(ID_PREFIX) else ID_PREFIX + item_id, "task": task, "split": "test",
        "prompt": prompt, "answer": ans,
        "meta": {"source": source, "source_id": source_id, "date": date, "license": license,
                 "generator_version": generator_version, "train_ok": False, "extra": ex}})
    return validate_provisional(it)


def write_provisional(items: Iterable[Item | dict], path: str | Path, frozen_ids: set[str] | None = None) -> int:
    """Validate every item, refuse repeated IDs, and write a new JSONL (never overwrites)."""
    vals = [validate_provisional(i, frozen_ids) for i in items]
    ids = [i.id for i in vals]
    if len(ids) != len(set(ids)):
        raise ProvisionalItemError("repeated item IDs")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x", encoding="utf-8") as fh:
        fh.writelines(it.to_jsonl_line() + "\n" for it in vals)
    return len(vals)
