import importlib.util
from pathlib import Path

import pytest

from cybercti.benchlabel.assemble import assemble

spec = importlib.util.spec_from_file_location("bsu2_build_v2p",
                                              Path(__file__).resolve().parents[1] / "scripts/bsu2_build_v2p.py")
v2p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2p)


def test_behaviour_split_keeps_unflagged_accepts_only():
    rows = [{"item_id": "a", "outcome": "accept", "flags": ["regate_minor"], "reason": None},
            {"item_id": "b", "outcome": "accept", "flags": ["gold_matched_normal_events"], "reason": None},
            {"item_id": "c", "outcome": "translator_failed", "flags": [], "reason": "did not parse"}]
    checked, review = v2p.behaviour_split(rows)
    assert checked == {"a"}
    assert review == {"b": "gold rule matched normal events", "c": "translator_failed: did not parse"}


def test_relabel_keeps_prompt_and_marks_task_mean():
    it = {"prompt": [{"role": "user", "content": "q"}], "answer": "x", "meta": {"extra": {"subset": "old"}}}
    out = v2p.relabel(it, v2p.PENDING)
    assert (out["prompt"], out["answer"]) == (it["prompt"], it["answer"])
    assert out["meta"]["extra"] == {"subset": v2p.PENDING, "subset_before_review": "old", "in_task_mean": False}
    assert it["meta"]["extra"] == {"subset": "old"}


def test_means_map_leaves_out_experimental_and_pending():
    got = v2p.means_map({"t19": {"per_subset": {"frozen_v1": 53, v2p.CHECKED: 50, v2p.PENDING: 11}}})
    assert got["t19"]["task_mean_items"] == 103
    assert got["t19"]["outside_task_mean"] == {v2p.PENDING: 11}


def test_manifest_extra_may_not_replace_manifest_keys(tmp_path):
    with pytest.raises(ValueError, match="repeats manifest keys"):
        assemble("b", [], out_root=tmp_path, manifest_extra={"tasks": {}})
    assert not (tmp_path / "b").exists()


def test_verified_card_keeps_reviewer_and_names_earlier_anchors():
    card = {"name": v2p.VERIFIED, "label_method": "m", "score_reporting": "inside the task mean"}
    decisions = {"a": {"decision": "accept", "reviewer": "codex assisted (X)"},
                 "b": {"decision": "accept", "reviewer": "codex assisted (X)"},
                 "c": {"decision": "reject", "reviewer": "codex assisted (X)"}}
    rows = [{"item_id": "a", "anchor": True}, {"item_id": "b", "anchor": False}, {"item_id": "c", "anchor": True}]
    got = v2p.verified_card(card, decisions, rows, "see README")
    assert v2p.VERIFIED == "new_ai_translated_user_approved_ai_assisted"
    assert v2p.VERIFIED not in v2p.OUT_OF_MEANS
    from cybercti.benchlabel.items import HUMAN_REVIEW, LABEL_SOURCES

    assert v2p.VERIFIED_LABEL_SOURCE in LABEL_SOURCES and v2p.VERIFIED_HUMAN_REVIEW in HUMAN_REVIEW
    assert got["reviewer_verbatim"] == ["codex assisted (X)"]
    assert got["accepted"] == 2
    assert got["earlier_blind_anchors_judged_non_blind"]["items"] == ["a"]
    assert got["label_method"] == "m" and "approved by the user" in got["review"]
