"""Tests for the Track B builder (scripts/benchmark_scaleup_track_b.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from cybercti.schema import ChatMessage, Item, ItemMeta

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_scaleup_track_b.py"
_SPEC = importlib.util.spec_from_file_location("bsu2_track_b", _SCRIPT)
tb = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(tb)

RAW = Path(tb.RAW_DIR) / "catalogs" / "attack" / "enterprise-attack.json"
NOVEL = Path(
    "$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/audit/track_B/run3/"
    "software_novelty/software_name_hits.jsonl"
)
FROZEN18 = Path(tb.FROZEN_DIR) / "t18_test.jsonl"


def test_mask_violations_finds_leak_and_respects_boundaries() -> None:
    text = "[GROUP] used APT10 tools; apt28 also ran Cobalt Strike against Cobalt targets."
    bad, allowed = tb.mask_violations(text, ["APT1", "APT28", "Cobalt"], ["Cobalt Strike"])
    # APT1 does not match inside APT10; APT28 matches case-insensitively.
    assert bad == ["APT28", "Cobalt"]
    assert allowed == ["Cobalt"]


def test_mask_violations_clean_text() -> None:
    bad, allowed = tb.mask_violations("[GROUP] used [SOFTWARE].", ["APT28", "Fancy Bear"], [])
    assert bad == [] and allowed == []


def test_sha1_norm_ignores_case_and_punctuation() -> None:
    assert tb.sha1_norm("APT28 used X.") == tb.sha1_norm("apt28  used x")


def _item(i: int, subset: str) -> Item:
    return Item(
        id=f"v2p-t15_test_x{i}_{subset}",
        task="t15",
        split="test",
        prompt=[ChatMessage(role="system", content="s"), ChatMessage(role="user", content="u")],
        answer=json.dumps({"groups": ["APT28"]}),
        meta=ItemMeta(source="s", source_id=str(i), license="l", generator_version="g",
                      train_ok=False, extra={"subset": subset}),
    )


def test_pilot_ids_quota_and_determinism() -> None:
    items = [_item(i, s) for s in tb.SUBSETS for i in range(30)]
    first = tb.pilot_ids(items)
    assert first == tb.pilot_ids(items)
    assert len(first) == sum(tb.PILOT_QUOTA.values()) == 50
    for s, k in tb.PILOT_QUOTA.items():
        assert sum(1 for x in first if x.endswith(s)) == k


@pytest.fixture(scope="module")
def built():
    if not (RAW.exists() and NOVEL.exists() and FROZEN18.exists()):
        pytest.skip("ATT&CK 20.1 or Phase 1 inputs not available")
    ctx = tb.load_ctx()
    builder = tb.Builder(ctx, tb.novel_software_ids(str(NOVEL)), tb.advisories_by_rel())
    items = builder.build_t15() + builder.build_t18(tb.read_jsonl(FROZEN18))
    return ctx, builder, items


def test_counts_match_phase1(built) -> None:
    _, builder, items = built
    assert len(builder.novel) == 33
    by = {}
    for it in items:
        by[it.meta.extra["subset"]] = by.get(it.meta.extra["subset"], 0) + 1
    assert by == {tb.SUB_T15_EXISTING: 9, tb.SUB_SOFTWARE: 61, tb.SUB_T18: 36, tb.SUB_CAMPAIGN: 22}
    soft_groups = {}
    for it in items:
        if it.meta.extra["subset"] == tb.SUB_SOFTWARE:
            soft_groups[it.meta.extra["cluster"]] = soft_groups.get(it.meta.extra["cluster"], 0) + 1
    assert soft_groups == {"G0007": 3, "G0069": 8, "G0090": 5, "G0094": 2, "G0129": 4, "G1052": 3,
                           "G1053": 3, "G1054": 2, "G1056": 14, "G1058": 5, "G1059": 12}


def test_every_item_passes_checks(built) -> None:
    ctx, builder, items = built
    words: set[str] = set()
    frozen_ids = {r["id"] for r in tb.read_jsonl(FROZEN18)}
    for it in items:
        res = tb.check_item(it, builder.attack, ctx.catalogs, builder.users, frozen_ids,
                            builder.post_soft, words)
        assert res["ok"], res
        assert res["score_gold"] == 1.0 and res["score_wrong"] == 0.0


def test_check_catches_an_unmasked_software_name(built) -> None:
    ctx, builder, items = built
    soft = next(it for it in items if it.meta.extra["subset"] == tb.SUB_SOFTWARE)
    name = builder.attack.entities[soft.meta.extra["bundle_software_ids"][0]].name
    leaked = soft.model_copy(deep=True)
    leaked.prompt[1].content = leaked.prompt[1].content.replace("[SOFTWARE]", name, 1)
    res = tb.check_item(leaked, builder.attack, ctx.catalogs, builder.users, set(),
                        builder.post_soft, set())
    assert "software_name_leak" in res["fails"]


def test_check_catches_an_unmasked_group_name(built) -> None:
    ctx, builder, items = built
    it = next(x for x in items if x.task == "t15" and "[GROUP]" in x.prompt[1].content)
    leaked = it.model_copy(deep=True)
    leaked.prompt[1].content = leaked.prompt[1].content.replace(
        "[GROUP]", it.meta.extra["group_name"], 1)
    res = tb.check_item(leaked, builder.attack, ctx.catalogs, builder.users, set(),
                        builder.post_soft, set())
    assert "actor_name_leak" in res["fails"]


def test_review_rows_hide_nothing_in_anchor_and_carry_columns(built) -> None:
    _, _, items = built
    t15 = next(json.loads(i.model_dump_json()) for i in items if i.task == "t15")
    t18 = next(json.loads(i.model_dump_json()) for i in items if i.task == "t18")
    r = tb.review_row(t15, anchor=False)
    assert r["extra_columns"] == tb.LEAK_COLUMNS["t15"] and r["agreement"] == "source_original"
    assert r["majority_label"] == json.loads(t15["answer"])["groups"][0]
    a = tb.review_row(t15, anchor=True)
    assert a["anchor_columns"][0] == "blind_group"
    assert t15["meta"]["extra"]["group_name"] not in a["source_excerpt"] + a["question"]
    a18 = tb.review_row(t18, anchor=True)
    gold = sorted({s for c in json.loads(t18["answer"])["claims"] for s in c["evidence"]}, key=lambda s: int(s[1:]))
    assert json.loads(a18["majority_label"]) == gold
    assert tb.review_row(t18, anchor=False)["majority_label"] == t18["answer"]


def test_anchor_decisions_never_correct_the_gold(built) -> None:
    _, builder, _ = built
    rows = [{"item_id": "a", "task": "t15", "majority_label": "APT28"},
            {"item_id": "b", "task": "t15", "majority_label": "APT28"},
            {"item_id": "c", "task": "t18", "majority_label": json.dumps(["s2", "s10"])},
            {"item_id": "d", "task": "t15", "majority_label": "APT28"}]
    dec = [
        {"item_id": "a", "anchor": True, "decision": "correct", "corrected_label": "Fancy Bear",
         "blind": {"blind_group": "Fancy Bear", "masking_decision": ""}},
        {"item_id": "b", "anchor": True, "decision": "correct", "corrected_label": "Lazarus Group",
         "blind": {"blind_group": "Lazarus Group", "masking_decision": "reject"}},
        {"item_id": "c", "anchor": True, "decision": "correct", "corrected_label": "s10, s2",
         "blind": {"blind_target_sentence_ids": "s10, s2", "dossier_decision": "accept"}},
        {"item_id": "d", "anchor": False, "decision": "accept", "corrected_label": None},
    ]
    out = {d["item_id"]: d for d in tb.track_b_decisions(dec, rows, builder.attack)}
    assert out["a"]["decision"] == "accept" and out["a"]["anchor_match"] is True
    assert out["a"]["corrected_label"] is None
    assert out["b"]["decision"] == "reject" and out["b"]["anchor_match"] is False
    assert out["c"]["decision"] == "accept" and out["c"]["anchor_match"] is True
    assert out["d"] == dec[3]


def _anchor_row(item_id: str, subset: str, task: str = "t18") -> dict:
    return {"id": item_id, "task": task, "meta": {"extra": {"subset": subset}}}


def test_extend_anchors_adds_subsets_without_redraw(tmp_path: Path) -> None:
    old = {"tasks": {"t18": {"seed": 1, "n": 2, "item_ids": ["a", "b"]}}}
    (tmp_path / "anchors.json").write_text(json.dumps(old), encoding="utf-8")
    rows = [_anchor_row(f"r{i:02d}", "recut") for i in range(20)]
    rows += [_anchor_row(f"s{i:02d}", "soft") for i in range(10)]
    rows.append(_anchor_row("x", "other", task="t15"))
    res = tb.extend_anchors(tmp_path, "t18", rows, n_task=6, all_new=40)
    cur = json.loads((tmp_path / "anchors.json").read_text(encoding="utf-8"))
    assert cur["tasks"]["t18"] == old["tasks"]["t18"]
    assert res["sizes"] == {"t18:recut": 3, "t18:soft": 2}
    assert set(cur["tasks"]["t18:recut"]["item_ids"]) <= {r["id"] for r in rows[:20]}
    assert len(list(tmp_path.glob("anchors.json.*.prev"))) == 1
    # Same seed rule gives the same draw; a second call adds nothing.
    again = tb.extend_anchors(tmp_path, "t18", rows, n_task=6, all_new=40)
    assert again["added"] == []
    other = tmp_path / "other"
    other.mkdir()
    (other / "anchors.json").write_text(json.dumps(old), encoding="utf-8")
    tb.extend_anchors(other, "t18", rows, n_task=6, all_new=40)
    cur2 = json.loads((other / "anchors.json").read_text(encoding="utf-8"))
    assert cur2["tasks"]["t18:recut"]["item_ids"] == cur["tasks"]["t18:recut"]["item_ids"]
