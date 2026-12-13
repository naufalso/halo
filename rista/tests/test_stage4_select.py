"""Stage 4 trace selection: pass rules, split, caps and hint quotas (src/cybercti/data/stage4.py)."""

import pytest

from cybercti.data import stage4 as s4

CFG = {
    "seed": 42,
    "set_min_recall": 0.5,
    "t18_min_precision": 0.9,
    "split_tasks": ["t01", "t18", "t13"],
    "sft_only_tasks": ["t04", "t05", "t06", "t12", "t14"],
    "many_pass_min": 6,
    "answer_share_budgeted": 0.05,
    "answer_share_whole": 0.25,
    "t06_assigner_share": 0.25,
    "task_share": 0.5,
    "hint_share": 0.10,
    "hint_task_share": 0.25,
}


def row(task, score=1.0, details=None, correct=False, **kw):
    r = {
        "task": task,
        "score": score,
        "details": details or {},
        "correct": correct,
        "finish_reason": "stop",
        "parse_failed": False,
        "api_error": None,
        "scorer_error": None,
        "reasoning": "because",
        "completion": "{}",
    }
    r.update(kw)
    return r


def test_single_answer_needs_full_score():
    assert s4.passes(row("t01", 1.0), CFG)
    assert not s4.passes(row("t01", 0.5), CFG)


def test_common_gates():
    assert not s4.passes(row("t01", finish_reason="length"), CFG)
    assert not s4.passes(row("t01", reasoning="  "), CFG)
    assert not s4.passes(row("t01", parse_failed=True), CFG)
    assert not s4.passes(row("t01", completion=""), CFG)


def test_cvss_uses_exact_vector_flag():
    assert s4.passes(row("t05", 0.9, correct=True), CFG)
    assert not s4.passes(row("t06", 0.95, correct=False), CFG)


def test_set_tasks_exclude_padding_hedge():
    assert s4.passes(row("t04", 0.67, {"precision": 1.0, "recall": 0.5}), CFG)
    assert not s4.passes(
        row("t04", 0.8, {"precision": 0.75, "recall": 1.0}), CFG
    )  # extra element
    assert not s4.passes(row("t14", 0.4, {"precision": 1.0, "recall": 0.25}), CFG)
    # t13 details carry only pred and gold
    assert s4.passes(
        row("t13", 0.8, {"pred": ["TA0002"], "gold": ["TA0002", "TA0003"]}), CFG
    )
    assert not s4.passes(
        row("t13", 0.8, {"pred": ["TA0002", "TA0004"], "gold": ["TA0002"]}), CFG
    )


def test_t18_relaxed_precision():
    assert s4.passes(row("t18", 0.9, {"precision": 0.9, "recall": 0.5}), CFG)
    assert not s4.passes(row("t18", 0.8, {"precision": 0.85, "recall": 0.9}), CFG)


def test_split_is_half_and_order_free():
    ids = [f"t01_{i}" for i in range(101)]
    a = s4.sft_pool("t01", ids, CFG)
    b = s4.sft_pool("t01", list(reversed(ids)), CFG)
    assert a == b and len(a) == 50
    assert s4.sft_pool("t04", ids, CFG) == set(ids)


def test_traces_per_item():
    item = {"id": "x", "task": "t01", "answer": "A", "meta": {}}
    many = {s: row("t01") for s in range(8)}
    few = {s: row("t01", 1.0 if s < 3 else 0.0) for s in range(8)}
    assert len(s4.item_traces(item, many, CFG)[0]) == 1
    tr, n = s4.item_traces(item, few, CFG)
    assert n == 3 and len(tr) == 2 and {x["rank"] for x in tr} == {0, 1}


def test_fill_holds_answer_cap_at_final_size():
    traces = [
        {
            "id": str(i),
            "sample_idx": 0,
            "rank": 0,
            "hash": s4.h(i),
            "gold": "A" if i < 50 else f"g{i}",
            "assigner": None,
        }
        for i in range(100)
    ]
    kept = s4.fill("t04", traces, 40, CFG)  # 5% of 40 -> at most 2 traces with gold "A"
    assert len(kept) == 40
    assert sum(x["gold"] == "A" for x in kept) <= 2


def test_task_cap_water_filling():
    by_task = {
        t: [
            {
                "id": f"{t}{i}",
                "sample_idx": 0,
                "rank": 0,
                "hash": s4.h(t, i),
                "gold": f"{t}{i}",
                "assigner": None,
            }
            for i in range(n)
        ]
        for t, n in (("t12", 100), ("t04", 10), ("t14", 10))
    }
    final, _limit = s4.apply_task_cap(
        by_task, CFG
    )  # share 0.5: t12 may hold half of the total
    total = sum(len(v) for v in final.values())
    assert len(final["t12"]) <= 0.5 * total + 1 and len(final["t04"]) == 10


def test_hint_quota_limits():
    q = s4.hint_quotas(
        {"t01": 30, "t04": 300}, {"t01": 100, "t04": 5}, {"t01": 100, "t04": 1000}, CFG
    )
    assert q["t01"] <= 10 and q["t04"] <= 5 and sum(q.values()) <= 33


def test_hint_tasks_limit_quotas():
    cfg = dict(CFG, hint_tasks=["t01"])
    q = s4.hint_quotas(
        {"t01": 30, "t04": 300}, {"t01": 100, "t04": 50}, {"t01": 100, "t04": 1000}, cfg
    )
    assert q["t04"] == 0 and q["t01"] == 10


def test_traces_per_item_config():
    item = {"id": "x", "task": "t01", "answer": "T1", "meta": {}}
    ok = {
        "task": "t01",
        "score": 1.0,
        "finish_reason": "stop",
        "reasoning": "r",
        "completion": "c",
    }
    replies = {s: dict(ok) for s in range(8)}
    one, n = s4.item_traces(item, replies, CFG)
    four, _ = s4.item_traces(item, replies, dict(CFG, traces_many=4, traces_few=4))
    assert n == 8 and len(one) == 1 and len(four) == 4


def test_excluded_replies_not_chosen():
    item = {"id": "x", "task": "t01", "answer": "T1", "meta": {}}
    ok = {
        "task": "t01",
        "score": 1.0,
        "finish_reason": "stop",
        "reasoning": "r",
        "completion": "c",
    }
    replies = {s: dict(ok) for s in range(8)}
    ex = {("x", s) for s in range(7)}
    tr, n = s4.item_traces(item, replies, dict(CFG, traces_many=4, traces_few=4), ex)
    assert n == 8 and [t["sample_idx"] for t in tr] == [7]


def test_t21_multiple_choice_needs_the_correct_letter():
    assert s4.passes(row("t21", 1.0, {"pred": "A", "gold": "A"}, correct=True), CFG)
    assert not s4.passes(row("t21", 0.0, {"pred": "B", "gold": "A"}), CFG)


def test_t20_ner_threshold_is_required_and_inclusive():
    cfg = dict(CFG, t20_min_f1=0.8)
    assert s4.passes(row("t20", 1.0), cfg)
    assert s4.passes(row("t20", 2 * 2 / (3 + 2)), cfg)  # F1 0.8: one spurious entity on two gold
    assert s4.passes(row("t20", 2 * 4 / (5 + 4)), cfg)
    assert not s4.passes(row("t20", 2 / 3), cfg)
    assert not s4.passes(row("t20", 0.0), cfg)
    with pytest.raises(ValueError):
        s4.passes(row("t20", 1.0), CFG)  # a config without t20_min_f1 never passes t20 by accident


def t21_trace(i, answer_id):
    it = {"id": f"q{i}", "task": "t21", "answer": f'{{"choice": "{"ABCD"[i % 4]}"}}',
          "meta": {"extra": {"answer_id": answer_id}}}
    return {"id": it["id"], "sample_idx": 0, "rank": 0, "hash": s4.h(42, "cap", i), "assigner": None,
            "gold": s4.cap_gold(it, dict(CFG, answer_cap_key={"t21": "answer_id"}))}


def test_cap_gold_and_per_task_answer_share():
    it = {"id": "x", "task": "t21", "answer": '{"choice": "B"}', "meta": {"extra": {"answer_id": "TA0005"}}}
    assert s4.cap_gold(it, CFG) == '{"choice": "B"}'  # unchanged without answer_cap_key
    assert s4.cap_gold(it, dict(CFG, answer_cap_key={"t21": "answer_id"})) == "TA0005"
    with pytest.raises(ValueError):
        s4.cap_gold({**it, "meta": {}}, dict(CFG, answer_cap_key={"t21": "answer_id"}))
    cfg = dict(CFG, sft_only_tasks=[*CFG["sft_only_tasks"], "t20", "t21"], answer_share_by_task={"t20": 0.25})
    assert s4.answer_share("t20", cfg) == 0.25
    assert s4.answer_share("t21", cfg) == 0.05
    assert s4.answer_share("t01", cfg) == 0.25


def test_t21_answer_cap_on_letters_collapses_but_not_on_answer_id():
    cfg = dict(CFG, sft_only_tasks=[*CFG["sft_only_tasks"], "t21"])
    by_letter = [{**t21_trace(i, f"T{i:04d}"), "gold": "ABCD"[i % 4]} for i in range(400)]
    assert len(s4.fill("t21", by_letter, 400, cfg)) == 4  # why t21 needs answer_cap_key
    by_id = [t21_trace(i, f"T{i:04d}") for i in range(400)]
    assert len(s4.fill("t21", by_id, 400, cfg)) == 400
    # One entry answering half of the questions is held to 5% of the final size.
    skew = [t21_trace(i, "TA0005" if i % 2 else f"T{i:04d}") for i in range(400)]
    kept = s4.fill("t21", skew, 400, cfg)
    assert 0 < sum(1 for x in kept if x["gold"] == "TA0005") <= 0.05 * len(kept)
