"""Unit tests for cybercti.schema and cybercti.tasks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from cybercti.schema import (
    AttributionReply,
    ChatMessage,
    Item,
    ItemMeta,
    canonical_answer_json,
    load_items,
    save_items,
    validate_reply,
)
from cybercti.tasks import (
    TaskRegistry,
    TaskSpec,
    get_default_registry,
    get_task,
    load_task_registry,
    validate_item,
)


def _make_item(
    *,
    item_id: str = "item_1",
    task: str = "t01",
    split: str = "test",
    answer: dict | None = None,
    train_ok: bool | None = True,
    date: str | None = "2026-12-03",
) -> Item:
    payload = answer if answer is not None else {"technique": "T1059.001"}
    return Item(
        id=item_id,
        task=task,
        split=split,  # type: ignore[arg-type]
        prompt=[ChatMessage(role="user", content="Map this record.")],
        answer=canonical_answer_json(payload),
        meta=ItemMeta(
            source="unit-test",
            source_id="src-1",
            date=date,
            license="Apache-2.0",
            generator_version="0.1.0",
            train_ok=train_ok,
        ),
    )


def test_default_registry_loads_tasks_and_benchmarks() -> None:
    reg = get_default_registry()
    assert reg.task_ids() == [f"t{idx:02d}" for idx in range(1, 22)]
    for bench_id in ("ctibench_taa", "ctibench_ate", "athenabench_taa", "athenabench_ate"):
        assert bench_id in reg.benchmark_ids()
    assert set(reg.test_only_ids()) == {"t10", "t11"} | set(reg.benchmark_ids())
    no_minerva_tasks = {
        tid for tid in reg.task_ids() if not reg.get(tid).has_minerva_score
    }
    assert no_minerva_tasks == {"t06", "t18", "t19", "t20", "t21"}


def test_t20_t21_train_dev_only() -> None:
    cases = [
        ("t20", {"entities": [{"text": "APT29", "type": "THREAT_ACTOR"}]}),
        ("t21", {"choice": "B"}),
    ]
    for task_id, payload in cases:
        for ok_split in ("train", "dev"):
            item = _make_item(task=task_id, split=ok_split, answer=payload, train_ok=True)
            assert validate_item(item).id == task_id
        bad_item = _make_item(task=task_id, split="test", answer=payload, train_ok=False)
        with pytest.raises(ValueError, match="not allowed"):
            validate_item(bad_item)


def test_duplicate_task_id_rejected() -> None:
    spec = TaskSpec(
        id="t01",
        name="dup",
        scorer="technique",
        reply_format="technique",
        reply_key="technique",
        allowed_splits=("test",),
        has_minerva_score=True,
    )
    with pytest.raises(ValueError, match="Duplicate"):
        TaskRegistry([spec, spec])


@pytest.mark.parametrize(
    ("task_id", "payload"),
    [
        ("t10", {"technique": "T1059.001"}),
        ("t11", {"tactics": ["TA0002"]}),
        ("ctibench_taa", {"groups": ["APT29"]}),
        ("ctibench_ate", {"technique": "T1059.001"}),
        ("athenabench_taa", {"groups": ["APT28"]}),
        ("athenabench_ate", {"technique": "T1566.001"}),
    ],
)
def test_test_only_tasks_block_train_and_dev(task_id: str, payload: dict) -> None:
    for bad_split in ("train", "dev"):
        item = _make_item(task=task_id, split=bad_split, answer=payload, train_ok=True)
        with pytest.raises(ValueError, match="not allowed"):
            validate_item(item)

    ok_item = _make_item(task=task_id, split="test", answer=payload, train_ok=False)
    spec = validate_item(ok_item)
    assert spec.is_test_only


def test_t19_items_need_attack_and_normal_events() -> None:
    rule = {"rule": "title: Test\nlogsource:\n  category: process_creation\n"}
    item = _make_item(task="t19", answer=rule)
    with pytest.raises(ValueError, match="attack_events"):
        validate_item(item)
    item.meta.extra = {"attack_events": [{"Image": "a.exe"}], "normal_events": []}
    with pytest.raises(ValueError, match="normal_events"):
        validate_item(item)
    item.meta.extra = {"attack_events": [{"Image": "a.exe"}], "normal_events": [{"Image": "b.exe"}]}
    assert validate_item(item).id == "t19"


def test_train_ok_false_blocks_train_and_dev_even_for_trainable_task() -> None:
    for bad_split in ("train", "dev"):
        item = _make_item(task="t01", split=bad_split, train_ok=False)
        with pytest.raises(ValueError, match="train_ok=False"):
            validate_item(item)

    ok_item = _make_item(task="t01", split="test", train_ok=False)
    assert validate_item(ok_item).id == "t01"


@pytest.mark.parametrize(
    ("reply_format", "valid_payload", "invalid_payload"),
    [
        ("technique", {"technique": "T1059.001"}, {"technique": ""}),
        ("tactics", {"tactics": ["TA0002", "TA0005"]}, {"tactics": "TA0002"}),
        ("cwe", {"cwe": ["CWE-79"]}, {"cwe": [79]}),
        ("vector", {"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"}, {}),
        ("mitigations", {"mitigations": ["M1042"]}, {"mitigations": [], "extra": 1}),
        ("groups", {"groups": ["APT28", "APT29"]}, {"groups": "APT28"}),
        ("capec", {"capec": "CAPEC-66"}, {"capec": None}),
        (
            "claims",
            {"claims": [{"technique": "T1566.001", "evidence": ["s3", "s7"]}]},
            {"claims": [{"technique": "T1566.001"}]},
        ),
        ("rule", {"rule": "title: Test\nlogsource:\n  category: process_creation\n"}, {"rule": ""}),
        ("choice", {"choice": "A"}, {"choice": ""}),
        ("entities", {"entities": [{"text": "APT29", "type": "THREAT_ACTOR"}]}, {"entities": "bad"}),
        ("math_answer", {"answer": "42"}, {"answer": ""}),
        (
            "tool_calls",
            {"tool_calls": [{"name": "fn", "arguments": {"x": 1}}]},
            {"tool_calls": [{"arguments": {}}]},
        ),
        (
            "ifeval",
            {"instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
            {"instruction_id_list": "bad"},
        ),
        ("refusal", {"should_refuse": True}, {"should_refuse": "yes"}),
    ],
)
def test_all_fifteen_reply_formats(
    reply_format: str,
    valid_payload: dict,
    invalid_payload: dict,
) -> None:
    model = validate_reply(reply_format, valid_payload)
    assert model is not None
    with pytest.raises(ValidationError):
        validate_reply(reply_format, invalid_payload)


def test_attribution_reply_allows_more_than_three_groups_for_scoring() -> None:
    reply = AttributionReply.model_validate({"groups": ["G1", "G2", "G3", "G4"]})
    assert len(reply.groups) == 4


def test_item_meta_date_validation() -> None:
    assert _make_item(date="2026-12-03").meta.date == "2026-12-03"
    assert _make_item(date=None).meta.date is None
    for bad_date in ("2026-13-01", "2026/12/03", "2026-12-3", "not-a-date"):
        with pytest.raises(ValidationError):
            _make_item(date=bad_date)


def test_item_answer_must_be_json_object() -> None:
    base_kw = {
        "id": "bad",
        "task": "t01",
        "split": "test",
        "prompt": [ChatMessage(role="user", content="hi")],
        "meta": ItemMeta(
            source="unit-test",
            source_id="s1",
            license="Apache-2.0",
            generator_version="0.1.0",
        ),
    }
    for bad_answer in ("not-json", "[]", "123", '"T1059"', ""):
        with pytest.raises(ValidationError):
            Item(**base_kw, answer=bad_answer)


def test_unknown_task_errors() -> None:
    with pytest.raises(KeyError):
        get_task("t99")
    bad_item = _make_item(task="t99", split="test")
    with pytest.raises(ValueError, match="Unregistered task"):
        validate_item(bad_item)


def test_jsonl_roundtrip(tmp_path: Path) -> None:
    items = [
        _make_item(item_id="a", task="t01", split="train", answer={"technique": "T1059.001"}),
        _make_item(
            item_id="b",
            task="t18",
            split="test",
            answer={"claims": [{"technique": "T1566.001", "evidence": ["s1", "s2"]}]},
            train_ok=False,
        ),
        _make_item(
            item_id="c",
            task="ctibench_taa",
            split="test",
            answer={"groups": ["Lazarus Group"]},
            train_ok=False,
        ),
    ]
    out_file = tmp_path / "nested" / "items.jsonl"
    written = save_items(items, out_file)
    assert written == 3

    # Add a blank line to verify load_items skips blank lines cleanly.
    out_file.write_text(out_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    loaded = load_items(out_file, validate_registry=True)
    assert loaded == items
    assert json.loads(loaded[1].answer)["claims"][0]["evidence"] == ["s1", "s2"]


def test_load_task_registry_explicit_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "tasks.yaml"
    cfg.write_text(
        "tasks:\n"
        "  - id: custom\n"
        "    name: Custom\n"
        "    scorer: technique\n"
        "    reply_format: technique\n"
        "    reply_key: technique\n"
        "    allowed_splits: [test]\n"
        "    has_minerva_score: false\n",
        encoding="utf-8",
    )
    reg = load_task_registry(cfg)
    assert reg.all_ids() == ["custom"]
    assert reg.get("custom").is_test_only

    # The environment override is used when no explicit path is given.
    monkeypatch.setenv("CYBERCTI_TASKS_CONFIG", str(cfg))
    assert load_task_registry().all_ids() == ["custom"]


def test_load_task_registry_missing_file_says_how_to_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CYBERCTI_TASKS_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError, match="CYBERCTI_TASKS_CONFIG"):
        load_task_registry()
