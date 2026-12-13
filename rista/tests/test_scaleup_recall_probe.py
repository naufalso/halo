"""Tests for the recall probe (scripts/scaleup_recall_probe.py): item build and scorer.

A synthetic STIX bundle only; no catalog file or model is needed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from cybercti.catalogs.attack import AttackCatalog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import scaleup_recall_probe as rp


def _ref(ext_id: str) -> list[dict[str, str]]:
    return [{"source_name": "mitre-attack", "external_id": ext_id}]


def _tactic(stix: str, ta: str, name: str, short: str) -> dict:
    return {"type": "x-mitre-tactic", "id": stix, "name": name, "x_mitre_shortname": short,
            "external_references": _ref(ta)}


def _tech(stix: str, tid: str, name: str, phases: list[str], sub: bool = False, **kw) -> dict:
    return {"type": "attack-pattern", "id": stix, "name": name, "x_mitre_is_subtechnique": sub,
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": p} for p in phases],
            "external_references": _ref(tid), **kw}


def _mit(stix: str, mid: str, name: str) -> dict:
    return {"type": "course-of-action", "id": stix, "name": name, "external_references": _ref(mid)}


def _rel(i: int, src: str, dst: str, **kw) -> dict:
    return {"type": "relationship", "id": f"relationship--{i}", "relationship_type": "mitigates",
            "source_ref": src, "target_ref": dst, **kw}


@pytest.fixture(scope="module")
def attack(tmp_path_factory: pytest.TempPathFactory) -> AttackCatalog:
    objs = [
        _tactic("x-mitre-tactic--1", "TA0002", "Execution", "execution"),
        _tactic("x-mitre-tactic--2", "TA0003", "Persistence", "persistence"),
        _tech("attack-pattern--1", "T1059", "Command and Scripting Interpreter", ["execution"]),
        _tech("attack-pattern--2", "T1059.001", "PowerShell", ["execution"], sub=True),
        _tech("attack-pattern--3", "T1078", "Valid Accounts", ["persistence", "execution"]),
        _tech("attack-pattern--4", "T1078.002", "Domain Accounts", ["persistence"], sub=True),
        _tech("attack-pattern--5", "T1087", "Account Discovery", ["execution"]),
        _tech("attack-pattern--6", "T1087.002", "Domain Accounts", ["execution"], sub=True),
        _tech("attack-pattern--7", "T1999", "Old Technique", ["execution"], revoked=True),
        _mit("course-of-action--1", "M1042", "Disable or Remove Feature or Program"),
        _mit("course-of-action--2", "M1026", "Privileged Account Management"),
        _rel(1, "course-of-action--1", "attack-pattern--1"),
        _rel(2, "course-of-action--1", "attack-pattern--2"),
        _rel(3, "course-of-action--2", "attack-pattern--2"),
        _rel(4, "course-of-action--2", "attack-pattern--3"),
        _rel(5, "course-of-action--2", "attack-pattern--4"),
        _rel(6, "course-of-action--1", "attack-pattern--7"),
        _rel(7, "course-of-action--2", "attack-pattern--5", revoked=True),
    ]
    path = tmp_path_factory.mktemp("attack") / "bundle.json"
    path.write_text(json.dumps({"type": "bundle", "objects": objs}), encoding="utf-8")
    return AttackCatalog.from_stix_file(path)


def test_build_gold_and_names(attack: AttackCatalog) -> None:
    items = rp.build_items(attack, {"t2m": 99, "m2t": 99, "name2id": 99, "t2tac": 99}, seed=42)
    by = {(it["task"], it["messages"][1]["content"].split("\n\n")[0]): it for it in items}
    # Technique -> mitigations: exact mappings only; revoked techniques and relationships are out.
    t2m = {it["meta"]["technique"]: it["ground_truth"] for it in items if it["task"] == "recall_t2m"}
    assert t2m == {"T1059": ["M1042"], "T1059.001": ["M1026", "M1042"], "T1078": ["M1026"],
                   "T1078.002": ["M1026"]}
    # (Mitigation, tactic) -> techniques.
    m2t = {(it["meta"]["mitigation"], it["meta"]["tactic"]): it["ground_truth"]
           for it in items if it["task"] == "recall_m2t"}
    assert m2t == {("M1042", "TA0002"): ["T1059", "T1059.001"],
                   ("M1026", "TA0002"): ["T1059.001", "T1078"],
                   ("M1026", "TA0003"): ["T1078", "T1078.002"]}
    # Sub-technique names use "Parent: Sub"; the display names here are all unique.
    names = {it["messages"][1]["content"].split("\n\n")[0]: it["ground_truth"]
             for it in items if it["task"] == "recall_name2id"}
    assert names["Technique name: Valid Accounts: Domain Accounts"] == ["T1078.002"]
    assert names["Technique name: Account Discovery: Domain Accounts"] == ["T1087.002"]
    assert "Technique name: Old Technique" not in names
    t2tac = {it["meta"]["technique"]: it["ground_truth"] for it in items if it["task"] == "recall_t2tac"}
    assert t2tac["T1078"] == ["TA0002", "TA0003"]
    assert ("recall_t2m", "Technique: T1059.001 Command and Scripting Interpreter: PowerShell") in by
    # Keys the generate step reads, unique ids, running index.
    assert [it["index"] for it in items] == list(range(len(items)))
    assert len({it["id"] for it in items}) == len(items)
    for it in items:
        assert {"id", "index", "task", "data_source", "messages", "ground_truth"} <= set(it)
        assert it["messages"][1]["content"].endswith(rp.REPLY[it["task"].removeprefix("recall_")][1])


def test_build_is_seeded(attack: AttackCatalog) -> None:
    counts = {"t2m": 2, "m2t": 1, "name2id": 3, "t2tac": 2}
    a = rp.build_items(attack, counts, seed=42)
    assert a == rp.build_items(attack, counts, seed=42)
    assert [sum(it["task"] == f"recall_{k}" for it in a) for k in rp.KINDS] == [2, 1, 3, 2]


def test_build_skips_ambiguous_names(tmp_path: Path) -> None:
    objs = [_tactic("x-mitre-tactic--1", "TA0002", "Execution", "execution"),
            _tech("attack-pattern--1", "T1001", "Same Name", ["execution"]),
            _tech("attack-pattern--2", "T1002", "same name", ["execution"]),
            _tech("attack-pattern--3", "T1003", "Other", ["execution"])]
    path = tmp_path / "b.json"
    path.write_text(json.dumps({"objects": objs}), encoding="utf-8")
    items = rp.build_items(AttackCatalog.from_stix_file(path), {"name2id": 10}, seed=1)
    assert [it["ground_truth"] for it in items] == [["T1003"]]


def test_score_set_f1() -> None:
    s = rp.score_reply("t2m", ["M1026", "M1042"], '{"mitigations": ["M1042", "m1026"]}')
    assert s["f1"] == 1.0 and s["exact"] and not s["parse_failed"]
    s = rp.score_reply("t2m", ["M1026", "M1042"], '{"mitigations": ["M1042", "M1050"]}')
    assert s["f1"] == pytest.approx(0.5) and not s["exact"]
    # A name instead of an ID counts as a wrong prediction (strict, like the repo set_f1 scorer).
    s = rp.score_reply("t2m", ["M1042"], '{"mitigations": ["M1042", "Disable or Remove Feature"]}')
    assert s["f1"] == pytest.approx(2 / 3)
    s = rp.score_reply("t2m", ["M1042"], '```json\n{"mitigations": ["M1042"]}\n```')
    assert s["f1"] == 1.0


def test_score_failures() -> None:
    for reply in ("", "M1042", '{"mitigation": ["M1042"]}', '{"mitigations": "M1042"}'):
        s = rp.score_reply("t2m", ["M1042"], reply)
        assert s["parse_failed"] and s["f1"] == 0.0
    s = rp.score_reply("t2m", ["M1042"], '{"mitigations": ["M1042"]}', finish_reason="length")
    assert s["truncated"] and s["f1"] == 0.0 and not s["parse_failed"]
    s = rp.score_reply("t2m", ["M1042"], '{"mitigations": []}')
    assert s["f1"] == 0.0 and not s["parse_failed"]


def test_score_technique_kinds() -> None:
    s = rp.score_reply("m2t", ["T1078", "T1078.002"], '{"techniques": ["T1078.001"]}')
    assert s["f1"] == 0.0 and s["f1_parent"] == 1.0
    s = rp.score_reply("name2id", ["T1078.002"], '{"technique": "T1078.002"}')
    assert s["f1"] == 1.0 and s["exact"]
    s = rp.score_reply("name2id", ["T1078.002"], '{"technique": "T1078"}')
    assert s["f1"] == 0.0 and s["f1_parent"] == 1.0
    # Only the first ID counts when several are given for one name.
    s = rp.score_reply("name2id", ["T1078.002"], '{"technique": ["T1078.001", "T1078.002"]}')
    assert s["f1"] == 0.0
    s = rp.score_reply("t2tac", ["TA0002", "TA0003"], '{"tactics": ["TA0002"]}')
    assert s["f1"] == pytest.approx(2 / 3) and s["f1_parent"] == s["f1"]


def test_score_cli_and_summary(tmp_path: Path, attack: AttackCatalog) -> None:
    items = rp.build_items(attack, {"t2m": 2, "name2id": 2}, seed=3)
    rp.write_jsonl(tmp_path / "items.jsonl", items)
    preds = []
    for it in items:
        key = rp.REPLY[it["task"].removeprefix("recall_")][0]
        val = it["ground_truth"][0] if key == "technique" else it["ground_truth"]
        preds.append({"id": it["id"], "completion": json.dumps({key: val}), "finish_reason": "stop"})
    preds[0]["completion"] = "no idea"
    rp.write_jsonl(tmp_path / "preds.jsonl", preds)
    rp.main(["score", "--items", str(tmp_path / "items.jsonl"), "--preds", str(tmp_path / "preds.jsonl"),
             "--out", str(tmp_path / "scored"), "--facts", ""])
    summ = json.loads((tmp_path / "scored/summary.json").read_text())["summary"]
    assert summ["ALL"]["total"] == 4 and summ["ALL"]["parse_failures"] == 1
    assert summ["ALL"]["f1"] == pytest.approx(0.75)
    assert summ["recall_name2id"]["exact"] == 2
    assert "ALL|kept" not in summ
    # With a facts file the summary is split by fact status.
    facts = {"items": {it["id"]: {"kept": i != 0} for i, it in enumerate(items)}}
    (tmp_path / "facts.json").write_text(json.dumps(facts))
    rp.main(["score", "--items", str(tmp_path / "items.jsonl"), "--preds", str(tmp_path / "preds.jsonl"),
             "--out", str(tmp_path / "scored_f"), "--facts", str(tmp_path / "facts.json")])
    summ = json.loads((tmp_path / "scored_f/summary.json").read_text())["summary"]
    assert summ["ALL|dropped"]["total"] == 1 and summ["ALL|dropped"]["f1"] == 0.0
    assert summ["ALL|kept"]["total"] == 3 and summ["ALL|kept"]["f1"] == 1.0
    # A missing prediction stops the run.
    rp.write_jsonl(tmp_path / "preds2.jsonl", preds[1:])
    with pytest.raises(SystemExit):
        rp.main(["score", "--items", str(tmp_path / "items.jsonl"), "--preds",
                 str(tmp_path / "preds2.jsonl"), "--out", str(tmp_path / "scored2"), "--facts", ""])


def _krow(fact: str, form: str, user: str, reply: str) -> dict:
    return {"id": f"knowledge:{fact}|{form}", "messages": [{"role": "user", "content": user},
                                                          {"role": "assistant", "content": reply}]}


def test_fact_table(attack: AttackCatalog) -> None:
    items = rp.build_items(attack, {"t2m": 99, "m2t": 99, "t2tac": 99}, seed=42)
    mix = [
        _krow("technique_mitigations:T1059.001", "knowledge_list|a0", "Which mitigations address T1059.001?",
              "- M1042: Disable\n- M1026: Privileged"),
        _krow("technique_mitigations:T1059", "knowledge_list|a0", "Mitigations for T1059?", "- M1042"),
        _krow("technique_mitigations:T1078", "knowledge_list|a0", "Mitigations for T1078?", "- M1026, M1050"),
        _krow("mitigation_techniques:M1026", "knowledge_list|a0", "Techniques of M1026?",
              "T1059.001, T1078, T1078.002"),
        {"id": "corpus:x", "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "T1078"}]},
    ]
    built = [_krow("technique_mitigations:T1078.002", "knowledge_list|a0", "Mitigations for T1078.002?", "M1026")]
    hits = ["knowledge:technique_mitigations:T1078.002|knowledge_list|a1"]
    table = rp.fact_table(items, mix, built, hits)
    st = {it["meta"].get("technique", it["meta"].get("mitigation")) + ":" + it["task"]: table["items"][it["id"]]
          for it in items}
    assert st["T1059.001:recall_t2m"]["kept"] and st["T1059.001:recall_t2m"]["mix_rows"] == 1
    # Built but dropped from the mix: not kept.
    assert not st["T1078.002:recall_t2m"]["kept"] and st["T1078.002:recall_t2m"]["decontam_dropped_rows"] == 1
    assert st["M1026:recall_m2t"]["fact"] == "mitigation_techniques:M1026" and st["M1026:recall_m2t"]["kept"]
    assert not st["M1042:recall_m2t"]["kept"]
    assert "technique_tactics:T1059" in table["dropped_facts"]
    chk = table["checks"]
    assert chk["probe_prompts_equal_to_a_knowledge_request"] == 0
    # T1078's replies name M1050, which the probe gold lacks: one gold mismatch.
    assert [m["fact"] for m in chk["gold_mismatches"]] == ["technique_mitigations:T1078"]
