"""SFT Stage 1 builder: pure parts (scripts/scaleup_build_sft_stage1.py, scripts/scaleup_sft1_*.py)."""

from __future__ import annotations

import collections
import importlib.util
import itertools
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import scaleup_build_sft_stage1 as b
import scaleup_sft1_catalog as cat
import scaleup_sft1_common as c


def _ms():
    spec = importlib.util.spec_from_file_location("ms_test", ROOT / "scripts" / "stage4_midtrain_seeds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def item(task, user_fmt, answer, iid=None, system="You are an analyst. Reply with a single JSON object."):
    return {"id": iid or f"{task}_train_x", "task": task, "split": "train",
            "prompt": [{"role": "system", "content": system},
                       {"role": "user", "content": f"Some input text.\n\n{user_fmt}"}],
            "answer": answer, "meta": {"extra": {}}}


FORMATS = [
    ("t01", 'Output JSON format: {"technique": "Txxxx.xxx"}', '{"technique": "T1190"}'),
    ("t04", 'Output JSON format: {"cwe": ["CWE-xxx"]}', '{"cwe": ["CWE-79", "CWE-89"]}'),
    ("t05", 'Output JSON format: {"vector": "CVSS:3.1/AV:_/AC:_/PR:_/UI:_/S:_/C:_/I:_/A:_"}',
     '{"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"}'),
    ("t13", 'Reply format: {"tactics": ["TAxxxx"]}', '{"tactics": ["TA0004", "TA0005"]}'),
    ("t15", 'Reply format: {"groups": ["<group name>", "..."]}', '{"groups": ["Axiom"]}'),
    ("t16", 'Reply format: {"capec": "CAPEC-<number>"}', '{"capec": "CAPEC-1"}'),
    ("t18", 'Output JSON format: {"claims": [{"technique": "Txxxx.xxx", "evidence": ["s1"]}]}',
     '{"claims": [{"evidence": ["s13"], "technique": "T1001.002"}]}'),
    ("t19", 'Output JSON format: {"rule": "<Sigma rule as YAML text>"}', '{"rule": "title: x\\nlevel: low\\n"}'),
]


@pytest.mark.parametrize(("task", "fmt", "answer"), FORMATS)
def test_gold_row_reply_is_exactly_the_gold_answer(task, fmt, answer):
    it = item(task, fmt, answer)
    r = c.gold_row(it)
    assert c.check_row(r) is None
    assert r["messages"][-1] == {"role": "assistant", "content": answer, "reasoning": None}
    assert r["messages"][:-1] == [{**m, "reasoning": None} for m in it["prompt"]]
    assert r["reasoning_effort"] == "off" and r["task"] == task and r["sample_idx"] == 0


@pytest.mark.parametrize(("fmt", "answer"), [
    ('Output JSON format: {"cwe": ["CWE-xxx"]}', '{"cwe": "CWE-79"}'),
    ('Output JSON format: {"technique": "Txxxx.xxx"}', '{"tactics": ["TA0001"]}'),
    ('Output JSON format: {"technique": "Txxxx.xxx"}', "T1190"),
    ("No format line here.", '{"technique": "T1190"}'),
])
def test_gold_row_rejects_a_reply_outside_the_format(fmt, answer):
    with pytest.raises(ValueError):
        c.gold_row(item("t01", fmt, answer))


def test_check_row_rejects_reasoning_and_multi_turn_task_rows():
    r = c.gold_row(item(*FORMATS[0]))
    bad = json.loads(json.dumps(r))
    bad["messages"][-1]["reasoning"] = "thinking"
    assert "reasoning" in c.check_row(bad)
    mt = json.loads(json.dumps(r))
    mt["messages"].insert(1, c.msg("assistant", "earlier turn"))
    assert c.check_row(mt) is not None
    assert c.check_row(mt, multi_turn=True) is None


def test_exclusion_by_id_and_by_normalised_prompt():
    a = item(*FORMATS[0], iid="t01_train_A")
    bb = item(*FORMATS[0], iid="t01_train_B")
    bb["prompt"][1]["content"] = "Other input.\n\n" + FORMATS[0][1]
    cc = item(*FORMATS[0], iid="t01_train_C")
    cc["prompt"][1]["content"] = "OTHER   input.\n\n" + FORMATS[0][1]  # same prompt as B after normalisation
    d = item(*FORMATS[0], iid="t01_train_D")
    d["prompt"][1]["content"] = "Unrelated.\n\n" + FORMATS[0][1]
    stages = [("rl", {"t01_train_A"}, set()), ("sft_stage2", set(), {c.prompt_key(bb)})]
    keep, why = b.exclude([a, bb, cc, d], stages)
    assert [x["id"] for x in keep] == ["t01_train_D"]
    assert why == {"rl_id": 1, "sft_stage2_prompt": 2}


def test_answer_cap_holds_at_final_size():
    rows = []
    for i in range(200):
        ans = '{"cwe": ["CWE-79"]}' if i < 120 else f'{{"cwe": ["CWE-{i}"]}}'
        rows.append(c.gold_row(item("t04", FORMATS[1][1], ans, iid=f"t04_train_{i}")))
    kept = c.cap_answers("t04", rows, 0.05, 42)
    n79 = sum(r["messages"][-1]["content"] == '{"cwe": ["CWE-79"]}' for r in kept)
    assert len(kept) == 80 + n79
    assert n79 <= 0.05 * len(kept) and n79 >= 1
    assert {r["id"] for r in kept} >= {f"t04_train_{i}" for i in range(120, 200)}
    assert len(c.cap_answers("t04", rows, 0.05, 42, limit=50)) == 50
    assert kept == c.cap_answers("t04", list(reversed(rows)), 0.05, 42)


def test_rlvr_reserve_is_deterministic_and_takes_the_share():
    by_task = {"t04": [{"id": f"t04_train_{i}"} for i in range(1000)], "t15": [{"id": f"t15_train_{i}"} for i in range(30)]}
    r1 = c.rlvr_reserve(by_task, 0.08, 42)
    shuffled = {t: random.Random(1).sample(v, len(v)) for t, v in by_task.items()}
    assert r1 == c.rlvr_reserve(shuffled, 0.08, 42)
    per = collections.Counter(x.split("_")[0] for x in r1)
    assert per == {"t04": 80, "t15": 2}
    assert r1 != c.rlvr_reserve(by_task, 0.08, 7)


def test_postcutoff_relabel_and_drop():
    t14 = item("t14", 'Reply format: {"mitigations": ["Mxxxx"]}', '{"mitigations": ["M1031", "M1037"]}', iid="t14_train_a")
    t14["meta"]["extra"]["technique"] = "T1071.001"
    table = {"T1071.001": {"M1031"}}
    rec_b = {"rule": "b", "reason": "t14_post_cutoff_mitigation", "allowed": ["M1031"]}
    assert b.apply_postcutoff(t14, rec_b, table, "relabel") == ('{"mitigations": ["M1031"]}', "relabelled_t14_17.1_list")
    assert b.apply_postcutoff(t14, rec_b, table, "drop")[0] is None
    rec_a = {"rule": "a", "reason": "t14_technique_created_after_cutoff", "techniques": ["T1071.001"]}
    assert b.apply_postcutoff(t14, rec_a, table, "relabel")[0] is None
    same = item("t14", 'Reply format: {"mitigations": ["Mxxxx"]}', '{"mitigations": ["M1031"]}', iid="t14_train_b")
    same["meta"]["extra"]["technique"] = "T1071.001"
    assert b.apply_postcutoff(same, None, table, "relabel") == ('{"mitigations": ["M1031"]}', "unchanged")
    t13 = item("t13", 'Reply format: {"tactics": ["TAxxxx"]}', '{"tactics": ["TA0112"]}')
    differs = {"rule": "a", "reason": "t13_gold_differs_from_pre_bundle", "status": "differs", "pre_bundle_tactics": ["TA0005", "TA0004"]}
    assert b.apply_postcutoff(t13, differs, table, "relabel")[0] == '{"tactics": ["TA0004", "TA0005"]}'
    gone = {"rule": "a", "reason": "t13_gold_differs_from_pre_bundle", "status": "technique_not_in_17.1", "pre_bundle_tactics": None}
    assert b.apply_postcutoff(t13, gone, table, "relabel")[0] is None
    t19 = item(*FORMATS[-1])
    assert b.apply_postcutoff(t19, {"rule": "a", "reason": "x", "techniques": ["T1685"], "exempt": "post_cutoff_id_in_prompt"},
                              table, "relabel")[1] == "exempt_kept"
    assert b.apply_postcutoff(t19, {"rule": "a", "reason": "gold_technique_created_after_cutoff"}, table, "relabel")[0] is None


def _ref(eid):
    return [{"source_name": "mitre-attack", "external_id": eid}]


BUNDLE = [
    {"type": "x-mitre-tactic", "id": "x-mitre-tactic--1", "name": "Execution", "x_mitre_shortname": "execution",
     "external_references": _ref("TA0002"), "description": "The adversary is trying to run malicious code."},
    {"type": "attack-pattern", "id": "attack-pattern--1", "name": "Command and Scripting Interpreter",
     "external_references": _ref("T1059"), "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "execution"}],
     "x_mitre_platforms": ["Linux"], "description": "Adversaries may abuse interpreters. (Citation: X)"},
    {"type": "attack-pattern", "id": "attack-pattern--2", "name": "PowerShell", "external_references": _ref("T1059.001"),
     "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "execution"}], "description": "Abuse PowerShell."},
    {"type": "attack-pattern", "id": "attack-pattern--3", "name": "Old", "external_references": _ref("T1000"), "revoked": True},
    {"type": "relationship", "id": "relationship--1", "relationship_type": "subtechnique-of",
     "source_ref": "attack-pattern--2", "target_ref": "attack-pattern--1"},
    {"type": "intrusion-set", "id": "intrusion-set--1", "name": "Axiom", "aliases": ["Axiom", "Group 72"], "external_references": _ref("G0001"),
     "description": "never used"},
    {"type": "tool", "id": "tool--1", "name": "Cobalt Strike", "x_mitre_aliases": ["Cobalt Strike", "CS"],
     "external_references": _ref("S0154"), "description": "A commercial framework."},
]


def test_catalog_rows_are_deterministic_and_use_only_the_bundle():
    ms = _ms()
    tab = cat.attack_tables(BUNDLE, ms.mitre_id, ms.inactive, ms.pre_cutoff_tactic_tables)
    assert set(tab["techniques"]) == {"T1059", "T1059.001"}
    assert tab["techniques"]["T1059.001"]["name"] == "Command and Scripting Interpreter: PowerShell"
    assert tab["groups"]["G0001"]["aliases"] == ["Group 72"]
    r1 = cat.attack_rows(tab, 42)
    assert r1 == cat.attack_rows(tab, 42)
    assert [r["id"] for r in r1] != [r["id"] for r in cat.attack_rows(tab, 7)]
    per = collections.Counter(r["id"].rsplit("#", 1)[0] for r in r1)
    assert per["catalog_technique_describe:T1059"] == cat.PER_ENTRY
    text = json.dumps(r1)
    assert "T1000" not in text and "never used" not in text
    assert all(c.check_row(r) is None for r in r1)
    allowed = set(tab["techniques"]) | set(tab["tactics"]) | set(tab["groups"]) | set(tab["software"])
    assert all(not cat.post_cutoff_ids(r["messages"][-1]["content"], allowed) for r in r1)


def test_post_cutoff_ids_are_flagged():
    allowed = {"T1059", "TA0002", "TA0005"}
    assert cat.post_cutoff_ids("Tactics: TA0112 Defense Impairment; T1685 and T1059", allowed) == ["T1685", "TA0112"]
    assert cat.post_cutoff_ids("CWE-79 and CVE-2020-1234 and TA0002", allowed) == []


def test_pick_is_seeded():
    assert c.pick(42, "p", "T1059", 5, 2) == c.pick(42, "p", "T1059", 5, 2)
    assert len(set(c.pick(42, "p", "T1059", 5, 5))) == 5
    assert any(c.pick(s, "p", "T1059", 5, 2) != c.pick(42, "p", "T1059", 5, 2) for s in range(5))


def test_ghsa_text_cuts_code_and_poc():
    import scaleup_sft1_ghsa as ghsa

    adv = {"summary": "Remote Memory Exposure in floody", "affected": [{"package": {"ecosystem": "npm", "name": "floody"}}],
           "details": "Versions before 0.1.1 expose memory.\n\n.write(number)` passes a number to Buffer.\n\n"
                      "Proof of Concept: \n\n```\nvar f = require('floody');\nf.write(INPUT);\n\n## Recommendation\n\nUpdate."}
    text = ghsa.advisory_text(adv, ghsa._ofc())
    assert "```" not in text and "require(" not in text and "Proof of Concept" not in text
    assert text.splitlines()[0] == "Summary: Remote Memory Exposure in floody"
    assert "Versions before 0.1.1 expose memory." in text


def test_exploitintel_consensus_labels():
    import scaleup_sft1_exploitintel as exi

    assert exi.consensus_labels("CWE-89, CWE-79") == ["CWE-79", "CWE-89"]
    assert exi.consensus_labels("cwe-020") == ["CWE-20"]


def test_gold_row_t20_and_t21_formats():
    t20 = {"id": "t20_x", "task": "t20", "prompt": [
        {"role": "system", "content": "Extract entities."},
        {"role": "user", "content": 'Entity types: Malware\nOutput JSON format: {"entities": [{"text": "...", "type": "..."}]}'
                                    "\n\nText:\nEmotet spreads."}],
        "answer": '{"entities": [{"text": "Emotet", "type": "Malware"}]}'}
    t21 = {"id": "t21_x", "task": "t21", "prompt": [
        {"role": "user", "content": 'Which?\nA) x\nB) y\n\nReply format: {"choice": "<LETTER>"}'}],
        "answer": '{"choice": "B"}'}
    assert c.gold_row(t20)["messages"][-1]["content"] == t20["answer"]
    assert c.gold_row(t21)["messages"][-1]["content"] == '{"choice": "B"}'
    assert c.gold_row({**t20, "answer": '{"entities": []}'})["messages"][-1]["content"] == '{"entities": []}'
    with pytest.raises(ValueError):
        c.gold_row({**t21, "answer": '{"choice": 2}'})


def test_load_reserved_reads_sft_rows(tmp_path):
    f = tmp_path / "sft_train.jsonl"
    rows = [{"id": "t04_train_CVE-1", "task": "t04", "source": "r2", "sample_idx": 0,
             "messages": [{"role": "user", "content": "Describe  CVE-1"}, {"role": "assistant", "content": "x"}]},
            {"id": "nemotron_v1_math_abc", "task": "general_math", "source": "n", "sample_idx": 0,
             "messages": [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "4"}]}]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ids, prompts, _ = b.load_reserved([str(f)])
    assert ids == {"t04_train_CVE-1", "nemotron_v1_math_abc"}
    item = {"id": "t04_train_CVE-9", "prompt": [{"role": "user", "content": "Describe CVE-1"}]}
    _, why = b.exclude([item], [("sft_stage2", ids, prompts)])
    assert sum(why.values()) == 1


def test_paragraph_grams_do_not_span_paragraphs():
    import numpy as np

    def fake(text):  # one hash per two-word window
        w = text.split()
        return np.unique(np.array([hash((a, b)) & 0xFFFF for a, b in itertools.pairwise(w)], dtype=np.uint64))

    r = {"messages": [{"role": "user", "content": "alpha beta\n\ngamma delta"}, {"role": "assistant", "content": "x y"}]}
    got = set(b.paragraph_grams(r, fake).tolist())
    assert got == {hash(("alpha", "beta")) & 0xFFFF, hash(("gamma", "delta")) & 0xFFFF, hash(("x", "y")) & 0xFFFF}


def test_cc_by_sa_pool_names():
    assert b.CC_TASKS == ["t20"] and "t20" in b.TASKS and "t21" in b.TASKS
    assert any("sampling/r5/" in p for p in b.DEFAULT_RESERVED)
