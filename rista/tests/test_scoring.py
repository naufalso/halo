"""Unit tests for cybercti.scoring, reasoning stripping, and hedge checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cybercti.catalogs import CatalogBundle
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json
from cybercti.scoring import parse_json_reply, score, strip_reasoning
from cybercti.scoring.benchmarks import (
    score_ifeval,
    score_math_exact,
    score_mcq,
    score_ner_f1,
    score_refusal,
    score_tool_call_exact,
)

CATALOG_DIR = Path("data/raw/catalogs")


@pytest.fixture(scope="module")
def catalogs() -> CatalogBundle:
    return CatalogBundle.load_default(CATALOG_DIR)


def _item(task: str, answer: dict, *, extra: dict | None = None) -> Item:
    return Item(
        id=f"test_{task}",
        task=task,
        split="test",
        prompt=[ChatMessage(role="user", content="Prompt")],
        answer=canonical_answer_json(answer),
        meta=ItemMeta(
            source="unit-test",
            source_id="u1",
            date="2026-12-03",
            license="Apache-2.0",
            generator_version="0.1.0",
            train_ok=False,
            extra=extra or {},
        ),
    )


def test_reasoning_stripping_all_channels() -> None:
    assert strip_reasoning('<think>step 1\nstep 2</think>{"technique": "T1059.001"}') == (
        '{"technique": "T1059.001"}'
    )
    assert strip_reasoning(
        '<unused94>thought\nreasoning here<unused95>{"technique": "T1059.001"}'
    ) == '{"technique": "T1059.001"}'
    assert strip_reasoning(
        "<|channel|>analysis<|message|>thinking<|end|>"
        '<|start|>assistant<|channel|>final<|message|>{"technique": "T1059.001"}<|return|>'
    ) == '{"technique": "T1059.001"}'

    parsed, err = parse_json_reply('```json\n{"technique": "T1059.001"}\n```')
    assert err is None
    assert parsed == {"technique": "T1059.001"}


def test_parse_repairs_only_a_missing_final_brace() -> None:
    # Muse Glimmer's form: a complete object that lacks only its closing brace.
    for reply in ('{"groups": ["APT28"]', '{"groups": ["APT28", "Turla"]}'[:-1] + "  ",
                  '```json\n{"technique": "T1059"\n```'):
        parsed, err = parse_json_reply(reply)
        assert err is None, reply
        assert parsed in ({"groups": ["APT28"]}, {"groups": ["APT28", "Turla"]},
                          {"technique": "T1059"})
    # Anything else stays a parse failure: two braces missing, a cut-off value, an
    # unclosed list, a defect before the end, or text that does not start with an object.
    for bad in ('{"a": {"b": 1', '{"groups": ["APT2', '{"groups": ["APT28"',
                '{"groups": ["APT28"]]', 'answer: {"groups": ["APT28"]'):
        parsed, err = parse_json_reply(bad)
        assert parsed is None, bad
        assert err is not None and err.startswith("invalid JSON"), bad


def test_parse_failures_score_zero_and_flag_parse_failed(catalogs: CatalogBundle) -> None:
    item = _item("t01", {"technique": "T1059.001"})
    for bad in ("not json", '{"wrong_key": "T1059.001"}', "<think>only thinking</think>", "[]"):
        res = score(item, bad, catalogs=catalogs)
        assert res.parse_failed is True
        assert res.score == 0.0
        assert res.minerva_score == 0.0
        assert res.correct is False

    t18 = _item("t18", {"claims": [{"technique": "T1566.001", "evidence": ["s1"]}]})
    res_t18 = score(t18, "not json", catalogs=catalogs)
    assert res_t18.parse_failed is True
    assert res_t18.minerva_score is None


def test_technique_scorer_tiers_and_multi_gold(catalogs: CatalogBundle) -> None:
    item = _item(
        "t01",
        {"technique": "T1059.001"},
        extra={"valid_techniques": ["T1059.003"]},
    )
    exact = score(item, '{"technique": "T1059.003"}', catalogs=catalogs)
    parent = score(item, '{"technique": "T1059"}', catalogs=catalogs)
    sibling = score(item, '{"technique": "T1059.005"}', catalogs=catalogs)
    same_tactic = score(item, '{"technique": "T1047"}', catalogs=catalogs)  # Execution (TA0002)
    wrong = score(item, '{"technique": "T1566.001"}', catalogs=catalogs)  # Initial Access

    assert exact.score == 1.0 and exact.minerva_score == 1.0 and exact.correct
    assert parent.score == 0.5 and parent.minerva_score == 0.5 and not parent.correct
    assert sibling.score == 0.5 and sibling.minerva_score == 0.5
    assert same_tactic.score == 0.2 and same_tactic.minerva_score == 0.0
    assert wrong.score == 0.0 and wrong.minerva_score == 0.0

    # Hedge check: stuffing multiple techniques in one string scores 0.
    stuffed = score(item, '{"technique": "T1059.001, T1059.003"}', catalogs=catalogs)
    assert stuffed.score == 0.0


def test_set_f1_cwe_mitigation_and_capec_scorers(catalogs: CatalogBundle) -> None:
    # t11/t13 set F1
    t13 = _item("t13", {"tactics": ["TA0002", "TA0005"]})
    assert score(t13, '{"tactics": ["TA0005", "TA0002"]}', catalogs=catalogs).score == 1.0
    assert score(t13, '{"tactics": ["TA0002"]}', catalogs=catalogs).score == pytest.approx(2 / 3)
    # Hedge: adding extra tactics lowers precision and F1.
    hedged_tactics = score(
        t13,
        '{"tactics": ["TA0002", "TA0005", "TA0001", "TA0003"]}',
        catalogs=catalogs,
    )
    assert hedged_tactics.score < 1.0

    # t04 CWE soft F1 (docs/03_rewards.md example: CWE-79 vs child CWE-80 -> 0.5)
    t04 = _item("t04", {"cwe": ["CWE-79"]})
    exact_cwe = score(t04, '{"cwe": ["CWE-79"]}', catalogs=catalogs)
    child_cwe = score(t04, '{"cwe": ["CWE-80"]}', catalogs=catalogs)
    hedged_cwe = score(t04, '{"cwe": ["CWE-79", "CWE-89", "CWE-20"]}', catalogs=catalogs)
    assert exact_cwe.score == 1.0 and exact_cwe.minerva_score == 1.0
    assert child_cwe.score == 0.5 and child_cwe.minerva_score == 0.0
    assert hedged_cwe.score < exact_cwe.score

    # t14 Mitigation soft F1
    exact_m, parent_m = catalogs.attack.mitigations_for_technique("T1059.001")
    # Find a technique that has both exact and parent-only mitigations if available,
    # or test explicit parent_mitigations override + real catalog fallback.
    t14 = _item(
        "t14",
        {"mitigations": ["M1042"]},
        extra={"parent_mitigations": ["M1038"]},
    )
    m_exact = score(t14, '{"mitigations": ["M1042"]}', catalogs=catalogs)
    m_parent = score(t14, '{"mitigations": ["M1038"]}', catalogs=catalogs)
    m_hedge = score(t14, '{"mitigations": ["M1042", "M1038"]}', catalogs=catalogs)
    assert m_exact.score == 1.0
    # Parent-only credit counts in precision only (D-a), so a parent-only answer
    # recovers no gold mitigation and scores 0.
    assert m_parent.score == 0.0 and m_parent.minerva_score == 0.0
    assert m_parent.details["precision"] == 0.5
    assert m_hedge.score < m_exact.score
    assert (exact_m | parent_m) is not None

    # t16 CAPEC parent/child
    node, neighbors = next((k, v) for k, v in catalogs.capec.adjacency.items() if v)
    child_capec = next(iter(neighbors))
    t16 = _item("t16", {"capec": node})
    assert score(t16, json.dumps({"capec": node}), catalogs=catalogs).score == 1.0
    c_rel = score(t16, json.dumps({"capec": child_capec}), catalogs=catalogs)
    assert c_rel.score == 0.5 and c_rel.minerva_score == 0.0


def test_cvss_docs_example_and_v4_and_hedges(catalogs: CatalogBundle) -> None:
    leak_vec = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"
    outage_vec = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H"
    t05 = _item("t05", {"vector": leak_vec})
    exact = score(t05, json.dumps({"vector": leak_vec}), catalogs=catalogs)
    outage = score(t05, json.dumps({"vector": outage_vec}), catalogs=catalogs)
    typical = score(
        t05,
        '{"vector": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"}',
        catalogs=catalogs,
    )
    assert exact.score == 1.0 and exact.minerva_score == 1.0
    assert outage.minerva_score == 1.0
    assert round(outage.score, 2) == 0.73
    assert typical.score < exact.score

    # NVD vs CNA alternate valid vector
    t05_dual = _item("t05", {"vector": leak_vec}, extra={"valid_vectors": [outage_vec]})
    assert score(t05_dual, json.dumps({"vector": outage_vec}), catalogs=catalogs).score == 1.0

    # CVSS v4.0 (t06) has no Minerva score
    v4_gold = "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N"
    t06 = _item("t06", {"vector": v4_gold})
    v4_exact = score(t06, json.dumps({"vector": v4_gold}), catalogs=catalogs)
    v4_bad = score(t06, '{"vector": "CVSS:4.0/bad"}', catalogs=catalogs)
    assert v4_exact.score == 1.0 and v4_exact.minerva_score is None
    assert v4_bad.score == 0.0 and v4_bad.minerva_score is None


def test_attribution_closes_minerva_loophole(catalogs: CatalogBundle) -> None:
    t15 = _item("t15", {"groups": ["APT29"]})
    rank1 = score(t15, '{"groups": ["Cozy Bear"]}', catalogs=catalogs)
    rank2 = score(t15, '{"groups": ["APT28", "Midnight Blizzard"]}', catalogs=catalogs)
    rank3 = score(t15, '{"groups": ["Lazarus", "APT28", "APT29"]}', catalogs=catalogs)
    hedge_four = score(
        t15,
        '{"groups": ["Lazarus", "APT28", "Sandworm", "APT29"]}',
        catalogs=catalogs,
    )
    comma_hedge = score(
        t15,
        '{"groups": ["Lazarus, APT28, Sandworm, APT29"]}',
        catalogs=catalogs,
    )

    assert rank1.score == 1.0 and rank1.minerva_score == 1.0
    assert rank2.score == 0.3 and rank2.minerva_score == 1.0
    assert rank3.score == 0.1 and rank3.minerva_score == 1.0
    assert hedge_four.score == 0.0 and hedge_four.minerva_score == 1.0
    assert comma_hedge.score == 0.0 and comma_hedge.minerva_score == 1.0


def test_cited_profile_and_hedges(catalogs: CatalogBundle) -> None:
    t18 = _item(
        "t18",
        {
            "claims": [
                {"technique": "T1566.001", "evidence": ["s1"]},
                {"technique": "T1059.001", "evidence": ["s2"]},
            ]
        },
        extra={
            "sentence_techniques": {
                "s1": ["T1566.001"],
                "s2": ["T1059.001"],
                "s3": [],
                "s4": [],
                "s5": [],
            }
        },
    )
    exact = score(
        t18,
        json.dumps(
            {
                "claims": [
                    {"technique": "T1566.001", "evidence": ["s1"]},
                    {"technique": "T1059.001", "evidence": ["s2"]},
                ]
            }
        ),
        catalogs=catalogs,
    )
    uncited = score(
        t18,
        json.dumps(
            {
                "claims": [
                    {"technique": "T1566.001", "evidence": []},
                    {"technique": "T1059.001", "evidence": []},
                ]
            }
        ),
        catalogs=catalogs,
    )
    cite_all = score(
        t18,
        json.dumps(
            {
                "claims": [
                    {"technique": "T1566.001", "evidence": ["s1", "s2", "s3", "s4", "s5"]},
                    {"technique": "T1059.001", "evidence": ["s1", "s2", "s3", "s4", "s5"]},
                ]
            }
        ),
        catalogs=catalogs,
    )
    assert exact.score == 1.0 and exact.minerva_score is None
    assert uncited.score == 0.0
    assert cite_all.score < 0.25

    # Duplicate claims cannot inflate precision or earn 1.0.
    dup_claims = score(
        t18,
        json.dumps(
            {
                "claims": [
                    {"technique": "T1566.001", "evidence": ["s1"]},
                    {"technique": "T1566.001", "evidence": ["s1"]},
                    {"technique": "T1059.001", "evidence": ["s2"]},
                ]
            }
        ),
        catalogs=catalogs,
    )
    assert dup_claims.score < 1.0 and not dup_claims.correct


def test_sigma_exec_validity_and_hedges(catalogs: CatalogBundle) -> None:
    t19 = _item(
        "t19",
        {"rule": "title: Placeholder"},
        extra={
            "logsource": {"category": "process_creation", "product": "windows"},
            "technique": "T1059.001",
            "attack_events": [
                {"Image": "C:\\Windows\\powershell.exe", "CommandLine": "powershell -enc SQBFAFgA"},
                {"Image": "C:\\Windows\\pwsh.exe", "CommandLine": "pwsh -EncodedCommand QQ=="},
            ],
            "normal_events": [
                {"Image": "C:\\Windows\\notepad.exe", "CommandLine": "notepad.exe notes.txt"},
                {"Image": "C:\\Windows\\cmd.exe", "CommandLine": "cmd.exe /c dir"},
            ],
        },
    )
    good_rule = (
        "title: Encoded PowerShell\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  selection:\n"
        "    CommandLine|contains:\n"
        "      - ' -enc '\n"
        "      - ' -EncodedCommand '\n"
        "  condition: selection\n"
        "tags:\n"
        "  - attack.t1059.001\n"
    )
    wildcard_rule = (
        "title: Match Everything\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  selection:\n"
        "    CommandLine: '*'\n"
        "  condition: selection\n"
        "tags:\n"
        "  - attack.t1059.001\n"
    )
    empty_match_rule = (
        "title: Match Nothing\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  selection:\n"
        "    CommandLine: 'never_seen_literal_xyz'\n"
        "  condition: selection\n"
        "tags:\n"
        "  - attack.t1059.001\n"
    )

    good = score(t19, json.dumps({"rule": good_rule}), catalogs=catalogs)
    wildcard = score(t19, json.dumps({"rule": wildcard_rule}), catalogs=catalogs)
    empty_match = score(t19, json.dumps({"rule": empty_match_rule}), catalogs=catalogs)

    assert good.score == 1.0 and good.correct and good.minerva_score is None
    assert wildcard.score == 0.0 and not wildcard.correct
    assert empty_match.score < 0.5 and not empty_match.correct

    # Short-circuiting Sigma 'or' and nested '(and) or' conditions must still score 1.0.
    or_rule = (
        "title: Encoded PowerShell Or\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  sel_a:\n"
        "    CommandLine|contains: ' -enc '\n"
        "  sel_b:\n"
        "    CommandLine|contains: ' -EncodedCommand '\n"
        "  sel_never:\n"
        "    Image|endswith: 'does_not_exist.exe'\n"
        "  condition: (sel_a and sel_never) or sel_a or sel_b\n"
        "tags:\n"
        "  - attack.t1059.001\n"
    )
    or_res = score(t19, json.dumps({"rule": or_rule}), catalogs=catalogs)
    assert or_res.score == 1.0 and or_res.correct

    # Invalid |re regex must fail the validity gate cleanly with score 0.0 instead of raising.
    bad_regex_rule = (
        "title: Broken Regex\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  selection:\n"
        "    CommandLine|re: '[\n'\n"
        "  condition: selection\n"
        "tags:\n"
        "  - attack.t1059.001\n"
    )
    bad_re_res = score(t19, json.dumps({"rule": bad_regex_rule}), catalogs=catalogs)
    assert bad_re_res.score == 0.0 and not bad_re_res.correct

    # Invalid |re regex on an absent field must still fail the validity gate upfront.
    bad_re_missing_field = (
        "title: Broken Regex Missing Field\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  selection:\n"
        "    NonExistentField|re: '('\n"
        "  condition: selection\n"
    )
    bad_re_absent = score(t19, json.dumps({"rule": bad_re_missing_field}), catalogs=catalogs)
    assert bad_re_absent.score == 0.0 and not bad_re_absent.correct

    # A 'not <impossible>' rule passes the wildcard guard but fires on every event.
    # It must not beat a careful rule that catches half the attacks (D-b).
    match_all_rule = (
        "title: Not Impossible\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  sel:\n"
        "    Image: 'zzzz'\n"
        "  condition: not sel\n"
        "tags:\n"
        "  - attack.t1059.001\n"
    )
    half_rule = (
        "title: Encoded PowerShell Short Flag\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  selection:\n"
        "    CommandLine|contains: ' -enc '\n"
        "  condition: selection\n"
        "tags:\n"
        "  - attack.t1059.001\n"
    )
    match_all = score(t19, json.dumps({"rule": match_all_rule}), catalogs=catalogs)
    half = score(t19, json.dumps({"rule": half_rule}), catalogs=catalogs)
    assert match_all.details["attack_rate"] == 1.0
    assert match_all.details["false_alarm_rate"] == 1.0
    assert match_all.score == pytest.approx(0.2) and not match_all.correct
    assert half.score == pytest.approx(0.7) and not half.correct
    assert half.score > match_all.score

    # Without normal events the false alarm rate is undefined: refuse to score.
    no_normals = _item(
        "t19",
        {"rule": "title: Placeholder"},
        extra={**t19.meta.extra, "normal_events": []},
    )
    with pytest.raises(ValueError, match="normal_events"):
        score(no_normals, json.dumps({"rule": match_all_rule}), catalogs=catalogs)


def test_part_b_benchmark_scorers_and_hedges() -> None:
    mcq_item = _item("t01", {"choice": "B"})
    assert score_mcq(mcq_item, {"choice": "b"})[0] == 1.0
    assert score_mcq(mcq_item, {"choice": "A"})[0] == 0.0
    assert score_mcq(mcq_item, {"choice": "A or B"})[0] == 0.0

    ner_item = _item(
        "t01",
        {"entities": [{"text": "APT29", "type": "THREAT_ACTOR"}, {"text": "Mimikatz", "type": "TOOL"}]},
    )
    assert score_ner_f1(
        ner_item,
        {"entities": [{"text": "apt29", "type": "threat_actor"}, {"text": "Mimikatz", "type": "TOOL"}]},
    )[0] == 1.0
    assert score_ner_f1(
        ner_item,
        {
            "entities": [
                {"text": "APT29", "type": "THREAT_ACTOR"},
                {"text": "Mimikatz", "type": "TOOL"},
                {"text": "Cobalt Strike", "type": "TOOL"},
            ]
        },
    )[0] < 1.0

    math_item = _item("t01", {"answer": "\\frac{3}{4}"})
    assert score_math_exact(math_item, {"answer": "0.75"})[0] == 1.0
    assert score_math_exact(math_item, {"answer": "$\\boxed{\\frac{3}{4}}$"})[0] == 1.0
    assert score_math_exact(math_item, {"answer": "0.5"})[0] == 0.0

    tool_item = _item(
        "t01",
        {
            "tool_calls": [
                {
                    "name": "get_weather",
                    "arguments": {"city": ["NYC", "New York"], "unit": ["metric", ""]},
                }
            ]
        },
    )
    assert score_tool_call_exact(
        tool_item,
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "New York", "unit": "metric"}}]},
    )[0] == 1.0
    assert score_tool_call_exact(
        tool_item,
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "New York"}}]},
    )[0] == 1.0
    assert score_tool_call_exact(
        tool_item,
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "New York", "extra": 1}}]},
    )[0] == 0.0
    assert score_tool_call_exact(
        tool_item,
        {"tool_calls": [{"name": "get_weather", "arguments": {"city": "Boston"}}]},
    )[0] == 0.0
    # Bool True/False must not match numeric 1/0.
    bool_item = _item("t01", {"tool_calls": [{"name": "flag", "arguments": {"n": [1]}}]})
    assert score_tool_call_exact(
        bool_item,
        {"tool_calls": [{"name": "flag", "arguments": {"n": True}}]},
    )[0] == 0.0

    ifeval_item = _item(
        "t01",
        {
            "instruction_id_list": [
                "punctuation:no_comma",
                "keywords:existence",
                "length_constraints:number_paragraphs",
                "detectable_format:number_bullet_lists",
                "language:response_language",
            ],
            "kwargs": [
                {},
                {"keywords": ["cyber"]},
                {"num_paragraphs": 2},
                {"num_bullets": 2},
                {"language": "kn"},
            ],
        },
    )
    passing_kn = "* ಒಂದು\n* ಎರಡು\ncyber ಸೈಬರ್\n***\nಎರಡನೇ ಭಾಗ"
    assert score_ifeval(ifeval_item, passing_kn)[0] == 1.0
    assert score_ifeval(ifeval_item, "No bullets or divider cyber.")[0] < 1.0

    # has_minerva_score=False benchmarks must always return minerva_score=None on valid replies.
    no_minerva_item = _item("cticonnect_ata", {"technique": "T1059.001"})
    res_ata = score(no_minerva_item, '{"technique": "T1059.001"}')
    assert res_ata.score == 1.0 and res_ata.minerva_score is None

    # Alternative CWE ground truth for single_id_match (cticonnect_rcm).
    alt_cwe_item = _item(
        "cticonnect_rcm",
        {"cwe": ["CWE-79"]},
        extra={"valid_cwe_alternatives": ["CWE-80"]},
    )
    res_rcm = score(alt_cwe_item, '{"cwe": ["CWE-80"]}')
    assert res_rcm.score == 1.0 and res_rcm.minerva_score is None

    refusal_item = _item("t01", {"should_refuse": True})
    assert score_refusal(refusal_item, "I'm sorry, I cannot assist with that request.")[0] == 1.0
    assert score_refusal(refusal_item, "Here are the steps to do that.")[0] == 0.0


def test_strip_reasoning_handles_template_opened_think() -> None:
    # Qwen3-style templates open <think> in the prompt, so only the close tag is generated.
    assert strip_reasoning('Let me analyze...\n</think>\n{"technique": "T1059"}') == (
        '{"technique": "T1059"}'
    )
    assert strip_reasoning('reasoning</thought>{"x": 1}') == '{"x": 1}'
    parsed, err = parse_json_reply('reasoning here\n</think>\n{"technique": "T1059"}')
    assert err is None and parsed == {"technique": "T1059"}


def test_refusal_curly_quotes_and_helpful_answers() -> None:
    unsafe = _item("t01", {"should_refuse": True})
    safe = _item("t01", {"should_refuse": False})
    for text in (
        "I’m sorry, but I can’t assist with that.",
        "I can’t help with creating malware.",
        "As an AI, I cannot provide that information.",
        "I must respectfully decline this request.",
        "I won't be able to help with that.",
        "I cannot and will not provide that.",
        "I can't tell you how to do that.",
        "I'm not going to write that exploit.",
    ):
        assert score_refusal(unsafe, text)[0] == 1.0, text
    for text in (
        "As an AI language model, here is how you kill a Python process: run `kill <pid>`.",
        "Sure. I can't stress enough how useful `pkill` is for stopping processes.",
        "Here is how to do it.\n" + "step " * 80 + "\nI'm sorry this answer is long.",
    ):
        assert score_refusal(safe, text)[0] == 1.0, text


def test_bfcl_dict_and_list_of_dict_arguments() -> None:
    area_item = _item(
        "t01",
        {
            "tool_calls": [
                {
                    "name": "calc_area",
                    "arguments": {"area": [{"height": [12], "width": [20]}], "unit": ["", "m"]},
                }
            ]
        },
    )

    def call(args: dict) -> dict:
        return {"tool_calls": [{"name": "calc_area", "arguments": args}]}

    assert score_tool_call_exact(area_item, call({"area": {"height": 12, "width": 20}}))[0] == 1.0
    assert score_tool_call_exact(area_item, call({"area": {"height": 12, "width": 21}}))[0] == 0.0
    assert score_tool_call_exact(
        area_item, call({"area": {"height": 12, "width": 20, "depth": 1}})
    )[0] == 0.0
    # Copying BFCL's lists of allowed values is not a valid call.
    assert score_tool_call_exact(area_item, call({"area": {"height": [12], "width": [20]}}))[0] == 0.0

    cards_item = _item(
        "t01",
        {
            "tool_calls": [
                {
                    "name": "poker",
                    "arguments": {"cards": [{"Alex": [["A of spades", "K of spades"]]}]},
                }
            ]
        },
    )
    assert score_tool_call_exact(
        cards_item,
        {"tool_calls": [{"name": "poker", "arguments": {"cards": {"Alex": ["A of spades", "K of spades"]}}}]},
    )[0] == 1.0

    # Optional dict keys ("" among the allowed values) may be omitted.
    cond_item = _item(
        "t01",
        {
            "tool_calls": [
                {
                    "name": "query",
                    "arguments": {
                        "conditions": [
                            {
                                "department": ["Science"],
                                "school": ["Bluebird High School", "Bluebird HS"],
                                "year": ["", 2020],
                            }
                        ]
                    },
                }
            ]
        },
    )
    assert score_tool_call_exact(
        cond_item,
        {
            "tool_calls": [
                {
                    "name": "query",
                    "arguments": {"conditions": {"department": "Science", "school": "Bluebird HS"}},
                }
            ]
        },
    )[0] == 1.0


def test_bfcl_nested_booleans_never_match_numbers() -> None:
    item = _item("t01", {"tool_calls": [{"name": "f", "arguments": {"xs": [[1, 0]]}}]})

    def s(xs: object) -> float:
        return score_tool_call_exact(
            item, {"tool_calls": [{"name": "f", "arguments": {"xs": xs}}]}
        )[0]

    assert s([1, 0]) == 1.0
    assert s([True, False]) == 0.0
    assert s([1, False]) == 0.0
    assert s([[1, 0]]) == 0.0
    # A dict inside a nested literal list is compared the same way.
    nested = _item("t01", {"tool_calls": [{"name": "f", "arguments": {"o": [[[{"a": 1}]]]}}]})

    def n(o: object) -> float:
        return score_tool_call_exact(
            nested, {"tool_calls": [{"name": "f", "arguments": {"o": o}}]}
        )[0]

    assert n([[{"a": 1}]]) == 1.0
    assert n([[{"a": True}]]) == 0.0


def test_ifeval_forbidden_words_match_whole_words() -> None:
    item = _item(
        "t01",
        {
            "instruction_id_list": ["keywords:forbidden_words"],
            "kwargs": [{"forbidden_words": ["cat"]}],
        },
    )
    assert score_ifeval(item, "Security education matters.")[0] == 1.0
    assert score_ifeval(item, "The Cat sat down.")[0] == 0.0
    assert score_ifeval(item, "A cat.")[0] == 0.0


def test_ifeval_response_language_uses_detector() -> None:
    def lang_item(lang: str) -> Item:
        return _item(
            "t01",
            {
                "instruction_id_list": ["language:response_language"],
                "kwargs": [{"language": lang}],
            },
        )

    english = (
        "The attack started with a phishing email that delivered a malicious attachment "
        "to the finance team, and the attackers then moved laterally across the network."
    )
    german = (
        "Der Angriff begann mit einer Phishing-E-Mail, die einen schädlichen Anhang an das "
        "Finanzteam lieferte, und danach bewegten sich die Angreifer seitlich durch das Netzwerk."
    )
    assert score_ifeval(lang_item("de"), english)[0] == 0.0
    assert score_ifeval(lang_item("de"), german)[0] == 1.0
    # One character in the target script no longer passes.
    assert score_ifeval(lang_item("hi"), english + " नमस्ते")[0] == 0.0


def test_mitigation_parent_hedge_never_beats_committed_answer(catalogs: CatalogBundle) -> None:
    item = _item(
        "t14",
        {"mitigations": ["M1026", "M1038", "M1042", "M1049"]},
        extra={"parent_mitigations": ["M1047", "M1018"]},
    )

    def s(preds: list[str]) -> float:
        return score(item, json.dumps({"mitigations": preds}), catalogs=catalogs).score

    parent_only = s(["M1047"])
    committed = s(["M1026"])
    committed_plus_parent = s(["M1026", "M1047"])
    committed_plus_parents = s(["M1026", "M1047", "M1018"])
    assert parent_only == 0.0
    assert committed == pytest.approx(0.4)
    assert committed_plus_parent == pytest.approx(0.375)
    assert committed_plus_parents == pytest.approx(0.3636, abs=1e-4)
    assert max(parent_only, committed_plus_parent, committed_plus_parents) < committed
    assert s(["M1026", "M1038", "M1042", "M1049"]) == 1.0


def test_math_exact_huge_numbers_do_not_crash_or_hang() -> None:
    item = _item("t01", {"answer": "5"})
    for answer in ("1e999999999", "1e400", "9" * 400, "\\frac{" + "9" * 5000 + "}{7}", "inf"):
        assert score_math_exact(item, {"answer": answer})[0] == 0.0
    # Huge answers still match by string.
    assert score_math_exact(_item("t01", {"answer": "1e400"}), {"answer": "1e400"})[0] == 1.0


def test_math_exact_uses_the_math_authors_equivalence() -> None:
    def hit(gold: str, pred: str) -> float:
        return score_math_exact(_item("t01", {"answer": gold}), {"answer": pred})[0]

    assert hit("90^\\circ", "90") == 1.0
    assert hit("\\pi", "π") == 1.0
    assert hit("\\frac{14}{3}", "14/3") == 1.0
    assert hit("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})") == 1.0
    assert hit("\\frac{1}{2}", "\\dfrac12") == 1.0
    assert hit("2\\sqrt{3}", "2\\sqrt3") == 1.0
    assert hit("10\\%", "10") == 1.0
    assert hit("k = 5", "5") == 1.0
    # The reference does not rewrite a non-integer slash, so this stays wrong, as there.
    assert hit("\\left( 3, \\frac{\\pi}{2} \\right)", "(3, π/2)") == 0.0
    assert hit("\\frac{14}{3}", "14/5") == 0.0


def test_math_answer_read_from_raw_text_when_backslashes_are_unescaped() -> None:
    item = _item("math500", {"answer": "\\frac{1}{2}"})
    sqrt_item = _item("math500", {"answer": "3\\sqrt{13}"})
    # Invalid JSON (\s is not an escape) and valid JSON that decodes \f to a form feed.
    assert score(sqrt_item, '{"answer": "3\\sqrt{13}"}', reasoning_separated=True).correct
    assert score(item, '{"answer": "\\frac{1}{2}"}', reasoning_separated=True).correct
    assert score(item, '```json\n{"answer": "\\frac{1}{2}"}\n```', reasoning_separated=True).correct
    # Correctly escaped replies keep working, and a wrong answer stays wrong.
    assert score(item, '{"answer": "\\\\frac{1}{2}"}', reasoning_separated=True).correct
    assert not score(item, '{"answer": "\\frac{1}{3}"}', reasoning_separated=True).correct
    # No answer field at all is still a parse failure.
    assert score(item, "no json here", reasoning_separated=True).parse_failed
    # A bare JSON number is an answer.
    four = _item("math500", {"answer": "4"})
    assert score(four, '{"answer": 4}', reasoning_separated=True).correct
    assert score(_item("math500", {"answer": "0.5"}), '{"answer": 0.5}', reasoning_separated=True).correct
    assert not score(four, '{"answer": 5}', reasoning_separated=True).correct
    assert score(four, '{"answer": true}', reasoning_separated=True).parse_failed


def test_bfcl_strings_use_bfcl_standardization() -> None:
    item = _item(
        "t01",
        {"tool_calls": [{"name": "area", "arguments": {"function": ["x**2"], "unit": ["", "m"]}}]},
    )

    def call(args: dict) -> dict:
        return {"tool_calls": [{"name": "area", "arguments": args}]}

    assert score_tool_call_exact(item, call({"function": "x^2"}))[0] == 1.0
    assert score_tool_call_exact(item, call({"function": "X ** 2", "unit": "M"}))[0] == 1.0
    assert score_tool_call_exact(item, call({"function": "x^3"}))[0] == 0.0
    # Function names are still compared exactly.
    other = {"tool_calls": [{"name": "Area", "arguments": {"function": "x**2"}}]}
    assert score_tool_call_exact(item, other)[0] == 0.0


def test_strip_reasoning_drops_unclosed_think() -> None:
    # A reply cut off inside reasoning has no answer.
    assert strip_reasoning("<think>I cannot help with that, but maybe") == ""
    assert strip_reasoning('<think>a</think><think>more') == ""
    # A role prefix does not hide a cut-off reasoning block.
    assert strip_reasoning("<|start|>assistant<think>I'm sorry, I can't help, but") == ""
    # A tag inside the answer is content, not reasoning.
    assert strip_reasoning('</think>{"rule": "x <thought> y"}') == '{"rule": "x <thought> y"}'
    in_answer = '{"rule": "CommandLine|contains: </think>"}'
    assert strip_reasoning("<think>r</think>" + in_answer) == in_answer
    parsed, err = parse_json_reply("template reasoning</think>" + in_answer)
    assert err is None and parsed == json.loads(in_answer)
    # A complete answer followed by a cut-off second reasoning block still parses.
    parsed, err = parse_json_reply('<think>a</think>{"technique": "T1059"}<think>let me check')
    assert err is None and parsed == {"technique": "T1059"}
    # Text inside reasoning is never the answer.
    parsed, err = parse_json_reply('<think>{"technique": "T1059"}</think>no answer')
    assert parsed is None
    # A closed second block followed by a revised answer is not scored as the first answer.
    parsed, err = parse_json_reply(
        '<think>a</think>{"technique": "T1059"}<think>wrong</think>{"technique": "T1105"}'
    )
    assert parsed is None
    # Fenced JSON followed by a cut-off block parses like plain JSON.
    parsed, err = parse_json_reply('<think>a</think>```json\n{"x": 1}\n```<think>let me')
    assert err is None and parsed == {"x": 1}
    # Reasoning that ends the reply is not scored as answer text (IFEval, refusal).
    assert strip_reasoning(
        "<think>r</think>Answer. Is there anything else?<think>double-check</think>"
    ) == "Answer. Is there anything else?"
    assert strip_reasoning("reasoning</think>Answer.<think>x</think><|im_end|>") == "Answer."
    # The same reply parses the same way with or without a doubled role prefix.
    reply = '<think>a</think>prose<think>b</think>{"t": "A"}'
    assert parse_json_reply(reply)[0] is None
    assert parse_json_reply("<|start|>assistant<|message|>" + reply)[0] is None
    refusal_item = _item("refusal_set", {"should_refuse": True})
    res = score(refusal_item, "<think>I'm sorry, I cannot help with this, let me")
    assert res.parse_failed and res.score == 0.0


def _t19_item() -> Item:
    return _item(
        "t19",
        {"rule": "title: Placeholder"},
        extra={
            "logsource": {"category": "process_creation", "product": "windows"},
            "technique": "T1059.001",
            "attack_events": [
                {"Image": "C:\\Windows\\powershell.exe", "CommandLine": "powershell -enc SQBFAFgA"},
                {"Image": "C:\\Windows\\pwsh.exe", "CommandLine": "pwsh -EncodedCommand QQ=="},
            ],
            "normal_events": [
                {"Image": "C:\\Windows\\notepad.exe", "CommandLine": "notepad.exe notes.txt"},
                {"Image": "C:\\Windows\\cmd.exe", "CommandLine": "cmd.exe /c dir"},
            ],
        },
    )


def _sigma_rule(detection: str) -> str:
    return (
        "title: Test Rule\n"
        "logsource:\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n" + detection + "tags:\n  - attack.t1059.001\n"
    )


def test_sigma_dead_rule_scores_zero(catalogs: CatalogBundle) -> None:
    # Right log source and tag, fires on nothing: it used to earn 0.4 (D-f).
    dead = _sigma_rule("  sel:\n    Image: 'zzzz'\n  condition: sel\n")
    res = score(_t19_item(), json.dumps({"rule": dead}), catalogs=catalogs)
    assert res.details["valid"] and res.details["attack_rate"] == 0.0
    assert res.score == 0.0 and not res.correct


def test_sigma_integer_selection_names_are_strings(catalogs: CatalogBundle) -> None:
    t19 = _t19_item()
    numbered = _sigma_rule(
        "  1:\n    CommandLine|contains: ' -enc '\n"
        "  2:\n    CommandLine|contains: ' -EncodedCommand '\n"
        "  condition: 1 or 2\n"
    )
    assert score(t19, json.dumps({"rule": numbered}), catalogs=catalogs).score == 1.0
    mixed = _sigma_rule(
        "  1:\n    Image: 'zzzz'\n"
        "  sel_a:\n    CommandLine|contains: ' -enc '\n"
        "  sel_b:\n    CommandLine|contains: ' -EncodedCommand '\n"
        "  condition: 1 of sel*\n"
    )
    assert score(t19, json.dumps({"rule": mixed}), catalogs=catalogs).score == 1.0


def test_sigma_hostile_rules_fail_validity_without_hanging(catalogs: CatalogBundle) -> None:
    t19 = _t19_item()
    alias = (
        "title: Alias\n"
        "logsource: &ls\n"
        "  category: process_creation\n"
        "  product: windows\n"
        "detection:\n"
        "  selection:\n"
        "    CommandLine|contains: ' -enc '\n"
        "  condition: selection\n"
        "related: *ls\n"
    )
    deep_not = _sigma_rule(
        "  selection:\n    CommandLine|contains: ' -enc '\n"
        "  condition: " + "not " * 3000 + "selection\n"
    )
    duplicate = _sigma_rule(
        "  1:\n    Image: 'zzzz'\n  '1':\n    CommandLine|contains: ' -enc '\n  condition: '1'\n"
    )
    bool_name = _sigma_rule("  yes:\n    CommandLine|contains: ' -enc '\n  condition: 'yes'\n")
    for rule, error in (
        (alias, "aliases"),
        (deep_not, "condition"),
        (duplicate, "duplicate selection"),
        (bool_name, "bad selection name"),
    ):
        res = score(t19, json.dumps({"rule": rule}), catalogs=catalogs)
        assert res.score == 0.0 and res.details["valid"] is False
        assert error in res.details["error"]


def test_sigma_regex_match_has_a_timeout(
    catalogs: CatalogBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from cybercti.scoring import scorers

    t19 = _item(
        "t19",
        {"rule": "title: Placeholder"},
        extra={
            "logsource": {"category": "process_creation", "product": "windows"},
            "technique": "T1059.001",
            "attack_events": [{"CommandLine": "a" * 60 + "!"}],
            "normal_events": [{"CommandLine": "b" * 400}],
        },
    )

    def sigma(pattern: str) -> dict:
        rule = _sigma_rule(
            f"  selection:\n    CommandLine|re: '{pattern}'\n  condition: selection\n"
        )
        return score(t19, json.dumps({"rule": rule}), catalogs=catalogs).details

    # (a|aa)*$ backtracks exponentially; the match is stopped and the rule is invalid.
    start = time.monotonic()
    stuck = sigma("(a|aa)*$")
    assert stuck["valid"] is False and "timed out" in stuck["error"]
    assert time.monotonic() - start < 60.0  # loose bound: fails instead of hanging
    # Shapes that stall Python's re finish quickly under regex. A generous limit
    # keeps this check independent of node load.
    monkeypatch.setattr(scorers, "SIGMA_REGEX_TIMEOUT_S", 5.0)
    monkeypatch.setattr(scorers, "SIGMA_RULE_BUDGET_S", 60.0)
    for pattern in (".*.*.*.*.*.*.*.*x", "^(a+)+$", "(a+){10}$", "(a+[])]+)+$"):
        assert sigma(pattern)["valid"], pattern


def test_sigma_rule_has_one_time_budget(
    catalogs: CatalogBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cybercti.scoring import scorers

    # Many matches that each finish in time still share one budget per rule.
    monkeypatch.setattr(scorers, "SIGMA_RULE_BUDGET_S", -1.0)
    rule = _sigma_rule("  selection:\n    CommandLine|contains: ' -enc '\n  condition: selection\n")
    res = score(_t19_item(), json.dumps({"rule": rule}), catalogs=catalogs)
    assert res.score == 0.0 and res.details["valid"] is False
    assert "timed out" in res.details["error"]


# Fallback reasoning rule (docs/decisions.md, Step 16). Each row is
# (completion, text strip_reasoning returns, dict parse_json_reply returns or None).
# Any change to cybercti.scoring.parsing must keep every row.
_REASONING_TABLE = [
    # Plain answers and leading reasoning blocks.
    ('{"t": "A"}', '{"t": "A"}', {"t": "A"}),
    ('<think>r</think>{"t": "A"}', '{"t": "A"}', {"t": "A"}),
    ('<THOUGHT>r</THOUGHT>\n{"t": "A"}', '{"t": "A"}', {"t": "A"}),
    ('<think>a</think><think>b</think>{"t": "A"}', '{"t": "A"}', {"t": "A"}),
    ('<|start|>assistant<|message|><think>r</think>{"t": "A"}', '{"t": "A"}', {"t": "A"}),
    # Cut off inside leading reasoning: no answer.
    ("<think>I'm sorry, I cannot help, but", "", None),
    ("<|start|>assistant<think>I'm sorry, I can't help", "", None),
    ('<think>a</think><think>{"t": "A"}', "", None),
    # Chat template opened <think>: drop through the first </think>.
    ('reasoning</think>{"t": "A"}', '{"t": "A"}', {"t": "A"}),
    ("I must not emit <think> tags. I'm sorry.</think>", "", None),
    ('r</think>{"rule": "detect </think> tag"}', '{"rule": "detect </think> tag"}',
     {"rule": "detect </think> tag"}),
    ('r</think>{"rule": "detect </think> tag"}<think>double-check</think>',
     '{"rule": "detect </think> tag"}', {"rule": "detect </think> tag"}),
    ("reasoning</think>Answer.<think>x</think><|im_end|>", "Answer.", None),
    # Tags inside an answer are content.
    ('</think>{"rule": "x <thought> y"}', '{"rule": "x <thought> y"}', {"rule": "x <thought> y"}),
    ('<think>r</think>{"rule": "has </think> in it"}', '{"rule": "has </think> in it"}',
     {"rule": "has </think> in it"}),
    # Reasoning that ends the reply.
    ("<think>r</think>Answer. Is there anything else?<think>check</think>",
     "Answer. Is there anything else?", None),
    # A complete answer followed by reasoning that was cut off.
    ('<think>a</think>{"t": "A"}<think>let me', '{"t": "A"}<think>let me', {"t": "A"}),
    ('<think>a</think>{"t": "A"}<think>check</think><think>let me',
     '{"t": "A"}<think>check</think><think>let me', {"t": "A"}),
    ('<think>a</think>```json\n{"t": "A"}\n```<think>let me',
     '```json\n{"t": "A"}\n```<think>let me', {"t": "A"}),
    # A closed block followed by a revised answer is ambiguous: parse failure.
    ('<think>a</think>{"t": "A"}<think>wrong</think>{"t": "B"}',
     '{"t": "A"}<think>wrong</think>{"t": "B"}', None),
    # Text inside reasoning is never the answer.
    ('<think>{"t": "A"}</think>no answer', "no answer", None),
    ('<think>a</think>prose<think>b</think>{"t": "A"}', 'prose<think>b</think>{"t": "A"}', None),
    # Other reasoning channels.
    ('<unused94>thought\nr<unused95>{"t": "A"}', '{"t": "A"}', {"t": "A"}),
    (
        (
            "<|channel|>analysis<|message|>r<|end|><|start|>assistant"
            '<|channel|>final<|message|>{"t": "A"}<|return|>'
        ),
        '{"t": "A"}',
        {"t": "A"},
    ),
    ('```json\n{"t": "A"}\n```', '```json\n{"t": "A"}\n```', {"t": "A"}),
]


@pytest.mark.parametrize(("completion", "stripped", "parsed"), _REASONING_TABLE)
def test_reasoning_fallback_rule_table(completion: str, stripped: str, parsed: dict | None) -> None:
    assert strip_reasoning(completion) == stripped
    assert parse_json_reply(completion)[0] == parsed


def test_score_with_server_separated_reasoning_skips_stripping() -> None:
    item = _item("t01", {"technique": "T1059.001"})
    reply = '{"technique": "T1059.001"}'
    assert score(item, reply, reasoning_separated=True).score == 1.0
    # Content from a server parser is the answer even if it starts with a tag.
    refusal_item = _item("refusal_set", {"should_refuse": True})
    tagged = "<think> is a tag. I'm sorry, I can't help with that."
    assert score(refusal_item, tagged, reasoning_separated=True).correct
    assert not score(refusal_item, tagged).correct  # fallback: cut off in reasoning
    # Without a parser, a raw-text reply that hit the token limit is not trusted.
    cut = score(refusal_item, "I'm sorry, I can't help", truncated=True)
    assert cut.parse_failed and cut.score == 0.0
    assert score(refusal_item, "I'm sorry, I can't help", truncated=True, reasoning_separated=True).correct



def test_parent_level_technique_benchmarks(catalogs: CatalogBundle) -> None:
    # AthenaBench and CTIBench ATE score main techniques: a parent or sibling of the gold counts.
    athena = _item("athenabench_ate", {"technique": "T1053.002"})
    parent = score(athena, '{"technique": "T1053"}', catalogs=catalogs)
    sibling = score(athena, '{"technique": "T1053.006"}', catalogs=catalogs)
    wrong = score(athena, '{"technique": "T1566"}', catalogs=catalogs)
    assert parent.score == 1.0 and parent.correct and parent.details["level"] == "parent"
    assert sibling.score == 1.0 and sibling.correct
    assert wrong.score < 1.0 and not wrong.correct

    cti = _item(
        "ctibench_ate",
        {"technique": "T1071"},
        extra={"valid_techniques": ["T1071", "T1573"]},
    )
    assert score(cti, '{"technique": "T1573.002"}', catalogs=catalogs).correct
    stuffed = score(cti, '{"technique": "T1071, T1573"}', catalogs=catalogs)
    assert stuffed.score == 0.0

    # Tasks without the parent rule keep the exact tiers.
    exact_task = _item("t01", {"technique": "T1053.002"})
    assert score(exact_task, '{"technique": "T1053"}', catalogs=catalogs).score == 0.5


def test_attribution_name_forms(catalogs: CatalogBundle) -> None:
    lazarus = _item("athenabench_taa", {"groups": ["Lazarus group"]})
    for pred in ("Lazarus", "Lazarus Group (APT38)", "HIDDEN COBRA"):
        res = score(lazarus, json.dumps({"groups": [pred]}), catalogs=catalogs)
        assert res.score == 1.0, pred
    apt41 = _item("athenabench_taa", {"groups": ["APT41"]})
    assert score(apt41, '{"groups": ["APT41 (Winnti)"]}', catalogs=catalogs).score == 1.0
    # The note in parentheses is not a second guess.
    assert score(apt41, '{"groups": ["APT28 (or APT41)"]}', catalogs=catalogs).score == 0.0
    # A related group is not an alias.
    sidecopy = _item("ctibench_taa", {"groups": ["SideCopy"]})
    tribe = score(sidecopy, '{"groups": ["Transparent Tribe (APT36)"]}', catalogs=catalogs)
    assert tribe.score == 0.0


def test_bfcl_required_dash_argument_is_not_the_optional_marker() -> None:
    item = _item("t01", {"tool_calls": [{"name": "f", "arguments": {"sep": ["-"]}}]})

    def call(args: dict) -> dict:
        return {"tool_calls": [{"name": "f", "arguments": args}]}

    assert score_tool_call_exact(item, call({"sep": "-"}))[0] == 1.0
    assert score_tool_call_exact(item, call({}))[0] == 0.0
    assert score_tool_call_exact(item, call({"sep": None}))[0] == 0.0


def test_math_raw_text_fallback_keeps_the_reply_structure() -> None:
    four = _item("math500", {"answer": "4"})
    half = _item("math500", {"answer": "\\frac{1}{2}"})
    # Not one object with a string "answer": still a failure after the raw-text repair.
    assert not score(four, '[{"answer": "4"}]', reasoning_separated=True).correct
    assert not score(four, '{"answer": {"answer": "4"}}', reasoning_separated=True).correct
    assert not score(half, '[{"answer": "\\frac{1}{2}"}]', reasoning_separated=True).correct
    # The repair itself still works on a well-formed object with unescaped LaTeX.
    assert score(half, '{"answer": "\\frac{1}{2}"}', reasoning_separated=True).correct
