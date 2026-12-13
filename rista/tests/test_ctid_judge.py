"""Tests for the track A judge prompt, parser, evidence check, majority and items."""

from __future__ import annotations

import json

import pytest

from cybercti.data import ctid_judge as cj
from cybercti.data.nvd import TechniqueResolver

ACTIVE = [
    "T1190", "T1133", "T1059", "T1059.004", "T1059.007", "T1068", "T1005", "T1078",
    "T1505.003", "T1203", "T1204.002", "T1499.004", "T1552", "T1574", "T1210",
]


def resolver() -> TechniqueResolver:
    status = {t: "active" for t in ACTIVE}
    status["T1086"] = "revoked"
    status["T1064"] = "deprecated"
    return TechniqueResolver(
        status=status,
        revoked_to={"T1086": "T1059"},
        names={t: f"Name {t}" for t in ACTIVE},
    )


EXCERPT = (
    "An OS command injection vulnerability in the web interface of Example Router "
    "allows a remote unauthenticated attacker to execute arbitrary commands as root."
)


def reply(e, p, s, ev_e="web interface of Example Router", ev_p="execute arbitrary commands", ev_s=""):
    return json.dumps(
        {
            "exploitation_technique": {"techniques": e, "evidence": ev_e if e else ""},
            "primary_impact": {"techniques": p, "evidence": ev_p if p else ""},
            "secondary_impact": {"techniques": s, "evidence": ev_s},
        }
    )


def test_parse_basic_and_resolve():
    r = resolver()
    a = cj.parse_reply(reply(["T1190"], ["T1086", "T1059.004"], []), r)
    assert a["exploitation_technique"]["techniques"] == ["T1190"]
    # revoked T1086 resolves to T1059
    assert a["primary_impact"]["techniques"] == ["T1059", "T1059.004"]
    assert a["secondary_impact"]["techniques"] == []


def test_parse_fence_none_string_and_cap():
    r = resolver()
    text = "```json\n" + json.dumps(
        {
            "exploitation_technique": {"techniques": "T1190", "evidence": "x"},
            "primary_impact": "none",
            "secondary_impact": {"techniques": ["T1005", "T1078", "T1552", "T1574"], "evidence": "y"},
        }
    ) + "\n```"
    a = cj.parse_reply(text, r)
    assert a["exploitation_technique"]["techniques"] == ["T1190"]
    assert a["primary_impact"]["raw"] == []
    assert a["secondary_impact"]["raw"] == ["T1005", "T1078", "T1552"]


@pytest.mark.parametrize(
    "text",
    ["not json", "[]", json.dumps({"exploitation_technique": {"techniques": []}}),
     json.dumps({k: {"techniques": [1]} for k in cj.MAPPING_TYPES})],
)
def test_parse_errors(text):
    with pytest.raises(cj.ParseError):
        cj.parse_reply(text, resolver())


def test_evidence_check():
    r = resolver()
    a = cj.parse_reply(reply(["T1190"], ["T1059.004"], []), r)
    ev, ok = cj.check_evidence(a, EXCERPT)
    assert ok
    assert {"kind": "catalog_id", "text": "T1190", "type": "exploitation_technique"} in ev
    # curly quotes, extra whitespace and a trailing period still match
    a = cj.parse_reply(reply(["T1190"], ["T1059"], [], ev_p="“execute  arbitrary commands as root.”"), r)
    assert cj.check_evidence(a, EXCERPT)[1]
    # a span that is not in the excerpt fails
    a = cj.parse_reply(reply(["T1190"], ["T1059"], [], ev_p="runs arbitrary code"), r)
    assert not cj.check_evidence(a, EXCERPT)[1]
    # too short a span fails
    a = cj.parse_reply(reply(["T1190"], ["T1059"], [], ev_p="root"), r)
    assert not cj.check_evidence(a, EXCERPT)[1]
    # an unresolvable ID fails
    a = cj.parse_reply(reply(["T1064"], ["T1059"], []), r)
    assert not cj.check_evidence(a, EXCERPT)[1]
    assert cj.check_evidence(None, EXCERPT) == ([], False)


def test_vote_label_abstain_and_none():
    r = resolver()
    a = cj.parse_reply(reply(["T1064"], [], []), r)
    assert cj.vote_label(a, "exploitation_technique") is None
    assert cj.vote_label(a, "primary_impact") == "none"
    assert cj.vote_label(None, "primary_impact") is None


def test_majority_and_valid_techniques():
    r = resolver()
    v1 = cj.parse_reply(reply(["T1190", "T1133"], ["T1059.004", "T1059"], ["T1005"], ev_s="execute arbitrary commands"), r)
    v2 = cj.parse_reply(reply(["T1190"], ["T1059", "T1059.004"], ["T1059", "T1005"], ev_s="execute arbitrary commands"), r)
    v3 = cj.parse_reply(reply(["T1133", "T1190"], ["T1059.004"], []), r)
    m = cj.task_majorities([v1, v2, v3])
    assert (m["t01"].majority, m["t01"].agreement) == ("T1190", "2_of_3")
    assert m["t01"].valid_techniques == ["T1133"]
    assert (m["t02"].majority, m["t02"].agreement) == ("T1059.004", "2_of_3")
    assert m["t02"].valid_techniques == ["T1059"]
    # t03: shown primary is T1059.004 and T1059; v2's T1059 is removed, T1005 is left
    assert m["t03"].shown_primary == ["T1059.004", "T1059"]
    assert m["t03"].labels == ["T1005", "T1005", "none"]
    assert (m["t03"].majority, m["t03"].agreement) == ("T1005", "2_of_3")


def test_majority_none_and_split():
    r = resolver()
    v1 = cj.parse_reply(reply(["T1190"], [], []), r)
    v2 = cj.parse_reply(reply(["T1133"], [], []), r)
    v3 = cj.parse_reply(reply(["T1203"], ["T1068"], []), r)
    m = cj.task_majorities([v1, v2, v3])
    assert (m["t01"].majority, m["t01"].agreement) == (None, "split")
    assert (m["t02"].majority, m["t02"].agreement) == ("none", "2_of_3")
    assert m["t03"].agreement == "no_primary_majority"
    # unanimous, and a parse failure abstains
    m = cj.task_majorities([v1, v1, v1])
    assert m["t01"].agreement == "unanimous"
    m = cj.task_majorities([v1, v1, None])
    assert (m["t01"].majority, m["t01"].agreement) == ("T1190", "2_of_3")
    m = cj.task_majorities([v1, None, None])
    assert m["t01"].majority is None


def test_prefix_and_stale_method_ids():
    r = resolver()
    with pytest.raises(ValueError):
        cj.system_prefix(r)  # method text IDs are not all in the small fake catalog
    assert "T1185" in cj.method_ids() and "T1446" not in cj.method_ids()
    text = cj.technique_list_text(r)
    assert text.index("T1059:") < text.index("T1059.004:") < text.index("T1068:")


def test_request_and_item():
    r = resolver()
    req = cj.build_request(item_id="v2p-A-CVE-2025-1", cve_id="CVE-2025-1", excerpt=EXCERPT, prefix="PREFIX", subset="new_kev_ai")
    assert req["messages"][0] == {"role": "system", "content": "PREFIX"}
    assert EXCERPT in req["messages"][1]["content"]
    assert req["prompt_version"] == cj.PROMPT_VERSION
    it = cj.build_item(
        task="t03", cve_id="CVE-2025-1", excerpt=EXCERPT, published="2025-08-01",
        kev_date_added="2025-09-01", subset="new_kev_ai", gold="T1005",
        valid_techniques=[], primary=["T1059.004"], names=r.names, agreement="2_of_3",
        drafting_models=["m1", "m2", "m3"], gate={"subject": "pass", "text": "pass", "gate_version": "x"},
        cutoff_date="2025-07-01", seed=42,
    )
    assert it.id == "v2p-t03_test_CVE-2025-1"
    assert it.parsed_answer() == {"technique": "T1005"}
    assert "Primary impact technique(s): T1059.004 (Name T1059.004)" in it.prompt[1].content
    ex = it.meta.extra
    assert ex["label_source"] == "ai_majority_pending_human" and ex["subset"] == "new_kev_ai"
    assert ex["benchmark_version"] == "v2-provisional" and ex["human_review"] == "pending"
    assert ex["subject"]["cve"] == ["CVE-2025-1"]
    with pytest.raises(ValueError):
        cj.task_prompt("t03", "CVE-2025-1", EXCERPT, r.names, None)


def test_kit_adapters():
    r = resolver()
    req = cj.build_request(item_id="x", cve_id="CVE-2025-1", excerpt=EXCERPT, prefix="P", subset="new_kev_ai")
    parse = cj.kit_parser(r)
    ans, ev = parse(reply(["T1190"], ["T1059"], []), req)
    assert cj.kit_checker(req, ans, ev)
    assert req["source_excerpt"] == EXCERPT
    with pytest.raises(ValueError):
        parse("no json here", req)


def test_prompt_versions():
    # v1 must stay byte-identical to the prompt its votes were cast on
    assert cj.judge_user_message("CVE-1", "d", cj.PROMPT_V1) == "CVE ID: CVE-1\nDescription: d\n\nReply with the JSON object for this CVE."
    assert cj._HEADS[cj.PROMPT_V1].startswith("You are a cyber threat intelligence analyst. You map vulnerabilities")
    v2 = cj.judge_user_message("CVE-1", "a {b} c", cj.PROMPT_V2)
    assert "a {b} c" in v2 and "defensive" in v2 and "JSON" in v2
    req = cj.build_request(item_id="x", cve_id="CVE-1", excerpt="e", prefix="P", subset="s", prompt_version=cj.PROMPT_V1)
    assert req["prompt_version"] == cj.PROMPT_V1 and req["messages"][1]["content"].startswith("CVE ID:")


def test_v3_examples_checked():
    assert cj.PROMPT_V3 in cj.PROMPT_VERSIONS
    cves = [x[0] for x in cj.FEWSHOT]
    assert len(cves) == len(set(cves))

    def item(task, tech, extra=()):
        return {
            "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "CVE ID: X\nDescription: " + EXCERPT}],
            "answer": json.dumps({"technique": tech}),
            "meta": {"extra": {"valid_techniques": list(extra)}},
        }

    ok = {c: {"t01": item("t01", "T1190"), "t02": item("t02", "T1059")} for c in cves}
    spans = {c: (e, p, s) for c, e, p, s in cj.FEWSHOT}
    # the real descriptions hold the spans; a fake description that does not must raise
    with pytest.raises(ValueError):
        cj.examples_text(ok)
    assert all(spans.values())
