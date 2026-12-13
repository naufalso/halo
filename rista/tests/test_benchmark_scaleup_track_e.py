"""Tests for the Track E t07 hunting-query builder (no network, no paid calls)."""

from __future__ import annotations

import json

import pytest

from cybercti.benchlabel.majority import majorities
from cybercti.benchlabel.votes import EvidenceChecker
from cybercti.catalogs.attack import AttackCatalog
from cybercti.data import t07_hunting as th
from cybercti.schema import Item

AZURE_YAML = """
id: 11111111-2222-3333-4444-555555555555
name: Rare process on host
description: |
  'Finds rare processes.'
query: |
  DeviceProcessEvents
  | where FileName =~ "rundll32.exe"
relevantTechniques:
  - T1218.011
"""

HEADER_KQL = """// Title:       LSASS dump via comsvcs
// Rationale:   rundll32 dumps LSASS memory with the MiniDump export,
//              signal is the client: the command line.
// MITRE ATT&CK:  T1003.001 - OS Credential Dumping: LSASS Memory
//                T1218.011 - Rundll32
// Ref:         https://example.org/report
// MITRE ATT&CK T1218.011 - Rundll32
// ----------------------------------------------------------------
DeviceProcessEvents
// Technique : T1003.001 - LSASS Memory
| where ProcessCommandLine has "comsvcs.dll" // keeps this comment
| extend Url = "https://example.org/x"
"""

MARKDOWN = """# Suspicious Explorer Child

## Query Information

#### MITRE ATT&CK Technique(s)

| Technique ID | Title |
| --- | --- |
| T1059.001 | Command and Scripting Interpreter: PowerShell |

#### Description
Explorer starts a shell.

#### Risk
Bad.

## Defender XDR
```KQL
DeviceProcessEvents
| where InitiatingProcessFileName =~ "explorer.exe"
```
"""


@pytest.fixture(scope="module")
def attack() -> AttackCatalog:
    objects = []
    for tid, name in (("T1003", "OS Credential Dumping"), ("T1003.001", "LSASS Memory"),
                      ("T1218", "System Binary Proxy Execution"), ("T1218.011", "Rundll32"),
                      ("T1059", "Command and Scripting Interpreter"), ("T1059.001", "PowerShell")):
        objects.append({
            "type": "attack-pattern", "id": f"attack-pattern--{tid}", "name": name,
            "external_references": [{"source_name": "mitre-attack", "external_id": tid}],
            "x_mitre_is_subtechnique": "." in tid,
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": "execution"}],
        })
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "attack.json"
        p.write_text(json.dumps({"type": "bundle", "objects": objects}))
        return AttackCatalog.from_stix_file(p)


def build(ex: th.Extracted, attack, source="a2awais", path="KQL/x T1003.001.kql") -> Item:
    techniques, remapped, reason = th.resolve_tags(ex.raw_tags, attack, {})
    assert reason is None
    return th.build_item(
        ex, source=source, source_id=path, rel_path=path, date="2025-08-01", license_id="MIT",
        techniques=techniques, remapped=remapped, attack=attack, inactive_names={},
        known_ids=frozenset(attack.techniques),
    )


def test_header_file_drops_tag_metadata(attack):
    ex = th.extract_header_file(HEADER_KQL, "KQL/x.kql")
    assert ex.name == "LSASS dump via comsvcs"
    assert "signal is the client" in ex.description
    assert "example.org/report" not in ex.description
    assert ex.raw_tags == ("T1003.001", "T1218.011")
    item = build(ex, attack)
    prompt = item.prompt[-1].content
    assert "Technique" not in prompt and "MITRE" not in prompt and "LSASS Memory" not in prompt
    assert "T1003" not in prompt
    assert "keeps this comment" in prompt and "https://example.org/x" in prompt
    assert json.loads(item.answer) == {"technique": "T1003.001"}
    assert "t1003" not in item.id.lower()


def test_markdown_drops_attack_table(attack):
    ex = th.extract_markdown(MARKDOWN, "Defender/Explorer.md")
    assert ex.name == "Suspicious Explorer Child"
    assert ex.description == "Explorer starts a shell."
    assert ex.raw_tags == ("T1059.001",)
    assert ex.query.startswith("DeviceProcessEvents")
    prompt = build(ex, attack, "Bert-JanP", "Defender/Explorer.md").prompt[-1].content
    assert "T1059" not in prompt and "PowerShell" not in prompt


def test_azure_item_matches_t07_format(attack):
    ex = th.extract_azure(AZURE_YAML)
    item = build(ex, attack, th.AZURE_SOURCE, "Hunting Queries/Microsoft 365 Defender/Execution/r.yaml")
    assert item.id == "v2p-t07_test_11111111-2222-3333-4444-555555555555"
    assert item.prompt[0].content == th.SYSTEM_PROMPT
    assert item.prompt[1].content.startswith('Output JSON format: {"technique": "Txxxx.xxx"}\n\nRule name: ')
    assert item.meta.extra["subset"] == th.SUBSET_AZURE
    assert th.stratum(item) == "azure:Microsoft 365 Defender"
    assert ex.rule_id in item.meta.extra["subject"]["strings"]
    assert "Rare process on host" in item.meta.extra["subject"]["strings"]


def test_request_parse_and_majority(attack):
    item = build(th.extract_header_file(HEADER_KQL, "KQL/x.kql"), attack)
    req = th.voter_request(item, attack)
    user = req["messages"][1]["content"]
    assert "1. T1003.001 OS Credential Dumping: LSASS Memory" in user and "Output JSON format" not in user
    reply = json.dumps({
        "verdicts": {"T1003.001": "Yes", "T1218.011": False}, "technique": "t1003.001",
        "evidence": [{"kind": "quote", "text": '| where ProcessCommandLine has "comsvcs.dll"'}],
    })
    answer, evidence = th.parse_vote(reply, req)
    assert answer["supported"] == "yes" and answer["verdicts"]["T1218.011"] == "no"
    assert EvidenceChecker(source_field="query_text")(req, answer, evidence)
    with pytest.raises(ValueError):
        th.parse_vote(json.dumps({"verdicts": {"T1003.001": "maybe"}, "technique": "T1003"}), req)
    assert th.match_level("T1003.001", req["tags"], attack, {}) == "primary"
    assert th.match_level("T1218.011", req["tags"], attack, {}) == "other_tag"
    assert th.match_level("T1003", req["tags"], attack, {}) == "same_parent"
    assert th.match_level("T1059", req["tags"], attack, {}) == "different"

    votes = [{"item_id": item.id, "task": "t07", "voter": v, "parse_ok": True, "model_id": v,
              "answer": {"supported": s}} for v, s in (("V1", "yes"), ("V2", "no"), ("V3", "yes"))]
    maj = majorities(votes, lambda a: a["supported"])[0]
    assert th.verdict_of(maj) == "yes" and th.route_of(maj) == "quick_accept"
    refused = [*votes[:2], {**votes[2], "voter": "V3", "refused": "content_policy", "parse_ok": False}]
    assert th.route_of(majorities(refused, lambda a: a["supported"])[0]) == "full_review"

    row = th.review_row(item, maj, votes, True, attack)
    assert "T1003" not in row["question"] + row["source_excerpt"]
    assert row["majority_label"] == "T1003.001"
    assert "T1003.001" in th.review_row(item, maj, votes, False, attack)["question"]


def test_decisions_and_apply(attack):
    base = build(th.extract_header_file(HEADER_KQL, "KQL/x.kql"), attack)
    items = [base.model_copy(update={"id": f"v2p-{i}"}, deep=True) for i in range(5)]
    rows = [{"item_id": i.id, "valid_techniques": i.meta.extra["valid_techniques"]} for i in items]
    decisions = th.track_decisions([
        {"item_id": "v2p-0", "decision": "correct", "corrected_label": "t1218.011", "anchor": True},
        {"item_id": "v2p-1", "decision": "correct", "corrected_label": "T1059", "anchor": False},
        {"item_id": "v2p-3", "decision": "reject", "anchor": False},
        {"item_id": "v2p-4", "decision": "accept", "anchor": False},
    ], rows, attack, {})
    # a blind label that is another accepted tag is an accept
    assert decisions[0]["decision"] == "accept" and decisions[0]["anchor_match"] is False
    out = {i.id: i for i in th.apply_decisions(items[:2], items[2:], decisions)}
    assert sorted(out) == ["v2p-0", "v2p-1", "v2p-4"]  # undecided held (2) and rejected (3) are out
    assert out["v2p-1"].meta.extra["valid_techniques"] == ["T1059"]
    assert json.loads(out["v2p-1"].answer) == {"technique": "T1059"}
    assert out["v2p-0"].meta.extra["valid_techniques"] == ["T1003.001", "T1218.011"]
    assert items[1].meta.extra["valid_techniques"] == ["T1003.001", "T1218.011"]


def test_twin_index_and_draw():
    index = th.TwinIndex()
    q = "DeviceProcessEvents | where FileName == 'a' | project Timestamp, DeviceName, AccountName"
    index.add("old", q)
    assert index.best(q + " // comment") == (1.0, "old")
    assert index.best("SigninLogs | take 5")[0] == 0.0
    rows = [(f"a{i}", "x") for i in range(90)] + [(f"b{i}", "y") for i in range(10)]
    drawn = th.stratified_draw(rows, 50, 1)
    assert len(drawn) == 50 and sum(i.startswith("b") for i in drawn) == 5
    assert drawn == th.stratified_draw(rows, 50, 1)
