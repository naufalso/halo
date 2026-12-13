"""Tests for the AI-translated t19 candidates: prompts, draft checks, evidence, decisions."""

from __future__ import annotations

import json

import pytest

from cybercti.data import t19_ai
from cybercti.data.t19_categories import SYSMON_NEW, WINDOWS_B2
from cybercti.tasks import t19


def _rule(detection: str, category: str = "process_creation") -> str:
    return f"title: x\nlogsource:\n  product: windows\n  category: {category}\ndetection:\n{detection}"


def test_check_draft_accepts_a_supported_rule() -> None:
    draft = t19_ai.check_draft(
        _rule(
            "  selection_a:\n    Image|endswith: '\\cmd.exe'\n    CommandLine|contains|all: [a, b]\n"
            "  filter_x:\n  - ParentImage: '*\\explorer.exe'\n  - User|startswith: NT\n"
            "  condition: 1 of selection_* and not filter_x\n"
        )
    )
    assert draft.category == "process_creation"
    assert set(draft.detection) == {"selection_a", "filter_x", "condition"}


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (_rule("  s:\n    TargetObject: a\n  condition: s\n"), "not available"),
        (_rule("  s:\n    CommandLine|windash: a\n  condition: s\n"), "unsupported modifiers"),
        (_rule("  s:\n    CommandLine|contains: 'a*b'\n  condition: s\n"), "wildcard inside"),
        (_rule("  s:\n    Image: 'a[1].exe'\n  condition: s\n"), "character class"),
        (_rule("  s: [abc]\n  condition: s\n"), "keyword lists"),
        (_rule("  s:\n    Image: a\n  condition: s | count() > 5\n"), "condition token"),
        (_rule("  s:\n    Image: null\n  condition: s\n"), "unsupported value"),
        (_rule("  s:\n    Image: a\n  condition: s\n", "network_connection"), "category"),
        (_rule("  s: &a\n    Image: a\n  t: *a\n  condition: s\n"), "aliases"),
        ("not: [valid", "invalid YAML"),
    ],
)
def test_check_draft_rejects(text: str, reason: str) -> None:
    with pytest.raises(t19_ai.DraftRejected, match=reason):
        t19_ai.check_draft(text)


def test_excerpt_holds_nested_macro_definitions_and_prompts_hold_no_events() -> None:
    macros = {
        "outer": t19.Macro(args=(), definition="`inner` x=1"),
        "inner": t19.Macro(args=(), definition="y=2"),
    }
    excerpt = t19_ai.spl_excerpt("n", "d  d", "| tstats `outer` ```a comment```", macros)
    assert "`outer` = `inner` x=1" in excerpt and "`inner` = y=2" in excerpt
    user = t19_ai.draft_messages(excerpt)[1]["content"]
    assert excerpt in user and "attack_events" not in user


def test_parsers() -> None:
    answer, ev = t19_ai.draft_parser(json.dumps({"expressible": False, "reason": "r", "evidence": ["abc"]}), {})
    assert answer["expressible"] is False and ev == [{"kind": "quote", "text": "abc"}]
    with pytest.raises(ValueError):
        t19_ai.draft_parser('{"expressible": true, "rule": ""}', {})
    answer, _ = t19_ai.fidelity_parser('{"faithful": "Yes", "evidence": []}', {})
    assert t19_ai.fidelity_label(answer) == "yes"
    with pytest.raises(ValueError):
        t19_ai.fidelity_parser('{"faithful": "partly"}', {})


def test_fidelity_evidence_needs_one_quote_from_each_side() -> None:
    req = {
        "spl_part": 'SPL:\nProcesses.process="*\\\\Temp\\\\*" BY x',
        "sigma_part": "SIGMA RULE\nCommandLine|contains: '\\Temp\\'",
    }
    spl = {"kind": "quote", "text": 'processes.process="*\\Temp\\*"'}
    sigma = {"kind": "quote", "text": "CommandLine|contains:  '\\\\Temp\\\\'"}
    assert t19_ai.fidelity_evidence_ok(req, {}, [spl, sigma])
    assert not t19_ai.fidelity_evidence_ok(req, {}, [spl])
    assert not t19_ai.fidelity_evidence_ok(req, {}, [sigma, {"kind": "quote", "text": "not in the SPL"}])
    assert not t19_ai.fidelity_evidence_ok(req, {}, [])


def test_short_quote_counts_only_as_a_whole_line() -> None:
    req = {
        "spl_part": 'SPL:\nNOT Processes.process = "*nmap*"\n(\n',
        "sigma_part": "SIGMA RULE\n    CommandLine|contains:\n    - nmap\n    - ' tsx '\n  condition: s",
    }
    spl = {"kind": "quote", "text": 'NOT Processes.process = "*nmap*"'}

    def ok(sigma_quote: str) -> bool:
        return t19_ai.fidelity_evidence_ok(req, {}, [spl, {"kind": "quote", "text": sigma_quote}])

    assert ok("    - nmap")
    assert not ok("- nma")  # not a whole line
    assert not ok("- NMAP")  # a short line must match exactly
    assert not t19_ai.fidelity_evidence_ok(req, {}, [{"kind": "quote", "text": "("}, spl])


def test_human_outcome() -> None:
    def out(decision: str, corrected: str = "", majority: str = "YES", source: str = "ai_majority_pending_human"):
        row = {"item_id": "i", "decision": decision, "corrected_label": corrected, "majority_label": majority}
        return t19_ai.human_outcome(row, source)

    assert out("accept") == "accept"
    assert out("accept", majority="NO") == "reject"
    assert out("correct", "yes", majority="NO") == "accept"
    assert out("correct", "no") == "reject"
    assert out("reject") == "reject"
    assert out("accept", source="source_original") == "accept"
    with pytest.raises(ValueError):
        out("correct", "yes", source="source_original")
    with pytest.raises(ValueError):
        out("accept", majority="")


def test_lookup_block_lists_the_key_column(tmp_path):
    (tmp_path / "names.yml").write_text("match_type:\n- WILDCARD(original_file_name)\ncase_sensitive_match: false\n")
    (tmp_path / "names.csv").write_text('original_file_name,description\ncmd.exe,"a, b"\nbash.exe,shell\n')
    search = "| tstats x WHERE [| inputlookup names | table a ] | lookup local=t names a OUTPUT d"
    block = t19_ai.lookup_block(search, tmp_path)
    assert block.count("Lookup table names") == 1
    assert "\ncmd.exe\nbash.exe" in block and "shell" not in block
    assert t19_ai.lookup_block("| tstats count ``` inputlookup names ```", tmp_path) == ""


def test_new_categories_are_offered_and_checked_only_when_passed():
    rule = ("logsource:\n  product: windows\n  category: image_load\ndetection:\n"
            "  s:\n    ImageLoaded|endswith: '\\x.dll'\n  condition: s\n")
    assert t19_ai.check_draft(rule, SYSMON_NEW).category == "image_load"
    with pytest.raises(t19_ai.DraftRejected):
        t19_ai.check_draft(rule)
    assert "image_load" not in t19_ai.draft_messages("x")[1]["content"]
    assert "image_load (Sysmon EventID 7)" in t19_ai.draft_messages("x", SYSMON_NEW)[1]["content"]


def test_security_and_powershell_log_sources_replace_the_sysmon_ones():
    rule = ("logsource:\n  product: windows\n  service: security\ndetection:\n"
            "  s:\n    NewProcessName|endswith: '\\cmd.exe'\n  condition: s\n")
    assert t19_ai.check_draft(rule, WINDOWS_B2).category == "security_4688"
    for sysmon_rule in (rule.replace("service: security", "category: process_creation"),):
        with pytest.raises(t19_ai.DraftRejected):
            t19_ai.check_draft(sysmon_rule, WINDOWS_B2)
    system, user = (m["content"] for m in t19_ai.draft_messages("x", WINDOWS_B2))
    assert "Sysmon" not in system and "Sysmon" not in user
    assert "logsource product: windows, service: security (EventID 4688)" in user
