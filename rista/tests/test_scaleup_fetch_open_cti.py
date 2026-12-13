"""Unit tests for the pure helpers of scripts/scaleup_fetch_open_cti.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("scaleup_fetch_open_cti", ROOT / "scripts" / "scaleup_fetch_open_cti.py")
m = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(m)


def test_strip_code_and_poc_removes_fences_and_poc_sections():
    md = (
        "### Impact\nAn attacker can read files.\n\n"
        "### PoC\nRun this:\ncurl http://x/../../etc/passwd\n\n"
        "### Patches\nFixed in 1.2.3.\n\n```python\nimport os\nos.system('id')\n```\nEnd."
    )
    out = m.strip_code_and_poc(md)
    assert "curl" not in out and "os.system" not in out
    assert "Fixed in 1.2.3." in out and "An attacker can read files." in out


def test_strip_code_handles_bold_headings():
    out = m.strip_code_and_poc("Intro text.\n**Proof of Concept**\nstep one\n**Remediation**\nUpgrade.")
    assert "step one" not in out and "Upgrade." in out


def test_drop_sentences_post_tactic():
    text = "Adversaries hide. This maps to Defense Impairment (TA0112). Defenders log it."
    out, n = m.drop_sentences(text, m.POST_TACTIC_RE)
    assert n == 1 and "TA0112" not in out and "Defenders log it." in out


def test_drop_sentences_late_year():
    out, n = m.drop_sentences("Seen in 2023. Updated in 2025. Still active.", m.LATE_YEAR_RE)
    assert n == 1 and "2025" not in out and "2023" in out


def test_chunk_text_bounds():
    text = "\n\n".join(["word " * 300] * 10)
    chunks = m.chunk_text(text, target=3000, max_chars=4000)
    assert len(chunks) > 1
    assert all(len(c) <= 4000 for c in chunks)
    long = "A sentence here. " * 2000
    assert all(len(c) <= m.MAX_CHARS for c in m.chunk_text(long))


def test_cfw_keep_rules():
    good = {"probability": 0.95, "date": "2024-03-01", "url": "https://example.org/a",
            "text": "The ransomware group used CVE-2021-44228 for lateral movement."}
    assert m.cfw_keep(good) == (True, "kept")
    assert m.cfw_keep({**good, "probability": 0.9})[1] == "probability_below_0.92"
    assert m.cfw_keep({**good, "date": "2025-08-01"})[1] == "undated_or_after_cutoff"
    assert m.cfw_keep({**good, "text": "Best camera for ransomware and malware fans."})[1] == "deny_keyword"
    assert m.cfw_keep({**good, "text": "A note about malware only."})[1] == "fewer_than_2_cti_anchors"


def test_cfw_keep_strict_rules():
    base = {"probability": 0.95, "date": "2024-03-01", "url": "https://example.org/a"}
    hard = {**base, "text": "The ransomware crew deployed a backdoor and used lateral movement via RDP."}
    assert m.cfw_keep(hard, strict=True) == (True, "kept")
    soft = {**base, "text": "Phishing is a vulnerability for every SOC and ransomware is bad."}
    assert m.cfw_keep(soft, strict=True)[1] == "strict_fewer_than_2_hard_anchors"
    job = {**base, "text": "Job Title: SOC analyst. Malware, ransomware and incident response skills."}
    assert m.cfw_keep(job, strict=True)[1] == "strict_deny"
    assert m.cfw_keep(job)[0] is True


def test_ossem_field_line_prefers_real_names():
    f = {"standard_name": "TBD", "name": "SubjectUserSid", "type": "SID", "description": "SID of the account."}
    assert m.ossem_field_line(f) == "- SubjectUserSid [SID]: SID of the account."
    g = {"standard_name": "UserSid", "name": "SubjectUserSid", "type": "SID", "description": "x"}
    assert m.ossem_field_line(g) == "- SubjectUserSid (standard name UserSid) [SID]: x"
    assert m.ossem_field_line({"standard_name": "TBD", "name": "TBD"}) == ""


def test_ghsa_text_fields_and_no_code():
    adv = {
        "id": "GHSA-aaaa-bbbb-cccc", "summary": "Path traversal in foo", "aliases": ["CVE-2020-1234"],
        "published": "2020-05-01T00:00:00Z",
        "affected": [{"package": {"ecosystem": "npm", "name": "foo"},
                      "ranges": [{"events": [{"introduced": "0"}, {"fixed": "1.2.3"}]}]}],
        "database_specific": {"cwe_ids": ["CWE-22"], "severity": "HIGH"},
        "details": "Impact text.\n```\nexploit()\n```\n",
    }
    t = m.ghsa_text(adv)
    assert "GHSA-aaaa-bbbb-cccc" in t and "CVE-2020-1234" in t and "CWE-22" in t and "npm/foo" in t
    assert "exploit()" not in t


def test_classify_license():
    assert m.classify_license("Apache License\nVersion 2.0, January 2004") == "apache-2.0"
    assert m.classify_license("Creative Commons Attribution 4.0 International") == "cc-by-4.0"
    assert m.classify_license("CC0 1.0 Universal") == "cc0-1.0"
    assert m.classify_license("Permission is hereby granted, free of charge, to any person") == "mit"
    assert m.classify_license("All rights reserved.") == "unknown"


def test_stable_cap_is_deterministic():
    rows = [{"seed_id": f"k:{i}"} for i in range(100)]
    a = m.stable_cap(rows, 10, "s")
    b = m.stable_cap(list(reversed(rows)), 10, "s")
    assert [r["seed_id"] for r in a] == [r["seed_id"] for r in b] and len(a) == 10
