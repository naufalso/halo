"""Offline unit tests for scripts/fetch_cisa_advisories.py (no network calls)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fetch_cisa_advisories as fca


def test_normalize_and_sort_advisory_urls() -> None:
    assert fca.normalize_advisory_url(
        "https://www.cisa.gov/news-events/cybersecurity-advisories/AA23-136A/"
    ) == (
        "AA23-136A",
        "https://www.cisa.gov/news-events/cybersecurity-advisories/aa23-136a",
    )
    assert fca.normalize_advisory_url(
        "http://cisa.gov/news-events/cybersecurity-advisories/aa24-312b?utm_source=x"
    ) == (
        "AA24-312B",
        "https://www.cisa.gov/news-events/cybersecurity-advisories/aa24-312b",
    )
    assert (
        fca.normalize_advisory_url(
            "https://www.cisa.gov/news-events/ics-advisories/icsa-24-001-01"
        )
        is None
    )
    assert (
        fca.normalize_advisory_url(
            "https://www.cisa.gov/news-events/cybersecurity-advisories"
        )
        is None
    )

    ids = ["AA24-010A", "AA19-331A", "AA23-136A"]
    assert sorted(ids, key=fca.advisory_sort_key) == [
        "AA19-331A",
        "AA23-136A",
        "AA24-010A",
    ]


def test_extract_links_from_map_response_handles_strings_and_dicts() -> None:
    resp_str = {"links": ["https://a", "https://b"]}
    resp_dict = {"links": [{"url": "https://a"}, {"url": "https://c"}]}
    assert fca.extract_links_from_map_response(resp_str) == ["https://a", "https://b"]
    assert fca.extract_links_from_map_response(resp_dict) == ["https://a", "https://c"]


def test_parse_title_and_dates() -> None:
    md = (
        "# [#StopRansomware: BianLian Ransomware Group](https://example.com)\n\n"
        "Release Date\n\n"
        "May 16, 2023\n\n"
        "Last Revised\n\n"
        "November 20, 2024\n"
    )
    assert fca.parse_title(md) == "#StopRansomware: BianLian Ransomware Group"
    assert fca.parse_dates(md) == ("2023-05-16", "2024-11-20")

    md_escaped = (
        "# \\#StopRansomware: Interlock\n\n"
        "Last Revised\n\n"
        "February 23, 2022\n\n"
        "### Revisions\n\n"
        "February 23, 2022: Initial Version\n"
    )
    assert fca.parse_title(md_escaped) == "#StopRansomware: Interlock"
    assert fca.parse_dates(md_escaped) == ("2022-02-23", "2022-02-23")

    md_iso = "Release Date: 2024-02-07\nOriginal release date: January 5, 2024\n"
    assert fca.parse_title(md_iso, metadata_title="Advisory Title | CISA") == (
        "Advisory Title"
    )
    assert fca.parse_dates(md_iso) == ("2024-02-07", None)


def test_coauthoring_agencies_and_license_classification() -> None:
    us_only_md = (
        "# Joint Advisory\n\n"
        "CISA and the Federal Bureau of Investigation (FBI) released this advisory.\n\n"
        "## Affected Products\n\n"
        "Microsoft Windows and Cisco IOS XE are affected.\n"
    )
    agencies_us, cats_us = fca.parse_co_authoring_agencies(us_only_md)
    assert agencies_us == ["CISA", "FBI"]
    note_us, _ = fca.classify_license(us_only_md, agencies_us, cats_us)
    assert note_us == "us_gov"

    joint_intl_md = (
        "# #StopRansomware: BianLian Data Extortion Group\n\n"
        "This Joint Cybersecurity Advisory was co-authored by CISA, FBI, and "
        "the Australian Signals Directorate's Australian Cyber Security Centre (ASD's ACSC).\n"
    )
    agencies_intl, cats_intl = fca.parse_co_authoring_agencies(joint_intl_md)
    assert agencies_intl == ["CISA", "ASD-ACSC", "FBI"]
    note_intl, _ = fca.classify_license(joint_intl_md, agencies_intl, cats_intl)
    assert note_intl == "joint_review_needed"

    third_party_md = (
        "# Advisory\n\n"
        "Co-authored by CISA and MS-ISAC.\n"
        "Figure 1 copyright Example Vendor Corp. All rights reserved.\n"
    )
    agencies_tp, cats_tp = fca.parse_co_authoring_agencies(third_party_md)
    note_tp, _ = fca.classify_license(third_party_md, agencies_tp, cats_tp)
    assert note_tp == "third_party"


def test_parse_attack_table_variants() -> None:
    md = (
        "## MITRE ATT&CK Techniques\n\n"
        "| Tactic | Technique | ID | Use |\n"
        "| --- | --- | --- | --- |\n"
        "| Initial Access | Valid Accounts | [T1078](https://attack.mitre.org/techniques/T1078/) | Used stolen VPN credentials. |\n"
        "| Execution | PowerShell | T1059.001 | Ran encoded scripts.<br>Downloaded payloads. |\n\n"
        "### Persistence\n\n"
        "| Technique Title | ID | Use |\n"
        "| --- | --- | --- |\n"
        "| Create Account | T1136 | Created local admin accounts. |\n\n"
        "| Technique | ID | Use |\n"
        "| --- | --- | --- |\n"
        "| **Impact** | | |\n"
        "| Data Encrypted for Impact | T1486, T1490 | Encrypted servers and deleted backups. |\n"
    )
    rows = fca.parse_attack_table(md)
    assert rows == [
        {
            "technique_id": "T1078",
            "tactic": "Initial Access",
            "use": "Used stolen VPN credentials.",
        },
        {
            "technique_id": "T1059.001",
            "tactic": "Execution",
            "use": "Ran encoded scripts.; Downloaded payloads.",
        },
        {
            "technique_id": "T1136",
            "tactic": "Persistence",
            "use": "Created local admin accounts.",
        },
        {
            "technique_id": "T1486",
            "tactic": "Impact",
            "use": "Encrypted servers and deleted backups.",
        },
        {
            "technique_id": "T1490",
            "tactic": "Impact",
            "use": "Encrypted servers and deleted backups.",
        },
    ]

    no_table_md = "# Advisory\n\nNo ATT&CK table here.\n"
    assert fca.parse_attack_table(no_table_md) == []


def test_parse_attack_table_cisa_caption_and_rowspan_formats() -> None:
    md = (
        "### Impact\n\n"
        "Prose before ATT&CK section mentioning TA0001 and TA0005.\n\n"
        "## **MITRE ATT&CK Tactics and Techniques**\n\n"
        "| Technique Title | ID | Use |\n"
        "| --- | --- | --- |\n"
        "| **Technique Title** Drive-By Compromise | **ID** [T1189(link is external)](https://attack.mitre.org) | **Use**<br>Compromised website. |\n\n"
        "Table 5. Initial Access\n\n"
        "| Technique Title | ID | Use |\n"
        "| --- | --- | --- |\n"
        "| **Technique Title** Indicator Removal: File Deletion | **ID** [T1070.004(link is external)](https://attack.mitre.org) | **Use** Deleted binary. |\n\n"
        "Table 9. Defense Escalation\n\n"
        "|     |     |     |\n"
        "| --- | --- | --- |\n"
        "| Tactic | Technique | Procedure |\n"
        "| Persistence | T1542.001 | Pre-OS Boot<br>Deployed in firmware |\n"
        "| T1037.004 | RC Scripts<br>Executed on startup |\n"
    )
    rows = fca.parse_attack_table(md)
    assert rows == [
        {
            "technique_id": "T1189",
            "tactic": "Initial Access",
            "use": "Compromised website.",
        },
        {
            "technique_id": "T1070.004",
            "tactic": "Defense Evasion",
            "use": "Deleted binary.",
        },
        {
            "technique_id": "T1542.001",
            "tactic": "Persistence",
            "use": "Pre-OS Boot; Deployed in firmware",
        },
        {
            "technique_id": "T1037.004",
            "tactic": "Persistence",
            "use": "RC Scripts; Executed on startup",
        },
    ]


def test_tactic_ids_and_footer_not_extracted_as_groups() -> None:
    md = (
        "# Advisory\n\n"
        "Actors used initial access [TA0001] and TA505 tools with Ghost variant ransomware.\n"
        "Sandworm communicated via Proton Mail on this web page.\n\n"
        "## Related Advisories\n\n"
        "### #StopRansomware: BlackCat\n"
        "APT28 was also seen in another advisory.\n"
    )
    groups, malware = fca.parse_groups_and_malware(md, "# Advisory")
    assert groups == ["Sandworm Team", "TA505"]
    assert malware == ["Ghost"]


def test_csa_acronym_tlp_white_and_uk_crown_copyright() -> None:
    md_csa_us = (
        "# Advisory\n\n"
        "This advisory, originally published March 2, 2023, was updated.\n"
        "In this CSA, CISA and FBI warn defenders.\n"
        "Subject to standard copyright rules, TLP:WHITE information may be distributed.\n"
    )
    assert fca.parse_dates(md_csa_us) == ("2023-03-02", None)
    agencies, cats = fca.parse_co_authoring_agencies(md_csa_us)
    assert agencies == ["CISA", "FBI"]
    assert fca.classify_license(md_csa_us, agencies, cats)[0] == "us_gov"

    md_crown = (
        "# Joint Advisory\n\n"
        "Co-authored by CISA and the United Kingdom's (UK) National Cyber Security Centre (NCSC-UK).\n"
        "All material is UK Crown Copyright.\n"
    )
    agencies_uk, cats_uk = fca.parse_co_authoring_agencies(md_crown)
    assert agencies_uk == ["CISA", "NCSC-UK"]
    assert fca.classify_license(md_crown, agencies_uk, cats_uk) == (
        "joint_review_needed",
        "uk_crown_copyright",
    )


def test_parse_attack_table_two_col_tactic_rowspan() -> None:
    md = (
        "| Tactic | Technique |\n"
        "| --- | --- |\n"
        "| **Tactic** Resource Development [TA0042] | **Technique** Obtain Capabilities: Malware [T1588.001] |\n"
        "| **Tactic** Obtain Capabilities: Tool [T1588.002] | **Technique** |\n"
    )
    rows = fca.parse_attack_table(md)
    assert rows == [
        {
            "technique_id": "T1588.001",
            "tactic": "Resource Development (TA0042)",
            "use": "Obtain Capabilities: Malware [T1588.001]",
        },
        {
            "technique_id": "T1588.002",
            "tactic": "Resource Development (TA0042)",
            "use": "Obtain Capabilities: Tool [T1588.002]",
        },
    ]


def test_parse_groups_and_malware_with_stix_catalog(tmp_path: Path) -> None:
    bundle = {
        "type": "bundle",
        "objects": [
            {
                "type": "intrusion-set",
                "name": "APT29",
                "aliases": ["APT29", "Cozy Bear", "Midnight Blizzard"],
            },
            {
                "type": "malware",
                "name": "SUNBURST",
                "aliases": ["SUNBURST", "Solorigate"],
            },
            {
                "type": "malware",
                "name": "Play",
                "aliases": ["Play"],
            },
            {
                "type": "tool",
                "name": "Mimikatz",
            },
        ],
    }
    cat_path = tmp_path / "enterprise-attack.json"
    cat_path.write_text(json.dumps(bundle), encoding="utf-8")

    group_lookup, malware_lookup = fca.load_attack_entities(cat_path)
    assert "Play" not in malware_lookup
    assert "Mimikatz" not in malware_lookup

    md = (
        "# #StopRansomware: Play Ransomware\n\n"
        "Play a role in defending networks. Cozy Bear deployed Solorigate and Volt Typhoon.\n"
    )
    groups, malware = fca.parse_groups_and_malware(
        md,
        "#StopRansomware: Play Ransomware",
        group_lookup=group_lookup,
        malware_lookup=malware_lookup,
    )
    assert "APT29" in groups
    assert "Volt Typhoon" in groups
    assert "SUNBURST" in malware
    assert "Play" in malware


def test_credit_tracker_persists_and_enforces_caps(tmp_path: Path) -> None:
    log_path = tmp_path / "credits_log.jsonl"
    tracker = fca.CreditTracker(log_path, firecrawl_cap=5, tavily_cap=3)
    tracker.check_budget("firecrawl", 3)
    tracker.record("firecrawl", "/v2/scrape", 3, 200, note="test1")
    tracker.record("tavily", "/extract", 2, 200, url_count=10, note="test2")

    reloaded = fca.CreditTracker(log_path, firecrawl_cap=5, tavily_cap=3)
    assert reloaded.used("firecrawl") == 3
    assert reloaded.remaining("firecrawl") == 2
    assert reloaded.used("tavily") == 2
    assert reloaded.remaining("tavily") == 1

    with pytest.raises(fca.BudgetExceededError):
        reloaded.check_budget("firecrawl", 3)
    with pytest.raises(fca.BudgetExceededError):
        reloaded.check_budget("tavily", 2)


def test_parse_advisory_markdown_deterministic() -> None:
    md = (
        "# Sample Advisory\n\n"
        "Release Date: January 10, 2025\n\n"
        "CISA and NSA observed APT40 using T1059.\n\n"
        "| Tactic | Technique | ID | Use |\n"
        "| --- | --- | --- | --- |\n"
        "| Execution | Command and Scripting Interpreter | T1059 | Executed commands. |\n"
    )
    row1 = fca.parse_advisory_markdown(
        "AA25-010A",
        "https://www.cisa.gov/news-events/cybersecurity-advisories/aa25-010a",
        md,
        scraper="firecrawl",
        scraped_utc="2026-12-05T00:00:00+00:00",
    )
    row2 = fca.parse_advisory_markdown(
        "AA25-010A",
        "https://www.cisa.gov/news-events/cybersecurity-advisories/aa25-010a",
        md,
        scraper="firecrawl",
        scraped_utc="2026-12-05T00:00:00+00:00",
    )
    assert row1 == row2
    assert row1["id"] == "AA25-010A"
    assert row1["release_date"] == "2025-01-10"
    assert row1["co_authoring_agencies"] == ["CISA", "NSA"]
    assert row1["named_groups"] == ["APT40"]
    assert row1["license_note"] == "us_gov"
    assert row1["attack_table"] == [
        {
            "technique_id": "T1059",
            "tactic": "Execution",
            "use": "Executed commands.",
        }
    ]


def test_authorship_found_anywhere_and_in_lists() -> None:
    filler = (
        "Background text about the threat.\n" * 150
    )  # pushes authorship past the header window
    md_listed = (
        "# Advisory\n\n"
        + filler
        + "This CSA is being released by the following authoring and "
        "co-sealing agencies:\n\n"
        "- Cybersecurity and Infrastructure Security Agency (CISA)\n"
        "- New Zealand National Cyber Security Centre (NCSC-NZ)\n"
    )
    agencies, cats = fca.parse_co_authoring_agencies(md_listed)
    assert "NCSC-NZ" in agencies
    assert fca.classify_license(md_listed, agencies, cats)[0] == "joint_review_needed"

    md_nations = (
        "# Report\n\nThis report is a collaborative research effort by the cyber security "
        "authorities of five nations: Australia, Canada, New Zealand, the United Kingdom, "
        "and the United States.\n"
    )
    agencies, cats = fca.parse_co_authoring_agencies(md_nations)
    assert fca.classify_license(md_nations, agencies, cats)[0] == "joint_review_needed"

    md_contrib = "# Alert\n\nCISA and FBI wrote this.\n\nSAP and Onapsis contributed to this Alert.\n"
    agencies, cats = fca.parse_co_authoring_agencies(md_contrib)
    assert fca.classify_license(md_contrib, agencies, cats)[0] == "third_party"


def test_country_mentions_outside_authorship_stay_us_gov() -> None:
    md = (
        "# Advisory\n\n"
        "This joint advisory is the result of analytic efforts among the FBI, CISA and "
        "Treasury to highlight the threat posed by North Korea, formally known as the "
        "Democratic People's Republic of Korea.\n\n"
        "- Apply the practices found in the joint Cybersecurity Advisory AA20-245A, developed "
        "by CISA and the cybersecurity authorities of Australia, Canada, New Zealand, and the "
        "United Kingdom.\n"
        "This joint advisory covers victims in Israel and Ukraine.\n"
    )
    agencies, cats = fca.parse_co_authoring_agencies(md)
    assert fca.classify_license(md, agencies, cats)[0] == "us_gov"


def test_acknowledged_contributors_and_third_party_signatures() -> None:
    md = "# Alert\n\nCISA and FBI wrote this.\n\nCISA would like to thank Ivanti for their contributions to this Alert.\n"
    agencies, cats = fca.parse_co_authoring_agencies(md)
    assert fca.classify_license(md, agencies, cats)[0] == "third_party"
    md = "# Alert\n\nCISA, FBI, and NSA acknowledge Mandiant for its contributions to this CSA.\n"
    agencies, cats = fca.parse_co_authoring_agencies(md)
    assert fca.classify_license(md, agencies, cats)[0] == "third_party"
    yara = '# Alert\n\nCISA and FBI wrote this.\n\n```\nrule x {\n meta:\n  author = "threatintel@volexity.com"\n}\n```\n'
    agencies, cats = fca.parse_co_authoring_agencies(yara)
    assert fca.classify_license(yara, agencies, cats)[0] == "third_party"
    own = yara.replace("threatintel@volexity.com", "CISA Code & Media Analysis")
    agencies, cats = fca.parse_co_authoring_agencies(own)
    assert fca.classify_license(own, agencies, cats)[0] == "us_gov"


@pytest.mark.parametrize(
    "line",
    [
        "The following third-party YARA rule detects the Godzilla web shell.",
        "The following Snort rules were provided in FireEye's blog post.",
        "These URIs come from detection content provided by https://github.com/x/sigma.",
        "CISA worked with researchers from Onapsis Inc. to develop the following Snort signature.",
        "Volexity has provided the following YARA signatures.",
        "The rule below was sourced from a [blog post by Example.",
        "CISA thanks Example Corp for its contributions to this advisory.",
        "FBI acknowledges Example for their contributions.",
    ],
)
def test_third_party_content_lines(line: str) -> None:
    md = f"# Alert\n\nCISA and FBI wrote this.\n\n{line}\n"
    agencies, cats = fca.parse_co_authoring_agencies(md)
    assert fca.classify_license(md, agencies, cats)[0] == "third_party", line


@pytest.mark.parametrize(
    "author", ["CISA Code & Media Analysis", "HHS HC3", "DOE CESER"]
)
def test_us_signature_authors_stay_us_gov(author: str) -> None:
    md = f'# Alert\n\nCISA wrote this.\n\n```\nrule x {{\n meta:\n  author = "{author}"\n}}\n```\n'
    agencies, cats = fca.parse_co_authoring_agencies(md)
    assert fca.classify_license(md, agencies, cats)[0] == "us_gov"


@pytest.mark.parametrize(
    "line",
    [
        "[20] Based on technical information shared by Mandiant.",
        "Based on incident reports and trusted third-party reporting, CISA and FBI act.",
        "According to Microsoft, “an attacker could exploit the vulnerability.”",
    ],
)
def test_third_party_information_is_not_us_gov(line: str) -> None:
    md = f"# Alert\n\nCISA and FBI wrote this.\n\n{line}\n"
    agencies, cats = fca.parse_co_authoring_agencies(md)
    assert fca.classify_license(md, agencies, cats)[0] == "third_party", line


def test_us_agency_quotes_stay_us_gov() -> None:
    md = '# Alert\n\nCISA wrote this.\n\nAccording to CISA, "patch now."\n'
    agencies, cats = fca.parse_co_authoring_agencies(md)
    assert fca.classify_license(md, agencies, cats)[0] == "us_gov"
