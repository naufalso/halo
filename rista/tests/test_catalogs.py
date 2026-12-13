"""Unit tests for cybercti.catalogs (ATT&CK, CWE-1000, CAPEC, CVSS v3.1/v4.0)."""

from __future__ import annotations

from pathlib import Path

import pytest

from cybercti.catalogs import (
    DEFAULT_CVSS4_LOOKUP,
    CapecCatalog,
    CatalogBundle,
    CweCatalog,
    cvss_metric_credit,
    load_cvss4_lookup,
    parse_cvss31,
    parse_cvss40,
)

CATALOG_DIR = Path("data/raw/catalogs")


def test_downloaded_catalogs_present_and_loaded() -> None:
    bundle = CatalogBundle.load_default(CATALOG_DIR)
    assert bundle.attack is not None
    assert bundle.cwe is not None
    assert bundle.capec is not None

    attack = bundle.attack
    assert len(attack.tactics) >= 14
    assert len(attack.techniques) > 600
    assert len(attack.mitigations) >= 40
    assert len(attack.groups) > 100
    assert len(attack.group_technique_rels) > 1000

    # Parent/tactic/mitigation lookup on a core technique.
    assert "TA0002" in attack.tactics_for_technique("T1059.001")
    exact_m, parent_m = attack.mitigations_for_technique("T1059.001")
    assert len(exact_m | parent_m) >= 1

    # Alias resolution across formatting and known ATT&CK aliases.
    assert attack.same_group("Cozy Bear", ["APT29"])
    assert attack.same_group("APT-29", ["APT 29"])
    assert attack.same_group("Midnight Blizzard", ["APT29"])
    assert not attack.same_group("APT28", ["APT29"])


def test_cwe1000_distances_real_and_synthetic(tmp_path: Path) -> None:
    cwe_xml = CATALOG_DIR / "cwe" / "cwec_latest.xml"
    cwe = CweCatalog.from_xml(cwe_xml)
    assert len(cwe.known_cwes) > 900
    assert cwe.distance("CWE-79", "CWE-79") == 0
    assert cwe.distance("CWE-79", "CWE-80") == 1
    assert cwe.distance("cwe-80", "CWE-79") == 1

    syn = tmp_path / "cwe.xml"
    syn.write_text(
        "<Weakness_Catalog>"
        "  <Weaknesses>"
        '    <Weakness ID="10"><Related_Weaknesses>'
        '      <Related_Weakness Nature="ChildOf" CWE_ID="20" View_ID="1000"/>'
        "    </Related_Weaknesses></Weakness>"
        '    <Weakness ID="20"><Related_Weaknesses>'
        '      <Related_Weakness Nature="ChildOf" CWE_ID="30" View_ID="1000"/>'
        '      <Related_Weakness Nature="ChildOf" CWE_ID="99" View_ID="1003"/>'
        "    </Related_Weaknesses></Weakness>"
        '    <Weakness ID="30"/>'
        '    <Weakness ID="99"/>'
        "  </Weaknesses>"
        "</Weakness_Catalog>",
        encoding="utf-8",
    )
    syn_cat = CweCatalog.from_xml(syn)
    assert syn_cat.distance("CWE-10", "CWE-20") == 1
    assert syn_cat.distance("CWE-10", "CWE-30") == 2
    assert syn_cat.distance("CWE-20", "CWE-99") is None


def test_capec_parent_child_real_and_synthetic(tmp_path: Path) -> None:
    capec = CapecCatalog.from_xml(CATALOG_DIR / "capec" / "capec_latest.xml")
    assert len(capec.known_capecs) > 500
    assert any(len(neighbors) > 0 for neighbors in capec.adjacency.values())
    # Pick any linked pair and verify symmetry.
    node, neighbors = next((k, v) for k, v in capec.adjacency.items() if v)
    other = next(iter(neighbors))
    assert capec.is_parent_or_child(node, other)
    assert capec.is_parent_or_child(other, node)
    assert not capec.is_parent_or_child(node, node)

    syn = tmp_path / "capec.xml"
    syn.write_text(
        "<Attack_Pattern_Catalog>"
        "  <Attack_Patterns>"
        '    <Attack_Pattern ID="66"><Related_Attack_Patterns>'
        '      <Related_Attack_Pattern Nature="ChildOf" CAPEC_ID="108"/>'
        "    </Related_Attack_Patterns></Attack_Pattern>"
        '    <Attack_Pattern ID="108"/>'
        "  </Attack_Patterns>"
        "</Attack_Pattern_Catalog>",
        encoding="utf-8",
    )
    syn_cap = CapecCatalog.from_xml(syn)
    assert syn_cap.is_parent_or_child("CAPEC-66", "capec-108")
    assert not syn_cap.is_parent_or_child("CAPEC-66", "CAPEC-999")


def test_cvss31_parsing_base_scores_and_metric_credit() -> None:
    leak = parse_cvss31("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N")
    outage = parse_cvss31("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:H")
    crit = parse_cvss31("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H")
    changed = parse_cvss31("CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:C/C:L/I:L/A:N")
    zero = parse_cvss31("CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:N/I:N/A:N")

    assert leak is not None and leak.base_score == 7.5
    assert outage is not None and outage.base_score == 7.5
    assert crit is not None and crit.base_score == 9.8
    assert changed is not None and changed.base_score == 5.4
    assert zero is not None and zero.base_score == 0.0

    # docs/03_rewards.md example: 0.8 * (0.5 + 1/6) + 0.2 * 1.0 = 0.7333...
    credit = cvss_metric_credit(outage, leak)
    assert credit == pytest.approx(2.0 / 3.0)
    assert round(0.8 * credit + 0.2 * 1.0, 2) == 0.73

    # One-step miss on AV (N->A) earns half of AV's 0.1 weight (0.95 total).
    adj = parse_cvss31("CVSS:3.1/AV:A/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N")
    assert adj is not None
    assert cvss_metric_credit(adj, leak) == pytest.approx(0.95)

    for bad in (
        "CVSS:3.0/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
        "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N",
        "CVSS:3.1/AV:X/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
        "CVSS:3.1/AC:L/AV:N/PR:N/UI:N/S:U/C:H/I:N/A:N",
        "not a vector",
    ):
        assert parse_cvss31(bad) is None


def test_cvss40_lookup_matches_downloaded_js_and_scores_known_vectors() -> None:
    downloaded = load_cvss4_lookup(CATALOG_DIR / "cvss4" / "cvss_lookup.js")
    assert downloaded == DEFAULT_CVSS4_LOOKUP

    v_crit = parse_cvss40(
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N",
        lookup=downloaded,
    )
    v_ten = parse_cvss40(
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:H/SI:H/SA:H",
        lookup=downloaded,
    )
    v_zero = parse_cvss40(
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:N/VI:N/VA:N/SC:N/SI:N/SA:N",
        lookup=downloaded,
    )
    v_mid = parse_cvss40(
        "CVSS:4.0/AV:L/AC:H/AT:P/PR:L/UI:P/VC:L/VI:L/VA:N/SC:N/SI:N/SA:N",
        lookup=downloaded,
    )

    assert v_crit is not None and v_crit.base_score == 9.3
    assert v_ten is not None and v_ten.base_score == 10.0
    assert v_zero is not None and v_zero.base_score == 0.0
    assert v_mid is not None and 0.0 < v_mid.base_score < 5.0

    # One-step miss on VC (H->L) out of 6 CIA metrics (0.5 / 6 * 0.5 = 1/24 loss).
    v_vc_low = parse_cvss40(
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:L/VI:H/VA:H/SC:N/SI:N/SA:N",
        lookup=downloaded,
    )
    assert v_vc_low is not None and v_crit is not None
    assert cvss_metric_credit(v_vc_low, v_crit) == pytest.approx(1.0 - (0.5 / 6.0) * 0.5)

    for bad in (
        "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N",
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:N/SI:N",
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:N/UI:N/VC:H/VI:H/VA:H/SC:S/SI:N/SA:N",
    ):
        assert parse_cvss40(bad) is None
