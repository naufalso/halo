"""Tests for the rule-based CTID labeller (synthetic NVD records only, no benchmark CVE)."""

from __future__ import annotations

import pytest

from cybercti.data import ctid_rules as R
from cybercti.data.ctid_judge import secondary_after_primary, vote_label
from cybercti.data.ctid_judge_eval import voter_calibration


def nvd_cve(desc, cwes=(), vector=None, version="3.1", source="nvd@nist.gov", cna="cna@example.org", extra_metrics=None):
    metrics = {}
    if vector:
        key = {"3.1": "cvssMetricV31", "3.0": "cvssMetricV30", "4.0": "cvssMetricV40", "2.0": "cvssMetricV2"}[version]
        metrics[key] = [{"source": source, "type": "Primary", "cvssData": {"vectorString": vector}}]
    if extra_metrics:
        metrics.update(extra_metrics)
    return {
        "id": "CVE-2099-0001",
        "published": "2099-01-01T00:00:00",
        "sourceIdentifier": cna,
        "descriptions": [{"lang": "en", "value": desc}],
        "weaknesses": [{"source": source, "type": "Primary", "description": [{"lang": "en", "value": c} for c in cwes]}],
        "metrics": metrics,
    }


def feats(desc, cwes=(), vector="CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", **kw):
    f = R.extract_features(nvd_cve(desc, cwes, vector, **kw))
    assert f is not None
    return f


class FakeResolver:
    """Accepts any well-formed ID except T1562 (revoked, remapped to T1685) and T1446 (mobile)."""

    def resolve(self, raw):
        if raw == "T1562":
            return "T1685", "revoked_remapped"
        if raw == "T1446":
            return None, "not_in_enterprise"
        return raw, "active"


def test_extract_prefers_v31_and_nvd_cwe():
    cve = nvd_cve(
        "A flaw allows remote attackers to execute arbitrary code via a crafted request to the server.",
        ["CWE-78"],
        "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H",
        extra_metrics={"cvssMetricV2": [{"source": "nvd@nist.gov", "type": "Primary", "cvssData": {"vectorString": "AV:L/AC:L/Au:N/C:P/I:P/A:P"}}]},
    )
    cve["weaknesses"].append({"source": "cna@example.org", "type": "Secondary", "description": [{"lang": "en", "value": "CWE-77"}]})
    f = R.extract_features(cve)
    assert (f.av, f.pr, f.ui, f.cvss_version) == ("N", "L", "N", "3.1")
    assert f.cwes == ("CWE-78", "CWE-77") and f.cwe_source == "nvd"


def test_extract_v2_fallback_and_placeholder_cwe():
    cve = nvd_cve("Some product allows local users to gain privileges via a crafted ioctl call.", ["NVD-CWE-Other"])
    cve["metrics"] = {"cvssMetricV2": [{"source": "nvd@nist.gov", "type": "Primary", "userInteractionRequired": False, "cvssData": {"vectorString": "AV:L/AC:L/Au:S/C:C/I:C/A:C"}}]}
    f = R.extract_features(cve)
    assert (f.av, f.pr, f.ui, f.cvss_version) == ("L", "L", "N", "2.0")
    assert f.cwes == () and f.cwe_source == "none"


def test_v4_user_interaction_maps_to_required():
    f = feats("A crafted file opened by a user leads to code execution in the viewer application.", vector="CVSS:4.0/AV:L/AC:L/AT:N/PR:N/UI:P/VC:H/VI:H/VA:H/SC:N/SI:N/SA:N", version="4.0")
    assert (f.av, f.ui, f.cvss_version) == ("L", "R", "4.0")


@pytest.mark.parametrize(
    "desc,cwes,vector,expl,prim",
    [
        ("Stored cross-site scripting in the comment field of the web application allows script injection.", ["CWE-79"], "CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:C/C:L/I:L/A:N", "T1189", "T1059.007"),
        ("Reflected cross-site scripting in the search page of the web application allows script injection.", ["CWE-79"], "CVSS:3.1/AV:N/AC:L/PR:N/UI:R/S:C/C:L/I:L/A:N", "T1204.001", "T1059.007"),
        ("Buffer overflow in the PDF viewer allows remote attackers to execute arbitrary code via a crafted PDF document.", ["CWE-787"], "CVSS:3.1/AV:L/AC:L/PR:N/UI:R/S:U/C:H/I:H/A:H", "T1204.002", "T1105"),
        ("OS command injection in the web management interface allows unauthenticated remote attackers to execute arbitrary commands.", ["CWE-78"], "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", "T1190", "T1059"),
        ("A use after free in a kernel driver allows a local attacker to gain elevated privileges on the host.", ["CWE-416"], "CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H", "T1078", "T1068"),
        ("Unrestricted file upload in the admin panel lets remote attackers place files on the web server.", ["CWE-434"], "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H", "T1190", "T1505.003"),
        ("Path traversal in the download endpoint allows remote attackers to read arbitrary files on the server.", ["CWE-22"], "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N", "T1190", "T1005"),
    ],
)
def test_rules_on_typical_records(desc, cwes, vector, expl, prim):
    out = R.label(feats(desc, cwes, vector))
    assert out["exploitation_technique"].techniques[0] == expl
    assert out["primary_impact"].techniques[0] == prim
    for o in out.values():
        assert o.rule and o.tag in {"method", "kev_train", "fallback"}


def test_every_record_gets_a_rule_and_a_deterministic_answer():
    f = feats("An unspecified vulnerability exists in a product that has some impact on the system as a whole.", [], None)
    a = R.label(f)
    b = R.label(f)
    assert {m: (o.rule, o.techniques) for m, o in a.items()} == {m: (o.rule, o.techniques) for m, o in b.items()}
    assert all(o.rule for o in a.values())


def test_as_answer_shape_and_resolver():
    f = feats("Reflected cross-site scripting in the search page of the web application allows script injection.", ["CWE-79"])
    ans = R.as_answer(R.label(f), FakeResolver())
    assert vote_label(ans, "exploitation_technique") == "T1204.001"
    assert vote_label(ans, "primary_impact") == "T1059.007"
    lab, _ = secondary_after_primary(ans, ans["primary_impact"]["techniques"])
    assert lab == "T1185"
    out = {"exploitation_technique": R.RuleOutput(["T1562"], "X", "method"), "primary_impact": R.RuleOutput([], None, None), "secondary_impact": R.RuleOutput([], "S00_none", "method")}
    ans = R.as_answer(out, FakeResolver())
    assert ans["exploitation_technique"]["techniques"] == ["T1685"]
    assert vote_label(ans, "primary_impact") is None  # abstains
    assert vote_label(ans, "secondary_impact") == "none"
    with pytest.raises(ValueError):
        R.as_answer({"exploitation_technique": R.RuleOutput(["T1446"], "X", "method")}, FakeResolver())


def test_voter_calibration_counts_rule_answers():
    f = feats("OS command injection in the web management interface allows unauthenticated remote attackers to execute arbitrary commands.", ["CWE-78"])
    ans = R.as_answer(R.label(f), FakeResolver())
    gold = {"CVE-2099-0001": {"t01": ["T1190"], "t02": ["T1059.004", "T1059"], "t03": ["T1005"]}}
    cal = voter_calibration({"CVE-2099-0001": ans}, gold)
    assert cal["t01"]["equals_ctid_first"] == 1
    assert cal["t02"]["in_ctid_set"] == 1 and cal["t02"]["equals_ctid_first"] == 0 and cal["t02"]["same_parent"] == 1
    assert cal["t03"]["in_ctid_set"] == 1


def test_all_emitted_ids_are_well_formed():
    import re

    ids = set()
    for fn in (R.exploitation, R.primary, R.secondary):
        src = __import__("inspect").getsource(fn)
        ids |= set(re.findall(r'"(T\d{4}(?:\.\d{3})?)"', src))
    assert ids and all(re.fullmatch(r"T\d{4}(?:\.\d{3})?", t) for t in ids)
    assert "T1562" not in ids  # revoked in ATT&CK 20.1


def test_every_rule_has_a_note():
    import inspect
    import re

    src = "".join(inspect.getsource(fn) for fn in (R.exploitation, R.primary, R.secondary))
    rules = set(re.findall(r'"([EPS]\d\d_[a-z_]+)"', src))
    assert rules and rules <= set(R.RULE_NOTES)
