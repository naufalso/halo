import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import scaleup_knowledge_set as ks
from scaleup_sft1_common import _load

ms = _load("midtrain_seeds", "stage4_midtrain_seeds.py")
OLD = "2020-01-01T00:00:00.000Z"


def ext(i):
    return [{"source_name": "mitre-attack", "external_id": i}]


def tech(i, name, stix, tactic="execution", created=OLD, **kw):
    return {"type": "attack-pattern", "id": stix, "name": name, "created": created, "external_references": ext(i),
            "kill_chain_phases": [{"kill_chain_name": "mitre-attack", "phase_name": tactic}], **kw}


def rel(src, tgt, rt, created=OLD, **kw):
    return {"type": "relationship", "id": f"relationship--{src}-{tgt}", "source_ref": src, "target_ref": tgt,
            "relationship_type": rt, "created": created, **kw}


def bundle(extra=()):
    objs = [
        {"type": "x-mitre-tactic", "id": "x-mitre-tactic--1", "name": "Execution", "x_mitre_shortname": "execution",
         "created": OLD, "external_references": ext("TA0002")},
        tech("T1059", "Command and Scripting Interpreter", "attack-pattern--a"),
        tech("T1059.001", "PowerShell", "attack-pattern--b"),
        tech("T1099", "Old Thing", "attack-pattern--c", revoked=True),
        tech("T1098", "Gone", "attack-pattern--d", x_mitre_deprecated=True),
        {"type": "course-of-action", "id": "course-of-action--m1", "name": "Disable or Remove Feature or Program",
         "created": OLD, "external_references": ext("M1042")},
        {"type": "course-of-action", "id": "course-of-action--m2", "name": "Execution Prevention",
         "created": OLD, "external_references": ext("M1038")},
        rel("attack-pattern--b", "attack-pattern--a", "subtechnique-of"),
        rel("course-of-action--m1", "attack-pattern--a", "mitigates"),
        rel("course-of-action--m2", "attack-pattern--a", "mitigates"),
        rel("course-of-action--m2", "attack-pattern--b", "mitigates"),
        rel("course-of-action--m1", "attack-pattern--c", "mitigates"),
        rel("course-of-action--m1", "attack-pattern--b", "mitigates", revoked=True),
        *extra,
    ]
    return {"type": "bundle", "objects": objs}


def write_bundle(tmp_path, b):
    p = tmp_path / "attack.json"
    p.write_text(json.dumps(b))
    return p


def facts_of(tmp_path):
    p = write_bundle(tmp_path, bundle())
    objs = json.loads(p.read_text())["objects"]
    return ks.attack_facts(objs, p, "2025-07-01", ms)


def test_attack_facts_tables(tmp_path):
    facts, names, _stats = facts_of(tmp_path)
    got = {(f["relation"], f["sid"]): [i for i, _ in f["items"]] for f in facts}
    assert got[("technique_mitigations", "T1059")] == ["M1038", "M1042"]
    assert got[("technique_mitigations", "T1059.001")] == ["M1038"]  # revoked relation left out
    assert got[("mitigation_techniques", "M1042")] == ["T1059"]  # revoked technique left out
    assert got[("mitigation_techniques", "M1038")] == ["T1059", "T1059.001"]
    assert got[("technique_tactics", "T1059.001")] == ["TA0002"]
    assert got[("tactic_techniques", "TA0002")] == ["T1059", "T1059.001"]
    assert got[("technique_subtechniques", "T1059")] == ["T1059.001"]
    assert got[("subtechnique_parent", "T1059.001")] == ["T1059"]
    assert "T1099" not in names and "T1098" not in names
    assert names["T1059.001"] == "Command and Scripting Interpreter: PowerShell"


def test_post_cutoff_bundle_refused(tmp_path):
    late = tech("T1685", "New Thing", "attack-pattern--z", created="2025-10-28T00:00:00.000Z")
    p = write_bundle(tmp_path, bundle([late]))
    with pytest.raises(SystemExit):
        ks.attack_facts(json.loads(p.read_text())["objects"], p, "2025-07-01", ms)


def test_id_guard():
    allowed = {"T1059", "M1038", "TA0002"}
    assert ks.id_guard("T1059 and M1038 in TA0002", allowed, {"T1685"}, set(), set()) == []
    assert ks.id_guard("T1059 and T1685", allowed, {"T1685"}, set(), set()) == ["T1685"]
    assert ks.id_guard("TA0112 here", allowed, set(), set(), set()) == ["TA0112"]
    assert ks.id_guard("CWE-79 and CAPEC-63", allowed, set(), {"CWE-79"}, set()) == ["CAPEC-63"]


def test_rows_forms_schema_and_determinism(tmp_path):
    facts, _, _ = facts_of(tmp_path)
    f = next(x for x in facts if x["relation"] == "technique_mitigations" and x["sid"] == "T1059")
    for per in (3, 4, 5):
        a = ks.fact_rows(f, 42, "a", per)
        assert len(a) == per
        assert {r["form"] for r in a} == set(ks.FORMS)
        assert all(ks.check_row(r) is None for r in a)
        assert a == ks.fact_rows(f, 42, "a", per)
        for r in a:  # every phrasing gives the whole list
            assert "M1038" in r["messages"][1]["content"] and "M1042" in r["messages"][1]["content"]
    a, b = ks.fact_rows(f, 42, "a", 4), ks.fact_rows(f, 42, "b", 4)
    assert len({r["id"] for r in a + b}) == 8
    assert [r["phrasing"] for r in a] != [r["phrasing"] for r in b]
    assert len({r["phrasing"] for r in a}) == 4
    table = next(r for r in a if r["form"] == "knowledge_table")["messages"][1]["content"]
    assert "| ID | Name |" in table and "| M1042 | Disable or Remove Feature or Program |" in table
    lst = next(r for r in a if r["form"] == "knowledge_list")["messages"][1]["content"]
    assert "- M1038: Execution Prevention" in lst
    prose = next(r for r in a if r["form"] == "knowledge_prose")["messages"][1]["content"]
    assert "2 mitigations" in prose and prose.endswith(".")
    assert list(a[0]) == list(ks.ROW_KEYS) and a[0]["domain"] is None


CAPEC_XML = """<Attack_Pattern_Catalog xmlns="http://capec.mitre.org/capec-3" Name="CAPEC" Version="3.9" Date="2023-01-24">
<Attack_Patterns>
<Attack_Pattern ID="63" Name="Cross-Site Scripting (XSS)" Status="Stable">
 <Related_Weaknesses><Related_Weakness CWE_ID="79"/><Related_Weakness CWE_ID="999"/></Related_Weaknesses>
 <Taxonomy_Mappings><Taxonomy_Mapping Taxonomy_Name="ATTACK"><Entry_ID>1059.001</Entry_ID></Taxonomy_Mapping></Taxonomy_Mappings>
 <Content_History><Submission><Submission_Date>2014-06-23</Submission_Date></Submission></Content_History>
</Attack_Pattern>
<Attack_Pattern ID="64" Name="Held Out" Status="Stable">
 <Related_Weaknesses><Related_Weakness CWE_ID="79"/></Related_Weaknesses>
 <Content_History><Submission><Submission_Date>2014-06-23</Submission_Date></Submission></Content_History>
</Attack_Pattern>
<Attack_Pattern ID="65" Name="Old" Status="Deprecated">
 <Related_Weaknesses><Related_Weakness CWE_ID="79"/></Related_Weaknesses>
</Attack_Pattern>
</Attack_Patterns></Attack_Pattern_Catalog>"""
CWE_XML = """<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-8" Name="CWE" Version="5.0" Date="2026-10-28">
<Weaknesses>
<Weakness ID="79" Name="New Name" Status="Stable">
 <Related_Attack_Patterns><Related_Attack_Pattern CAPEC_ID="63"/><Related_Attack_Pattern CAPEC_ID="66"/></Related_Attack_Patterns>
 <Content_History><Submission><Submission_Date>2006-07-19</Submission_Date></Submission>
 <Previous_Entry_Name Date="2008-01-01">Ancient Name</Previous_Entry_Name>
 <Previous_Entry_Name Date="2026-10-28">Cutoff Name</Previous_Entry_Name></Content_History>
</Weakness>
<Weakness ID="999" Name="Too New" Status="Stable">
 <Content_History><Submission><Submission_Date>2025-09-01</Submission_Date></Submission></Content_History>
</Weakness>
</Weaknesses></Weakness_Catalog>"""


def test_capec_facts(tmp_path):
    (tmp_path / "capec.xml").write_text(CAPEC_XML)
    (tmp_path / "cwe.xml").write_text(CWE_XML)
    split = {"CAPEC-64": "test"}
    facts, names, stats = ks.capec_facts(tmp_path / "capec.xml", tmp_path / "cwe.xml", "2025-07-01",
                                         lambda c, _d: split.get(c, "train"), set(), ms,
                                         {"T1059.001": "Command and Scripting Interpreter: PowerShell"}, [])
    got = {(f["relation"], f["sid"]): f["items"] for f in facts}
    assert got[("cwe_capec", "CWE-79")] == [("CAPEC-63", "Cross-Site Scripting (XSS)")]
    assert got[("capec_cwe", "CAPEC-63")] == [("CWE-79", "Cutoff Name")]  # name at the cutoff, CWE-999 too new
    assert got[("technique_capec", "T1059.001")] == [("CAPEC-63", "Cross-Site Scripting (XSS)")]
    assert got[("capec_technique", "CAPEC-63")][0][0] == "T1059.001"
    assert "CAPEC-64" not in names and "CAPEC-65" not in names and "CWE-999" not in names
    assert stats["cwe_name_restored_to_pre_cutoff"] == 1


def test_select_replay(tmp_path):
    rows = [{"id": f"c{i}", "form": "lesson", "messages": [{"role": "user", "content": "q"},
                                                          {"role": "assistant", "content": "x" * 10}]} for i in range(50)]
    rows += [{"id": f"g{i}", "form": "general", "domain": "chat", "messages": [
        {"role": "user", "content": "q"}, {"role": "assistant", "content": "y" * 10}]} for i in range(50)]
    f = tmp_path / "midtrain-00000.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    lines, st = ks.select_replay([f], {"corpus": 70, "general": 30}, 42)
    assert st["corpus"]["rows"] == 7 and st["general"]["rows"] == 3
    assert len(lines) == 10 and all(json.loads(x)["id"] in {r["id"] for r in rows} for x in lines)
    assert lines == ks.select_replay([f], {"corpus": 70, "general": 30}, 42)[0]


def test_fresh_dir_refuses_existing(tmp_path):
    (tmp_path / "mix").mkdir()
    with pytest.raises(SystemExit):
        ks.fresh_dir(tmp_path / "mix")
