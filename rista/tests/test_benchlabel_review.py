"""Tests for the labelling kit, step 2: majority, sheets, importer, anchors, items, assembler."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from cybercti.benchlabel.assemble import assemble
from cybercti.benchlabel.items import (
    ProvisionalItemError,
    make_provisional_item,
    validate_provisional,
    write_provisional,
)
from cybercti.benchlabel.majority import (
    agreement_shares,
    majorities,
    set_majority,
    single_majority,
)
from cybercti.benchlabel.review import (
    cohen_kappa,
    draw_anchors,
    import_review,
    label_key,
)
from cybercti.benchlabel.sheets import (
    MAX_CELL,
    clean_text,
    export_review,
    read_csv,
    read_xlsx,
)
from cybercti.schema import Item

SRC = str(Path(__file__).resolve().parents[1] / "src")


def openpyxl_or_skip():
    from cybercti.benchlabel import sheets

    try:
        return sheets._openpyxl()
    except ImportError:
        pytest.skip("openpyxl not available (outputs/benchmark_scaleup/pylib)")


# ------------------------------------------------------------------ majority


def test_single_majority():
    assert single_majority(["T1059", "t1059 ", "T1059"]) == ("T1059", "unanimous")
    assert single_majority(["T1059", "T1059", "T1566"]) == ("T1059", "2_of_3")
    assert single_majority(["T1059", None, "T1059"]) == ("T1059", "2_of_3")
    assert single_majority(["T1059", "T1566", "T1190"]) == (None, "split")
    assert single_majority([None, None, "T1190"]) == (None, "split")


def test_set_majority():
    a, b, c = ["TA0001", "TA0002"], ["TA0001", "TA0002"], ["TA0001"]
    assert set_majority([a, b, a]) == (frozenset({"TA0001", "TA0002"}), "unanimous")
    assert set_majority([a, b, c]) == (frozenset({"TA0001", "TA0002"}), "2_of_3")
    maj, agr = set_majority([["X", "Y"], ["Y", "Z"], ["X", "Z"]])
    assert maj == frozenset({"X", "Y", "Z"}) and agr == "split"
    assert set_majority([["X"], None, ["X"]]) == (frozenset({"X"}), "2_of_3")


def _vote(item, voter, answer, task="t01", parse_ok=True):
    return {"item_id": item, "task": task, "voter": voter, "answer": answer, "parse_ok": parse_ok}


def test_majorities_from_votes_and_shares():
    votes = [_vote("a", "V1", {"technique": "T1"}), _vote("a", "V2", {"technique": "T1"}),
             _vote("a", "V3", {"technique": "T1"}),
             _vote("b", "V1", {"technique": "T1"}), _vote("b", "V2", None, parse_ok=False),
             _vote("b", "V3", {"technique": "T1"}),
             _vote("c", "V1", {"technique": "T1"}), _vote("c", "V2", {"technique": "T2"}),
             _vote("c", "V3", {"technique": "T3"}),
             _vote("d", "V1", {"tactics": ["TA1"]}, task="t13"), _vote("d", "V2", {"tactics": ["TA1"]}, task="t13")]
    rows = majorities(votes[:9], lambda a: a["technique"])
    by = {r["item_id"]: r for r in rows}
    assert by["a"]["agreement"] == "unanimous" and by["b"]["agreement"] == "2_of_3" and by["c"]["agreement"] == "split"
    assert by["b"]["labels"]["V2"] is None and by["b"]["majority_label"] == "T1"
    sh = agreement_shares(rows)
    assert sh["t01"]["items"] == 3 and sh["t01"]["share_majority"] == pytest.approx(2 / 3, abs=1e-4)
    srows = majorities(votes[9:], lambda a: a["tactics"], kind="set")
    assert srows[0]["majority_label"] == ["TA1"] and srows[0]["agreement"] == "2_of_3"
    # a late voter (V3 added later) changes the majority when recomputed
    late = votes[:6] + [_vote("c", "V1", {"technique": "T1"}), _vote("c", "V2", {"technique": "T2"}),
                        _vote("c", "V3", {"technique": "T2"})]
    assert {r["item_id"]: r for r in majorities(late, lambda a: a["technique"])}["c"]["majority_label"] == "T2"


# ------------------------------------------------------------------ sheets


def _review_rows():
    long = "x" * 40000
    rows = []
    for k in range(5):
        rows.append({
            "item_id": f"v2p-t01-{k}", "task": "t01", "subset": "new_kev_ai",
            "source_excerpt": ["=SUM(A1:A2) is text", "-leading dash", "control\x01char and é ü 中文", long,
                               "plain\nnew line"][k],
            "question": "Which technique?",
            "votes": [{"voter": v, "model_id": f"m-{v}", "answer": {"technique": "T1190"},
                       "evidence": [{"kind": "quote", "text": "exploited a public-facing app"}]}
                      for v in ("V1", "V2", "V3")],
            "majority_label": "T1190", "agreement": "unanimous", "label_source": "ai_majority_pending_human",
            "anchor": k >= 3, "extra_columns": ["actor_name_leak"],
            **({"anchor_columns": ["blind_sentence_ids"]} if k == 4 else {}),
            "wc_flag": "not_flagged",
        })
    return rows


def test_export_round_trip_and_structure(tmp_path):
    openpyxl_or_skip()
    rows = _review_rows()
    res = export_review(rows, tmp_path / "trackA", "pilot1", "A")
    assert res["review_rows"] == 3 and res["anchor_rows"] == 2
    got = read_xlsx(res["xlsx"], "review")  # standard library reader
    assert [r["item_id"] for r in got] == ["v2p-t01-0", "v2p-t01-1", "v2p-t01-2"]
    assert got[0]["source_excerpt"] == "=SUM(A1:A2) is text"  # text, not a formula
    assert got[1]["source_excerpt"] == "-leading dash"
    assert got[2]["source_excerpt"] == "controlchar and é ü 中文"
    assert got[0]["V2_answer"] == json.dumps({"technique": "T1190"})
    assert got[0]["V3_evidence"] == "quote: exploited a public-facing app"
    assert got[0]["wc_flag"] == "not_flagged" and got[0]["actor_name_leak"] == ""
    for c in ("reviewer", "decision", "corrected_label", "note"):
        assert got[0][c] == ""
    cols = res["review_columns"]
    assert cols.index("reviewer") < cols.index("actor_name_leak")
    anchors = read_xlsx(res["xlsx"], "anchor_blind")
    assert [a["item_id"] for a in anchors] == ["v2p-t01-3", "v2p-t01-4"]
    assert len(anchors[0]["source_excerpt"]) == MAX_CELL and anchors[0]["source_excerpt"].endswith("characters]")
    assert set(res["anchor_columns"]) >= {"reviewer", "blind_label", "blind_sentence_ids", "note"}
    assert not any(k.endswith("_answer") or k in ("majority_label", "agreement") for k in anchors[0])
    # the csv files carry the same cells
    csv_rows = read_csv(res["csv"])
    assert csv_rows == got
    assert read_csv(res["anchors_csv"]) == anchors
    # workbook structure
    with zipfile.ZipFile(res["xlsx"]) as z:
        names = z.namelist()
        sheet1 = z.read("xl/worksheets/sheet1.xml").decode()
    assert "xl/worksheets/sheet2.xml" in names
    assert "dataValidation" in sheet1 and "accept,correct,reject" in sheet1
    assert 'ySplit="1"' in sheet1  # frozen header row
    with pytest.raises(FileExistsError):
        export_review(rows, tmp_path / "trackA", "pilot1", "A")


def test_clean_text():
    assert clean_text({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'
    assert clean_text("a\x00b\x1fc\td") == "abc\td"
    assert len(clean_text("y" * 50000)) == MAX_CELL


def test_kit_imports_without_openpyxl():
    code = ("import sys; import cybercti.benchlabel.sheets, cybercti.benchlabel.review, cybercti.benchlabel.majority, "
            "cybercti.benchlabel.items, cybercti.benchlabel.assemble, cybercti.benchlabel.votes, "
            "cybercti.benchlabel.ledger; assert 'openpyxl' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": SRC})


# ------------------------------------------------------------------ import


def _fill(xlsx: Path, out: Path, review_edits: dict, anchor_edits: dict) -> Path:
    openpyxl = openpyxl_or_skip()
    wb = openpyxl.load_workbook(xlsx)
    for sheet, edits in (("review", review_edits), ("anchor_blind", anchor_edits)):
        ws = wb[sheet]
        header = [c.value for c in ws[1]]
        for row in ws.iter_rows(min_row=2):
            iid = row[0].value
            for col, val in (edits.get(iid) or {}).items():
                row[header.index(col)].value = val
    wb.save(out)
    return out


def test_import_review_decisions_errors_anchors_kappa(tmp_path):
    openpyxl_or_skip()
    rows = _review_rows()
    rows[4].pop("anchor_columns")
    rows.append(dict(rows[0], item_id="v2p-t01-9", anchor=False))
    res = export_review(rows, tmp_path / "trackA", "b1", "A")
    filled = _fill(Path(res["xlsx"]), tmp_path / "filled.xlsx",
                   {"v2p-t01-0": {"reviewer": "ann", "decision": "accept"},
                    "v2p-t01-1": {"reviewer": "ann", "decision": "correct", "corrected_label": "T1133"},
                    "v2p-t01-2": {"reviewer": "ann", "decision": "maybe"},
                    "v2p-t01-9": {"decision": "accept"}},
                   {"v2p-t01-3": {"reviewer": "bob", "blind_label": "t1190"},
                    "v2p-t01-4": {"reviewer": "bob", "blind_label": "T1566"}})
    s = import_review(filled, rows, tmp_path / "trackA" / "review" / "b1")
    out = Path(s["out"])
    dec = {d["item_id"]: d for d in map(json.loads, (out / "decisions.jsonl").read_text().splitlines())}
    errs = [json.loads(x) for x in (out / "errors.jsonl").read_text().splitlines()]
    diffs = [json.loads(x) for x in (out / "anchor_differences.jsonl").read_text().splitlines()]
    assert dec["v2p-t01-0"]["decision"] == "accept" and dec["v2p-t01-1"]["corrected_label"] == "T1133"
    assert dec["v2p-t01-3"]["decision"] == "accept" and dec["v2p-t01-3"]["anchor_match"] is True
    assert dec["v2p-t01-4"]["decision"] == "correct" and dec["v2p-t01-4"]["corrected_label"] == "T1566"
    assert {e["item_id"] for e in errs} == {"v2p-t01-2", "v2p-t01-9"}
    assert [d["item_id"] for d in diffs] == ["v2p-t01-4"]
    assert len(dec["v2p-t01-0"]["file_sha256"]) == 64
    t = s["per_task"]["t01"]
    assert t["anchor_agreement"] == 0.5 and t["kappa_n"] == 4
    # csv import gives the same decisions
    s2 = import_review(res["csv"], rows, tmp_path / "trackA" / "review" / "b1_csv", anchors_csv=res["anchors_csv"])
    assert s2["decisions"] == 0 and s2["errors"] == 0  # the exported csv is still empty


def test_cohen_kappa_and_label_key():
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0]) == 0.5
    assert cohen_kappa(["a", "a"], ["a", "a"]) is None
    assert cohen_kappa([], []) is None
    assert label_key('["ta0001", "TA0002"]') == label_key(["TA0002", "TA0001"]) == label_key("TA0001, TA0002")


def test_draw_anchors_stratified_and_stable(tmp_path):
    cands = [{"item_id": f"a{k}", "task": "t01", "subset": "kev"} for k in range(80)]
    cands += [{"item_id": f"b{k}", "task": "t01", "subset": "nvd"} for k in range(20)]
    cands += [{"item_id": f"c{k}", "task": "t02", "subset": "kev"} for k in range(10)]
    d1 = draw_anchors(cands, tmp_path)
    t1 = d1["tasks"]["t01"]
    assert t1["n"] == 30 and t1["per_subset"] == {"kev": 24, "nvd": 6}
    assert d1["tasks"]["t02"]["n"] == 10
    d2 = draw_anchors(cands + [{"item_id": "z", "task": "t03", "subset": "x"}], tmp_path)
    assert d2["tasks"]["t01"]["item_ids"] == t1["item_ids"] and d2["added"] == ["t03"]
    assert list(tmp_path.glob("anchors.json.*.prev"))
    d3 = draw_anchors(cands, tmp_path / "other")
    assert d3["tasks"]["t01"]["item_ids"] == t1["item_ids"]  # fixed seed


# ------------------------------------------------------------------ items and assembler

GATE = {"subject": "pass", "text": "pass", "gate_version": "g1"}
SUBJECT = {"cve": ["CVE-2025-1"], "ghsa": [], "advisory": [], "attack_id": [], "capec": [], "names": [], "strings": []}
PROMPT = [{"role": "user", "content": "q"}]


def _item(k: int, **kw) -> Item:
    args = dict(item_id=f"t01-{k}", task="t01", prompt=PROMPT, answer={"technique": "T1190"}, source="cisa_kev",
                source_id=f"CVE-2025-{k}", license="CC0-1.0", generator_version="v2p", date="2025-08-01",
                subset="new_kev_ai", subject=SUBJECT, drafting_models=["gpt-6.2-sol"], prompt_version="p1",
                agreement="unanimous", gate=GATE)
    args.update(kw)
    return make_provisional_item(**args)


def test_provisional_item_rules(tmp_path):
    it = _item(1)
    assert it.id == "v2p-t01-1" and it.meta.extra["human_review"] == "pending"
    with pytest.raises(ProvisionalItemError, match="gate"):
        _item(2, gate={"subject": "pass", "text": "fail", "gate_version": "g1"})
    with pytest.raises(ProvisionalItemError, match="gate"):
        _item(3, gate=None)
    bad = it.model_dump()
    bad["id"] = "t01-1"
    with pytest.raises(ProvisionalItemError, match="v2p-"):
        validate_provisional(bad)
    with pytest.raises(ProvisionalItemError, match="collides"):
        validate_provisional(it, frozen_ids={"v2p-t01-1"})
    with pytest.raises(ProvisionalItemError, match="frozen_v1"):
        _item(4, subset="frozen_v1")
    p = tmp_path / "new.jsonl"
    assert write_provisional([_item(5), _item(6)], p) == 2
    with pytest.raises(FileExistsError):
        write_provisional([_item(7)], p)


def test_assemble_build(tmp_path):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    fitems = [Item.model_validate({"id": f"t01_test_CVE-{k}", "task": "t01", "split": "test", "prompt": PROMPT,
                                   "answer": '{"technique": "T1059"}',
                                   "meta": {"source": "ctid", "source_id": f"CVE-{k}", "license": "Apache-2.0",
                                            "generator_version": "s3",
                                            "extra": {"keep": k, "label_source": "ctid"}}}) for k in range(2)]
    (frozen / "t01_test.jsonl").write_text("".join(i.to_jsonl_line() + "\n" for i in fitems))
    before = hashlib.sha256((frozen / "t01_test.jsonl").read_bytes()).hexdigest()
    new = tmp_path / "new.jsonl"
    write_provisional([_item(k) for k in range(4)], new)
    dec = tmp_path / "decisions.jsonl"
    dec.write_text("".join(json.dumps(d) + "\n" for d in (
        {"item_id": "v2p-t01-0", "decision": "reject", "reviewer": "ann"},
        {"item_id": "v2p-t01-1", "decision": "correct", "corrected_label": '{"technique": "T1133"}', "reviewer": "ann"},
        {"item_id": "v2p-t01-2", "decision": "accept", "reviewer": "ann", "anchor": True})))
    lim = tmp_path / "known_limits.jsonl"
    lim.write_text(json.dumps({"task": "t01", "item_id": "t01_test_CVE-1", "known_limit": "post_cutoff_id"}) + "\n")
    out = tmp_path / "builds"
    m = assemble("b1", [new], decisions_files=[dec], known_limits_files=[lim], frozen_dir=frozen, out_root=out)
    assert m["tasks"]["t01"]["items"] == 5
    assert m["tasks"]["t01"]["per_subset"] == {"frozen_v1": 2, "new_kev_ai": 3}
    assert m["decisions_applied"]["t01"] == {"reject": 1, "correct": 1, "accept": 1}
    assert m["tasks"]["t01"]["known_limit"] == 1
    items = {i["id"]: i for i in map(json.loads, (out / "b1" / "tasks" / "t01_test.jsonl").read_text().splitlines())}
    assert "v2p-t01-0" not in items
    assert json.loads(items["v2p-t01-1"]["answer"]) == {"technique": "T1133"}
    assert items["v2p-t01-1"]["meta"]["extra"]["label_source"] == "ai_majority_human_verified"
    assert items["v2p-t01-1"]["meta"]["extra"]["human_review"] == "corrected"
    assert items["v2p-t01-2"]["meta"]["extra"]["human_review"] == "accepted"
    assert items["v2p-t01-3"]["meta"]["extra"]["label_source"] == "ai_majority_pending_human"
    fz = items["t01_test_CVE-1"]["meta"]["extra"]
    assert fz["subset"] == "frozen_v1" and fz["label_source"] == "source_original" and fz["keep"] == 1
    assert fz["stage3_label_source"] == "ctid"
    assert fz["benchmark_version"] == "v2-provisional" and fz["known_limit"] == "post_cutoff_id"
    assert hashlib.sha256((frozen / "t01_test.jsonl").read_bytes()).hexdigest() == before
    assert {x["role"] for x in m["inputs"]} == {"new_items", "decisions", "known_limits", "frozen_test"}
    with pytest.raises(FileExistsError):
        assemble("b1", [new], frozen_dir=frozen, out_root=out)
    m2 = assemble("b2", [new], frozen_dir=frozen, out_root=out)  # without decisions: all pending
    assert m2["tasks"]["t01"]["per_label_source"] == {"ai_majority_pending_human": 4, "source_original": 2}


def test_review_rows_from_votes():
    from cybercti.benchlabel.majority import review_rows

    votes = [_vote("a", v, {"technique": "T1"}) for v in ("V1", "V2", "V3")]
    votes += [_vote("b", "V1", {"technique": "T2"}), _vote("b", "V2", None, parse_ok=False)]
    reqs = [{"item_id": i, "task": "t01", "subset": "kev", "source_excerpt": "e", "question": "q"} for i in "abc"]
    rows = review_rows(reqs, votes, majorities(votes, lambda a: a["technique"]), anchor_item_ids={"b"},
                       extra_columns=["leak"])
    assert [r["item_id"] for r in rows] == ["a", "b"]
    assert rows[0]["agreement"] == "unanimous" and rows[0]["anchor"] is False and len(rows[0]["votes"]) == 3
    assert rows[1]["anchor"] is True and rows[1]["votes"][1]["answer"] is None and rows[1]["extra_columns"] == ["leak"]


def test_majorities_refuse_unknown_voter():
    with pytest.raises(ValueError, match="not one of"):
        majorities([_vote("a", "V1_meta", {"technique": "T1"})], lambda a: a["technique"])


def test_read_xlsx_shared_strings_as_spreadsheet_programs_save(tmp_path):
    m = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    r = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    p = tmp_path / "saved.xlsx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{m}" xmlns:r="{r}"><sheets>'
                   '<sheet name="review" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="worksheet" Target="/xl/worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{m}"><si><t>item_id</t></si><si><t>decision</t></si>'
                   '<si><t>note</t></si><si><t>count</t></si><si><t>v2p-1</t></si>'
                   '<si><r><t>acc</t></r><r><rPr><b/></rPr><t>ept</t></r></si><si><t xml:space="preserve"> x </t></si>'
                   '</sst>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{m}"><sheetData>'
                   '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c><c r="C1" t="s"><v>2</v></c>'
                   '<c r="D1" t="s"><v>3</v></c></row>'
                   '<row r="2"><c r="A2" t="s"><v>4</v></c><c r="B2" t="s"><v>5</v></c><c r="D2"><v>3</v></c></row>'
                   '<row r="4"><c r="A4" t="s"><v>6</v></c><c r="C4" t="b"><v>1</v></c></row>'
                   '</sheetData></worksheet>')
    rows = read_xlsx(p, "review")
    assert rows == [{"item_id": "v2p-1", "decision": "accept", "note": "", "count": "3"},
                    {"item_id": " x ", "decision": "", "note": "true", "count": ""}]


def test_chain_votes_to_build(tmp_path):
    """votes -> majorities -> review rows -> export -> fill -> import -> assemble."""
    openpyxl_or_skip()
    from cybercti.benchlabel.assemble import label_answer
    from cybercti.benchlabel.majority import review_rows

    track = tmp_path / "trackA"
    ids = [f"v2p-t01-{k}" for k in range(4)]
    votes = [_vote(i, v, {"technique": "T1190"}) for i in ids for v in ("V1", "V2", "V3")]
    reqs = [{"item_id": i, "task": "t01", "subset": "new_kev_ai", "source_excerpt": "e", "question": "q"} for i in ids]
    rows = review_rows(reqs, votes, majorities(votes, lambda a: a["technique"]), anchor_item_ids={ids[3]})
    res = export_review(rows, track, "b1", "A")
    filled = _fill(Path(res["xlsx"]), tmp_path / "filled.xlsx",
                   {ids[0]: {"reviewer": "ann", "decision": "accept"},
                    ids[1]: {"reviewer": "ann", "decision": "correct", "corrected_label": "t1133"},
                    ids[2]: {"reviewer": "ann", "decision": "reject"}},
                   {ids[3]: {"reviewer": "bob", "blind_label": "T1566"}})
    s = import_review(filled, rows, track / "review" / "b1")
    assert s["errors"] == 0 and s["decisions"] == 4
    new = tmp_path / "new.jsonl"
    write_provisional([_item(k) for k in range(4)], new)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "t01_test.jsonl").write_text("")
    with pytest.raises(ProvisionalItemError):  # bare labels need the track's label_answer
        assemble("x", [new], decisions_files=[Path(s["out"]) / "decisions.jsonl"], frozen_dir=frozen,
                 out_root=tmp_path / "builds")
    m = assemble("b1", [new], decisions_files=[Path(s["out"]) / "decisions.jsonl"], frozen_dir=frozen,
                 out_root=tmp_path / "builds", apply_label=label_answer("technique"))
    assert m["decisions_applied"]["t01"] == {"accept": 1, "correct": 2, "reject": 1}
    items = {i["id"]: i for i in map(json.loads, (tmp_path / "builds" / "b1" / "tasks" / "t01_test.jsonl")
                                     .read_text().splitlines())}
    assert json.loads(items[ids[1]]["answer"]) == {"technique": "T1133"}
    assert json.loads(items[ids[3]]["answer"]) == {"technique": "T1566"}
    assert items[ids[3]]["meta"]["extra"]["review_anchor"] is True and ids[2] not in items


def test_label_answer_and_registry_check():
    from cybercti.benchlabel.assemble import label_answer

    it = _item(1)
    assert json.loads(label_answer("tactics", "set")(it, "ta0002, TA0001")) == {"tactics": ["TA0001", "TA0002"]}
    assert json.loads(label_answer("tactics", "set")(it, '["TA0003"]')) == {"tactics": ["TA0003"]}
    assert json.loads(label_answer("technique")(it, '{"technique": "T1059"}')) == {"technique": "T1059"}
    with pytest.raises(ProvisionalItemError):  # wrong answer field for t01
        _item(9, answer={"tactic": "TA0001"})


def test_assemble_decision_names_an_ai_assisted_review(tmp_path):
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "t01_test.jsonl").write_text(Item.model_validate({
        "id": "t01_test_CVE-9", "task": "t01", "split": "test", "prompt": PROMPT, "answer": "{\"technique\": \"T1059\"}",
        "meta": {"source": "ctid", "source_id": "CVE-9", "license": "Apache-2.0", "generator_version": "s3"}}
    ).to_jsonl_line() + "\n")
    new = tmp_path / "new.jsonl"
    write_provisional([_item(k) for k in range(2)], new)
    dec = tmp_path / "decisions.jsonl"
    dec.write_text("".join(json.dumps(d) + "\n" for d in (
        {"item_id": "v2p-t01-0", "decision": "accept", "reviewer": "user",
         "label_source": "ai_translated_user_approved_ai_assisted", "human_review": "user_approved_ai_assisted"},
        {"item_id": "v2p-t01-1", "decision": "accept", "reviewer": "ann"})))
    assemble("b1", [new], decisions_files=[dec], frozen_dir=frozen, out_root=tmp_path / "builds")
    rows = (tmp_path / "builds/b1/tasks/t01_test.jsonl").read_text().splitlines()
    ex = {d["id"]: d["meta"]["extra"] for d in map(json.loads, rows)}
    assert ex["v2p-t01-0"]["label_source"] == "ai_translated_user_approved_ai_assisted"
    assert ex["v2p-t01-0"]["human_review"] == "user_approved_ai_assisted"
    assert ex["v2p-t01-1"]["label_source"] == "ai_majority_human_verified"
    assert ex["v2p-t01-1"]["human_review"] == "accepted"
