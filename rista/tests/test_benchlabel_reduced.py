"""Reduced review: selection, the prefilled flag column and the step after import."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from cybercti.benchlabel import reduced
from cybercti.benchlabel.assemble import assemble
from cybercti.benchlabel.items import make_provisional_item
from cybercti.benchlabel.review import import_review
from cybercti.benchlabel.sheets import export_review, read_csv, read_xlsx

GATE = {"subject": "pass", "text": "pass", "gate_version": "gate-v2"}
MODELS = ["m1", "m2", "m3"]


def row(item_id: str, task: str, *, agreement="unanimous", majority="T1190", anchor=False, subset="s") -> dict:
    return {"item_id": item_id, "task": task, "subset": subset, "source_excerpt": "x", "question": "q",
            "votes": [{"voter": "V1", "model_id": "m1", "answer": "T1190", "evidence": "quoted span"}],
            "majority_label": majority, "agreement": agreement, "label_source": "ai_majority_pending_human",
            "anchor": anchor}


def cve_rows() -> list[dict]:
    rows = [row(f"v2p-t01_test_CVE-1-{n:03d}", "t01") for n in range(40)]
    rows += [row(f"v2p-t01_test_CVE-2-{n}", "t01", agreement="2_of_3") for n in range(3)]
    rows += [row("v2p-t01_test_CVE-3-0", "t01", agreement="split", majority=None)]
    rows += [row(f"v2p-t01_test_CVE-4-{n}", "t01", anchor=True) for n in range(12)]
    return rows


def test_select_cve_rules_and_seed() -> None:
    sel = reduced.select(cve_rows())
    reasons = [r for v in sel.values() for r in v]
    assert reasons.count("anchor") == 12
    assert reasons.count("two_of_three") == 3
    assert reasons.count("no_majority") == 1
    assert reasons.count("random_unanimous") == 30
    assert sel == reduced.select(list(reversed(cve_rows())))
    cut = reduced.select(cve_rows(), anchor_cap=10, n_unanimous=15)
    assert sum(v == ["anchor"] for v in cut.values()) == 10
    assert sum(v == ["random_unanimous"] for v in cut.values()) == 15
    assert {i for i, v in cut.items() if v == ["anchor"]} <= {i for i, v in sel.items() if v == ["anchor"]}


def test_select_track_b_known_limits() -> None:
    rows = [row(f"v2p-t15_test_G1056_soft_b{n}", "t15") for n in range(2)]
    rows += [row("v2p-t18_test_G0032_lo1", "t18", subset=reduced.LEFTOVER_SUBSET)]
    rows += [row(f"v2p-t18_test_G9_d{n}", "t18") for n in range(40)]
    sel = reduced.select(rows)
    assert sum(v == ["known_limit"] for v in sel.values()) == 3
    assert sum(v == ["spot_check"] for v in sel.values()) == 30


def test_select_sigma_needs_each_normal_event_id_once() -> None:
    rows = [row(f"v2p-t19_test_{p}-aaaa_seed42", "t19", majority="YES") for p in reduced.NORMAL_MATCH]
    rows += [row("v2p-t19_test_ffff-1_seed42", "t19", agreement="2_of_3", majority="YES"),
             row("v2p-t19_test_ffff-2_seed42", "t19", majority="YES")]
    sel = reduced.select(rows)
    assert sorted(r for v in sel.values() for r in v) == ["normal_event_match"] * 6 + ["two_of_three"]
    with pytest.raises(ValueError, match="normal-event"):
        reduced.select(rows[1:])


def test_flag_column_is_prefilled_and_import_tolerates_it(tmp_path: Path) -> None:
    flags_file = tmp_path / "flags.jsonl"
    lines = [{"item_id": "a", "rule": "text:exact", "set": "sft_v5", "family": None},
             {"item_id": "a", "rule": "subject:cve", "set": "sft_v4", "family": "web"},
             {"item_id": "b", "rule": "subject:cve", "set": "sft_v4", "family": "web"}]
    flags_file.write_text("".join(json.dumps(x) + "\n" for x in lines))
    flags = reduced.load_flags(flags_file)
    assert flags["a"] == "subject:cve:sft_v4:web; text:exact:sft_v5:-"
    full = [row("a", "t01"), row("b", "t01", anchor=True), row("c", "t01"), row("d", "t01")]
    rows = reduced.sheet_rows(full, {"b": ["anchor"], "c": ["random_unanimous"]}, flags)
    assert [r["item_id"] for r in rows] == ["a", "b", "c"]  # flagged rows are forced in
    res = export_review(rows, tmp_path, "r", "A")
    for sheet, want in (("review", {"a": flags["a"], "c": ""}), ("anchor_blind", {"b": flags["b"]})):
        assert {r["item_id"]: r["regate_flag"] for r in read_xlsx(res["xlsx"], sheet)} == want
    assert "majority_label" not in res["anchor_columns"] and "V1_answer" not in res["anchor_columns"]
    assert read_xlsx(res["xlsx"], "review")[0]["V1_evidence"] == "quoted span"
    for filled, kw in ((res["xlsx"], {}), (res["csv"], {"anchors_csv": res["anchors_csv"]})):
        out = tmp_path / Path(filled).suffix[1:]
        summary = import_review(filled, rows, out, **kw)
        assert (summary["errors"], summary["decisions"]) == (0, 0)  # flagged but unfilled rows are no error
    cells = read_csv(res["csv"])
    cells[0].update(reviewer="p", decision="accept")
    with open(tmp_path / "filled.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cells[0]))
        w.writeheader()
        w.writerows(cells)
    summary = import_review(tmp_path / "filled.csv", rows, tmp_path / "filled")
    assert (summary["errors"], summary["decisions"]) == (0, 1)


def cve_item(task: str, cve: str, technique: str, agreement: str = "unanimous", valid=()) -> dict:
    it = make_provisional_item(
        item_id=f"{task}_test_{cve}", task=task, prompt=[{"role": "user", "content": f"{task} {cve}"}],
        answer={"technique": technique}, source="cisa_kev", source_id=cve, license="l", generator_version="1",
        date="2026-01-01", subset="new_kev_ai_human_verified", subject={"cve": [cve]}, drafting_models=MODELS,
        prompt_version="v", agreement=agreement, gate=GATE, extra={"valid_techniques": list(valid)})
    return json.loads(it.to_jsonl_line())


def world() -> tuple[dict, dict, set, dict]:
    items = {}
    for n in range(1, 5):
        for task, tech in (("t01", "T1190"), ("t02", "T1059"), ("t03", "T1005")):
            it = cve_item(task, f"CVE-2026-{n}", tech, valid=["T1133"] if (task, n) == ("t01", 2) else ())
            items[it["id"]] = it
    pending = {"v2p-t01_test_CVE-2026-9": {**row("v2p-t01_test_CVE-2026-9", "t01", majority=None, agreement="split"),
                                           "subset": "new_kev_ai_human_verified"}}
    on_sheet = {f"v2p-{t}_test_CVE-2026-{n}" for t, n in (("t01", 1), ("t01", 2), ("t01", 3), ("t02", 1), ("t02", 2),
                                                          ("t02", 3))} | set(pending)

    def d(i, decision, label=None):
        return i, {"item_id": i, "task": i[4:7], "decision": decision, "corrected_label": label, "reviewer": "p",
                   "anchor": False}

    decisions = dict([d("v2p-t01_test_CVE-2026-1", "accept"), d("v2p-t01_test_CVE-2026-2", "correct", "t1203"),
                      d("v2p-t01_test_CVE-2026-3", "correct", "none"), d("v2p-t02_test_CVE-2026-1", "reject"),
                      d("v2p-t02_test_CVE-2026-2", "correct", "T1068"), d("v2p-t02_test_CVE-2026-3", "correct", "T1059")])
    return items, pending, on_sheet, decisions


def test_assign_every_item_once() -> None:
    items, pending, on_sheet, decisions = world()
    out = {a["item_id"][4:]: a for a in reduced.assign(items, pending, on_sheet, decisions)}
    assert len(out) == len(items) + len(pending)
    got = {i: (a["bucket"], a["reason"]) for i, a in out.items()}
    assert got["t01_test_CVE-2026-1"] == ("reviewed", "accepted")
    assert got["t01_test_CVE-2026-2"] == ("reviewed", "corrected")
    assert got["t01_test_CVE-2026-3"] == ("dropped", "human_label_none")
    assert got["t01_test_CVE-2026-4"] == ("unreviewed", "not_selected")
    assert got["t02_test_CVE-2026-1"] == ("dropped", "rejected")
    assert got["t02_test_CVE-2026-3"] == ("reviewed", "accepted")  # retyped majority label
    assert got["t03_test_CVE-2026-1"] == ("dropped", "primary_impact_changed")
    assert got["t03_test_CVE-2026-2"] == ("dropped", "primary_impact_changed")
    assert got["t03_test_CVE-2026-3"] == ("unreviewed", "not_selected")
    assert got["t01_test_CVE-2026-9"] == ("dropped", "no_majority_no_label")
    assert out["t01_test_CVE-2026-4"]["subset"] == reduced.UNREVIEWED_A
    assert out["t01_test_CVE-2026-1"]["subset"] == "new_kev_ai_human_verified"


def test_assign_refuses_gaps() -> None:
    items, pending, on_sheet, decisions = world()
    del decisions["v2p-t01_test_CVE-2026-1"]
    with pytest.raises(ValueError, match="without a decision"):
        reduced.assign(items, pending, on_sheet, decisions)
    out = {a["item_id"]: a for a in reduced.assign(items, pending, on_sheet, decisions, allow_incomplete=True)}
    assert out["v2p-t01_test_CVE-2026-1"]["bucket"] == "dropped"
    items, pending, on_sheet, decisions = world()
    split = cve_item("t01", "CVE-2026-7", "T1190", agreement="2_of_3")
    with pytest.raises(ValueError, match="cannot be accepted without review"):
        reduced.assign({**items, split["id"]: split}, pending, on_sheet, decisions)
    with pytest.raises(ValueError, match="missing from the sheets"):
        reduced.assign(items, pending, on_sheet, decisions, flags={"v2p-t01_test_CVE-2026-4": "x"})
    pid = next(iter(pending))
    with pytest.raises(ValueError, match="accept on a row without a majority"):
        reduced.assign(items, pending, on_sheet, {**decisions, pid: {"decision": "accept"}})


def test_trim_follows_the_labelling_order() -> None:
    items, pending, on_sheet, decisions = world()
    order = [f"CVE-2026-{n}" for n in (4, 2, 1, 3, 9)]
    out = reduced.assign(items, pending, on_sheet, decisions, order=order, trim={"t01": 2})
    got = {a["item_id"][4:]: (a["bucket"], a["reason"]) for a in out if a["task"] == "t01"}
    assert got["t01_test_CVE-2026-4"][0] == "unreviewed"
    assert got["t01_test_CVE-2026-2"][0] == "reviewed"
    assert got["t01_test_CVE-2026-1"] == ("dropped", "trimmed")
    assert [a["judged"] for a in out if a["reason"] == "trimmed" and a["item_id"].endswith("-1")] == ["unchanged"]


def test_assembler_gets_final_items_and_leaves_frozen_files(tmp_path: Path) -> None:
    items, pending, on_sheet, decisions = world()
    pid = next(iter(pending))
    decisions[pid] = {"item_id": pid, "task": "t01", "decision": "correct", "corrected_label": "T1133",
                      "reviewer": "p", "anchor": False}
    assignment = reduced.assign(items, pending, on_sheet, decisions)
    built = {pid: cve_item("t01", "CVE-2026-9", "T1133", agreement="split")}
    cards = {"new_kev_ai_human_verified": {"name": "a"}, reduced.UNREVIEWED_A: {"name": reduced.UNREVIEWED_A}}
    keep, dec = reduced.final_items(assignment, items, built, cards)
    assert {i["prompt"][0]["content"] for i in keep} <= {i["prompt"][0]["content"] for i in [*items.values(), *built.values()]}
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    for task in ("t01", "t02", "t03"):
        it = json.loads(json.dumps(cve_item(task, "CVE-2020-1", "T1190")))
        it["id"] = f"{task}_test_CVE-2020-1"
        it["meta"]["extra"] = {}
        (frozen / f"{task}_test.jsonl").write_text(json.dumps(it) + "\n")
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.iterdir()}
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in keep))
    (tmp_path / "dec.jsonl").write_text("".join(json.dumps(d) + "\n" for d in dec))
    manifest = assemble("b", [tmp_path / "items.jsonl"], decisions_files=[tmp_path / "dec.jsonl"], frozen_dir=frozen,
                        out_root=tmp_path / "out", apply_label=reduced.apply_label)
    assert manifest["decisions_not_matching_a_build_item"] == []
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.iterdir()}
    built_t01 = {x["id"]: x for x in map(json.loads, (tmp_path / "out/b/tasks/t01_test.jsonl").read_text().splitlines())}
    corrected = built_t01["v2p-t01_test_CVE-2026-2"]
    assert json.loads(corrected["answer"]) == {"technique": "T1203"}
    assert corrected["meta"]["extra"]["valid_techniques"] == []
    assert corrected["meta"]["extra"]["ai_valid_techniques"] == ["T1133"]
    unrev = built_t01["v2p-t01_test_CVE-2026-4"]["meta"]["extra"]
    assert (unrev["subset"], unrev["label_source"], unrev["human_review"]) == (
        reduced.UNREVIEWED_A, "ai_majority_pending_human", "pending")
    assert unrev["subset_before_review"] == "new_kev_ai_human_verified"
    assert built_t01[pid]["meta"]["extra"]["no_majority_human_label"] is True
    assert set(manifest["tasks"]["t01"]["per_subset"]) == {"frozen_v1", "new_kev_ai_human_verified", reduced.UNREVIEWED_A}


def test_unreviewed_names_and_error_rate() -> None:
    assert reduced.unreviewed_subset("t19", "new_ai_translated", "unanimous") == "new_ai_translated_unanimous_unreviewed"
    assert reduced.unreviewed_subset("t19", "new_download_source", "source_original") == "new_download_source_unreviewed"
    assert reduced.unreviewed_subset("t18", "new_attack_t18_recut8", "source_original").endswith("recut8_unreviewed")
    assignment = [{"item_id": "a", "task": "t01", "judged": "unchanged"}, {"item_id": "b", "task": "t01", "judged": "changed"},
                  {"item_id": "c", "task": "t01", "judged": None}]
    sel = {i: ["random_unanimous"] for i in "abc"}
    assert reduced.error_rates(sel, assignment, {}) == {"t01:random_unanimous": {"sampled": 3, "judged": 2, "changed": 1}}
    assert round(reduced.zero_error_upper(30), 3) == 0.095


def test_import_conversions_for_rejections_and_no(tmp_path: Path) -> None:
    """Track B anchors never replace a gold; a Sigma "no" (anchor or review row) rejects."""
    import importlib.util

    script = Path(__file__).resolve().parents[1] / "scripts" / "bsu2_reduced_review.py"
    spec = importlib.util.spec_from_file_location("bsu2_reduced_cli", script)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    if not (Path(cli.track_b().RAW_DIR) / "catalogs" / "attack" / "enterprise-attack.json").exists():
        pytest.skip("ATT&CK catalog not available")

    def folder(track: str, rows: list[dict], decisions: list[dict]) -> tuple[dict, Path]:
        d = tmp_path / track
        imp = d / "import_x"
        imp.mkdir(parents=True)
        (d / "review_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (imp / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in decisions))
        (imp / "errors.jsonl").write_text("")
        return {"track": track, "folder": str(d)}, imp

    b_rows = [{**row("b1", "t15", majority="APT28", anchor=True), "label_source": "source_original"}]
    b_dec = [{"item_id": "b1", "task": "t15", "anchor": True, "decision": "correct", "corrected_label": "APT29",
              "blind": {"blind_group": "APT29", "masking_decision": "reject"}}]
    d_rows = [row("d1", "t19", majority="YES", anchor=True), row("d2", "t19", majority="YES"),
              row("d3", "t19", majority="YES", anchor=True)]
    d_dec = [{"item_id": "d1", "decision": "correct", "corrected_label": "no", "anchor": True},
             {"item_id": "d2", "decision": "correct", "corrected_label": "no", "anchor": False},
             {"item_id": "d3", "decision": "accept", "corrected_label": None, "anchor": True}]
    (sb, ib), (sd, id_) = folder("B", b_rows, b_dec), folder("D", d_rows, d_dec)
    out = cli.collect_decisions([ib, id_], [sb, sd])
    assert {i: (d["decision"], d["corrected_label"]) for i, d in out.items()} == {
        "b1": ("reject", None), "d1": ("reject", None), "d2": ("reject", None), "d3": ("accept", None)}
    (ib / "errors.jsonl").write_text('{"reason": "x"}\n')
    with pytest.raises(ValueError, match="import errors"):
        cli.collect_decisions([ib], [sb])
