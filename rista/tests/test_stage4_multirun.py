"""Stage 4 SFT v2: several sampling runs merged per item (src/cybercti/data/stage4.py and
scripts/stage4_build_sft.py), built end to end on small synthetic runs."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from cybercti.data import stage4 as s4

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_sft", ROOT / "scripts" / "stage4_build_sft.py")
build_sft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_sft)

CFG = {
    "seed": 42,
    "set_min_recall": 0.5,
    "t18_min_precision": 0.9,
    "split_tasks": ["t01"],
    "sft_only_tasks": ["t12", "t14"],
    "many_pass_min": 6,
    "answer_share_budgeted": 1.0,
    "answer_share_whole": 1.0,
    "t06_assigner_share": 1.0,
    "task_share": 1.0,
}


def ok_row(task="t12", text="r", **kw):
    r = {"task": task, "score": 1.0, "finish_reason": "stop", "reasoning": text, "completion": "{}",
         "details": {"precision": 1.0, "recall": 1.0}}
    r.update(kw)
    return r


def bad_row(task="t12"):
    return ok_row(task, score=0.0, details={"precision": 0.0, "recall": 0.0})


def test_legacy_config_is_one_r1_run():
    specs = s4.run_specs({"run_dir": "x", "n_samples": 8, "catalog_flags": "f"})
    assert [r["name"] for r in specs] == ["r1"]
    assert specs[0]["legacy_hash"] and specs[0]["counts_for_rate"] and specs[0]["require_complete"]
    assert s4.many_pass_rate({"many_pass_min": 6}, specs) == 0.75


def test_run_defaults_for_variant_and_teacher():
    specs = s4.run_specs({"runs": [
        {"name": "r2", "dir": "a", "n_samples": 4},
        {"name": "cat", "dir": "b", "n_samples": 4, "prompt_variant": "mitigation_catalog"},
        {"name": "teacher1", "dir": "c", "teacher": True},
    ]})
    r2, cat, te = specs
    assert r2["counts_for_rate"] and not cat["counts_for_rate"] and not te["counts_for_rate"]
    assert not te["require_complete"] and cat["require_complete"]
    with pytest.raises(ValueError):
        s4.run_specs({"runs": [{"name": "a", "dir": "x", "n_samples": 4}, {"name": "a", "dir": "y", "n_samples": 4}]})


def test_multi_matches_legacy_on_one_run():
    """r1 alone: same choice, ranks and hashes as the v1 item_traces."""
    item = {"id": "x", "task": "t12", "answer": "A", "meta": {}}
    runs = {r["name"]: r for r in s4.run_specs({"run_dir": "d", "n_samples": 8})}
    for npass in range(9):
        rows = {s: (ok_row(text=f"r{s}") if s < npass else bad_row()) for s in range(8)}
        old, n_old = s4.item_traces(item, rows, CFG, {("x", 0)})
        new, info = s4.item_traces_multi(item, {("r1", s): r for s, r in rows.items()}, CFG, runs,
                                         {("r1", "x", 0): "catalog_name"}, 0.75)
        assert n_old == info["n_pass"]
        assert [(t["sample_idx"], t["rank"], t["hash"]) for t in old] == [
            (t["sample_idx"], t["rank"], t["hash"]) for t in new]


def test_rate_uses_only_rate_runs_and_priority_orders_runs():
    item = {"id": "x", "task": "t14", "answer": "A", "meta": {}}
    runs = {r["name"]: r for r in s4.run_specs({"runs": [
        {"name": "r2", "dir": "a", "n_samples": 4},
        {"name": "cat", "dir": "b", "n_samples": 4, "prompt_variant": "m", "priority": 1},
    ]})}
    # Original prompt: 1 of 4 passes; catalog run: 4 of 4. Rate 0.25 -> up to 2 traces.
    rep = {("r2", 0): ok_row("t14", "a"), **{("r2", s): bad_row("t14") for s in (1, 2, 3)},
           **{("cat", s): ok_row("t14", f"c{s}") for s in range(4)}}
    tr, info = s4.item_traces_multi(item, rep, CFG, runs, {}, 0.75)
    assert info["rate_n"] == 4 and info["rate_clean"] == 1 and not info["many"]
    assert [t["run"] for t in tr] == ["r2", "cat"]  # the original-prompt reply first
    # The catalog replies alone do not make the item "many".
    rep2 = {**{("r2", s): bad_row("t14") for s in range(4)}, **{("cat", s): ok_row("t14", f"c{s}") for s in range(4)}}
    tr2, info2 = s4.item_traces_multi(item, rep2, CFG, runs, {}, 0.75)
    assert len(tr2) == 2 and {t["run"] for t in tr2} == {"cat"} and info2["rate_n"] == 4


def test_distinct_text_and_exclusions():
    item = {"id": "x", "task": "t12", "answer": "A", "meta": {}}
    runs = {r["name"]: r for r in s4.run_specs({"runs": [{"name": "r2", "dir": "a", "n_samples": 4}]})}
    rep = {("r2", s): ok_row(text="same") for s in range(3)}
    rep[("r2", 3)] = bad_row()
    tr, info = s4.item_traces_multi(item, rep, dict(CFG, traces_many=4, traces_few=4), runs, {}, 0.75)
    assert len(tr) == 1 and info["n_distinct_clean"] == 1 and info["many"]
    ex = {("r2", "x", s): "catalog_name" for s in range(3)}
    tr, info = s4.item_traces_multi(item, rep, CFG, runs, ex, 0.75)
    assert tr == [] and info["n_pass"] == 3 and info["n_clean"] == 0
    assert info["excluded"] == {"catalog_name": 3}


def test_block_references():
    pats = [r"\bthe (provided|given) list\b", r"\breference list\b"]
    assert s4.block_references("Checking the provided list: M1038.", pats) == [pats[0]]
    assert s4.block_references("M1038 is Execution Prevention.", pats) == []


# ---------------------------------------------------------------- end to end on synthetic runs


def write_run(d: Path, items: list[dict], replies: dict[str, list[dict]]) -> None:
    d.mkdir(parents=True)
    (d / "shard_00.jsonl").write_text("".join(json.dumps(it) + "\n" for it in items))
    out = d / "shard_00-1_0"
    out.mkdir()
    with open(out / "predictions_seed42.jsonl", "w") as fo:
        fo.writelines(json.dumps({"id": iid, "sample_idx": s, **r}) + "\n"
                      for iid, rs in replies.items() for s, r in enumerate(rs))


def item(iid, task, answer="A", system="sys"):
    return {"id": iid, "task": task, "answer": answer, "meta": {},
            "prompt": [{"role": "system", "content": system}, {"role": "user", "content": f"q {iid}"}]}


def flags(path: Path, rows: list[tuple[str, int, int]]) -> str:
    path.write_text("".join(json.dumps({"id": i, "sample_idx": s, "n_wrong": w}) + "\n" for i, s, w in rows))
    return str(path)


def test_build_end_to_end(tmp_path):
    t01 = [item(f"t01_{k}", "t01") for k in range(4)]
    r1_rep = {it["id"]: [ok_row("t01", f"{it['id']}{s}") for s in range(2)] for it in t01}
    t14 = [item("t14_a", "t14"), item("t14_b", "t14"), item("t14_rl", "t14")]
    r2_rep = {"t14_a": [ok_row("t14", "a0"), bad_row("t14")], "t14_b": [bad_row("t14")] * 2,
              "t14_rl": [ok_row("t14", "rl0"), ok_row("t14", "rl1")]}
    write_run(tmp_path / "r1", t01, r1_rep)
    write_run(tmp_path / "r2", t14, r2_rep)
    cat_items = [item(i["id"], "t14", system="sys\n\nReference: M1038: Execution Prevention") for i in t14[:2]]
    cat_rep = {"t14_a": [ok_row("t14", "cat a0"), ok_row("t14", "from the provided list")],
               "t14_b": [ok_row("t14", "cat b0"), ok_row("t14", "cat b1 misnamed")]}
    write_run(tmp_path / "cat", cat_items, cat_rep)
    # A teacher run: variable replies per item, and an item from the t01 RL half that must not get a row.
    pool = s4.sft_pool("t01", [i["id"] for i in t01], CFG)
    rl_half = sorted({i["id"] for i in t01} - pool)
    write_run(tmp_path / "teacher1", [t14[1], *[i for i in t01 if i["id"] == rl_half[0]]],
              {"t14_b": [ok_row("t14", "teacher b0", provider="Nebius")],
               rl_half[0]: [ok_row("t01", "teacher rl", provider="mistral")]})
    (tmp_path / "rl.jsonl").write_text(json.dumps({"id": "t14_rl"}) + "\n"
                                       + "".join(json.dumps({"id": i}) + "\n" for i in rl_half))
    r1_flags = [(i, s, 0) for i in pool for s in range(2)]
    cfg = dict(CFG, traces_many=1, traces_few=2, many_pass_rate=0.75, rl_holdout=str(tmp_path / "rl.jsonl"),
               block_reference_patterns=[r"\bthe (provided|given) list\b"], runs=[
                   {"name": "r1", "dir": str(tmp_path / "r1"), "n_samples": 2, "legacy_hash": True,
                    "catalog_flags": flags(tmp_path / "f1", r1_flags)},
                   {"name": "r2", "dir": str(tmp_path / "r2"), "n_samples": 2,
                    "catalog_flags": flags(tmp_path / "f2", [("t14_a", 0, 0), ("t14_rl", 0, 0), ("t14_rl", 1, 0)])},
                   {"name": "cat", "dir": str(tmp_path / "cat"), "n_samples": 2, "priority": 1,
                    "prompt_variant": "mitigation_catalog",
                    "catalog_flags": flags(tmp_path / "f3", [("t14_a", 0, 0), ("t14_a", 1, 0), ("t14_b", 0, 0),
                                                             ("t14_b", 1, 1)])},
                   {"name": "teacher1", "dir": str(tmp_path / "teacher1"), "teacher": True, "priority": 2,
                    "catalog_flags": flags(tmp_path / "f4", [("t14_b", 0, 0), (rl_half[0], 0, 0)])},
               ])
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    build_sft.main(["--config", str(cpath), "--out", str(out)])
    rows = [json.loads(x) for x in (out / "cti_traces.jsonl").read_text().splitlines()]
    got = {(r["id"], r["source"], r["sample_idx"]) for r in rows}
    ids = {r["id"] for r in rows}
    assert "t14_rl" not in ids and rl_half[0] not in ids  # RL holdout and the t01 RL half
    assert ids & set(rl_half) == set()
    assert {i for i in ids if i.startswith("t01")} == pool
    # t14_a: r2 reply first, then the catalog reply that does not refer to the block.
    assert ("t14_a", "r2", 0) in got and ("t14_a", "cat", 0) in got and ("t14_a", "cat", 1) not in got
    # t14_b: the catalog reply that passes the catalog check, then the teacher reply.
    assert ("t14_b", "cat", 0) in got and ("t14_b", "cat", 1) not in got and ("t14_b", "teacher1", 0) in got
    # Teacher rows say which API produced them (from the reply's provider); other rows do not.
    assert {r.get("source_api") for r in rows if r["source"] == "teacher1"} == {"nebius"}
    assert all("source_api" not in r for r in rows if r["source"] != "teacher1")
    # SFT rows of the catalog run keep the original prompt.
    cat_rows = [r for r in rows if r["source"] == "cat"]
    assert cat_rows and all(r["messages"][0]["content"] == "sys" for r in cat_rows)
    rep = json.loads((out / "build_report.json").read_text())
    assert rep["excluded_passing_replies"] == {"block_reference": 1, "catalog_name": 1}
    assert rep["tasks"]["t14"]["rl_holdout_removed"] == 1
    assert not rep["sft_uses_rl_items"] and rep["rl_items_with_rows"] == 0

    # Full-coverage variant (flagged): RL candidates and the t01 RL half get rows too.
    cfg["sft_uses_rl_items"] = True
    cfg["runs"][0]["catalog_flags"] = flags(tmp_path / "f1all", [(i["id"], s, 0) for i in t01 for s in range(2)])
    cpath.write_text(yaml.safe_dump(cfg))
    build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "full")])
    ids_full = {json.loads(x)["id"] for x in (tmp_path / "full" / "cti_traces.jsonl").read_text().splitlines()}
    assert {"t14_rl", *rl_half} <= ids_full and {i["id"] for i in t01} <= ids_full
    rep = json.loads((tmp_path / "full" / "build_report.json").read_text())
    assert rep["sft_uses_rl_items"] and rep["rl_items_with_rows"] == 3


def test_post_cutoff_reason():
    a = {"id": "x", "task": "t12", "rule": "a"}
    b = {"id": "y", "task": "t14", "rule": "b", "allowed": ["M1031"]}
    assert s4.post_cutoff_reason(None, ok_row()) is None
    assert s4.post_cutoff_reason(a, ok_row()) == "post_cutoff_item"
    inside = ok_row("t14", details={"precision": 1.0, "recall": 0.5, "pred": ["M1031"]})
    outside = ok_row("t14", details={"precision": 1.0, "recall": 1.0, "pred": ["M1031", "M1037"]})
    assert s4.post_cutoff_reason(b, inside) is None
    assert s4.post_cutoff_reason(b, outside) == "post_cutoff_mitigation"
    assert s4.post_cutoff_reason(b, ok_row("t14")) == "post_cutoff_unverifiable"
    assert s4.post_cutoff_reason(dict(a, exempt="post_cutoff_id_in_prompt"), ok_row()) is None


def test_build_post_cutoff_switch(tmp_path):
    t12 = [item("t12_old", "t12"), item("t12_new", "t12"), item("t12_given", "t12")]
    t14 = [item("t14_b", "t14")]
    pred = lambda p: {"precision": 1.0, "recall": 1.0, "pred": p}
    write_run(tmp_path / "r2", t12 + t14, {
        "t12_old": [ok_row("t12", "o0"), ok_row("t12", "o1")],
        "t12_new": [ok_row("t12", "n0"), ok_row("t12", "n1")],
        "t12_given": [ok_row("t12", "g0"), ok_row("t12", "g1")],
        "t14_b": [ok_row("t14", "b in", details=pred(["M1031"])),
                  ok_row("t14", "b out", details=pred(["M1031", "M1037"]))]})
    exc = tmp_path / "exc.jsonl"
    exc.write_text(json.dumps({"id": "t12_new", "task": "t12", "rule": "a"}) + "\n"
                   + json.dumps({"id": "t12_given", "task": "t12", "rule": "a",
                                 "exempt": "post_cutoff_id_in_prompt"}) + "\n"
                   + json.dumps({"id": "t14_b", "task": "t14", "rule": "b", "allowed": ["M1031"]}) + "\n")
    allf = [(i, s, 0) for i in ("t12_old", "t12_new", "t12_given", "t14_b") for s in range(2)]
    cfg = dict(CFG, traces_many=2, traces_few=2, many_pass_rate=0.75, block_reference_patterns=["x"],
               runs=[{"name": "r2", "dir": str(tmp_path / "r2"), "n_samples": 2,
                      "catalog_flags": flags(tmp_path / "f", allf)}])
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "off")])
    off = {(json.loads(x)["id"], json.loads(x)["sample_idx"]) for x in (tmp_path / "off" / "cti_traces.jsonl").read_text().splitlines()}
    assert {"t12_new", "t14_b"} <= {i for i, _ in off} and ("t14_b", 1) in off
    cpath.write_text(yaml.safe_dump(dict(cfg, post_cutoff_exclusions=str(exc))))
    build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "on")])
    on = {(json.loads(x)["id"], json.loads(x)["sample_idx"]) for x in (tmp_path / "on" / "cti_traces.jsonl").read_text().splitlines()}
    assert "t12_new" not in {i for i, _ in on} and ("t14_b", 0) in on and ("t14_b", 1) not in on
    assert ("t12_old", 0) in on and ("t12_given", 0) in on  # exempt: the ID is in its own prompt
    rep = json.loads((tmp_path / "on" / "build_report.json").read_text())
    assert rep["excluded_passing_replies"] == {"post_cutoff_label": 3}
    assert rep["post_cutoff"]["excluded_by_task_run"] == {"t12": {"r2": 2}, "t14": {"r2": 1}}
    assert rep["post_cutoff"]["passing_replies_hit"]["t14"] == {"r2": {"post_cutoff_mitigation": 1}}
    assert rep["post_cutoff"]["passing_replies_hit"]["t12"]["r2"] == {
        "post_cutoff_item": 2, "exempt_post_cutoff_id_in_prompt": 2}
    assert rep["post_cutoff"]["items"]["t12:rule_a_exempt"] == 1


def test_build_refuses_unchecked_and_mismatched_prompts(tmp_path):
    write_run(tmp_path / "r2", [item("t14_a", "t14")], {"t14_a": [ok_row("t14", "a")]})
    write_run(tmp_path / "cat", [item("t14_a", "t14", system="other")], {"t14_a": [ok_row("t14", "c")]})
    base = dict(CFG, many_pass_rate=0.75, block_reference_patterns=["x"])
    run_r2 = {"name": "r2", "dir": str(tmp_path / "r2"), "n_samples": 1}
    cpath = tmp_path / "cfg.yaml"
    # No catalog flags on a run.
    cpath.write_text(yaml.safe_dump(dict(base, runs=[run_r2])))
    with pytest.raises(SystemExit, match="catalog_flags"):
        build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "o1")])
    # A chosen reply missing from the flags file.
    cpath.write_text(yaml.safe_dump(dict(base, runs=[dict(run_r2, catalog_flags=flags(tmp_path / "f", []))])))
    with pytest.raises(SystemExit, match="not catalog-checked"):
        build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "o2")])
    # A variant prompt that is not the original plus a system block.
    cpath.write_text(yaml.safe_dump(dict(base, runs=[
        dict(run_r2, catalog_flags=flags(tmp_path / "f", [("t14_a", 0, 0)])),
        {"name": "cat", "dir": str(tmp_path / "cat"), "n_samples": 1, "prompt_variant": "m",
         "catalog_flags": str(tmp_path / "f")}])))
    with pytest.raises(SystemExit, match="differ"):
        build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "o3")])


def test_build_post_cutoff_content_flags(tmp_path):
    """SFT v2.2: flag rows with n_post_cutoff > 0 are never chosen (reason post_cutoff_content);
    a reply already excluded for a catalog name keeps that reason; old flag files change nothing."""
    t12 = [item("t12_a", "t12"), item("t12_b", "t12")]
    write_run(tmp_path / "r2", t12, {"t12_a": [ok_row("t12", "a0"), ok_row("t12", "a1")],
                                     "t12_b": [ok_row("t12", "b0"), ok_row("t12", "b1")]})
    rows = [{"id": "t12_a", "sample_idx": 0, "n_wrong": 0, "n_post_cutoff": 1},
            {"id": "t12_a", "sample_idx": 1, "n_wrong": 0, "n_post_cutoff": 0, "n_post_cutoff_exempt": 1},
            {"id": "t12_b", "sample_idx": 0, "n_wrong": 1, "n_post_cutoff": 2},
            {"id": "t12_b", "sample_idx": 1, "n_wrong": 0}]
    fpath = tmp_path / "f.jsonl"
    fpath.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert s4.load_post_cutoff_content(fpath) == {("t12_a", 0), ("t12_b", 0)}
    cfg = dict(CFG, traces_many=2, traces_few=2, many_pass_rate=0.75, block_reference_patterns=["x"],
               runs=[{"name": "r2", "dir": str(tmp_path / "r2"), "n_samples": 2, "catalog_flags": str(fpath)}])
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "out")])
    got = {(json.loads(x)["id"], json.loads(x)["sample_idx"]) for x in (tmp_path / "out" / "cti_traces.jsonl").read_text().splitlines()}
    assert got == {("t12_a", 1), ("t12_b", 1)}
    rep = json.loads((tmp_path / "out" / "build_report.json").read_text())
    assert rep["excluded_passing_replies"] == {"catalog_name": 1, "post_cutoff_content": 1}
    assert rep["catalog_flags"]["r2"]["post_cutoff_content"] == 2


def test_post_cutoff_hits_exempt_only_the_same_fact():
    import re
    spec = importlib.util.spec_from_file_location("catalog_check", ROOT / "scripts" / "stage4_catalog_check.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    pats = {"new ID": ("definite", re.compile(r"\bTA0112\b")),
            "paired": ("definite", re.compile(r"\bTA0005\b\W{0,4}Stealth\b")),
            "word": ("broad", re.compile(r"\bStealth\b"))}
    hits = cc.post_cutoff_hits([("reasoning", "TA0112 and TA0005 (Stealth)"), ("reply", "{}")],
                               "The tactic TA0112 is given.", pats)
    by = {(h["pattern"], h["in_prompt"]) for h in hits}
    assert ("new ID", True) in by and ("paired", False) in by and ("word", False) in by
    hits = cc.post_cutoff_hits([("reply", "TA0005: Stealth")], "Map to TA0005 (Stealth).", pats)
    assert all(h["in_prompt"] for h in hits if h["pattern"] == "paired")


def test_post_cutoff_hits_exempt_case_insensitive_echo():
    import re
    spec = importlib.util.spec_from_file_location("catalog_check", ROOT / "scripts" / "stage4_catalog_check.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    pats = {"name": ("definite", re.compile(r"\bDefense Impairment\b"))}
    hits = cc.post_cutoff_hits([("reasoning", "### Defense Impairment")], "Rule: exfiltration following defense impairment", pats)
    assert hits and all(h["in_prompt"] for h in hits)


def test_build_hinted_run(tmp_path):
    """v2.2h: a hinted teacher run ranks after the others, fills only items with no unhinted
    clean reply, writes hinted: true, never counts for the rate, and refuses a run/reply mismatch."""
    t12 = [item("t12_a", "t12"), item("t12_b", "t12")]
    write_run(tmp_path / "r2", t12, {"t12_a": [ok_row("t12", "a0"), bad_row()], "t12_b": [bad_row(), bad_row()]})
    write_run(tmp_path / "th", t12, {"t12_a": [ok_row("t12", "hint a", provider="mistral", hinted=True)],
                                     "t12_b": [ok_row("t12", "hint b", provider="mistral", hinted=True)]})
    f2 = flags(tmp_path / "f2.jsonl", [("t12_a", 0, 0)])
    fh = flags(tmp_path / "fh.jsonl", [("t12_a", 0, 0), ("t12_b", 0, 0)])
    run_h = {"name": "teacher_hint1", "dir": str(tmp_path / "th"), "teacher": True, "hinted": True,
             "priority": 3, "catalog_flags": fh}
    cfg = dict(CFG, traces_many=1, traces_few=1, many_pass_rate=0.75, block_reference_patterns=["x"],
               runs=[{"name": "r2", "dir": str(tmp_path / "r2"), "n_samples": 2, "catalog_flags": f2}, run_h])
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "out")])
    rows = [json.loads(x) for x in (tmp_path / "out" / "cti_traces.jsonl").read_text().splitlines()]
    got = {(r["id"], r["source"], r.get("hinted")) for r in rows}
    assert got == {("t12_a", "r2", None), ("t12_b", "teacher_hint1", True)}
    rep = json.loads((tmp_path / "out" / "build_report.json").read_text())
    assert rep["tasks"]["t12"]["per_run"]["teacher_hint1"]["passing_not_excluded"] == 2
    assert rep["tasks"]["t12"]["per_run"]["teacher_hint1"]["excluded"] == {}
    assert s4.run_specs({"runs": [run_h]})[0]["counts_for_rate"] is False
    # A hinted run that would count for the rate, and replies that do not match the run's switch.
    with pytest.raises(ValueError):
        s4.run_specs({"runs": [{**run_h, "counts_for_rate": True}]})
    cpath.write_text(yaml.safe_dump(dict(cfg, runs=[cfg["runs"][0], {**run_h, "hinted": False}])))
    with pytest.raises(SystemExit):
        build_sft.main(["--config", str(cpath), "--out", str(tmp_path / "out2")])


def test_assembly_schema_hinted():
    spec = importlib.util.spec_from_file_location("assemble", ROOT / "scripts" / "stage4_assemble_sft.py")
    asm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(asm)
    row = {"id": "a", "task": "t12", "source": "teacher_hint1", "sample_idx": 0, "source_api": "mistral",
           "messages": [{"role": "user", "content": "q", "reasoning": None},
                        {"role": "assistant", "content": "{}", "reasoning": "r"}]}
    assert asm.check_row({**row, "hinted": True}) is None
    assert asm.check_row({**row, "hinted": False})


def test_hold_and_add_hinted():
    """Option C: held traces stay, hinted ones fill after them up to the task share with the other
    tasks at their held sizes; a held trace that is missing is an error."""
    def tr(t, i, run, hinted=False):
        return {"id": f"{t}_{i}", "task": t, "run": run, "sample_idx": 0, "rank": 0, "hash": f"{i:04d}",
                "gold": f"g{i}", "assigner": None, "hinted": hinted}
    t12 = [tr("t12", i, "r2") for i in range(16)]
    t14 = [tr("t14", i, "teacher1") for i in range(2)] + [tr("t14", 10 + i, "teacher_hint1", True) for i in range(5)]
    held = [{"source": x["run"], "id": x["id"], "sample_idx": 0, "task": x["task"]} for x in t12 + t14[:2]]
    cfg = dict(CFG, task_share=0.2)
    final, limits = s4.hold_and_add_hinted({"t12": t12, "t14": t14}, cfg, held)
    assert final["t12"] == t12 and limits == {"t14": 4}
    assert [x["id"] for x in final["t14"]] == ["t14_0", "t14_1", "t14_10", "t14_11"]
    with pytest.raises(ValueError):
        s4.hold_and_add_hinted({"t12": t12[:-1], "t14": t14}, cfg, held)


def test_hold_and_add_hinted_joint_limit():
    """Two tasks with hinted traces share one limit L, the largest with L <= 20% of the final total;
    the single-task case keeps its closed form, and a task without room (held at its limit) adds none."""
    def tr(t, i, run, hinted=False):
        return {"id": f"{t}_{i}", "task": t, "run": run, "sample_idx": 0, "rank": 0, "hash": f"{i:04d}",
                "gold": f"g{i}", "assigner": None, "hinted": hinted}
    t04 = [tr("t04", i, "r2") for i in range(40)]
    t12 = [tr("t12", i, "r2") for i in range(8)] + [tr("t12", 100 + i, "teacher_hint1", True) for i in range(30)]
    t14 = [tr("t14", i, "r2") for i in range(4)] + [tr("t14", 100 + i, "teacher_hint1", True) for i in range(30)]
    held = [{"source": x["run"], "id": x["id"], "sample_idx": 0, "task": x["task"]}
            for x in t04 + t12[:8] + t14[:4]]
    cfg = dict(CFG, task_share=0.2)
    final, limits = s4.hold_and_add_hinted({"t04": t04, "t12": t12, "t14": t14}, cfg, held)
    total = sum(len(v) for v in final.values())
    lim = limits["t12"]
    assert limits["t14"] == lim and len(final["t04"]) == 40
    assert len(final["t12"]) == len(final["t14"]) == lim <= total * 0.2 < lim + 1 + 0.4
    assert {x["id"] for x in final["t12"][:8]} == {x["id"] for x in t12[:8]}


def test_load_id_lists_globs_and_fails_closed(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps({"id": "x"}) + "\n" + json.dumps({"id": "y"}) + "\n")
    (tmp_path / "shard_00.jsonl").write_text(json.dumps({"id": "z"}) + "\n")
    (tmp_path / "shard_01.jsonl").write_text(json.dumps({"id": "y"}) + "\n\n")
    ids, files = s4.load_id_lists(str(tmp_path / "a.jsonl"))
    assert ids == {"x", "y"} and files == {str(tmp_path / "a.jsonl"): 2}
    ids, files = s4.load_id_lists([str(tmp_path / "a.jsonl"), str(tmp_path / "shard_??.jsonl")])
    assert ids == {"x", "y", "z"} and len(files) == 3
    with pytest.raises(ValueError):
        s4.load_id_lists([str(tmp_path / "a.jsonl"), str(tmp_path / "missing_*.jsonl")])


def test_build_t20_t21_rl_lists_item_ids_and_tokens(tmp_path):
    """t20 and t21 pass rules, the t21 cap key, several RL lists, item_ids.jsonl and token sums."""
    def mcq(iid, letter, aid):
        it = item(iid, "t21", answer=json.dumps({"choice": letter}))
        it["meta"] = {"extra": {"answer_id": aid}}
        return it

    t21 = [mcq(f"t21_{k}", "ABCD"[k % 4], f"T{k:04d}") for k in range(8)]
    t20 = [item("t20_a", "t20", answer='{"entities": []}'), item("t20_b", "t20", answer='{"entities": [1]}'),
           item("t20_rl", "t20", answer='{"entities": [2]}')]
    use = {"prompt_tokens": 10, "completion_tokens": 30, "reasoning_tokens": 25}
    rep = {it["id"]: [ok_row("t21", f"{it['id']}{s}", usage=use) for s in range(2)] for it in t21}
    rep["t21_0"] = [ok_row("t21", "w0", score=0.0, usage=use), ok_row("t21", "w1", score=0.0, usage=use)]
    rep["t20_a"] = [ok_row("t20", "a0", usage=use), ok_row("t20", "a1", score=0.5, usage=use)]
    rep["t20_b"] = [ok_row("t20", "b0", score=0.8, usage=use), ok_row("t20", "b1", score=0.6, usage=use)]
    rep["t20_rl"] = [ok_row("t20", "rl0", usage=use), ok_row("t20", "rl1", usage=use)]
    write_run(tmp_path / "r5", t21 + t20, rep)
    (tmp_path / "rl1.jsonl").write_text(json.dumps({"id": "t21_7"}) + "\n")
    (tmp_path / "rlfull").mkdir()
    (tmp_path / "rlfull" / "shard_00.jsonl").write_text(json.dumps({"id": "t20_rl"}) + "\n")
    fl = [(i, s, 0) for i in rep for s in range(2)]
    cfg = dict(CFG, traces_many=1, traces_few=2, many_pass_rate=0.75, t20_min_f1=0.8,
               sft_only_tasks=["t20", "t21"], answer_share_budgeted=0.05,
               answer_cap_key={"t21": "answer_id"}, answer_share_by_task={"t20": 1.0},
               rl_holdout=[str(tmp_path / "rl1.jsonl"), str(tmp_path / "rlfull" / "shard_??.jsonl")],
               runs=[{"name": "r5", "dir": str(tmp_path / "r5"), "n_samples": 2,
                      "catalog_flags": flags(tmp_path / "f5", fl)}])
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "out"
    build_sft.main(["--config", str(cpath), "--out", str(out)])
    rows = [json.loads(x) for x in (out / "cti_traces.jsonl").read_text().splitlines()]
    ids = {r["id"] for r in rows}
    # t21_0 is never correct, t21_7 and t20_rl are held out; t20_b passes only at F1 0.8.
    assert ids == {f"t21_{k}" for k in range(1, 7)} | {"t20_a", "t20_b"}
    assert {(r["id"], r["sample_idx"]) for r in rows if r["task"] == "t20"} == {("t20_a", 0), ("t20_b", 0)}
    got = [json.loads(x) for x in (out / "item_ids.jsonl").read_text().splitlines()]
    assert [g["id"] for g in got] == sorted(ids) and {g["task"] for g in got} == {"t20", "t21"}
    rep_ = json.loads((out / "build_report.json").read_text())
    assert rep_["rl_holdout"]["items"] == 2 and len(rep_["rl_holdout"]["files"]) == 2
    assert rep_["tasks"]["t20"]["rl_holdout_removed"] == 1 and rep_["tasks"]["t21"]["rl_holdout_removed"] == 1
    n = len(rows)
    assert rep_["tokens_final"] == {"rows": n, "prompt": 10 * n, "completion": 30 * n, "reasoning": 25 * n,
                                    "reply": 5 * n}
    t21s = rep_["tasks"]["t21"]
    # Every t21 item passes 2 of 2, so one trace each; distinct answer_id values keep all of them
    # (the letters A to D under a 5% cap would keep 4).
    assert t21s["removed_by_answer_caps"] == 0 and t21s["traces_final"] == 6
    assert t21s["items_by_traces_final"] == {"1": 6}
    assert t21s["tokens_final_by_run"]["r5"]["rows"] == 6
