"""Tests for scripts/scaleup_push_hub.py: path guard, README config editing, sharding and the
JSONL to Parquet round trip. Synthetic data only; nothing touches the Hub."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("scaleup_push_hub", ROOT / "scripts" / "scaleup_push_hub.py")
hp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = hp
spec.loader.exec_module(hp)

README = """---
license: other
pretty_name: CyberCTI SFT
private: true
---

# CyberCTI SFT

Old body line.
"""


def test_forbidden_paths():
    assert hp.forbidden("$PROJECT_DIR/x/outputs/scaleup/web/full/seeds.jsonl")
    assert hp.forbidden("outputs/scaleup/web/x.jsonl")
    assert hp.forbidden("/a/b/raw_local_never_publish/seeds.jsonl")
    assert hp.forbidden("sft_stage2/v3a/raw_local_never_publish.jsonl")
    assert not hp.forbidden("$PROJECT_DIR/x/outputs/scaleup/midtrain_v2/final/v2d_g30/midtrain-00000.jsonl")
    assert not hp.forbidden("midtrain/v2/g30/train-00000-of-00002.parquet")


def test_add_configs_keeps_old_text_and_appends():
    out = hp.add_configs(README, [("rlvr_v2", "rlvr/v2/data")], "## New\n\nText.\n")
    fm = yaml.safe_load(hp.FM.match(out).group(1))
    assert fm["license"] == "other" and fm["private"] is True
    assert fm["configs"] == [{"config_name": "rlvr_v2",
                              "data_files": [{"split": "train", "path": "rlvr/v2/data/*.parquet"}]}]
    assert "# CyberCTI SFT\n\nOld body line." in out and out.endswith("## New\n\nText.\n")
    # A second run adds to the list and refuses a name already there.
    out2 = hp.add_configs(out, [("sft_stage2_v3a", "sft_stage2/v3a/data")], "## Part 2\n")
    names = [c["config_name"] for c in yaml.safe_load(hp.FM.match(out2).group(1))["configs"]]
    assert names == ["rlvr_v2", "sft_stage2_v3a"]
    assert out2.startswith("---\nlicense: other\npretty_name: CyberCTI SFT\nprivate: true\nconfigs:\n")
    assert "## New\n\nText.\n\n## Part 2\n" in out2
    with pytest.raises(SystemExit):
        hp.add_configs(out2, [("rlvr_v2", "x")], "## again\n")


def test_add_configs_refuses_configs_not_last():
    bad = "---\nconfigs:\n- config_name: a\n  data_files: a/*.parquet\nlicense: other\n---\nbody\n"
    with pytest.raises(SystemExit):
        hp.add_configs(bad, [("b", "b")], "x")
    with pytest.raises(SystemExit):
        hp.add_configs("no front matter\n", [("b", "b")], "x")


def test_plan_shards_even_split():
    sizes = [10] * 100
    assert hp.plan_shards(sizes, ratio=1.0, target=1000) == [0]
    assert hp.plan_shards(sizes, ratio=1.0, target=250) == [0, 25, 50, 75]
    assert hp.plan_shards(sizes, ratio=2.0, target=250) == [0, 50]


def _spec(tmp_path: Path, rows: list[dict], kind: str = "rlvr") -> hp.Spec:
    src = tmp_path / "src.jsonl"
    with open(src, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return hp.Spec("t", hp.SFT_REPO, "g", "g/data", kind, [src], lambda s: [],
                   stat_cols=("task",))


def test_round_trip_fills_nulls_and_keeps_strings(tmp_path):
    rows = [
        {"id": "a", "task": "t04", "prompt": [{"role": "user", "content": "hi there"}],
         "reward_ref": json.dumps({"answer": "x"}), "base_n_pass": None, "base_n": None,
         "answer": "x", "source": "s", "bucket": "cti"},
        {"id": "b", "task": "general_math",
         "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}],
         "reward_ref": "{}", "base_n_pass": 2, "base_n": 4, "answer": "42", "source": "s"},
    ]
    s = _spec(tmp_path, rows)
    schema = hp._schemas()["rlvr"]
    conv = hp.convert(s, schema, tmp_path / "out", target=1 << 20)
    assert conv["rows"] == 2 and conv["verify"]["mismatches"] == 0
    assert conv["stats"]["task"] == {"t04": 1, "general_math": 1}
    import pyarrow.parquet as pq

    t = pq.read_table(tmp_path / "out" / conv["shards"][0]["file"])
    assert t.schema.equals(schema)
    got = t.to_pylist()
    assert [r["id"] for r in got] == ["a", "b"]
    assert got[0]["prompt"][0] == {"role": "user", "content": "hi there", "reasoning": None}
    assert got[1]["bucket"] is None and isinstance(got[0]["reward_ref"], str)
    # No overwrite of staged shards.
    with pytest.raises(SystemExit):
        hp.convert(s, schema, tmp_path / "out", target=1 << 20)


def test_unknown_keys_and_duplicate_ids_stop(tmp_path):
    schema = hp._schemas()["rlvr"]
    s = _spec(tmp_path, [{"id": "a", "task": "t", "surprise": 1}])
    with pytest.raises(SystemExit):
        hp.scan(s, schema)
    s = _spec(tmp_path, [{"id": "a", "prompt": [{"role": "user", "content": "x", "tool_calls": []}]}])
    with pytest.raises(SystemExit):
        hp.scan(s, schema)
    s = _spec(tmp_path, [{"id": "a"}, {"id": "a"}])
    with pytest.raises(SystemExit):
        hp.scan(s, schema)


def test_report_checks(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text('{"id": "x"}\n', encoding="utf-8")
    sha = hp.sha256_file(f)
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps({"outputs": {"a.jsonl": {"rows": 1, "sha256": sha}}}), encoding="utf-8")
    s = hp.Spec("t", hp.SFT_REPO, "g", "g/d", "sft", [f], lambda s: [])
    assert hp.check_against(None, rep)(s) == []
    rep.write_text(json.dumps({"outputs": {"a.jsonl": {"sha256": "0" * 64}}}), encoding="utf-8")
    assert hp.check_against(None, rep)(s)
    ov = tmp_path / "overlap.json"
    assert hp.zero_overlap(ov)(s)  # missing file
    ov.write_text('{"zero_overlap": false}', encoding="utf-8")
    assert hp.zero_overlap(ov)(s)
    ov.write_text('{"zero_overlap": true}', encoding="utf-8")
    assert hp.both(hp.zero_overlap(ov), hp.check_against(None, rep))(s) == hp.check_against(None, rep)(s)


def test_nebius_note_only_when_rows_exist():
    s = hp.Spec("sft_stage2_v3a", hp.SFT_REPO, "g", "g/d", "sft", [], lambda s: [])
    assert hp.nebius_text([(s, {"source_api": {"mistral": 3}})]) == ""
    text = hp.nebius_text([(s, {"source_api": {"nebius": 2920, "mistral": 1}})])
    assert "2,920" in text and "must not be made public" in text


def test_web_split_requires_tier2_synthesis_only():
    ok = {"cross": {"source|form": {"web:cisa.gov|qa": 3, "web:securelist.com|synthesis": 2, "nvd|qa": 9}}}
    assert hp.web_split(ok) == {"tier1": {"qa": 3}, "tier2": {"synthesis": 2}}
    bad = {"cross": {"source|form": {"web:securelist.com|lesson": 1}}}
    with pytest.raises(SystemExit):
        hp.web_split(bad)


def test_sft_specs_v3a_unchanged_and_v3_layout(tmp_path):
    sp = hp.specs(tmp_path)
    # v3a is on the Hub: same configs, folders, extras and checks as when it was pushed.
    a2 = sp["sft_stage2_v3a"]
    assert (a2.group, a2.folder, a2.unique, a2.cross, a2.previous) == (
        "sft_stage2/v3a", "sft_stage2/v3a/data", None, (), None)
    assert [h for _, h in a2.extras] == ["sft_stage2/v3a/token_cap_report.json",
                                         "sft_stage2/v3a/assembly_report.json",
                                         "sft_stage2/v3a/overlap_id_check.json"]
    assert a2.sources == [tmp_path / "sft_stage2/final/cti_traces_v3a-tok25/sft_train.jsonl"]
    a1 = sp["sft_stage1_v3a"]
    assert a1.folder == "sft_stage1/v3a/main" and [h for _, h in a1.extras] == [
        "sft_stage1/v3a/report.json", "sft_stage1/v3a/overlap_v3a.json"]
    assert a1.extras[1][0] == tmp_path / "tmp/overlap_v3a.json"
    a1c = sp["sft_stage1_v3a_annoctr_cc_by_sa"]
    assert (a1c.folder, a1c.licence, a1c.extras, a1c.stat_cols) == (
        "sft_stage1/v3a/annoctr_cc_by_sa", "cc-by-sa-4.0", [], ("task", "source", "reasoning_effort"))
    assert "sft_stage2_v3a_annoctr_cc_by_sa" not in sp
    # v3: four new configs in new folders; the CC-BY-SA ones apart.
    want = {"sft_stage2_v3": ("sft_stage2/v3", "sft_stage2/v3/data", "other"),
            "sft_stage2_v3_annoctr_cc_by_sa": ("sft_stage2/v3", "sft_stage2/v3/annoctr_cc_by_sa", "cc-by-sa-4.0"),
            "sft_stage1_v3": ("sft_stage1/v3", "sft_stage1/v3/main", "other"),
            "sft_stage1_v3_annoctr_cc_by_sa": ("sft_stage1/v3", "sft_stage1/v3/annoctr_cc_by_sa", "cc-by-sa-4.0")}
    for name, (g, f, lic) in want.items():
        s = sp[name]
        assert (s.config, s.repo, s.group, s.folder, s.kind, s.licence) == (name, hp.SFT_REPO, g, f, "sft", lic)
        assert s.group in hp.CARDS and s.group in hp.EXTRA_NOTICES
    cc2 = sp["sft_stage2_v3_annoctr_cc_by_sa"]
    assert cc2.sources == [tmp_path / "sft_stage2_cc/final/cti_traces_v3/sft_train.jsonl"]
    assert cc2.report == tmp_path / "sft_stage2_cc/final/cti_traces_v3/assembly_report.json"
    assert cc2.unique == ("id", "sample_idx") and "source_api" in cc2.stat_cols
    assert sp["sft_stage2_v3"].previous == (
        "v3a", tmp_path / "sft_stage2/final/cti_traces_v3a-tok25/token_cap_report.json")
    assert sp["sft_stage1_v3"].previous == ("v3a", tmp_path / "sft_stage1_v3a/report.json")
    assert sp["sft_stage1_v3"].sources == [tmp_path / "sft_stage1_v3/sft_stage1.jsonl"]
    # Every v3 Hub path is new, unique and under a v3 folder; the overlap report is in both groups.
    hubs = [h for n in want for _, h in sp[n].extras] + [sp[n].folder + "/x.parquet" for n in want]
    assert len(hubs) == len(set(hubs)) and all("/v3/" in h for h in hubs)
    assert "sft_stage2/v3/overlap_v3.json" in hubs and "sft_stage1/v3/overlap_v3.json" in hubs
    # The Stage 2 AnnoCTR check needs both its assembly report and the overlap gate.
    probs = cc2.check(cc2)
    assert any("assembly_report.json is missing" in p for p in probs)
    assert any("overlap_v3.json is missing" in p for p in probs)


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    return path


def test_check_assembly(tmp_path):
    src = _jsonl(tmp_path / "cc/sft_train.jsonl", [{"id": "a", "task": "t20"}, {"id": "a", "task": "t20"}])
    asm = tmp_path / "cc/assembly_report.json"
    good = {"output": {"path": str(src), "sha256": hp.sha256_file(src)}, "counts": {"rows": 2},
            "git_dirty": False}
    s = hp.Spec("c", hp.SFT_REPO, "g", "g/d", "sft", [src], lambda s: [])
    assert hp.check_assembly(asm)(s) == [f"{asm} is missing"]
    asm.write_text(json.dumps(good), encoding="utf-8")
    assert hp.check_assembly(asm)(s) == []
    for change in ({"output": {"path": str(src), "sha256": "0" * 64}}, {"counts": {"rows": 3}},
                   {"git_dirty": True},
                   {"output": {"path": "/elsewhere.jsonl", "sha256": good["output"]["sha256"]}}):
        asm.write_text(json.dumps({**good, **change}), encoding="utf-8")
        assert len(hp.check_assembly(asm)(s)) == 1


def test_overlap_lists(tmp_path):
    src = _jsonl(tmp_path / "s.jsonl", [{"id": "a"}, {"id": "b"}])
    ov = tmp_path / "overlap.json"
    s = hp.Spec("c", hp.SFT_REPO, "g", "g/d", "sft", [src], lambda s: [])
    ov.write_text(json.dumps({"files": {"stage2_cc": str(src)}, "rows": {"stage2_cc": 2}}), encoding="utf-8")
    assert hp.overlap_lists(ov)(s) == []
    ov.write_text(json.dumps({"files": {"stage2_cc": str(src)}, "rows": {"stage2_cc": 1}}), encoding="utf-8")
    assert hp.overlap_lists(ov)(s)
    ov.write_text(json.dumps({"files": {"stage2": "/other.jsonl"}, "rows": {"stage2": 2}}), encoding="utf-8")
    assert hp.overlap_lists(ov)(s)


V3A_LICENSE = """# Licence of this folder

The rows in this folder (`sft_stage1_v3a_annoctr_cc_by_sa`) are derived from AnnoCTR
(Lange et al., Bosch Center for AI), licensed under the Creative Commons Attribution-ShareAlike
4.0 International licence (CC-BY-SA-4.0), https://creativecommons.org/licenses/by-sa/4.0/.
The derived rows are shared under the same licence. Keep them apart from the other configs:
a dataset or model data file that includes them must also be shared under CC-BY-SA-4.0.
"""


def test_cc_by_sa_text_per_config(tmp_path):
    sp = hp.specs(tmp_path)
    assert hp.cc_by_sa_text(sp["sft_stage1_v3a_annoctr_cc_by_sa"]) == V3A_LICENSE
    t1 = hp.cc_by_sa_text(sp["sft_stage1_v3_annoctr_cc_by_sa"])
    assert "(`sft_stage1_v3_annoctr_cc_by_sa`)" in t1 and "traces" not in t1
    t2 = hp.cc_by_sa_text(sp["sft_stage2_v3_annoctr_cc_by_sa"])
    assert "(`sft_stage2_v3_annoctr_cc_by_sa`)" in t2 and "Gemma 4 reasoning traces on t20" in t2


def test_api_counts_and_root_section(tmp_path):
    c = {"rows": 10, "source_api": {"nebius": 3, "mistral": 2}, "shards": [{"file": "a.parquet", "rows": 10}]}
    assert hp.api_counts(c) == "nebius 3, mistral 2, null 5"
    assert hp.api_counts({"rows": 4, "source_api": {}}) == "nebius 0, mistral 0, null 4"
    sp = hp.specs(tmp_path)
    empty = {"rows": 4, "source_api": {}, "shards": [{"file": "a.parquet", "rows": 4}]}
    items = [(sp["sft_stage2_v3"], c), (sp["sft_stage2_v3_annoctr_cc_by_sa"], empty),
             (sp["sft_stage1_v3"], empty), (sp["sft_stage1_v3_annoctr_cc_by_sa"], empty)]
    text = hp.root_section(items, "2026-12-10")
    assert text.startswith("## SFT v3 Parquet configs (scale-up v2, added 2026-12-10)")
    assert "SFT v3 is the version used for training" in text and "r6cc" in text
    assert "`sft_stage2_v3_annoctr_cc_by_sa`, `sft_stage1_v3_annoctr_cc_by_sa` are licensed" in text
    assert "3 in `sft_stage2_v3`" in text and "must not be made public" in text
    assert 'load_dataset("RISys-Lab/CyberCTI-SFT", "sft_stage1_v3_annoctr_cc_by_sa", split="train")' in text
    one = hp.root_section([(sp["rlvr_v2"], empty)], "2026-12-10")
    assert one.startswith("## Parquet configs (scale-up v2, added 2026-12-10)\n\nEach config")


# ---------------------------------------------------------------------------- later configs (Dec 10)

LATER = ["sft_stage2_v3c", "sft_stage2_v3c_annoctr_cc_by_sa", "sft_stage2_v4", "rlvr_v3",
         "midtrain_v2_g30_postcut", "midtrain_knowledge_v1_mix_postcut", "sft_stage1_v3_main_split",
         "sft_stage1_v3_annoctr_cc_by_sa_off"]
PUSHED = ["midtrain_v2_g30", "midtrain_v2_full", "rlvr_v2", "sft_stage2_v3a", "sft_stage1_v3a",
          "sft_stage1_v3a_annoctr_cc_by_sa", "sft_stage2_v3", "sft_stage2_v3_annoctr_cc_by_sa",
          "sft_stage1_v3", "sft_stage1_v3_annoctr_cc_by_sa"]


def test_later_specs_are_new_and_read_nothing(tmp_path):
    sp = hp.specs(tmp_path)  # nothing exists under tmp_path
    assert set(LATER) <= set(sp) and set(PUSHED) <= set(sp)
    # New config names, and no group, folder or extra path shared with a config already on the Hub.
    old_hubs = {h for n in PUSHED for _, h in sp[n].extras} | {sp[n].folder for n in PUSHED}
    old_groups = {sp[n].group for n in PUSHED}
    for n in LATER:
        s = sp[n]
        assert n not in PUSHED and s.group not in old_groups and s.folder not in old_hubs
        assert all(h not in old_hubs for _, h in s.extras)
        assert all(not hp.forbidden(p) for p in s.sources)
        assert s.group in hp.CARDS and s.group in hp.EXTRA_NOTICES
    assert "RLVR v3" in hp.EXTRA_NOTICES["rlvr/v3"] and "RLVR v2" not in hp.EXTRA_NOTICES["rlvr/v3"]
    assert "annoctr_cc_by_sa_off folders" in hp.EXTRA_NOTICES["sft_stage1/v3/annoctr_cc_by_sa_off"]
    assert {n for n in LATER if sp[n].optional} == {"sft_stage2_v4", "rlvr_v3"}
    assert not any(sp[n].optional for n in PUSHED)
    v3c, cc = sp["sft_stage2_v3c"], sp["sft_stage2_v3c_annoctr_cc_by_sa"]
    assert v3c.sources == [tmp_path / "sft_stage2/final/cti_traces_v3c-tok25/sft_train.jsonl"]
    assert cc.sources == [tmp_path / "sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl"]
    assert (v3c.folder, cc.folder, cc.licence) == ("sft_stage2/v3c/data", "sft_stage2/v3c/annoctr_cc_by_sa",
                                                   "cc-by-sa-4.0")
    assert sp["sft_stage2_v4"].sources == [tmp_path / "sft_stage2/final/cti_traces_v4-tok25/sft_train.jsonl"]
    assert sp["rlvr_v3"].sources == [tmp_path / "rl_v3/train/train_items.jsonl"]
    assert sp["midtrain_v2_g30_postcut"].repo == hp.MIDTRAIN_REPO and sp["rlvr_v3"].repo == hp.SFT_REPO
    # Each Modal folder is its own group, so no card or NOTICE path of the earlier folders is reused.
    for n in LATER[4:]:
        assert sp[n].group == sp[n].folder
    # Pushed specs are unchanged by the new ones.
    assert sp["sft_stage2_v3"].folder == "sft_stage2/v3/data"


def test_optional_missing_source_skips_before_any_hub_call(tmp_path, capsys, monkeypatch):
    real = hp.specs
    monkeypatch.setattr(hp, "specs", lambda: real(tmp_path))  # an empty output tree: no v4, no RL v3 yet
    hp.main(["--config", "sft_stage2_v4", "--config", "rlvr_v3", "--staging", str(tmp_path / "stg")])
    out = capsys.readouterr().out
    assert "skipped sft_stage2_v4" in out and "skipped rlvr_v3" in out and "nothing to stage" in out
    assert not (tmp_path / "stg").exists()


def test_drop_only_and_sums(tmp_path):
    base = tmp_path / "b.jsonl"
    base.write_bytes(b'{"id": "a"}\n{"id": "b"}\n{"id": "a"}\n{"id": "c"}\n')
    ok = tmp_path / "ok.jsonl"
    ok.write_bytes(b'{"id": "a"}\n{"id": "a"}\n{"id": "c"}\n')
    bad_order = tmp_path / "order.jsonl"
    bad_order.write_bytes(b'{"id": "c"}\n{"id": "a"}\n')
    edited = tmp_path / "edit.jsonl"
    edited.write_bytes(b'{"id":"a"}\n')
    assert hp.is_drop_only(base, ok) == 3 == hp._count(ok)
    assert hp.is_drop_only(base, bad_order) < hp._count(bad_order)
    assert hp.is_drop_only(base, edited) == 0
    sums = tmp_path / "SHA256SUMS"
    s = hp.Spec("t", hp.SFT_REPO, "g", "g/d", "sft", [ok], lambda s: [])
    sums.write_text(f"{hp.sha256_file(ok)}  ok.jsonl\n", encoding="utf-8")
    assert hp.check_sums(sums)(s) == []
    sums.write_text(f"{'0' * 64}  ok.jsonl\n", encoding="utf-8")
    assert hp.check_sums(sums)(s) and hp.check_sums(tmp_path / "none")(s)


def test_check_v3c_and_postcut(tmp_path):
    base = _jsonl(tmp_path / "v3/sft_train.jsonl", [{"id": "a"}, {"id": "b"}, {"id": "c"}])
    src = _jsonl(tmp_path / "v3c/sft_train.jsonl", [{"id": "a"}, {"id": "c"}])
    sha = hp.sha256_file(src)
    rep = tmp_path / "v3c/report.json"
    node = {"input": {"sha256": hp.sha256_file(base), "rows": 3},
            "output": {"path": str(src), "sha256": sha, "rows": 2}}
    rep.write_text(json.dumps(node), encoding="utf-8")
    sums = tmp_path / "v3c/SHA256SUMS"
    sums.write_text(f"{sha}  sft_train.jsonl\n", encoding="utf-8")
    s = hp.Spec("c", hp.SFT_REPO, "g", "g/d", "sft", [src], lambda s: [])
    assert hp.check_v3c(rep, sums, "main", base)(s) == []
    rep.write_text(json.dumps({"cc": node}), encoding="utf-8")
    assert hp.check_v3c(rep, sums, "cc", base)(s) == []
    bad = {**node, "input": {"sha256": "0" * 64, "rows": 3}}
    rep.write_text(json.dumps(bad), encoding="utf-8")
    assert len(hp.check_v3c(rep, sums, "main", base)(s)) == 1
    # A v3c file with a line that is not in v3 is not drop-only.
    src2 = _jsonl(tmp_path / "v3c/other.jsonl", [{"id": "a"}, {"id": "new"}])
    s2 = hp.Spec("c", hp.SFT_REPO, "g", "g/d", "sft", [src2], lambda s: [])
    node2 = {**node, "output": {"path": str(src2), "sha256": hp.sha256_file(src2), "rows": 2}}
    rep.write_text(json.dumps(node2), encoding="utf-8")
    sums.write_text(f"{hp.sha256_file(src2)}  other.jsonl\n", encoding="utf-8")
    assert any("drop-only" in p for p in hp.check_v3c(rep, sums, "main", base)(s2))
    # Post-cutoff folder: the shard is a drop-only copy of the report's source shard.
    sd = tmp_path / "srcdir"
    _jsonl(sd / "midtrain-00000.jsonl", [{"id": "a"}, {"id": "b"}])
    shard = _jsonl(tmp_path / "pc/midtrain-00000.jsonl", [{"id": "a"}])
    pr = tmp_path / "pc/report.json"
    srcs = {"midtrain-00000.jsonl": hp.sha256_file(sd / "midtrain-00000.jsonl")}
    pr.write_text(json.dumps({"src_dir": str(sd), "rows_kept": 1, "git_dirty": False, "sources": srcs}),
                  encoding="utf-8")
    sp = hp.Spec("m", hp.MIDTRAIN_REPO, "g", "g/d", "midtrain", [shard], lambda s: [])
    assert hp.check_postcut(pr)(sp) == []
    pr.write_text(json.dumps({"src_dir": str(sd), "rows_kept": 2, "git_dirty": False, "sources": srcs}),
                  encoding="utf-8")
    assert hp.check_postcut(pr)(sp)


def test_check_v4_and_rl_v3(tmp_path):
    v3c = _jsonl(tmp_path / "v3c.jsonl", [{"id": "a"}])
    v4 = _jsonl(tmp_path / "v4/sft_train.jsonl", [{"id": "a"}])
    rep = tmp_path / "v4/swap_report.json"
    good = {"v4": {"path": str(v4), "sha256": hp.sha256_file(v4), "rows": 1},
            "base": {"sha256": hp.sha256_file(v3c), "rows": 1}, "diff_ok": True}
    rep.write_text(json.dumps(good), encoding="utf-8")
    s = hp.Spec("v", hp.SFT_REPO, "g", "g/d", "sft", [v4], lambda s: [])
    assert hp.check_v4(rep, tmp_path / "v4/SHA256SUMS", v3c)(s) == []
    rep.write_text(json.dumps({**good, "diff_ok": False}), encoding="utf-8")
    assert hp.check_v4(rep, tmp_path / "v4/SHA256SUMS", v3c)(s)
    items = _jsonl(tmp_path / "rl/train_items.jsonl", [{"id": "a", "task": "t01"}])
    sr = tmp_path / "rl/select_report.json"
    rl = {"failed": [], "outputs": {"train_items.jsonl": {"sha256": hp.sha256_file(items)}},
          "train": {"rows": 1}}
    sr.write_text(json.dumps(rl), encoding="utf-8")
    r = hp.Spec("r", hp.SFT_REPO, "g", "g/d", "rlvr", [items], lambda s: [])
    assert hp.check_rl_v3(sr)(r) == []
    sr.write_text(json.dumps({**rl, "failed": ["x"]}), encoding="utf-8")
    assert hp.check_rl_v3(sr)(r)


def test_derived_card_and_root_blurbs(tmp_path):
    sp = hp.specs(tmp_path)
    rep = tmp_path / "report.json"
    rep.write_text(json.dumps({
        "rows_in": 12, "rows_kept": 10, "rows_dropped": 2, "cutoff": "2025-07-01", "ids": ["T1685"],
        "ids_json_sha256": "ab" * 32, "dropped_rows_by_source": {"nvd": 2},
        "dropped_rows_hit_outside_messages_only": 0, "git_commit": "1234567890", "git_dirty": False}),
        encoding="utf-8")
    s = sp["midtrain_v2_g30_postcut"]
    s.report = rep
    conv = {"rows": 10, "shards": [{"file": "train-00000-of-00001.parquet", "rows": 10, "sha256": "0" * 64,
                                    "bytes": 5}],
            "stats": {c: {"a": 10} for c in s.stat_cols}, "source_api": {}, "sources": []}
    card = hp.derived_card([(s, conv)])
    assert card.startswith("# CyberCTI mid-training v2 g30, post-cutoff ATT&CK IDs removed")
    assert "2 dropped (nvd 2), 10 kept" in card and "`midtrain/v2/g30_postcut/dropped_rows.jsonl`" in card
    assert "—" not in card
    conv["rows"] = 9
    with pytest.raises(SystemExit):
        hp.derived_card([(s, conv)])
    empty = {"rows": 2, "shards": [{}], "source_api": {}}
    root = hp.root_section([(sp["sft_stage2_v3c"], empty), (sp["sft_stage2_v3c_annoctr_cc_by_sa"], empty)],
                           "2026-12-10")
    assert "`sft_stage2_v3c`: SFT Stage 2 v3c" in root and "differs from" not in root
    assert root.startswith("## Parquet configs (scale-up v2, added 2026-12-10)")


# ---------------------------------------------------------------------------- v5 configs (Dec 11)


def test_v5_specs_layout(tmp_path):
    sp = hp.specs(tmp_path)
    want = {"sft_stage2_v5": ("sft_stage2/v5", "sft_stage2/v5/data", "other"),
            "sft_stage2_v5_cc_by_sa": ("sft_stage2/v5", "sft_stage2/v5/cc_by_sa", "cc-by-sa-4.0"),
            "sft_stage2_v5nsm": ("sft_stage2/v5nsm", "sft_stage2/v5nsm/data", "other")}
    for name, (g, f, lic) in want.items():
        s = sp[name]
        assert (s.repo, s.group, s.folder, s.licence, s.previous) == (hp.SFT_REPO, g, f, lic, None)
        assert s.group in hp.CARDS and s.group in hp.EXTRA_NOTICES
        assert all("/v5" in h for _, h in s.extras)
        assert any("is missing" in p for p in s.check(s))
    text = hp.cc_by_sa_text(sp["sft_stage2_v5_cc_by_sa"])
    assert "template rows" in text and "(`sft_stage2_v5_cc_by_sa`)" in text


def test_check_v5_and_v5nsm(tmp_path, monkeypatch):
    rows = [{"id": "a", "task": "t14", "source": "keep"}, {"id": "b", "task": "t14", "source": "drop"},
            {"id": "t20_train_cyner_1", "task": "t20", "source": "keep"}]
    main = _jsonl(tmp_path / "sft_train.jsonl", rows)
    nsm = _jsonl(tmp_path / "nsm.jsonl", [rows[0], rows[2]])
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("".join(f"{hp.sha256_file(p)}  {p.name}\n" for p in (main, nsm)), encoding="utf-8")
    asm = tmp_path / "assembly_report.json"
    asm.write_text(json.dumps({"main": {"tasks": {"t14": {"rows": 2}, "t20": {"rows": 1}}},
                               "cc": {"tasks": {"t14": {"rows": 2}, "t20": {"rows": 1}}}}), encoding="utf-8")
    s = hp.Spec("m", hp.SFT_REPO, "g", "g/d", "sft", [main], lambda s: [])
    assert hp.check_v5(sums, asm, "main")(s) == []
    assert any("not AnnoCTR" in p for p in hp.check_v5(sums, asm, "cc")(s))
    n = hp.Spec("n", hp.SFT_REPO, "g", "g/d", "sft", [nsm], lambda s: [])
    monkeypatch.setattr(hp, "V5NSM_DROPPED", {"drop": 1})
    assert hp.check_v5nsm(sums, main)(n) == []
    monkeypatch.setattr(hp, "V5NSM_DROPPED", {"drop": 2})
    assert any("dropped rows by source" in p for p in hp.check_v5nsm(sums, main)(n))
    bad = _jsonl(tmp_path / "sft_train.jsonl", [{"id": "t20_train_annoctr_train_x", "task": "t20"}])
    assert any("AnnoCTR rows in the main file" in p for p in hp.check_v5(sums, asm, "main")(s)) and bad


# ---------------------------------------------------------------------------- RL v5 config (Dec 12)


def test_rl_v5_spec_layout(tmp_path):
    sp = hp.specs(tmp_path)  # nothing exists under tmp_path
    s = sp["rlvr_v5"]
    assert (s.repo, s.group, s.folder, s.kind, s.licence, s.rows, s.optional) == (
        hp.SFT_REPO, "rlvr/v5", "rlvr/v5/data", "rlvr", "other", 3200, False)
    assert s.sources == [tmp_path / "rl_v5/train/train_items.jsonl"]
    assert s.report == tmp_path / "rl_v5/train/select_report.json"
    assert [h for _, h in s.extras] == ["rlvr/v5/select_report.json", "rlvr/v5/source_jsonl_SHA256SUMS"]
    assert hp.rl_v5_sums(tmp_path) == tmp_path / "hub_staging/rlvr_v5/source/SHA256SUMS"
    # A new group and folder: no path of a config already on the Hub (or staged earlier) is reused.
    earlier = [n for n in sp if n != "rlvr_v5"]
    old = {h for n in earlier for _, h in sp[n].extras} | {sp[n].folder for n in earlier}
    assert s.group not in {sp[n].group for n in earlier} and s.folder not in old
    assert all(h not in old for _, h in s.extras)
    assert all(not hp.forbidden(p) for p in [*s.sources, *(x for x, _ in s.extras)])
    assert hp.CARDS["rlvr/v5"] is hp.derived_card
    notice = hp.EXTRA_NOTICES["rlvr/v5"]
    assert "RLVR v5" in notice and "RLVR v2" not in notice
    assert notice.replace("RLVR v5", "RLVR v3") == hp.EXTRA_NOTICES["rlvr/v3"]
    assert any("is missing" in p for p in s.check(s))
    assert "1930605" in s.blurb and "checkpoint-4060" in s.blurb and "scaleup_rl_v5_sdpg.yaml" in s.blurb


def test_rl_v5_check_and_card(tmp_path):
    sp = hp.specs(tmp_path)
    items = _jsonl(tmp_path / "rl_v5/train/train_items.jsonl",
                   [{"id": "a", "task": "t01"}, {"id": "b", "task": "general_math"}])
    sr = tmp_path / "rl_v5/train/select_report.json"
    rep = {"failed": [], "outputs": {"train_items.jsonl": {"sha256": hp.sha256_file(items)}},
           "train": {"rows": 2, "by_task": {"t01": 1, "general_math": 1}, "by_source": {"x": 2}},
           "seed": 42, "git_commit": "d29c4997e6", "git_dirty": False,
           "rules": {"spread": "max reward > min reward over the replies"}}
    sr.write_text(json.dumps(rep), encoding="utf-8")
    sums = hp.rl_v5_sums(tmp_path)
    sums.parent.mkdir(parents=True)
    sums.write_text(f"{hp.sha256_file(items)}  train_items.jsonl\n", encoding="utf-8")
    s = sp["rlvr_v5"]
    assert s.check(s) == []
    sums.write_text(f"{'0' * 64}  train_items.jsonl\n", encoding="utf-8")
    assert any("sha256 differs" in p for p in s.check(s))
    sums.write_text(f"{hp.sha256_file(items)}  train_items.jsonl\n", encoding="utf-8")
    sr.write_text(json.dumps({**rep, "git_dirty": True}), encoding="utf-8")
    assert any("dirty" in p for p in s.check(s))
    sr.write_text(json.dumps(rep), encoding="utf-8")
    conv = {"rows": 2, "shards": [{"file": "train-00000-of-00001.parquet", "rows": 2, "sha256": "0" * 64,
                                   "bytes": 5}],
            "stats": {"task": {"t01": 1, "general_math": 1}}, "source_api": {}, "sources": []}
    card = hp.derived_card([(s, conv)])
    assert card.startswith("# CyberCTI RLVR v5 train items")
    assert "`rlvr/v5/select_report.json`" in card and "`rlvr/v5/source_jsonl_SHA256SUMS`" in card
    assert "rlvr/v3/" not in card and "git `d29c499`" in card and "—" not in card
    # The RL v3 facts line (already on the Hub) still names its own folder.
    v3 = sp["rlvr_v3"]
    v3.report = sr
    assert hp.rl_v3_facts(v3, conv).endswith("the overlap check: `rlvr/v3/select_report.json`.")
    conv["rows"] = 3
    with pytest.raises(SystemExit):
        hp.derived_card([(s, conv)])
