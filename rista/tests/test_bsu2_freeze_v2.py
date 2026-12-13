import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("bsu2_freeze_v2",
                                              Path(__file__).resolve().parents[1] / "scripts/bsu2_freeze_v2.py")
fz = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fz)


def test_capped_matches_the_subsets_rule(tmp_path):
    from cybercti.eval.subsets import build

    rows = [json.dumps({"id": f"x{i}", "task": "t07", "n": i}) for i in range(fz.CAP + 25)]
    src = tmp_path / "t07_test.jsonl"
    src.write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    build(str(src), cap=fz.CAP, seed=fz.SEED, out_dir=tmp_path / "out")
    want = (tmp_path / "out/subset/t07_test.jsonl").read_text(encoding="utf-8").splitlines()
    assert fz.capped(rows) == want


def test_subset_of_defaults_to_frozen():
    assert fz.subset_of(json.dumps({"meta": {"extra": None}})) == "frozen_v1"
    assert fz.subset_of(json.dumps({"meta": {"extra": {"subset": "s"}}})) == "s"


def test_readme_keeps_front_matter_and_body():
    old = "---\nlicense: other\nconfigs:\n- config_name: a\n  data_files:\n  - split: test\n    path: a.parquet\n---\n\n# Body\n\ntext\n"
    new = fz.readme_with_v2(old, [{"config_name": "v2_b", "data_files": [{"split": "test", "path": "b"}]}], "## v2\n")
    assert "config_name: v2_b" in new and new.endswith("## v2\n") and "# Body\n\ntext" in new
    with pytest.raises(SystemExit):
        fz.readme_with_v2(old, [{"config_name": "a", "data_files": []}], "x")


def test_as_v1_removes_only_the_assembler_annotation():
    v1 = {"id": "a", "meta": {"license": "x", "extra": {"label_source": "ctid", "seed": 42}}}
    built = {"id": "a", "meta": {"license": "x", "extra": {"label_source": "source_original", "seed": 42,
                                                          "stage3_label_source": "ctid", "subset": "frozen_v1",
                                                          "benchmark_version": "v2-provisional"}}}
    assert fz.as_v1(json.dumps(built)) == v1
    built["meta"]["extra"]["known_limit"] = "t1685_in_midtraining"
    assert fz.as_v1(json.dumps(built)) == v1


def test_as_v1_drops_an_added_label_source():
    v1 = {"id": "b", "meta": {"extra": {"group_id": "G1"}}}
    built = {"id": "b", "meta": {"extra": {"group_id": "G1", "label_source": "source_original", "subset": "frozen_v1",
                                           "benchmark_version": "v2-provisional"}}}
    assert fz.as_v1(json.dumps(built)) == v1


def _line(iid, task, extra=None, answer=None):
    return json.dumps({"id": iid, "task": task, "split": "test", "prompt": [{"role": "user", "content": f"q {iid}"}],
                       "answer": answer or json.dumps({"a": iid}),
                       "meta": {"source": "s", "source_id": iid, "license": "l", "generator_version": "g",
                                "extra": extra or {}}}, ensure_ascii=False)


def _fixture(tmp_path, monkeypatch, *, pending_in_mean=False, edit_v1=False, test19_sha=None):
    """Two benchmarks: t07 (v1 only, capped at 3) and t15 (v1 plus new items in and out of the mean)."""
    from cybercti.eval.subsets import build

    stage3, b = tmp_path / "stage3", tmp_path / "build"
    (stage3).mkdir()
    (b / "tasks").mkdir(parents=True)
    t07 = [_line(f"t07_test_{i}", "t07", {"seed": 42}) for i in range(6)]
    (stage3 / "t07_test.jsonl").write_text("".join(x + "\n" for x in t07), encoding="utf-8")
    v1 = [_line("t15_test_a", "t15", {"group_id": "G1", "label_source": "ctid"}), _line("t15_test_b", "t15")]
    (stage3 / "t15_test.jsonl").write_text("".join(x + "\n" for x in v1), encoding="utf-8")
    carried = []
    for x in v1:
        d = json.loads(x)
        ex = d["meta"]["extra"]
        if "label_source" in ex:
            ex["stage3_label_source"] = ex["label_source"]
        ex.update(benchmark_version="v2-provisional", label_source="source_original", subset="frozen_v1")
        if d["id"] == "t15_test_b":
            ex["known_limit"] = "unique_software_leaks_answer"
            if edit_v1:
                d["answer"] = json.dumps({"a": "changed"})
        carried.append(json.dumps(d, ensure_ascii=False))
    new = [_line("v2p-t15_in", "t15", {"subset": "new_attack_software_bundle", "in_task_mean": True}),
           _line("v2p-t15_exp", "t15", {"subset": "new_kev_ai_experimental", "in_task_mean": False}),
           _line("v2p-t15_pend", "t15", {"subset": "new_ai_translated_pending_review",
                                          "in_task_mean": pending_in_mean, "known_limit": "x"})]
    (b / "tasks" / "t15_test.jsonl").write_text("".join(x + "\n" for x in carried + new), encoding="utf-8")
    (b / "manifest.json").write_text(json.dumps({
        "git_commit": "build", "subset_cards": {},
        "subsets_out_of_task_means": ["new_kev_ai_experimental", "new_ai_translated_pending_review"]}))
    scores = tmp_path / "scores"
    scores.mkdir()
    (scores / "results.json").write_text(json.dumps({"meta": {"git": {"commit": "abc", "dirty": False}}}))
    (tmp_path / "table.md").write_text("table\n")
    build(str(stage3 / "t07_test.jsonl"), cap=3, seed=fz.SEED, out_dir=tmp_path / "sub")
    want = (tmp_path / "sub/subset/t07_test.jsonl").read_bytes()
    import hashlib

    t19 = tmp_path / "test19.json"
    t19.write_text(json.dumps({"benchmarks": [{"benchmark": "t07_test",
                                               "subset_sha256": test19_sha or hashlib.sha256(want).hexdigest()}]}))
    for k, v in {"STAGE3": stage3, "BENCH": tmp_path / "bench", "BUILD": b, "SCORES": scores,
                 "SCORE_TABLE": tmp_path / "table.md", "TEST19_MANIFEST": t19, "STAGE3_TASKS": ["t07", "t15"],
                 "SIGMAHQ": [], "NEW_TASKS": {"t15"}, "CAP": 3}.items():
        monkeypatch.setattr(fz, k, v)
    return stage3, want, new


def test_freeze_splits_by_in_task_mean_and_keeps_v1_bytes(tmp_path, monkeypatch):
    stage3, want, new = _fixture(tmp_path, monkeypatch)
    out = tmp_path / "v2"
    m = fz.freeze(out)
    v1_bytes = (stage3 / "t15_test.jsonl").read_bytes()
    t15 = (out / "tasks/t15_test.jsonl").read_bytes()
    assert t15 == v1_bytes + (new[0] + "\n").encode("utf-8")  # v1 bytes, then the new item in the mean
    assert (out / "experimental/t15_test.jsonl").read_text(encoding="utf-8") == new[1] + "\n" + new[2] + "\n"
    assert (out / "tasks/t07_test.jsonl").read_bytes() == want  # the test19 cap
    assert m["subsets_out_of_task_means"] == ["new_ai_translated_pending_review", "new_kev_ai_experimental"]
    assert m["total_rows"] == 3 + 3 and m["experimental_rows"] == 2
    assert m["known_limits"] == {"t15_test_b": "unique_software_leaks_answer", "v2p-t15_pend": "x"}
    assert m["scoring"]["commit"] == "abc" and len(m["rule"]["test19_manifest_sha256"]) == 64
    assert (out / "SHA256SUMS").exists() and "outside every task mean" in (out / "README.md").read_text()


@pytest.mark.parametrize("kw", [{"pending_in_mean": True}, {"edit_v1": True}, {"test19_sha": "0" * 64}])
def test_freeze_refuses_and_writes_nothing(tmp_path, monkeypatch, kw):
    _fixture(tmp_path, monkeypatch, **kw)
    with pytest.raises(SystemExit):
        fz.freeze(tmp_path / "v2")
    assert not (tmp_path / "v2").exists()


def _relabel_build(tmp_path):
    """The fixture's build with one new item's label_source changed (a re-freeze for metadata only)."""
    p = tmp_path / "build/tasks/t15_test.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines()
    d = json.loads(lines[2])
    d["meta"]["extra"]["label_source"] = "ai_translated_user_approved_ai_assisted"
    lines[2] = json.dumps(d, ensure_ascii=False)
    p.write_text("".join(x + "\n" for x in lines), encoding="utf-8")


def test_refreeze_records_what_it_replaces_and_update_plan_lists_changed_files(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    old = tmp_path / "v2_old"
    fz.freeze(old)
    assert "## Changes" not in (old / "README.md").read_text()
    _relabel_build(tmp_path)
    new = tmp_path / "v2_new"
    m = fz.freeze(new, {"folder": old, "hub_revision": "abc123", "change": "label_source of 1 item."})
    assert m["supersedes"]["hub_revision"] == "abc123" and len(m["supersedes"]["manifest_sha256"]) == 64
    card = (new / "README.md").read_text()
    assert "## Changes" in card and "abc123" in card and "label_source of 1 item." in card
    assert fz.update_plan(new, old) == ["README.md", "SHA256SUMS", "manifest.json", "tasks/t15_test.jsonl"]
    assert fz.hub_files(m)["tasks/t15_test.jsonl"] == ("v2_t15_test", "v2/tasks/t15_test/test.parquet")


def test_update_plan_refuses_other_rows_or_a_broken_folder(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    old = tmp_path / "v2_old"
    fz.freeze(old)
    monkeypatch.setattr(fz, "CAP", 2)  # t07 now has 2 rows: not a metadata-only re-freeze
    new = tmp_path / "v2_new"
    monkeypatch.setattr(fz, "TEST19_MANIFEST", tmp_path / "test19_cap2.json")
    from cybercti.eval.subsets import build

    build(str(tmp_path / "stage3/t07_test.jsonl"), cap=2, seed=fz.SEED, out_dir=tmp_path / "sub2")
    import hashlib

    want = (tmp_path / "sub2/subset/t07_test.jsonl").read_bytes()
    (tmp_path / "test19_cap2.json").write_text(json.dumps(
        {"benchmarks": [{"benchmark": "t07_test", "subset_sha256": hashlib.sha256(want).hexdigest()}]}))
    fz.freeze(new)
    with pytest.raises(SystemExit):
        fz.update_plan(new, old)
    same = tmp_path / "v2_same"
    monkeypatch.setattr(fz, "CAP", 3)
    monkeypatch.setattr(fz, "TEST19_MANIFEST", tmp_path / "test19.json")
    fz.freeze(same)
    (same / "tasks/t07_test.jsonl").write_text("edited\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        fz.update_plan(same, old)
