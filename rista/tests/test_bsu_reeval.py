"""Tests for scripts/bsu_reeval.py (task R re-evaluation driver)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "bsu_reeval", Path(__file__).resolve().parents[1] / "scripts" / "bsu_reeval.py"
)
rv = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(rv)


def _item(task: str, iid: str, text: str = "q", extra: dict | None = None, source_id: str = "x") -> dict:
    return {"id": iid, "task": task, "split": "test",
            "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": text}],
            "answer": "{}", "meta": {"source": "s", "source_id": source_id, "license": "l",
                                     "generator_version": "1", "extra": extra or {}}}


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_prompt_sha_depends_on_prompt_only():
    a = _item("t15", "a", "hello")
    b = _item("t15", "a", "hello")
    b["answer"] = '{"groups": ["X"]}'
    assert rv.prompt_sha(a["prompt"]) == rv.prompt_sha(b["prompt"])
    assert rv.prompt_sha(a["prompt"]) != rv.prompt_sha(_item("t15", "a", "hello!")["prompt"])


def test_cluster_fallbacks():
    assert rv.cluster_of(_item("t15", "a", extra={"cluster": "G1050", "group_id": "G9"})) == "G1050"
    assert rv.cluster_of(_item("t15", "a", extra={"group_id": "G0001"})) == "G0001"
    assert rv.cluster_of(_item("t18", "a", extra={"target_group_id": "G0046"})) == "G0046"
    assert rv.cluster_of(_item("t16", "a", source_id="CAPEC-9")) == "CAPEC-9"
    assert rv.cluster_of(_item("t17", "a", extra={"capec_ids": ["CAPEC-7"]}, source_id="zz")) == "CAPEC-7"
    assert rv.cluster_of(_item("t01", "a")) is None


def test_refuses_minerva_models():
    with pytest.raises(SystemExit):
        rv.check_allowed("/x/rl_r9_minervagrpo60/checkpoint-60")
    with pytest.raises(SystemExit):
        rv.check_allowed("final_rl_mgrpo60")
    rv.check_allowed("/x/r9_dapo60/checkpoint-60")


def test_boot_ci_item_and_cluster():
    vals = [1.0] * 30 + [0.0] * 70
    mean, lo, hi, units = rv.boot_ci(vals, None, n_boot=2000)
    assert mean == pytest.approx(0.3) and lo < 0.3 < hi and units == 100
    again = rv.boot_ci(vals, None, n_boot=2000)
    assert again == (mean, lo, hi, units)  # fixed seed
    # one cluster per value block: clustering widens the interval
    cl = [f"c{i // 10}" for i in range(100)]
    _, clo, chi, cunits = rv.boot_ci(vals, cl, n_boot=2000)
    assert cunits == 10 and (chi - clo) > (hi - lo)


def test_groups_known_limit_subsets_and_labels():
    rows = []
    for i in range(6):
        rows.append({"model": "m", "task": "t15", "id": f"f{i}", "score": float(i % 2), "correct": False,
                     "parse_failed": False, "api_error": False, "scorer_error": False, "truncated": False,
                     "subset": "frozen_v1", "label_source": "source_original", "label_group": "source_labelled",
                     "known_limit": "unique_software_leaks_answer" if i == 0 else None, "cluster": f"G{i}"})
    for i in range(4):
        rows.append({**rows[1], "id": f"n{i}", "subset": "new_x", "label_source": "ai_majority_pending_human",
                     "label_group": "ai_labelled", "known_limit": None})
    g = rv.task_groups(rows)
    assert len(g["all"]) == 10 and len(g["all|no_known_limit"]) == 9
    assert len(g["label:ai_labelled"]) == 4 and len(g["label:source_labelled"]) == 6
    assert len(g["subset:frozen_v1|no_known_limit"]) == 5 and "subset:new_x|no_known_limit" not in g
    res = rv.summarize(rows)
    assert res["m"]["t15"]["all"]["method"] == "cluster"


def test_capec_family_pools_t16_t17_by_pattern():
    rows = []
    for task in ("t16", "t17"):
        for i in range(5):
            rows.append({"model": "m", "task": task, "id": f"{task}{i}", "score": 1.0 if i < 2 else 0.0,
                         "correct": False, "parse_failed": False, "api_error": False, "scorer_error": False,
                         "truncated": False, "subset": "frozen_v1", "label_source": "source_original",
                         "label_group": "source_labelled", "known_limit": None, "cluster": f"CAPEC-{i}"})
    fam = rv.summarize(rows)["m"]["capec_family"]["frozen_v1 t16+t17"]
    assert fam["n"] == 10 and fam["units"] == 5 and fam["mean"] == pytest.approx(0.4)


def test_import_pending_ingest_round_trip(tmp_path: Path, monkeypatch):
    root = tmp_path / "reeval"
    rv.main(["--root", str(root), "register", "--name", "base", "--kind", "gemma_base"])
    assert (root / "models.yaml").exists()
    items = [_item("t15", f"i{k}", f"text {k}", {"group_id": f"G{k}"}) for k in range(4)]
    _write(tmp_path / "old/items/t15_test.jsonl", items[:3])
    preds = [{"id": "i0", "task": "t15", "seed": 42, "sample_idx": 0, "completion": "a", "api_error": None},
             {"id": "i1", "task": "t15", "seed": 42, "sample_idx": 0, "completion": "", "api_error": "boom"},
             {"id": "i2", "task": "t15", "seed": 43, "sample_idx": 0, "completion": "c", "api_error": None}]
    _write(tmp_path / "old/preds.jsonl", preds)
    rv.main(["--root", str(root), "import", "--model", "base", "--preds", str(tmp_path / "old/preds.jsonl"),
             "--items", str(tmp_path / "old/items"), "--tag", "imp"])
    store = rv.load_store(root, "base")
    assert len(store) == 2  # seed 43 row ignored
    # build: same i0 prompt (label changed), i1 had an API error, i2 had only seed 43, i3 new
    build = tmp_path / "build/tasks"
    changed = dict(items[0], answer='{"groups": ["Y"]}')
    _write(build / "t15_test.jsonl", [changed, *items[1:]])
    rv.main(["--root", str(root), "pending", "--model", "base", "--sets", str(tmp_path / "build"), "--tag", "g1"])
    pend = json.loads((root / "gen/base/g1/pending.json").read_text())
    assert pend["pending"] == 3 and pend["per_task"] == {"t15": 3}
    # fake generation output, then ingest
    out = [{"id": f"i{k}", "task": "t15", "seed": 42, "sample_idx": 0, "completion": f"r{k}", "api_error": None,
            "finish_reason": "stop"} for k in (1, 2, 3)]
    _write(root / "gen/base/g1/out/predictions_seed42.jsonl", out)
    rv.main(["--root", str(root), "ingest", "--model", "base", "--tag", "g1", "--job-id", "1"])
    store = rv.load_store(root, "base")
    assert len(store) == 4
    assert not any(r.get("api_error") for r in store.values())  # retry replaced the error row
    ledger = [json.loads(x) for x in (root / "test_ledger_v2p.jsonl").read_text().splitlines()]
    assert ledger[0]["replies"] == 3 and ledger[0]["model"] == "base"
    assert rv.pending_items(store, [changed, *items[1:]]) == []
    with pytest.raises(SystemExit):  # a generation tag is never reused
        rv.main(["--root", str(root), "pending", "--model", "base", "--sets", str(tmp_path / "build"), "--tag", "g1"])


def test_register_refuses_unfinished_checkpoint(tmp_path: Path):
    ck = tmp_path / "run/checkpoint-10"
    ck.mkdir(parents=True)
    (ck / "config.json").write_text("{}")
    (ck / "model.safetensors.index.json").write_text("{}")
    with pytest.raises(SystemExit):
        rv.main(["--root", str(tmp_path / "r"), "register", "--name", "x", "--kind", "gemma_full",
                 "--checkpoint", str(tmp_path / "run")])
    (ck / "trainer_state.json").write_text("{}")
    rv.main(["--root", str(tmp_path / "r"), "register", "--name", "x", "--kind", "gemma_full",
             "--checkpoint", str(tmp_path / "run")])
    rec = json.loads((tmp_path / "r/models/x.json").read_text())
    assert rec["checkpoint"] == str(ck) and rec["serve"]["tokenizer"].endswith(rv.GEMMA_REV)


def test_task_label_readable_names():
    assert rv.task_label("t01") == "CVE→Technique (t01)"
    assert rv.task_label("t18") == "Actor profile (t18)"
    assert rv.task_label("capec_family") == "CAPEC family (t16+t17)"
    assert rv.task_label("t99") == "t99"


def test_model_label_aliases():
    assert rv.model_label("r9") == "MT-v1 + SFT-v2 [r9]"
    assert rv.model_label("su_midtrain_1ep") == "MT-v2 [su_midtrain_1ep]"
    assert rv.model_label("su_v3a_ep2") == "MT-v2 + SFT-v3 (S2 2 ep) [su_v3a_ep2]"
    assert rv.model_label("unknown_x") == "unknown_x"


def test_variant_groups():
    base = {"model": "m", "task": "t15", "correct": False, "parse_failed": False, "api_error": False,
            "scorer_error": False, "truncated": False, "label_source": "source_original",
            "label_group": "source_labelled"}
    rows = [dict(base, id="a", score=1.0, subset="frozen_v1", known_limit="x", cluster="G1"),
            dict(base, id="b", score=0.0, subset="new_s", known_limit=None, cluster="G1056"),
            dict(base, id="c", score=1.0, subset="frozen_v1", known_limit=None, cluster="G2")]
    v = rv.parse_variant("no_unnameable:t15:cluster:G1056,G1058")
    g = rv.task_groups(rows, [v])
    assert [r["id"] for r in g["all|no_unnameable"]] == ["a", "c"]
    assert [r["id"] for r in g["only|no_unnameable"]] == ["b"]
    assert [r["id"] for r in g["all|no_known_limit|no_unnameable"]] == ["c"]
    res = rv.summarize(rows, [v, rv.parse_variant("x:t18:subset:new_s")])
    assert "all|no_unnameable" in res["m"]["t15"] and not any("|x" in k for k in res["m"]["t15"])


def test_variant_by_item_id():
    v = rv.parse_variant("no_ab:t15:id:a,b")
    rows = [{"id": i, "known_limit": None} for i in ("a", "b", "c")]
    g = {k: [r["id"] for r in x] for k, x in rv.task_groups(
        [dict(r, label_group="s", label_source="s", subset="f") for r in rows], [v]).items()}
    assert g["all|no_ab"] == ["c"] and g["only|no_ab"] == ["a", "b"]


def test_task_mean_group_leaves_out_experimental_and_pending():
    items = [{"task": "t01", "id": i, "meta": {"extra": ex}} for i, ex in (
        ("f", {}), ("e", {"subset": "new_kev_ai_experimental", "in_task_mean": False}),
        ("p", {"subset": "new_ai_translated_pending_review"}), ("n", {"subset": "new_s", "in_task_mean": True}))]
    scored = [{"task": "t01", "id": i, "score": 1.0, "correct": True, "parse_failed": False} for i in "fepn"]
    rows = rv.item_score_rows(scored, items, "m", out_of_means=["new_ai_translated_pending_review"],
                              known_limits={"f": "limit_from_manifest"})
    assert {r["id"]: r["in_task_mean"] for r in rows} == {"f": True, "e": False, "p": False, "n": True}
    assert rows[0]["known_limit"] == "limit_from_manifest"
    g = rv.task_groups(rows)
    assert [r["id"] for r in g[rv.TASK_MEAN]] == ["f", "n"] and len(g["all"]) == 4
    assert [r["id"] for r in g[f"{rv.TASK_MEAN}|no_known_limit"]] == ["n"]
    assert "experimental" in rv.group_label("all") and rv.group_label(rv.TASK_MEAN) == rv.TASK_MEAN


def test_mean_group_defaults_and_fallbacks():
    assert rv.mean_group({"all": {}, rv.TASK_MEAN: {}}) == rv.TASK_MEAN
    assert rv.mean_group({"all": {}, "all|main": {}}) == "all|main"  # results written before task_mean
    assert rv.mean_group({"all": {}, "subset:frozen_v1": {}}) == "all"  # nothing outside the means
    with pytest.raises(SystemExit):
        rv.mean_group({"all": {}, "subset:new_kev_ai_experimental": {}})
    assert rv.mean_group({"all": {}, rv.TASK_MEAN: {}}, "all") == "all"


def test_table_resolves_task_mean_on_older_results():
    old = {"all": {}, "all|main": {}, "all|no_known_limit": {}, "all|no_known_limit|main": {}}
    assert rv.resolve_group(rv.TASK_MEAN, old) == "all|main"
    assert rv.resolve_group(f"{rv.TASK_MEAN}|no_known_limit", old) == "all|no_known_limit|main"
    assert rv.resolve_group(rv.TASK_MEAN, {"all": {}, "subset:new_kev_ai_experimental": {}}) is None
    assert rv.resolve_group("subset:", old) == "subset:"


def test_build_inputs_reads_a_frozen_manifest(tmp_path):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"subsets_out_of_task_means": ["new_kev_ai_experimental"],
                                                        "known_limits": {"t03_test_1": "x"}}))
    out, limits, rec = rv.build_inputs(tmp_path, tmp_path / "tasks", None)
    assert out == ["new_kev_ai_experimental"] and limits == {"t03_test_1": "x"} and rec["known_limits"]["items"] == 1


def test_seed_folders_keep_seed_42_paths(tmp_path: Path):
    root = tmp_path / "r"
    assert rv.seed_dir(root, "replies") == root / "replies"
    assert rv.seed_dir(root, "gen", 42) == root / "gen"
    assert rv.seed_dir(root, "scores", 43) == root / "scores_seed43"
    assert rv.store_dir(root, "m") == root / "replies/m" and rv.store_dir(root, "m", 44) == root / "replies_seed44/m"


def test_other_seed_pending_ingest_and_score_stay_apart(tmp_path: Path, monkeypatch):
    root = tmp_path / "reeval"
    rv.main(["--root", str(root), "register", "--name", "base", "--kind", "gemma_base"])
    items = [_item("t15", f"i{k}", f"text {k}", {"group_id": f"G{k}"}) for k in range(2)]
    _write(tmp_path / "build/tasks/t15_test.jsonl", items)
    # seed 42 has replies for both items; seed 43 has none, so both are pending for seed 43 only
    rv.main(["--root", str(root), "pending", "--model", "base", "--sets", str(tmp_path / "build"), "--tag", "g42"])
    out42 = [{"id": f"i{k}", "task": "t15", "seed": 42, "sample_idx": 0, "completion": f"a{k}", "api_error": None}
             for k in range(2)]
    _write(root / "gen/base/g42/out/predictions_seed42.jsonl", out42)
    rv.main(["--root", str(root), "ingest", "--model", "base", "--tag", "g42", "--job-id", "1"])
    pend42 = json.loads((root / "gen/base/g42/pending.json").read_text())
    assert "seed" not in pend42  # seed-42 records keep their old fields
    rv.main(["--root", str(root), "--seed", "43", "pending", "--model", "base", "--sets", str(tmp_path / "build"),
             "--tag", "g43"])
    pend = json.loads((root / "gen_seed43/base/g43/pending.json").read_text())
    assert pend["pending"] == 2 and pend["seed"] == 43 and not (root / "gen/base/g43").exists()
    # the generation file of seed 43 also holds a stray seed-42 row, which is ignored
    out = [{"id": f"i{k}", "task": "t15", "seed": 43, "sample_idx": 0, "completion": f"b{k}", "api_error": None}
           for k in range(2)] + [dict(out42[0])]
    _write(root / "gen_seed43/base/g43/out/predictions_seed43.jsonl", out)
    rv.main(["--root", str(root), "--seed", "43", "ingest", "--model", "base", "--tag", "g43", "--job-id", "2"])
    s43 = rv.load_store(root, "base", 43)
    assert sorted(r["completion"] for r in s43.values()) == ["b0", "b1"] and {r["seed"] for r in s43.values()} == {43}
    assert sorted(r["completion"] for r in rv.load_store(root, "base").values()) == ["a0", "a1"]
    ledger = [json.loads(x) for x in (root / "test_ledger_v2p.jsonl").read_text().splitlines()]
    assert "seed" not in ledger[0] and ledger[1]["seed"] == 43
    assert rv.pending_items(s43, items) == []

    # scoring passes the seed to the harness and writes scores_seed43/; the harness is faked here
    import cybercti.eval.runner as runner

    seen = []

    def fake_run_eval(*, benchmark_paths, seeds, output_dir, score_only_path, **kw):
        seen.append(seeds)
        rows = [json.loads(x) for x in Path(score_only_path).read_text().splitlines()]
        assert {r["seed"] for r in rows} == set(seeds)
        _write(Path(output_dir) / f"predictions_seed{seeds[0]}.jsonl",
               [dict(r, score=1.0 if r["completion"].startswith("b") else 0.0, correct=True, parse_failed=False,
                     scorer_error=None) for r in rows])

    monkeypatch.setattr(runner, "run_eval", fake_run_eval)
    rv.main(["--root", str(root), "--seed", "43", "score", "--tasks-dir", str(tmp_path / "build"),
             "--build-id", "b", "--tag", "x", "--models", "base"])
    rv.main(["--root", str(root), "score", "--tasks-dir", str(tmp_path / "build"), "--build-id", "b", "--tag", "x",
             "--models", "base"])
    assert seen == [[43], [42]]
    r43 = json.loads((root / "scores_seed43/b/x/results.json").read_text())
    r42 = json.loads((root / "scores/b/x/results.json").read_text())
    assert r43["meta"]["seed"] == 43 and "seed" not in r42["meta"]
    assert r43["results"]["base"]["t15"]["all"]["mean"] == 1.0 and r42["results"]["base"]["t15"]["all"]["mean"] == 0.0
    assert "sampling seed 43" in (root / "scores_seed43/b/x/results.md").read_text()
