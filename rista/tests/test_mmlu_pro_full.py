"""Full MMLU-Pro split: item ids, verbatim subset lines, and the eval tool's mmlu_full part."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FULL = _load("mmlu_full_build", REPO / "scripts/build_mmlu_pro_full.py")
# EVAL_TOOL lets the test run against an edited copy before it replaces the live script.
EVAL = _load("eval_tool", Path(os.environ.get("EVAL_TOOL", REPO / "scripts/stage5_eval_checkpoint.py")))
FROZEN = REPO / "data/processed/benchmarks/mmlu_pro.jsonl"


def test_ids_keep_frozen_ids_and_never_collide():
    ids = FULL.full_ids(["7", "70", "8"], {"70": "mmlu_pro_0001"})
    assert ids == ["mmlu_pro_q7", "mmlu_pro_0001", "mmlu_pro_q8"]
    with pytest.raises(ValueError):
        FULL.full_ids(["7", "7"], {})


def test_subset_lines_must_be_verbatim():
    frozen = ['{"id":"a","x":1}', '{"id":"b","x":2}']
    FULL.check_subset_lines(['{"id":"q1"}', *frozen], frozen)
    with pytest.raises(ValueError, match="1 frozen"):
        FULL.check_subset_lines(['{"id":"a","x":1}', '{"id":"b", "x":2}'], frozen)


def test_item_helper_rebuilds_frozen_lines_byte_for_byte():
    pd = pytest.importorskip("pandas")
    builder = FULL.load_builder()
    parquet = FULL.HUB_CACHE / builder.MMLU_PRO_REVISION / "data/test-00000-of-00001.parquet"
    if not parquet.exists():
        pytest.skip("MMLU-Pro parquet not cached")
    rows = {str(r["question_id"]): r for r in pd.read_parquet(parquet).to_dict("records")}
    for line in FROZEN.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        item = builder.mmlu_pro_item(rows[d["meta"]["source_id"]], d["id"], 42)
        assert item.to_jsonl_line() == line, d["id"]


def _manifest(tmp_path: Path, lines: list[str], sha: str | None = None) -> Path:
    items = tmp_path / "mmlu_pro_full.jsonl"
    items.write_text("\n".join(lines) + "\n", encoding="utf-8")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps({"path": str(items),
                               "sha256": sha or hashlib.sha256(items.read_bytes()).hexdigest()}))
    return man


def test_prepare_mmlu_full_takes_every_item(tmp_path, monkeypatch):
    lines = FROZEN.read_text(encoding="utf-8").splitlines()[:5]
    monkeypatch.setattr(EVAL, "MMLU_FULL_MANIFEST", _manifest(tmp_path, lines))
    out = tmp_path / "run"
    EVAL.main(["prepare", "--out", str(out), "--kind", "base", "--parts", "mmlu_full"])
    sub = out / "inputs/mmlu_full/subset/mmlu_pro_full.jsonl"
    assert sorted(sub.read_text(encoding="utf-8").splitlines()) == sorted(lines)
    assert (out / "inputs/mmlu_full_benchmarks.txt").read_text().strip() == str(sub)
    meta = json.loads((out / "run_meta.json").read_text())
    assert meta["parts"] == ["mmlu_full"] and meta["mmlu_full"]["rows"] == 5


def test_prepare_mmlu_full_checks_sha_and_runs_alone(tmp_path, monkeypatch):
    lines = FROZEN.read_text(encoding="utf-8").splitlines()[:2]
    monkeypatch.setattr(EVAL, "MMLU_FULL_MANIFEST", _manifest(tmp_path, lines, sha="0" * 64))
    with pytest.raises(SystemExit, match="sha256"):
        EVAL.main(["prepare", "--out", str(tmp_path / "r1"), "--kind", "base", "--parts", "mmlu_full"])
    with pytest.raises(SystemExit, match="alone"):
        EVAL.main(["prepare", "--out", str(tmp_path / "r2"), "--kind", "base", "--parts", "mmlu_full,general"])


def test_manifest_env_override(tmp_path, monkeypatch):
    man = tmp_path / "retry_manifest.json"
    monkeypatch.setenv("MMLU_FULL_MANIFEST", str(man))
    mod = _load("eval_tool_env", Path(os.environ.get("EVAL_TOOL", REPO / "scripts/stage5_eval_checkpoint.py")))
    assert mod.MMLU_FULL_MANIFEST == man
    monkeypatch.delenv("MMLU_FULL_MANIFEST")
    mod = _load("eval_tool_env2", REPO / "scripts/stage5_eval_checkpoint.py")
    assert mod.MMLU_FULL_MANIFEST == REPO / "configs/eval/mmlu_pro_full.manifest.json"


def test_report_parses_main_and_retry_runs(tmp_path):
    rep = _load("mmlu_full_report", REPO / "scripts/mmlu_full_report.py")
    lst = tmp_path / "l.txt"
    lst.write_text("# c\nmmlu_full_rl_ck100_on full /x mmlu_full 42 on\nmmlu_full_base_off base - mmlu_full 42 off\n"
                   "mmlu_full_rl_ck100_on_retry full /x mmlu_full 42 on\n")
    runs, retries = rep.parse_lists([lst])
    assert runs == {("rl_ck100", "on"): "mmlu_full_rl_ck100_on", ("base", "off"): "mmlu_full_base_off"}
    assert retries == {("rl_ck100", "on"): "mmlu_full_rl_ck100_on_retry"}
    main = tmp_path / "p.jsonl"
    main.with_name("p.jsonl.partial").write_text('{"id": "a", "score": 1}\n{"id": "b", "score": 0, "api_error": "timeout"}\n')
    retry = tmp_path / "r.jsonl"
    retry.write_text('{"id": "a", "score": 0}\n{"id": "b", "score": 1}\n{"id": "c", "score": 1}\n')
    rows, n = rep.merged_rows(main, retry)
    assert {r["id"]: r["score"] for r in rows} == {"a": 1, "b": 1, "c": 1} and n == 2
