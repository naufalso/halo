"""Manifest rows of scripts/stage4_push_sft.py carry each version's own provenance."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stage4_push_sft", ROOT / "scripts" / "stage4_push_sft.py")
ps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ps)


def _rep(commit, rows):
    return {"git_commit": commit, "git_dirty": False, "seed": 42, "counts": {"rows": rows}}


def _tok(commit, in_rows, out_rows, seed=7):
    return {"git_commit": commit, "git_dirty": False, "seed": seed,
            "input": {"rows": in_rows}, "output": {"rows": out_rows}}


def test_manifest_rows_use_each_versions_own_report(tmp_path):
    root = tmp_path / "repo"
    d1 = root / "outputs" / "v1"
    d2 = root / "outputs" / "v2-tok25"
    rows = [
        ps.sft_manifest_row("v1", d1, _rep("aaa", 100), None, "s1"),
        ps.sft_manifest_row("v2-tok25", d2, _rep("bbb", 200), _tok("ccc", 200, 150), "s2"),
    ]
    entries = ps.manifest_entries("org/other-repo", "rev1", rows, root=root)
    e1, e2 = entries
    assert e1["name"] == "stage4_sft_v1" and e2["name"] == "stage4_sft_v2_tok25"
    assert (e1["rows"], e1["git_commit"], e1["seed"]) == (100, "aaa", 42)
    # Token-capped: output rows, commit and seed of token_cap_report.json, not the assembly's.
    assert (e2["rows"], e2["git_commit"], e2["seed"]) == (150, "ccc", 7)
    assert {e["hf_repo"] for e in entries} == {"org/other-repo"}
    assert e1["local_path"] == "outputs/v1/sft_train.jsonl"
    assert e2["local_path"] == "outputs/v2-tok25/sft_train.jsonl"


def test_local_path_outside_repo_kept_as_given(tmp_path):
    outside = tmp_path / "elsewhere" / "f.jsonl"
    assert ps.rel_path(outside, tmp_path / "repo") == str(outside)
