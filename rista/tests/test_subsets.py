"""Capped subsets (cybercti.eval.subsets): the pick, the complement, and the merge checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cybercti.eval.subsets import build, merge


def _write(path: Path, task: str, ids: list[str]) -> None:
    path.write_text("".join(json.dumps({"id": i, "task": task}) + "\n" for i in ids))


def _ids(path: Path) -> list[str]:
    return [json.loads(line)["id"] for line in path.read_text().splitlines()]


def _bench(tmp_path: Path, big_ids: list[str]) -> Path:
    bench = tmp_path / "bench"
    bench.mkdir(parents=True, exist_ok=True)
    _write(bench / "big.jsonl", "big", big_ids)
    _write(bench / "small.jsonl", "small", ["s0", "s1"])
    return bench


def test_build_picks_cap_items_and_writes_the_complement(tmp_path: Path) -> None:
    ids = [f"b{i:02d}" for i in range(20)]
    bench = _bench(tmp_path, ids)
    manifest = build("big,small", cap=5, seed=42, out_dir=tmp_path / "out", benchmark_dir=bench)

    subset, rest = _ids(tmp_path / "out/subset/big.jsonl"), _ids(tmp_path / "out/rest/big.jsonl")
    assert len(subset) == 5 and len(rest) == 15
    assert sorted(subset + rest) == ids
    assert subset == sorted(subset) and rest == sorted(rest)  # source order kept
    assert _ids(tmp_path / "out/subset/small.jsonl") == ["s0", "s1"]
    assert not (tmp_path / "out/rest/small.jsonl").exists()

    big, small = manifest["benchmarks"]
    assert (big["capped"], big["subset_ids"], big["rest_rows"]) == (True, subset, 15)
    assert (small["capped"], small["subset_ids"], small["rest"]) == (False, None, None)
    assert json.loads((tmp_path / "out/manifest.json").read_text()) == manifest


def test_build_pick_ignores_file_order_and_depends_on_seed(tmp_path: Path) -> None:
    ids = [f"b{i:02d}" for i in range(30)]
    build("big", cap=7, seed=42, out_dir=tmp_path / "a", benchmark_dir=_bench(tmp_path, ids))
    build("big", cap=7, seed=42, out_dir=tmp_path / "b",
          benchmark_dir=_bench(tmp_path / "rev", ids[::-1]))
    build("big", cap=7, seed=43, out_dir=tmp_path / "c", benchmark_dir=_bench(tmp_path, ids))
    picked = set(_ids(tmp_path / "a/subset/big.jsonl"))
    assert picked == set(_ids(tmp_path / "b/subset/big.jsonl"))
    assert picked != set(_ids(tmp_path / "c/subset/big.jsonl"))


def _preds(path: Path, keys: list[tuple[str, str]], seed: int = 42) -> Path:
    path.write_text("".join(
        json.dumps({"id": i, "task": t, "seed": seed, "sample_idx": 0}) + "\n" for i, t in keys
    ))
    return path


def test_merge_checks_full_coverage(tmp_path: Path) -> None:
    ids = [f"b{i:02d}" for i in range(6)]
    bench = _bench(tmp_path, ids)
    build("big,small", cap=4, seed=42, out_dir=tmp_path / "out", benchmark_dir=bench)
    first = [(i, "big") for i in _ids(tmp_path / "out/subset/big.jsonl")] + [
        ("s0", "small"), ("s1", "small")]
    second = [(i, "big") for i in _ids(tmp_path / "out/rest/big.jsonl")]
    a, b = _preds(tmp_path / "a.jsonl", first), _preds(tmp_path / "b.jsonl", second)

    out = tmp_path / "merged/predictions_seed42.jsonl"
    assert merge("big,small", [a, b], out, benchmark_dir=bench) == 8
    assert sorted(_ids(out)) == sorted([*ids, "s0", "s1"])

    with pytest.raises(ValueError, match="have no prediction"):
        merge("big,small", [a], out, benchmark_dir=bench)
    with pytest.raises(ValueError, match="more than once"):
        merge("big,small", [a, b, b], out, benchmark_dir=bench)
    extra = _preds(tmp_path / "x.jsonl", [("zz", "big")])
    with pytest.raises(ValueError, match="not in the benchmarks"):
        merge("big,small", [a, b, extra], out, benchmark_dir=bench)
    other_seed = _preds(tmp_path / "c.jsonl", second, seed=43)
    with pytest.raises(ValueError, match="mix seeds"):
        merge("big,small", [a, other_seed], out, benchmark_dir=bench)


def test_build_rejects_two_inputs_with_the_same_file_name(tmp_path: Path) -> None:
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        _write(tmp_path / sub / "test.jsonl", sub, ["x0", "x1"])
    arg = f"{tmp_path / 'a/test.jsonl'},{tmp_path / 'b/test.jsonl'}"
    with pytest.raises(ValueError, match="share a file name"):
        build(arg, cap=1, seed=42, out_dir=tmp_path / "out", benchmark_dir=tmp_path)
    assert not (tmp_path / "out").exists()  # nothing written


def test_rebuild_with_a_larger_cap_removes_the_old_complement(tmp_path: Path) -> None:
    bench = _bench(tmp_path, [f"b{i}" for i in range(6)])
    build("big", cap=4, seed=42, out_dir=tmp_path / "out", benchmark_dir=bench)
    assert (tmp_path / "out/rest/big.jsonl").exists()
    manifest = build("big", cap=6, seed=42, out_dir=tmp_path / "out", benchmark_dir=bench)
    assert manifest["benchmarks"][0]["rest"] is None
    assert not (tmp_path / "out/rest/big.jsonl").exists()
