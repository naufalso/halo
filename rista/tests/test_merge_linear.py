"""scripts/merge_linear.py: linear merge of sharded safetensors on tiny tensors."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "merge_linear", Path(__file__).resolve().parents[1] / "scripts" / "merge_linear.py"
)
assert _SPEC and _SPEC.loader
ml = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ml)


def _make(root: Path, scale: float, *, shape_b: tuple[int, int] = (2, 3), ids_value: int = 7) -> Path:
    """A two-shard checkpoint: float32 and bfloat16 weights, an int tensor and a shared tensor."""
    root.mkdir(parents=True)
    torch.manual_seed(0)
    same = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    shard1 = {
        "w1": same * scale,
        "w2": (torch.arange(4, dtype=torch.float32) * scale).to(torch.bfloat16),
        "shared": same,
    }
    shard2 = {
        "w3": torch.ones(*shape_b, dtype=torch.float32) * scale,
        "ids": torch.tensor([ids_value, 8], dtype=torch.int64),
    }
    ml.save_tensors(shard1, root / "model-00001-of-00002.safetensors")
    ml.save_tensors(shard2, root / "model-00002-of-00002.safetensors")
    wmap = {n: "model-00001-of-00002.safetensors" for n in shard1}
    wmap.update({n: "model-00002-of-00002.safetensors" for n in shard2})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": wmap})
    )
    (root / "config.json").write_text('{"a": 1}')
    (root / "tokenizer.json").write_text("{}")
    return root


def test_roundtrip_keeps_bytes_and_dtypes(tmp_path: Path) -> None:
    t = {"x": torch.randn(3, 5).to(torch.bfloat16), "y": torch.tensor([1, 2], dtype=torch.int32)}
    path = tmp_path / "s.safetensors"
    ml.save_tensors(t, path)
    back = ml.load_tensors(path)
    assert list(back) == ["x", "y"]
    assert back["x"].dtype == torch.bfloat16 and torch.equal(back["x"], t["x"])
    assert back["y"].dtype == torch.int32 and torch.equal(back["y"], t["y"])
    assert int.from_bytes(path.read_bytes()[:8], "little") % 8 == 0


def test_merge_values_and_outputs(tmp_path: Path) -> None:
    a = _make(tmp_path / "a", 3.0)
    b = _make(tmp_path / "b", 1.0)
    out5 = tmp_path / "m50" / "checkpoint-1"
    out7 = tmp_path / "m70" / "checkpoint-1"
    ml.main(["--a", str(a), "--b", str(b), "--merge", f"0.5={out5}", "--merge", f"0.7={out7}"])
    for w, out in ((0.5, out5), (0.7, out7)):
        s1 = ml.load_tensors(out / "model-00001-of-00002.safetensors")
        s2 = ml.load_tensors(out / "model-00002-of-00002.safetensors")
        base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        want = (w * 3.0 + (1 - w) * 1.0) * base
        assert s1["w1"].dtype == torch.bfloat16
        assert torch.allclose(s1["w1"].to(torch.float32), want, rtol=1e-2, atol=1e-3)
        # Equal inputs stay exactly equal after the blend.
        assert torch.equal(s1["shared"], base.to(torch.bfloat16))
        assert torch.allclose(s2["w3"].to(torch.float32), torch.full((2, 3), w * 3.0 + (1 - w) * 1.0), atol=0.02)
        assert s2["ids"].dtype == torch.int64 and s2["ids"].tolist() == [7, 8]
        info = json.loads((out / "merge_info.json").read_text())
        assert info["w_on_a"] == w and info["floating_tensors_differing"] == 3
        index = json.loads((out / "model.safetensors.index.json").read_text())
        assert index["metadata"]["total_size"] == info["data_bytes"] > 0
        assert (out / "config.json").read_text() == '{"a": 1}'
        assert (out / "tokenizer.json").exists()


def test_weight_one_returns_a_and_zero_returns_b(tmp_path: Path) -> None:
    a = _make(tmp_path / "a", 3.0)
    b = _make(tmp_path / "b", 1.0)
    ml.main(["--a", str(a), "--b", str(b), "--merge", f"1.0={tmp_path / 'one'}", "--merge", f"0.0={tmp_path / 'zero'}"])
    sa = ml.load_tensors(a / "model-00002-of-00002.safetensors")["w3"].to(torch.bfloat16)
    sb = ml.load_tensors(b / "model-00002-of-00002.safetensors")["w3"].to(torch.bfloat16)
    assert torch.equal(ml.load_tensors(tmp_path / "one" / "model-00002-of-00002.safetensors")["w3"], sa)
    assert torch.equal(ml.load_tensors(tmp_path / "zero" / "model-00002-of-00002.safetensors")["w3"], sb)


def test_shape_mismatch_is_refused_before_anything_is_written(tmp_path: Path) -> None:
    a = _make(tmp_path / "a", 3.0)
    b = _make(tmp_path / "b", 1.0, shape_b=(3, 2))
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="shape"):
        ml.main(["--a", str(a), "--b", str(b), "--merge", f"0.5={out}"])
    assert not out.exists()


def test_differing_integer_tensor_is_refused(tmp_path: Path) -> None:
    a = _make(tmp_path / "a", 3.0)
    b = _make(tmp_path / "b", 1.0, ids_value=9)
    with pytest.raises(SystemExit, match="non-floating"):
        ml.main(["--a", str(a), "--b", str(b), "--merge", f"0.5={tmp_path / 'out'}"])


def test_existing_output_is_refused_and_verify_only_writes_nothing(tmp_path: Path) -> None:
    a = _make(tmp_path / "a", 3.0)
    b = _make(tmp_path / "b", 1.0)
    taken = tmp_path / "taken"
    taken.mkdir()
    with pytest.raises(SystemExit, match="already exists"):
        ml.main(["--a", str(a), "--b", str(b), "--merge", f"0.5={taken}"])
    ml.main(["--a", str(a), "--b", str(b), "--verify-only"])
    assert list(taken.iterdir()) == []


def test_dtype_mismatch_is_refused(tmp_path: Path) -> None:
    a = _make(tmp_path / "a", 3.0)
    b = _make(tmp_path / "b", 1.0)
    sh = b / "model-00002-of-00002.safetensors"
    t = ml.load_tensors(sh)
    t["w3"] = t["w3"].to(torch.bfloat16)
    ml.save_tensors(t, sh)
    with pytest.raises(SystemExit, match="dtype"):
        ml.main(["--a", str(a), "--b", str(b), "--verify-only"])
