"""Stage 4 decontamination inputs fail loudly when a pattern or folder matches no files."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


asm = _load("stage4_assemble_sft")
lib = _load("stage4_midtrain_lib")


def test_against_rejects_pattern_with_no_files(tmp_path):
    (tmp_path / "a.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="matched no files"):
        asm.Against([str(tmp_path / "a.jsonl"), str(tmp_path / "missing" / "*.jsonl")])
    with pytest.raises(FileNotFoundError, match="no --against patterns"):
        asm.Against([])


def test_against_paths_rejects_empty_folders(tmp_path):
    bench, tasks = tmp_path / "bench", tmp_path / "tasks"
    bench.mkdir()
    tasks.mkdir()
    with pytest.raises(FileNotFoundError, match="benchmark"):
        lib.against_paths(bench, tasks)
    (bench / "b.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="CTI test"):
        lib.against_paths(bench, tasks)
    (tasks / "t01_test.jsonl").write_text("", encoding="utf-8")
    assert [p.name for p in lib.against_paths(bench, tasks)] == ["b.jsonl", "t01_test.jsonl"]
