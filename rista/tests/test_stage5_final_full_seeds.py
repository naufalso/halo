"""stage5_final_full.py: one run built from several seed files or folders (NAME=DIR1+DIR2)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ff_under_test", REPO / "scripts/stage5_final_full.py")
FF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FF)

BENCH = "cybermetric_500"


def write_run(root: Path, name: str, per_seed: dict[int, list[float]], bench: str = BENCH) -> Path:
    """Folder root/name/final with one predictions_seed<N>.jsonl per seed; item ids i1, i2, ..."""
    d = root / name / "final"
    d.mkdir(parents=True)
    for seed, scores in per_seed.items():
        with (d / f"predictions_seed{seed}.jsonl").open("w") as fh:
            for i, s in enumerate(scores, 1):
                fh.write(json.dumps({"id": f"i{i}", "task": bench, "score": s, "seed": seed,
                                     "parse_failed": False, "finish_reason": "stop"}) + "\n")
    return root / name


def run_script(monkeypatch, tmp_path: Path, runs: list[str], *extra: str) -> str:
    out = tmp_path / "out.md"
    monkeypatch.setattr(sys, "argv", ["x", "--runs", *runs, "--vs", "B", "--out", str(out), *extra])
    FF.main()
    return out.read_text()


def first_row(md: str) -> str:
    return next(ln for ln in md.splitlines() if ln.startswith(f"| {BENCH} | "))


@pytest.fixture
def folders(tmp_path: Path) -> dict[str, Path]:
    return {
        "a42": write_run(tmp_path, "a42", {42: [1, 0, 1, 0]}),
        "a43": write_run(tmp_path, "a43", {43: [1, 1, 1, 0]}),
        "b": write_run(tmp_path, "b", {42: [0, 0, 0, 1]}),
    }


def test_single_folder_unchanged(monkeypatch, tmp_path, folders):
    md = run_script(monkeypatch, tmp_path, [f"A={folders['a42']}", f"B={folders['b']}"])
    assert "sampling seed 42, one sample per item. Scores are" in md
    assert "Seed spread" not in md
    # A mean 50.0, items sd .5774, 2 SE 57.7; B mean 25.0 (50.0); pair diff [1,0,1,-1] mean .25
    assert first_row(md).startswith(f"| {BENCH} | 4 | 50.0 (57.7) | 25.0 (50.0) | +25.0 (")


def test_two_folders_merge_and_average_before_pairing(monkeypatch, tmp_path, folders):
    md = run_script(monkeypatch, tmp_path, [f"A={folders['a42']}+{folders['a43']}", f"B={folders['b']}"])
    assert "sampling seeds A 42, 43; B 42, one sample per item and seed" in md
    # item means over seeds [1, .5, 1, 0]: mean 62.5, 2 SE 47.9; paired with B [0,0,0,1]: +37.5 (94.6)
    assert first_row(md).startswith(f"| {BENCH} | 4 | 62.5 (47.9) | 25.0 (50.0) | +37.5 (94.6) |")
    # seed means .5 and .75, standard deviation .1768 points 17.68
    assert "| A | 42, 43 | 17.68 | n/a |" in md


def test_seed_files_in_one_folder_equal_two_folders(monkeypatch, tmp_path, folders):
    both = write_run(tmp_path, "both", {42: [1, 0, 1, 0], 43: [1, 1, 1, 0]})
    md = run_script(monkeypatch, tmp_path, [f"A={both}", f"B={folders['b']}"])
    assert first_row(md).startswith(f"| {BENCH} | 4 | 62.5 (47.9) | 25.0 (50.0) | +37.5 (94.6) |")


def test_duplicate_seed_refused(monkeypatch, tmp_path, folders):
    other = write_run(tmp_path, "a42_again", {42: [1, 1, 1, 1]})
    with pytest.raises(SystemExit, match="seed 42 appears twice"):
        run_script(monkeypatch, tmp_path, [f"A={folders['a42']}+{other}", f"B={folders['b']}"])


def test_duplicate_run_name_refused(monkeypatch, tmp_path, folders):
    with pytest.raises(SystemExit, match="given twice"):
        run_script(monkeypatch, tmp_path, [f"A={folders['a42']}", f"A={folders['a43']}"])


def test_seeds_with_different_items_refused(monkeypatch, tmp_path, folders):
    short = write_run(tmp_path, "a43_short", {43: [1, 1, 1]})
    with pytest.raises(SystemExit, match="seeds must cover the same items"):
        run_script(monkeypatch, tmp_path, [f"A={folders['a42']}+{short}", f"B={folders['b']}"])


def test_missing_folder_in_merge_refused(monkeypatch, tmp_path, folders):
    with pytest.raises(SystemExit, match="no final/predictions_seed"):
        run_script(monkeypatch, tmp_path, [f"A={folders['a42']}+{tmp_path / 'not_there'}", f"B={folders['b']}"])


def test_item_set_mismatch_between_paired_runs_warns(monkeypatch, tmp_path, folders, capsys):
    short_b = write_run(tmp_path, "b_short", {42: [0, 0, 0]})
    run_script(monkeypatch, tmp_path, [f"A={folders['a42']}", f"B={short_b}"])
    err = capsys.readouterr().err
    assert f"warning: {BENCH}: A has 4 items, B has 3; the pair uses the 3 they share" in err


def test_same_seeds_for_all_runs_give_one_seed_list(monkeypatch, tmp_path, folders):
    b43 = write_run(tmp_path, "b43", {43: [0, 1, 0, 1]})
    md = run_script(monkeypatch, tmp_path, [f"A={folders['a42']}+{folders['a43']}", f"B={folders['b']}+{b43}"])
    assert "sampling seeds 42, 43, one sample per item and seed" in md
