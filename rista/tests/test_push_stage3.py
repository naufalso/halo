"""scripts/push_stage3_to_hub.py: clash rules, raw deletions and the card's cutoffs."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "push_stage3_to_hub",
    Path(__file__).resolve().parents[1] / "scripts" / "push_stage3_to_hub.py",
)
assert _SPEC and _SPEC.loader
push = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(push)

OLD = "stage3/c2025-07-01/t12/train.parquet"
NEW = "stage3/c2026-02-01/t12/train.parquet"


def test_new_cutoff_replaces_shared_files_only() -> None:
    on_hub = {OLD, "README.md", "NOTICE.md", "raw/sources/nvd/a.json"}
    staged = {NEW, "README.md", "NOTICE.md", "raw/sources/nvd/a.json"}
    assert push.clashing_paths(on_hub, staged, {NEW}, update=False) == set()
    # Re-uploading an existing cutoff without --update is refused.
    assert push.clashing_paths(on_hub, {OLD}, {OLD}, update=False) == {OLD}


def test_update_replaces_only_its_own_cutoff() -> None:
    report = "stage3/c2025-07-01/reports/build_report.json"
    on_hub = {OLD, report, NEW}
    assert push.clashing_paths(on_hub, {OLD, report}, {OLD}, update=True) == set()
    assert push.clashing_paths(on_hub, {OLD, NEW}, {OLD}, update=True) == {NEW}


def test_raw_to_delete_needs_the_local_source(tmp_path: Path) -> None:
    (tmp_path / "cisa_advisories").mkdir()
    previous = {
        "raw/sources/cisa_advisories/AA1.md": "a",
        "raw/sources/cisa_advisories/AA2.md": "b",
    }
    current = {"raw/sources/cisa_advisories/AA1.md": "a"}
    assert push.raw_to_delete(previous, current, tmp_path) == [
        "raw/sources/cisa_advisories/AA2.md"
    ]
    with pytest.raises(SystemExit, match="missing locally"):
        push.raw_to_delete({"raw/sources/nvd/x.json": "c"}, {}, tmp_path)


def test_card_lists_every_cutoff() -> None:
    manifest = [
        {
            "name": "t12_train_c2025-07-01",
            "hf_repo": push.TRAIN_REPO,
            "hf_path": OLD,
            "rows": 3,
            "git_commit": "aaa",
        },
        {
            "name": "t12_test_c2025-07-01",
            "hf_repo": push.BENCH_REPO,
            "hf_path": "benchmarks/t12_test_c2025-07-01/test.parquet",
            "rows": 1,
            "git_commit": "aaa",
        },
    ]
    current = [
        {
            "name": "t12_train_c2026-02-01",
            "hf_repo": push.TRAIN_REPO,
            "hf_path": NEW,
            "rows": 5,
            "git_commit": "bbb",
        }
    ]
    sections = push.card_sections(manifest, current, push.TRAIN_REPO)
    assert [cutoff for cutoff, _ in sections] == ["2025-07-01", "2026-02-01"]
    card = push._card(sections, ["MIT"])
    assert "config_name: t12_c2025-07-01" in card
    assert "config_name: t12_c2026-02-01" in card
    assert "benchmarks/" not in card.split("---")[1]


def test_check_clean_requires_build_minus_removals(tmp_path: Path) -> None:
    built, clean = tmp_path / "t_train.jsonl", tmp_path / "t_train.clean.jsonl"
    built.write_text("".join(f'{{"id": "{i}"}}\n' for i in "abc"), encoding="utf-8")
    clean.write_text('{"id": "a"}\n{"id": "c"}\n', encoding="utf-8")
    push.check_clean(built, clean, {"b"})
    with pytest.raises(SystemExit, match="rerun dedup"):
        push.check_clean(built, clean, set())


def test_latest_raw_files_uses_the_last_inventory() -> None:
    manifest = {
        "uploads": [
            {"cutoff": "2025-07-01", "raw_files": {"raw/a.md": "1", "raw/b.md": "2"}},
            {"cutoff": "2025-07-01", "revisions": {"x": "y"}},  # a reports-only fix
            {"cutoff": "2025-07-01", "raw_files": {"raw/a.md": "3"}},
            {"cutoff": "2026-02-01", "raw_files": {"raw/c.md": "4"}},
        ]
    }
    assert push.latest_raw_files(manifest, "2025-07-01") == {"raw/a.md": "3"}
    assert push.latest_raw_files(manifest, "1999-01-01") == {}
