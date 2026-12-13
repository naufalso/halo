"""Tests for cybercti.hub (Parquet round trip and verified pulls, no network)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from cybercti.hub import (
    STAGE3_TRAIN_REPO,
    carry_hub_fields,
    check_raw_inventory,
    jsonl_bytes,
    main,
    pull_datasets,
    pull_raw,
    pull_stage3_raw,
    read_parquet_items,
    sha256_bytes,
    stale_repo_files,
    write_datasets_manifest,
    write_parquet,
)
from cybercti.provenance import sha256_file
from cybercti.schema import (
    ChatMessage,
    Item,
    ItemMeta,
    canonical_answer_json,
    save_items,
)


def _items() -> list[Item]:
    extras = [
        {"attack_events": [{"EventID": 1, "Image": "C:\\x.exe"}], "normal_events": [{"a": None}]},
        {"support": {"s1": ["T1059", "T1566.001"]}, "score": 0.25, "note": "naïve ✓"},
        {},
    ]
    return [
        Item(
            id=f"x_{i}",
            task="ctibench_ate",
            split="test",
            prompt=[
                ChatMessage(role="system", content="sys"),
                ChatMessage(role="user", content=f"Prompt {i}\nwith \"quotes\""),
            ],
            answer=canonical_answer_json({"technique": "T1059.001"}),
            meta=ItemMeta(
                source="unit-test",
                source_id=str(i),
                date="2025-01-0" + str(i + 1) if i < 2 else None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra=extra,
            ),
        )
        for i, extra in enumerate(extras)
    ]


def test_parquet_round_trip_reproduces_frozen_jsonl(tmp_path: Path) -> None:
    items = _items()
    jsonl = tmp_path / "x.jsonl"
    save_items(items, jsonl)
    parquet = tmp_path / "x.parquet"
    write_parquet(items, parquet)
    back = read_parquet_items(parquet)
    assert back == items
    assert jsonl_bytes(back) == jsonl.read_bytes()


def _publish(tmp_path: Path) -> tuple[Path, Path, dict]:
    """Make a fake Hub file and a manifest that points at it."""
    items = _items()
    hub_file = tmp_path / "hub" / "benchmarks" / "x" / "test.parquet"
    parquet_sha = write_parquet(items, hub_file)
    local = tmp_path / "processed" / "x.jsonl"
    entry = {
        "name": "x",
        "hf_repo": "org/repo",
        "hf_revision": "abc123",
        "hf_path": "benchmarks/x/test.parquet",
        "parquet_sha256": parquet_sha,
        "rows": 3,
        "sha256": sha256_bytes(jsonl_bytes(items)),
        "local_path": str(local),
    }
    manifest = tmp_path / "datasets.yaml"
    write_datasets_manifest(manifest, [entry])
    return manifest, local, entry


def test_pull_datasets_verifies_and_writes(tmp_path: Path) -> None:
    manifest, local, entry = _publish(tmp_path)
    calls: list[dict] = []

    def download(**kw: str) -> str:
        calls.append(kw)
        return str(tmp_path / "hub" / kw["filename"])

    assert pull_datasets(manifest, root=tmp_path, download=download) == [local]
    assert calls[0]["revision"] == "abc123" and calls[0]["repo_type"] == "dataset"
    assert sha256_file(local) == entry["sha256"]
    # Already matching: nothing written.
    assert pull_datasets(manifest, root=tmp_path, download=download) == []
    # A different local file is not overwritten without force.
    local.write_text("changed\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        pull_datasets(manifest, root=tmp_path, download=download)
    assert pull_datasets(manifest, root=tmp_path, download=download, force=True) == [local]
    with pytest.raises(ValueError, match="Not in the manifest"):
        pull_datasets(manifest, root=tmp_path, names=["nope"], download=download)


@pytest.mark.parametrize("field", ["parquet_sha256", "sha256"])
def test_pull_datasets_rejects_hash_mismatch(tmp_path: Path, field: str) -> None:
    manifest, local, entry = _publish(tmp_path)
    entry[field] = "0" * 64
    write_datasets_manifest(manifest, [entry])
    with pytest.raises(ValueError, match="differs from the manifest"):
        pull_datasets(
            manifest, root=tmp_path, download=lambda **kw: str(tmp_path / "hub" / kw["filename"])
        )
    assert not local.exists()


def test_pull_datasets_checks_every_entry_before_downloading(tmp_path: Path) -> None:
    manifest, local, entry = _publish(tmp_path)
    rebuilt = dict(entry, name="y", hf_revision=None, local_path=str(tmp_path / "y.jsonl"))
    write_datasets_manifest(manifest, [entry, rebuilt])

    def no_download(**kw: str) -> str:
        raise AssertionError("no download may start")

    with pytest.raises(ValueError, match="y: manifest has no hf_revision"):
        pull_datasets(manifest, root=tmp_path, names=["x", "y"], download=no_download)
    with pytest.raises(ValueError, match="Not in the manifest: nope"):
        pull_datasets(manifest, root=tmp_path, names=["x", "nope"], download=no_download)
    with pytest.raises(FileNotFoundError):
        pull_datasets(tmp_path / "missing.yaml", download=no_download)
    assert not local.exists()
    # Without names, a dataset that is not on the Hub yet is skipped with a warning.
    warnings: list[str] = []
    pulled = pull_datasets(
        manifest,
        root=tmp_path,
        download=lambda **kw: str(tmp_path / "hub" / kw["filename"]),
        warn=warnings.append,
    )
    assert pulled == [local]
    assert len(warnings) == 1 and warnings[0].startswith("skipped y:")


def test_pull_datasets_refuses_conflicts_and_unsafe_paths_before_downloading(
    tmp_path: Path,
) -> None:
    manifest, local, entry = _publish(tmp_path)
    other = dict(entry, name="z", local_path=str(tmp_path / "z.jsonl"))
    write_datasets_manifest(manifest, [other, entry])
    local.parent.mkdir(parents=True)
    local.write_text("changed\n", encoding="utf-8")

    def no_download(**kw: str) -> str:
        raise AssertionError("no download may start")

    with pytest.raises(FileExistsError):
        pull_datasets(manifest, root=tmp_path, download=no_download)
    assert not (tmp_path / "z.jsonl").exists()
    write_datasets_manifest(manifest, [dict(entry, local_path="../outside.jsonl")])
    with pytest.raises(ValueError, match="outside"):
        pull_datasets(manifest, root=tmp_path, download=no_download)


def test_carry_hub_fields_keeps_location_only_for_same_bytes(tmp_path: Path) -> None:
    manifest, _, entry = _publish(tmp_path)
    rebuilt = {"name": "x", "hf_repo": None, "git_commit": "c2", "sha256": entry["sha256"]}
    changed = dict(rebuilt, sha256="f" * 64)
    new = {"name": "y", "hf_repo": None, "sha256": "e" * 64}
    out = carry_hub_fields(manifest, [rebuilt, changed, new])
    assert list(out[0])[:5] == ["name", "hf_repo", "hf_revision", "hf_path", "parquet_sha256"]
    assert out[0]["hf_revision"] == "abc123" and out[0]["git_commit"] == "c2"
    # The build that first made the same bytes is kept; a changed dataset records the new one.
    write_datasets_manifest(manifest, [dict(entry, git_commit="c1", created="2026-01-01")])
    same = dict(rebuilt, created="2026-12-04")
    out = carry_hub_fields(manifest, [same, dict(same, sha256="f" * 64)])
    assert out[0]["git_commit"] == "c1" and out[0]["created"] == "2026-01-01"
    assert out[1]["git_commit"] == "c2" and out[1]["created"] == "2026-12-04"
    out = carry_hub_fields(manifest, [rebuilt, changed, new])
    assert out[1]["hf_repo"] is None and out[1]["hf_revision"] is None
    assert out[2]["hf_path"] is None


def test_pull_raw_verifies_every_file_before_writing(tmp_path: Path) -> None:
    hub_raw = tmp_path / "hub" / "raw" / "benchmarks"
    hub_raw.mkdir(parents=True)
    (hub_raw / "a.tsv").write_text("a\tb\n", encoding="utf-8")
    (hub_raw / "b.tsv").write_text("b\n", encoding="utf-8")
    hub_manifest = tmp_path / "hub.yaml"
    files = {f"benchmarks/{n}": sha256_file(hub_raw / n) for n in ("a.tsv", "b.tsv")}

    def write_hub(raw_files: dict[str, str]) -> None:
        doc = {"repo": "org/repo", "revision": "abc123", "raw_files": raw_files}
        hub_manifest.write_text(yaml.safe_dump(doc), encoding="utf-8")

    write_hub(files)
    raw_dir = tmp_path / "raw"

    def download(**kw: str) -> str:
        assert kw["revision"] == "abc123"
        return str(tmp_path / "hub" / kw["filename"])

    a, b = raw_dir / "benchmarks/a.tsv", raw_dir / "benchmarks/b.tsv"
    assert pull_raw(hub_manifest, raw_dir, download=download) == [a, b]
    assert a.read_text(encoding="utf-8") == "a\tb\n"
    assert pull_raw(hub_manifest, raw_dir, download=download) == []
    # A tampered download stops the run before any file is written.
    a.unlink()
    b.unlink()
    (hub_raw / "b.tsv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256 differs"):
        pull_raw(hub_manifest, raw_dir, download=download)
    assert not a.exists()
    # A differing local file is refused before any download.
    a.parent.mkdir(parents=True, exist_ok=True)
    b.write_text("local\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        pull_raw(hub_manifest, raw_dir, download=download)
    assert not a.exists()
    write_hub({"../escape.tsv": files["benchmarks/a.tsv"]})
    with pytest.raises(ValueError, match="outside"):
        pull_raw(hub_manifest, raw_dir, download=download)
    write_hub({})
    with pytest.raises(ValueError, match="no raw_files"):
        pull_raw(hub_manifest, raw_dir, download=download)


def test_cli_rejects_options_that_fetch_nothing() -> None:
    with pytest.raises(SystemExit):
        main(["pull", "--no-benchmarks"])
    with pytest.raises(SystemExit):
        main(["pull", "--raw", "--no-benchmarks", "--names", "x"])


def test_pull_writes_through_a_fresh_temp_file_not_a_planted_symlink(tmp_path: Path) -> None:
    manifest, local, _ = _publish(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep\n", encoding="utf-8")
    local.parent.mkdir(parents=True)
    (local.parent / "x.jsonl.part").symlink_to(outside)
    pulled = pull_datasets(
        manifest, root=tmp_path, download=lambda **kw: str(tmp_path / "hub" / kw["filename"])
    )
    assert pulled == [local]
    assert outside.read_text(encoding="utf-8") == "keep\n"
    leftovers = [p.name for p in local.parent.iterdir() if p.name not in {"x.jsonl", "x.jsonl.part"}]
    assert leftovers == []


def test_check_raw_inventory_refuses_empty_or_partial_raw() -> None:
    previous = {"a.tsv": "1", "b.tsv": "2"}
    with pytest.raises(ValueError, match="empty or missing"):
        check_raw_inventory({}, previous)
    with pytest.raises(ValueError, match="1 raw file"):
        check_raw_inventory({"a.tsv": "1"}, previous)
    check_raw_inventory({"a.tsv": "1"}, previous, allow_removal=True)
    check_raw_inventory({"a.tsv": "9", "b.tsv": "2", "c.tsv": "3"}, previous)
    check_raw_inventory({"a.tsv": "1"}, {})


def test_stale_repo_files_lists_only_managed_paths_not_kept() -> None:
    repo = [
        "README.md",
        "manifests/datasets.yaml",
        "benchmarks/cybermetric_2000/test.parquet",
        "benchmarks/cybermetric_500/test.parquet",
        "raw/benchmarks/CyberMetric-2000-v1.json",
        "raw/benchmarks/CyberMetric-500-v1.json",
        "benchmarks/t12_test_c2025-07-01/test.parquet",
    ]
    keep = {"benchmarks/cybermetric_500/test.parquet", "raw/benchmarks/CyberMetric-500-v1.json"}
    assert stale_repo_files(repo, keep) == [
        "benchmarks/cybermetric_2000/test.parquet",
        "raw/benchmarks/CyberMetric-2000-v1.json",
    ]


def test_pull_stage3_raw_maps_paths_and_uses_last_upload(tmp_path: Path) -> None:
    hub = tmp_path / "hub"
    files = {
        "raw/sources/nvd/a.json": "nvd\n",
        "raw/interim/dates.json": "{}\n",
        "raw/licenses/L.txt": "license\n",
    }
    for rel, text in files.items():
        (hub / rel).parent.mkdir(parents=True, exist_ok=True)
        (hub / rel).write_text(text, encoding="utf-8")
    shas = {rel: sha256_file(hub / rel) for rel in files}
    manifest = tmp_path / "hub_stage3.yaml"
    uploads = [
        {
            "cutoff": "2025-07-01",
            "revisions": {STAGE3_TRAIN_REPO: "old"},
            "raw_files": {},
        },
        {
            "cutoff": "2025-07-01",
            "revisions": {STAGE3_TRAIN_REPO: "new"},
            "raw_files": shas,
        },
    ]
    manifest.write_text(yaml.safe_dump({"uploads": uploads}), encoding="utf-8")

    def download(**kw: str) -> str:
        assert kw["revision"] == "new" and kw["repo_id"] == STAGE3_TRAIN_REPO
        return str(hub / kw["filename"])

    root = tmp_path / "repo"
    got = pull_stage3_raw(manifest, only="raw/sources/", download=download, root=root)
    assert got == [root / "data/raw/sources/nvd/a.json"]
    got = pull_stage3_raw(manifest, cutoff="2025-07-01", download=download, root=root)
    assert sorted(got) == [
        root / "data/interim/dates.json",
        root / "data/raw/licenses/L.txt",
    ]
    (hub / "raw/licenses/L.txt").write_text("tampered\n", encoding="utf-8")
    (root / "data/raw/licenses/L.txt").unlink()
    with pytest.raises(ValueError, match="sha256 differs"):
        pull_stage3_raw(manifest, download=download, root=root)
    with pytest.raises(ValueError, match="no upload"):
        pull_stage3_raw(manifest, cutoff="2030-01-01", download=download, root=root)
