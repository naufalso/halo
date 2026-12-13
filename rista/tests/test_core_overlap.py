"""scripts/stage3_core_overlap.py: subject CVE and whole-sentence overlap after dedup."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from cybercti.data.dedup import run_dedup
from cybercti.schema import ChatMessage, Item, ItemMeta, save_items

_SPEC = importlib.util.spec_from_file_location(
    "stage3_core_overlap",
    Path(__file__).resolve().parents[1] / "scripts" / "stage3_core_overlap.py",
)
assert _SPEC and _SPEC.loader
core = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(core)

SCAFFOLD = (
    "Which CWE weaknesses does this vulnerability have? List every CWE ID that applies."
)
STOCK = (
    "This makes it possible for authenticated attackers to inject arbitrary web scripts "
    "in pages that will execute whenever a user accesses an injected page."
)


def _item(
    item_id: str, text: str, *, split: str = "train", source_id: str = "x"
) -> Item:
    return Item(
        id=item_id,
        task=item_id.split("_")[0],
        split=split,
        prompt=[
            ChatMessage(role="system", content="You are an analyst."),
            ChatMessage(role="user", content=text),
        ],
        answer=json.dumps({"cwe": ["CWE-79"]}),
        meta=ItemMeta(
            source="unit_test",
            source_id=source_id,
            date="2024-01-01" if split != "test" else "2025-08-01",
            license="Apache-2.0",
            generator_version="0",
            train_ok=split != "test",
        ),
    )


def _ours(item_id: str, cve: str, desc: str, *, split: str = "train") -> Item:
    return _item(
        item_id,
        f"CVE ID: {cve}\nDescription: {desc}\n\n{SCAFFOLD}",
        split=split,
        source_id=cve,
    )


def _bench(item_id: str, desc: str, source_id: str) -> Item:
    return _item(
        item_id,
        f'Output JSON format: {{"cwe": ["CWE-79"]}}\n\nCVE description:\n{desc}',
        split="test",
        source_id=source_id,
    )


def _desc(name: str) -> str:
    return (
        f"The {name} plugin for WordPress is vulnerable to Stored Cross-Site Scripting via "
        f"the {name.lower()} shortcode in all versions up to 1.2.3 due to missing escaping."
    )


def test_subject_and_against_cves() -> None:
    by_source = _ours(
        "t04_train_a", "CVE-2024-0001", "See also CVE-2020-9999 for details."
    )
    assert core.subject_cves(by_source) == {"CVE-2024-0001"}
    by_line = _item(
        "t01_train_b", "CVE ID: cve-2023-1234\nDescription: x", source_id="map-1"
    )
    assert core.subject_cves(by_line) == {"CVE-2023-1234"}
    prose_only = _item("t17_train_c", "An attack like CVE-2021-44228 abuses lookups.")
    assert core.subject_cves(prose_only) == set()
    mcq = _item(
        "ckt_1", "Which CVE? A) CVE-2019-0001 B) CVE-2019-0002", source_id="row_1"
    )
    assert core.against_cves(mcq) == {"CVE-2019-0001", "CVE-2019-0002"}


def test_text_units_label_prose_and_length() -> None:
    desc = _desc("Mortgage Calculator")
    ours = core.text_units(f"CVE ID: CVE-1\nDescription: {desc}", 12)
    theirs = core.text_units(f"CVE description:\n{desc}", 12)
    shared = set(ours) & set(theirs)
    assert shared and all(ours[u][2] and theirs[u][2] for u in shared)
    assert core.text_units("Use after free in Office allows code execution.", 12) == {}
    spl = (
        "by Processes.action Processes.dest Processes.parent_process Processes.process_id "
        * 2
    )
    assert core.text_units(spl, 12) == {}
    # Digit masking makes slot-filled scaffold lines count as one boilerplate unit.
    a = core.text_units(f"Tag the rule with attack.t1059 and {STOCK}", 12)
    b = core.text_units(f"Tag the rule with attack.t1218 and {STOCK}", 12)
    assert set(a).isdisjoint(b)
    assert {v[0] for v in a.values()} == {v[0] for v in b.values()}


def _setup(tmp_path: Path) -> tuple[list[Path], list[Path], Path]:
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    train = [
        # Subject CVE is a benchmark item's subject (different wording).
        _ours("t05_train_cve", "CVE-2024-0001", _desc("Alpha Gallery")),
        # Cites a test CVE only in prose: kept.
        _ours(
            "t04_train_prose",
            "CVE-2024-0002",
            "Incomplete fix for CVE-2024-0001 in a tool.",
        ),
        # Same description as a CTIBench row without any CVE ID: removed (line).
        _ours("t04_train_desc", "CVE-2024-0003", _desc("Bravo Forms")),
        # Same description as our own test item under another CVE ID: removed (line).
        _ours("t04_dev_dup", "CVE-2024-0004", _desc("Charlie Menu")),
        # Shares only the stock sentence (in many lines) and the scaffold: kept.
        _ours("t04_train_stock", "CVE-2024-0005", f"{_desc('Delta Table')} {STOCK}"),
    ]
    # The stock sentence sits in six different lines: boilerplate for --max-contexts 3.
    test = [
        _ours(
            f"t04_test_{i}", f"CVE-2026-{i:04d}", f"{_desc(name)} {STOCK}", split="test"
        )
        for i, name in enumerate(["Echo", "Fox", "Golf", "Hotel", "India", "Juliet"])
    ]
    test.append(
        _ours("t04_test_dup", "CVE-2026-0100", _desc("Charlie Menu"), split="test")
    )
    bench = [
        _bench(
            "athena_1", "A different text about the same plugin bug.", "CVE-2024-0001"
        ),
        _bench("ctibench_1", _desc("Bravo Forms"), "row_0001"),
    ]
    paths = {
        "t04_train": [i for i in train if i.id.startswith("t04_train")],
        "t04_dev": [i for i in train if i.id.startswith("t04_dev")],
        "t05_train": [i for i in train if i.id.startswith("t05_train")],
    }
    train_paths = []
    for name, items in paths.items():
        save_items(items, tasks / f"{name}.jsonl")
        train_paths.append(tasks / f"{name}.jsonl")
    save_items(test, tasks / "t04_test.jsonl")
    save_items(bench, tmp_path / "bench.jsonl")
    unrelated = tmp_path / "unrelated.jsonl"
    save_items([_item("u_1", "nothing in common at all here", split="test")], unrelated)
    run_dedup(
        train_patterns=[str(p) for p in train_paths],
        against_patterns=[str(unrelated)],
        out_dir=tmp_path / "dedup",
        workers=1,
        write_clean=True,
    )
    return (
        train_paths,
        [tmp_path / "bench.jsonl", tasks / "t04_test.jsonl"],
        tmp_path / "dedup",
    )


def test_core_overlap_end_to_end(tmp_path: Path) -> None:
    train, against, dedup_dir = _setup(tmp_path)
    argv = ["--dedup-dir", str(dedup_dir), "--train", *map(str, train)]
    argv += ["--against", *map(str, against)]
    argv += ["--max-contexts", "3", "--max-file-items", "3"]
    core.main(argv)

    summary = json.loads((dedup_dir / "core_overlap.json").read_text())
    removed = {r["id"]: r for r in summary["removed"]}
    assert set(removed) == {"t05_train_cve", "t04_train_desc", "t04_dev_dup"}
    assert removed["t05_train_cve"]["reason"] == "cve_id"
    assert removed["t05_train_cve"]["matched_id"] == "athena_1"
    assert removed["t04_train_desc"]["reason"] == "sentence_exact"
    assert removed["t04_train_desc"]["matched_id"] == "ctibench_1"
    assert removed["t04_dev_dup"]["matched_id"] == "t04_test_dup"
    assert "matched_text" not in json.dumps(summary)

    rows = [
        json.loads(x)
        for x in (dedup_dir / "removed_ids.jsonl").read_text().splitlines()
    ]
    assert {r["id"] for r in rows} == set(removed)
    clean = (train[0].parent / "t04_train.clean.jsonl").read_text()
    assert "t04_train_prose" in clean and "t04_train_desc" not in clean
    report = json.loads((dedup_dir / "contamination_report.json").read_text())
    assert report["totals"]["post_dedup_removed"] == 3
    assert report["totals"]["kept"] == 2
    assert "post-dedup steps): 3" in (dedup_dir / "contamination_report.md").read_text()

    with pytest.raises(SystemExit):
        core.main(argv)


def test_scaffold_kept_when_file_items_allow(tmp_path: Path) -> None:
    """With a loose per-file limit, the shared scaffold line alone would remove items."""
    train, against, dedup_dir = _setup(tmp_path)
    argv = ["--dedup-dir", str(dedup_dir), "--train", *map(str, train)]
    argv += ["--against", *map(str, against), "--max-file-items", "100"]
    core.main(argv)
    summary = json.loads((dedup_dir / "core_overlap.json").read_text())
    assert "t04_train_prose" in {r["id"] for r in summary["removed"]}


def test_cve_scope_subject_ignores_mentions(tmp_path: Path) -> None:
    train, against, dedup_dir = _setup(tmp_path)
    mcq = tmp_path / "mcq.jsonl"
    save_items(
        [_item("mcq_1", "Which CVE? A) CVE-2024-0002 B) CVE-2019-1", split="test")], mcq
    )
    argv = ["--dedup-dir", str(dedup_dir), "--train", *map(str, train)]
    argv += ["--against", *map(str, against), str(mcq), "--cve-scope", "subject"]
    argv += ["--max-file-items", "3"]
    core.main(argv)
    summary = json.loads((dedup_dir / "core_overlap.json").read_text())
    removed = {r["id"]: r for r in summary["removed"]}
    assert "t04_train_prose" not in removed
    assert removed["t05_train_cve"]["match"] == "against_subject"


def test_cve_scope_text_counts_mentions(tmp_path: Path) -> None:
    train, against, dedup_dir = _setup(tmp_path)
    mcq = tmp_path / "mcq.jsonl"
    save_items(
        [_item("mcq_1", "Which CVE? A) CVE-2024-0002 B) CVE-2019-1", split="test")], mcq
    )
    argv = ["--dedup-dir", str(dedup_dir), "--train", *map(str, train)]
    argv += ["--against", *map(str, against), str(mcq), "--max-file-items", "3"]
    core.main(argv)
    summary = json.loads((dedup_dir / "core_overlap.json").read_text())
    removed = {r["id"]: r for r in summary["removed"]}
    assert removed["t04_train_prose"]["match"] == "against_mention"
    assert removed["t04_train_prose"]["matched_id"] == "mcq_1"


def test_file_limit_scales_with_file_size() -> None:
    from collections import Counter

    big: dict[bytes, int] = {}
    core._max_into(big, Counter({b"desc": 50, b"scaffold": 120_000}), 122_000, 0.001)
    assert big == {b"scaffold": 120_000}  # 50 of 122,000 items is not scaffold
    small: dict[bytes, int] = {}
    core._max_into(small, Counter({b"line": 50}), 364, 0.001)
    assert small == {b"line": 50}  # 50 of 364 items is; compared with --max-file-items


def test_short_whole_line_is_a_unit() -> None:
    line = "Use after free in DNS Server allows code execution."
    assert core.text_units(line, 12) == {}
    units = core.text_units(f"Description: {line}", 12, 6)
    assert len(units) == 1 and next(iter(units.values()))[2]


def test_short_lines_need_a_sentence_of_plain_words() -> None:
    for line in (
        "Event fields available: EventID, EventType, Image, TargetObject, Details",
        "| project-reorder *, Tags, TrafficLightProtocolLevel, Url, Type",
        "count min(_time) as firstTime max(_time) as lastTime",
        "Technique: T1021.003 (Distributed Component Object Model)",
    ):
        assert core.text_units(line, 12, 6) == {}, line
    units = core.text_units(
        "Use after free in DNS Server allows code execution.", 12, 6
    )
    assert len(units) == 1 and next(iter(units.values()))[3]


def test_short_description_line_without_period_is_a_unit() -> None:
    title = "Windows Ancillary Function Driver for WinSock Elevation of Privilege Vulnerability"
    units = core.text_units(f"CVE ID: CVE-1\nDescription: {title}", 12, 6)
    assert len(units) == 1 and next(iter(units.values()))[3]
    # The same words under another label, or with no label, still need a period.
    assert core.text_units(f"Detection name: {title}", 12, 6) == {}
    assert core.text_units(title, 12, 6) == {}
