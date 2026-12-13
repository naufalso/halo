"""Tests for t18 deterministic generator and the fixed actor/attribution benchmark subset."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cybercti.catalogs import CatalogBundle
from cybercti.schema import load_items
from cybercti.scoring import score
from cybercti.tasks import generate_t18_items

CATALOG_DIR = Path("data/raw/catalogs")
BENCH_DIR = Path("data/processed/benchmarks")


def test_t18_determinism_and_time_split_isolation() -> None:
    bundle = CatalogBundle.load_default(CATALOG_DIR)
    assert bundle.attack is not None

    cutoff = "2025-01-01"
    test_a = generate_t18_items(bundle.attack, split="test", cutoff_date=cutoff, seed=42)
    test_b = generate_t18_items(bundle.attack, split="test", cutoff_date=cutoff, seed=42)
    assert [it.to_jsonl_line() for it in test_a] == [it.to_jsonl_line() for it in test_b]
    assert len(test_a) >= 20

    train_items = generate_t18_items(bundle.attack, split="train", cutoff_date=cutoff, seed=42)
    assert len(train_items) > 0
    # Test items are never trainable; train items are.
    assert all(it.meta.train_ok is False for it in test_a)
    assert all(it.meta.train_ok is True for it in train_items)

    post_rels = {
        r.description: r.created
        for r in bundle.attack.group_technique_rels
        if r.created >= cutoff
    }
    pre_rels = {
        r.description: r.created
        for r in bundle.attack.group_technique_rels
        if r.created < cutoff
    }
    assert post_rels and pre_rels
    for item in test_a:
        assert item.meta.date is not None
        assert item.meta.date >= cutoff
        # Gold answer must score 1.0 against its own sentence_techniques.
        res = score(item, item.answer, catalogs=bundle)
        assert res.score == 1.0 and res.correct and not res.parse_failed

    for item in train_items:
        assert item.meta.date is not None
        assert item.meta.date < cutoff


def test_actor_benchmarks_built_valid_and_gold_scores_one(tmp_path: Path) -> None:
    bundle = CatalogBundle.load_default(CATALOG_DIR)
    expected_files = {
        "t18_test.jsonl": ("t18", False),
        "ctibench_taa.jsonl": ("ctibench_taa", False),
        "ctibench_ate.jsonl": ("ctibench_ate", False),
        "athenabench_taa.jsonl": ("athenabench_taa", False),
        "athenabench_ate.jsonl": ("athenabench_ate", False),
    }

    pred_rows: list[dict] = []
    for fname, (task_id, expected_train_ok) in expected_files.items():
        fpath = BENCH_DIR / fname
        assert fpath.exists(), f"Missing built benchmark {fpath}"
        items = load_items(fpath, validate_registry=True)
        assert len(items) > 0
        for item in items:
            assert item.task == task_id
            assert item.split == "test"
            assert item.meta.train_ok is expected_train_ok
            res = score(item, item.answer, catalogs=bundle)
            assert res.score == 1.0, f"Gold failed on {item.id}: {res}"
            assert res.correct is True
            assert res.parse_failed is False
            pred_rows.append(
                {
                    "id": item.id,
                    "task": item.task,
                    "seed": 42,
                    "sample_idx": 0,
                    "completion": item.answer,
                }
            )

    # Verify offline rescoring over the full `actor` bundle via CLI.
    pred_file = tmp_path / "predictions_seed42.jsonl"
    pred_file.write_text(
        "\n".join(json.dumps(r) for r in pred_rows) + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "eval_out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cybercti.eval",
            "--benchmark",
            "actor",
            "--model",
            "gold-oracle",
            "--score-only",
            str(pred_file),
            "--output-dir",
            str(out_dir),
        ],
        check=True,
    )
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["aggregated"]["ALL"]["parse_failures"] == 0
    assert summary["aggregated"]["ALL"]["our_score_mean"] == 1.0
    assert summary["aggregated"]["ALL"]["correct"] == summary["aggregated"]["ALL"]["total"]
