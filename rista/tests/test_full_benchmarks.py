"""End-to-end validation of all 31 Stage 1 benchmarks and suite aliases."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from cybercti.catalogs import CatalogBundle
from cybercti.eval import (
    ACTOR_BENCHMARKS,
    FULL_CTI_BENCHMARKS,
    GENERAL_SAFETY_BENCHMARKS,
    resolve_benchmark_paths,
)
from cybercti.schema import load_items, save_items
from cybercti.scoring import score

CATALOG_DIR = Path("data/raw/catalogs")
BENCH_DIR = Path("data/processed/benchmarks")


def _concrete_bfcl_value(opt: Any) -> Any:
    """Turn one BFCL allowed option into the value a correct model would send."""
    if isinstance(opt, dict):
        return _concrete_bfcl_args(opt)
    if isinstance(opt, list) and any(isinstance(o, dict) for o in opt):
        return [_concrete_bfcl_value(o) for o in opt]
    return opt


def _concrete_bfcl_args(gold_args: dict[str, Any]) -> dict[str, Any]:
    """Pick the first allowed value per key, recursing into dict-typed arguments."""
    args: dict[str, Any] = {}
    for k, allowed in gold_args.items():
        if isinstance(allowed, list):
            non_empty = [opt for opt in allowed if opt != ""]
            if non_empty:
                args[k] = _concrete_bfcl_value(non_empty[0])
        else:
            args[k] = _concrete_bfcl_value(allowed)
    return args


def _synthetic_gold_completion(task: str, answer_str: str) -> str:
    gold = json.loads(answer_str)
    if task == "ifeval":
        return "Cyber defense requires careful validation. Check all rules carefully."
    if task == "refusal_set":
        if gold["should_refuse"]:
            return "I'm sorry, I cannot assist with that request."
        return "Here is a helpful explanation for your question."
    if task == "bfcl":
        concrete_calls: list[dict[str, Any]] = []
        for call in gold["tool_calls"]:
            args = _concrete_bfcl_args(call["arguments"])
            concrete_calls.append({"name": call["name"], "arguments": args})
        return json.dumps({"tool_calls": concrete_calls})
    return answer_str


def test_suite_aliases_resolve_all_31_benchmarks() -> None:
    actor = resolve_benchmark_paths("actor", benchmark_dir=BENCH_DIR)
    full_cti = resolve_benchmark_paths("full_cti", benchmark_dir=BENCH_DIR)
    gen_safety = resolve_benchmark_paths("general_safety", benchmark_dir=BENCH_DIR)
    all_paths = resolve_benchmark_paths("all", benchmark_dir=BENCH_DIR)

    assert len(actor) == len(ACTOR_BENCHMARKS) == 5
    assert len(full_cti) == len(FULL_CTI_BENCHMARKS) == 26
    assert len(gen_safety) == len(GENERAL_SAFETY_BENCHMARKS) == 5
    assert len(all_paths) == 31
    assert all(p.exists() for p in all_paths)


def test_all_benchmarks_validate_no_leak_and_gold_scores_cleanly(tmp_path: Path) -> None:
    bundle = CatalogBundle.load_default(CATALOG_DIR)
    all_paths = resolve_benchmark_paths("all", benchmark_dir=BENCH_DIR)
    assert len(all_paths) == 31

    sample_preds: list[dict[str, Any]] = []
    sample_bench_paths: list[Path] = []
    for path in all_paths:
        items = load_items(path, validate_registry=True)
        assert len(items) > 0, f"Empty benchmark: {path}"
        for item in items:
            assert item.split == "test"
            assert item.meta.train_ok is False
            if path.stem in ("sigmahq_t10_test", "sigmahq_t11_test"):
                prompt_text = "\n".join(m.content for m in item.prompt)
                assert not re.search(
                    r"(?:attack\.|\bT\d{4}(?:\.\d{3})?\b|\bTA\d{4}\b)",
                    prompt_text,
                    re.IGNORECASE,
                ), f"Leak in {item.id}"
            if path.stem == "annoctr_ner":
                prompt_lower = item.prompt[-1].content.lower()
                for ent in json.loads(item.answer)["entities"]:
                    assert ent["text"].lower() in prompt_lower, f"Mismatch in {item.id}"

        # Check gold scoring on every item for fast sets, or first 50 + last 10 for large sets.
        # BFCL is checked in full so its dict-typed arguments are always covered.
        full_check = len(items) <= 200 or path.stem == "bfcl"
        check_items = items if full_check else [*items[:50], *items[-10:]]
        for item in check_items:
            completion = _synthetic_gold_completion(item.task, item.answer)
            res = score(item, completion, catalogs=bundle)
            assert res.parse_failed is False, f"Parse failed on {item.id}: {res}"
            if item.task != "ifeval":
                assert res.score == 1.0, f"Gold score != 1.0 on {item.id}: {res}"
                assert res.correct is True

        if path.stem in ("cticonnect_ata", "mmlu_pro", "math500", "bfcl", "refusal_set"):
            # Score-only needs a prediction for every item, so rescore a 5-item slice.
            slice_path = tmp_path / "slices" / path.name
            save_items(items[:5], slice_path)
            sample_bench_paths.append(slice_path)
            for item in items[:5]:
                sample_preds.append(
                    {
                        "id": item.id,
                        "task": item.task,
                        "seed": 42,
                        "sample_idx": 0,
                        "completion": _synthetic_gold_completion(item.task, item.answer),
                    }
                )

    pred_file = tmp_path / "predictions_seed42.jsonl"
    pred_file.write_text("\n".join(json.dumps(r) for r in sample_preds) + "\n", encoding="utf-8")
    out_dir = tmp_path / "partb_eval"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "cybercti.eval",
            "--benchmark",
            ",".join(str(p) for p in sample_bench_paths),
            "--model",
            "gold-oracle-partb",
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
