"""scripts/stage3_answer_overlap.py: answer n-grams come from unescaped JSON strings."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json

_SPEC = importlib.util.spec_from_file_location(
    "stage3_answer_overlap",
    Path(__file__).resolve().parents[1] / "scripts" / "stage3_answer_overlap.py",
)
assert _SPEC and _SPEC.loader
overlap = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(overlap)


def _item(answer: dict) -> Item:
    return Item(
        id="t19_train_x",
        task="t19",
        split="train",
        prompt=[ChatMessage(role="user", content="write a rule")],
        answer=canonical_answer_json(answer),
        meta=ItemMeta(
            source="s",
            source_id="x",
            date="2024-01-01",
            license="MIT",
            generator_version="0",
            train_ok=True,
        ),
    )


def test_answer_text_unescapes_newlines() -> None:
    rule = "Image|endswith:\n- cmd.exe\n- cscript.exe\n- mshta.exe"
    text = overlap.answer_text(_item({"rule": rule, "technique": "T1059"}))
    assert "cmd.exe\n- cscript.exe" in text
    assert overlap.ngrams(text, 4) >= overlap.ngrams(rule, 4)
    assert "n" not in overlap.tokenize_for_ngrams(text)


def test_strip_report_text_drops_quotes() -> None:
    import json

    spec = importlib.util.spec_from_file_location(
        "push_stage3_to_hub",
        Path(__file__).resolve().parents[1] / "scripts" / "push_stage3_to_hub.py",
    )
    assert spec and spec.loader
    push = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(push)
    md = "### Pair 1\n- Train: `a`\n- Train text: `x`\n- Matched text: `secret test`\n"
    assert push.strip_report_text("r.md", md) == "### Pair 1\n- Train: `a`\n"
    js = json.dumps(
        {"flagged_samples": [{"train_id": "a", "matched_text": "t", "train_text": "x"}]}
    )
    out = json.loads(push.strip_report_text("r.json", js))
    assert out == {"flagged_samples": [{"train_id": "a"}]}


def test_answer_overlap_updates_report_and_refuses_rerun(tmp_path: Path) -> None:
    import json

    import pytest

    from cybercti.data.dedup import run_dedup
    from cybercti.schema import save_items

    rule = " ".join(f"token{i}" for i in range(30))
    train_items = [
        _item({"rule": rule}),
        _item({"rule": " ".join(f"other{i}" for i in range(30))}).model_copy(
            update={
                "id": "t19_train_y",
                "prompt": [ChatMessage(role="user", content="write another rule")],
            }
        ),
    ]
    train_p = tmp_path / "t19_train.jsonl"
    save_items(train_items, train_p)
    sigma = _item({"rule": "unused"}).model_copy(
        update={
            "id": "sigma_1",
            "split": "test",
            "prompt": [ChatMessage(role="user", content=rule)],
        }
    )
    sigma_p = tmp_path / "sigma.jsonl"
    save_items([sigma], sigma_p)
    out = tmp_path / "dedup"
    run_dedup(
        train_patterns=[str(train_p)],
        against_patterns=[str(tmp_path / "sigma.jsonl")],
        out_dir=out,
        workers=1,
        write_clean=True,
    )
    assert not (out / "removed_ids.jsonl").read_text().strip()
    argv = ["--dedup-dir", str(out), "--train", str(train_p), "--against", str(sigma_p)]
    argv += ["--template-max-doc-freq", "1"]  # one reference item: keep its n-grams
    overlap.main(argv)
    summary = json.loads((out / "answer_overlap.json").read_text())
    assert [r["id"] for r in summary["removed"]] == ["t19_train_x"]
    report = json.loads((out / "contamination_report.json").read_text())
    assert report["totals"]["kept"] == 1
    assert len((tmp_path / "t19_train.clean.jsonl").read_text().splitlines()) == 1
    with pytest.raises(SystemExit):
        overlap.main(argv)
    assert json.loads((out / "answer_overlap.json").read_text()) == summary
