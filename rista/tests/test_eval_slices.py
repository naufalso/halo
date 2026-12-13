"""cybercti.eval.slices: per-slice means from a scored run."""

from __future__ import annotations

import json
from pathlib import Path

from cybercti.eval.slices import render_markdown, slice_scores
from cybercti.schema import ChatMessage, Item, ItemMeta, save_items


def _item(item_id: str, task: str, extra: dict) -> Item:
    return Item(
        id=item_id,
        task=task,
        split="test",
        prompt=[ChatMessage(role="user", content="q")],
        answer='{"technique": "T1059"}',
        meta=ItemMeta(
            source="s",
            source_id=item_id,
            date="2025-08-01",
            license="MIT",
            generator_version="0",
            train_ok=False,
            extra=extra,
        ),
    )


def test_slice_scores_mean_per_item_then_per_slice(tmp_path: Path) -> None:
    items = tmp_path / "t12_test.jsonl"
    save_items(
        [
            _item("a", "t12", {"gold_name_in_text": True}),
            _item("b", "t12", {"gold_name_in_text": False}),
            _item("c", "t12", {"gold_name_in_text": False}),
            _item("d", "t15", {"kind": "description"}),
            _item("e", "t12", {}),
        ],
        items,
    )
    preds = tmp_path / "predictions_seed42.jsonl"
    rows = [
        {"task": "t12", "id": "a", "score": 1.0, "minerva_score": 1.0},
        {"task": "t12", "id": "b", "score": 1.0, "minerva_score": 1.0},
        {"task": "t12", "id": "b", "score": 0.0, "minerva_score": 0.0},
        {"task": "t15", "id": "d", "score": 0.5, "minerva_score": None},
        {"task": "t12", "id": "e", "score": 1.0, "minerva_score": 1.0},
    ]
    preds.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = slice_scores([items], [preds])
    hidden = out["t12"]["gold_name_in_text"]["false"]
    assert hidden == {
        "items": 2,
        "scored": 1,
        "missing": 1,
        "score": 0.5,
        "minerva_score": 0.5,
    }
    assert out["t12"]["gold_name_in_text"]["true"]["score"] == 1.0
    assert out["t15"]["kind"]['"description"']["score"] == 0.5
    assert "| t12 | gold_name_in_text | false | 2 | 1 | 0.5000 |" in render_markdown(
        out
    )
