"""Score slices of a scored run, split by a field of ``meta.extra``.

Stage 3 rules (docs/decisions.md, "Stage 3 data rules") ask for two slices next to
the full score:

* ``gold_name_in_text`` (t07 to t09, t12 to t14): items whose prompt names the gold
  technique against items that do not. The ``false`` slice is the harder one.
* ``kind`` (t15): group descriptions, which are not time-held-out, against
  procedure bundles, which are the main t15 test score.

The input is the benchmark JSONL files the run used and its ``predictions_seed*.jsonl``
files (``python -m cybercti.eval`` output). Each item's score is the mean over its
rows (samples and seeds), then each slice reports the mean over its items. Items with
no prediction are counted as missing, not as zero.

Usage:
    python -m cybercti.eval.slices --items TEST1.jsonl TEST2.jsonl \
        --predictions RUN/predictions_seed42.jsonl --out RUN/slices.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from cybercti.schema import load_items

DEFAULT_KEYS = ("gold_name_in_text", "kind")


def slice_scores(
    item_paths: list[Path],
    prediction_paths: list[Path],
    keys: tuple[str, ...] = DEFAULT_KEYS,
) -> dict[str, Any]:
    """Return ``{task: {key: {value: {items, scored, missing, score, minerva_score}}}}``."""
    values: dict[tuple[str, str], dict[str, str]] = {}
    for path in item_paths:
        for item in load_items(path):
            found = {
                k: json.dumps(item.meta.extra[k]) for k in keys if k in item.meta.extra
            }
            if found:
                values[(item.task, item.id)] = found
    rows: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    for path in prediction_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (str(row["task"]), str(row["id"]))
                if key in values and row.get("score") is not None:
                    minerva = row.get("minerva_score")
                    rows[key].append(
                        (
                            float(row["score"]),
                            float(minerva if minerva is not None else 0.0),
                        )
                    )
    groups: dict[str, dict[str, dict[str, list[tuple[float, float] | None]]]] = (
        defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    )
    for key, found in sorted(values.items()):
        task = key[0]
        item_rows = rows.get(key)
        mean = (
            (
                sum(r[0] for r in item_rows) / len(item_rows),
                sum(r[1] for r in item_rows) / len(item_rows),
            )
            if item_rows
            else None
        )
        for field, value in found.items():
            groups[task][field][value].append(mean)
    out: dict[str, Any] = {}
    for task, fields in sorted(groups.items()):
        out[task] = {}
        for field, by_value in sorted(fields.items()):
            out[task][field] = {}
            for value, means in sorted(by_value.items()):
                scored = [m for m in means if m is not None]
                out[task][field][value] = {
                    "items": len(means),
                    "scored": len(scored),
                    "missing": len(means) - len(scored),
                    "score": sum(m[0] for m in scored) / len(scored)
                    if scored
                    else None,
                    "minerva_score": sum(m[1] for m in scored) / len(scored)
                    if scored
                    else None,
                }
    return out


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "| Task | Field | Value | Items | Scored | Score | Minerva |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task, fields in result.items():
        for field, by_value in fields.items():
            for value, s in by_value.items():
                score = "" if s["score"] is None else f"{s['score']:.4f}"
                minerva = (
                    "" if s["minerva_score"] is None else f"{s['minerva_score']:.4f}"
                )
                lines.append(
                    f"| {task} | {field} | {value} | {s['items']} | {s['scored']} "
                    f"| {score} | {minerva} |"
                )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--items", type=Path, nargs="+", required=True)
    parser.add_argument("--predictions", type=Path, nargs="+", required=True)
    parser.add_argument("--keys", default=",".join(DEFAULT_KEYS))
    parser.add_argument(
        "--out", type=Path, default=None, help="JSON output; .md is written next"
    )
    args = parser.parse_args(argv)
    keys = tuple(k.strip() for k in args.keys.split(",") if k.strip())
    result = slice_scores(args.items, args.predictions, keys)
    text = render_markdown(result)
    print(text, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        args.out.with_suffix(".md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
