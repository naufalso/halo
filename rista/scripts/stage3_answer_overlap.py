"""Remove train/dev items whose gold answer shares a 13-gram with a test-only source.

``cybercti.data.dedup`` compares prompts (and exact answers). t19's gold answer is a
detection rule, and SigmaHQ (test-only, t10/t11) is a rule corpus, so a t19 rule that
was ported from a SigmaHQ rule would pass prompt dedup. This step applies the same
13-gram rule to answers: after dropping n-grams found in more than 1% of the
reference items (lists every rule repeats), any shared 13-gram removes the item.

It runs after ``dedup --write-clean``: it appends rows (reason ``answer_ngram``) to
``removed_ids.jsonl``, rewrites the affected ``*.clean.jsonl`` files, writes
``answer_overlap.json`` and updates the totals of ``contamination_report.{json,md}``
(``cybercti.data.dedup.apply_post_dedup_removals``). It refuses to run twice in one
dedup directory, so a rerun cannot replace the recorded rows.

Usage (on a compute node):
    python scripts/stage3_answer_overlap.py --dedup-dir DIR \
        --train TASKS/t19_train.jsonl TASKS/t19_dev.jsonl \
        --against data/processed/benchmarks/sigmahq_t10_test.jsonl ...
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cybercti.data.dedup import (
    apply_post_dedup_removals,
    extract_user_text,
    read_removed_rows,
    tokenize_for_ngrams,
)
from cybercti.schema import Item


def ngrams(text: str, n: int) -> set[str]:
    words = tokenize_for_ngrams(text)
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def answer_text(item: Item) -> str:
    """The answer's string values, unescaped (raw JSON would turn \\n into a word)."""
    try:
        return "\n".join(_strings(json.loads(item.answer)))
    except json.JSONDecodeError:
        return item.answer


def load(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as handle:
        return [Item.model_validate_json(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--against", type=Path, nargs="+", required=True)
    parser.add_argument("--dedup-dir", type=Path, required=True)
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--template-max-doc-freq", type=float, default=0.01)
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=None,
        help="Directory of the *.clean.jsonl files (default: beside each train file)",
    )
    args = parser.parse_args(argv)
    if (args.dedup_dir / "answer_overlap.json").exists():
        raise SystemExit(f"answer_overlap.json exists in {args.dedup_dir}; already ran")

    ref: dict[tuple[str, str], set[str]] = {}
    for path in args.against:
        for item in load(path):
            text = f"{extract_user_text(item)}\n{answer_text(item)}"
            ref[(str(path), item.id)] = ngrams(text, args.ngram)
    df = Counter(g for grams in ref.values() for g in grams)
    limit = len(ref) * args.template_max_doc_freq
    index: dict[str, tuple[str, str]] = {}
    for key, grams in sorted(ref.items()):
        for g in grams:
            if df[g] <= limit:
                index.setdefault(g, key)

    already = {row["id"] for row in read_removed_rows(args.dedup_dir)}

    rows = []
    for path in args.train:
        items = load(path)
        n_drop = 0
        for item in items:
            if item.id in already:
                continue
            grams = ngrams(answer_text(item), args.ngram)
            hits = Counter(index[g] for g in grams if g in index)
            if not hits:
                continue
            (mfile, mid), count = hits.most_common(1)[0]
            n_drop += 1
            rows.append(
                {
                    "file": str(path),
                    "id": item.id,
                    "matched_file": mfile,
                    "matched_id": mid,
                    "reason": "answer_ngram",
                    "score": round(count / max(1, len(grams)), 6),
                }
            )
        print(f"{path}: {len(items)} items, {n_drop} removed for answer overlap")

    apply_post_dedup_removals(
        args.dedup_dir,
        step="answer_overlap",
        reasons=["answer_ngram"],
        train_paths=list(args.train),
        rows=rows,
        clean_dir=args.clean_dir,
        summary={"against": [str(p) for p in args.against], "ngram": args.ngram},
    )


if __name__ == "__main__":
    main()
