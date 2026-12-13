"""Stage 5 comparison: distinct train items that have at least one SFT trace, per task and in total.

Ours: distinct `id` per task in a Halo SFT file (an id is one Stage 3 train item, or one general
prompt), against the item count of the frozen Stage 3 train file (`t*_train.clean.jsonl`). DART:
distinct `uid` per task among the rows as trained (rows with an empty analysis left out) and among
all 64,000 rows, against MINERVA's 32,000 train items (`minerva_base_train.parquet`). Counts only.
Runs in the main .venv (pyarrow) on a compute node.

Usage: python scripts/stage5_coverage_counts.py --dart <parquet> --minerva-train <parquet> \
           --stage3 <tasks dir> --ours v1-tok25=<jsonl> --ours v1-large-tok25=<jsonl> > coverage_counts.md
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dart", type=Path, required=True)
    ap.add_argument("--minerva-train", type=Path, required=True)
    ap.add_argument("--stage3", type=Path, required=True)
    ap.add_argument("--ours", action="append", required=True, help="label=path")
    ap.add_argument("--seed", type=int, default=42, help="unused: deterministic")
    args = ap.parse_args()

    pool = {}
    for p in sorted(args.stage3.glob("t*_train.clean.jsonl")):
        pool[p.name.split("_")[0]] = sum(1 for ln in open(p, encoding="utf-8") if ln.strip())
    files = {}
    for spec in args.ours:
        label, path = spec.split("=", 1)
        rows, items = collections.Counter(), collections.defaultdict(set)
        for ln in open(path, encoding="utf-8"):
            r = json.loads(ln)
            rows[r["task"]] += 1
            items[r["task"]].add(r["id"])
        files[label] = (rows, items)
    labels = list(files)

    print("# Stage 5 comparison: train items covered by at least one SFT trace\n")
    print("Made by `scripts/stage5_coverage_counts.py`. An item is one Stage 3 train item (ours), one "
          "general prompt (ours, general_* tasks), or one MINERVA train item (DART `uid`).\n")
    print("## Ours\n")
    head = " | ".join(f"{l} rows | {l} items | {l} share of pool" for l in labels)
    print(f"| Task | Stage 3 train pool | {head} |")
    print("|---|---|" + "---|---|---|" * len(labels))
    tasks = sorted({t for rows, _ in files.values() for t in rows})
    tot = collections.Counter()
    for t in tasks:
        cells = []
        for l in labels:
            rows, items = files[l]
            n_items = len(items[t])
            share = f"{n_items / pool[t]:.1%}" if t in pool and pool[t] else ""
            cells.append(f"{rows[t]:,} | {n_items:,} | {share}")
            tot[(l, "rows")] += rows[t]
            tot[(l, "items")] += n_items
            if t in pool:
                tot[(l, "cti_items")] += n_items
        print(f"| {t} | {pool.get(t, 0):,} | " + " | ".join(cells) + " |")
    cti_pool = sum(pool[t] for t in tasks if t in pool)
    print()
    for l in labels:
        print(f"- `{l}`: {tot[(l, 'rows')]:,} rows over {tot[(l, 'items')]:,} distinct items; CTI tasks "
              f"{tot[(l, 'cti_items')]:,} items of a Stage 3 train pool of {cti_pool:,} for the same tasks "
              f"({tot[(l, 'cti_items')] / max(1, cti_pool):.1%}).")

    print("\n## DART\n")
    t = pq.read_table(args.dart, columns=["uid", "task", "response_analysis", "response_final"]).to_pylist()
    m = pq.read_table(args.minerva_train, columns=["extra_info"]).to_pylist()
    mpool = collections.Counter(r["extra_info"]["task"] for r in m)
    all_items, kept_items, kept_rows = collections.defaultdict(set), collections.defaultdict(set), collections.Counter()
    for r in t:
        all_items[r["task"]].add(r["uid"])
        if (r["response_analysis"] or "").strip() and (r["response_final"] or "").strip():
            kept_items[r["task"]].add(r["uid"])
            kept_rows[r["task"]] += 1
    print("| Task | MINERVA train items | Items in all 64,000 rows | Rows as trained | Items as trained | Share of train items |")
    print("|---|---|---|---|---|---|")
    for task in sorted(set(all_items) | set(mpool)):
        a, k = len(all_items[task]), len(kept_items[task])
        print(f"| {task} | {mpool[task]:,} | {a:,} | {kept_rows[task]:,} | {k:,} | {k / max(1, mpool[task]):.1%} |")
    A = sum(len(v) for v in all_items.values())
    K = sum(len(v) for v in kept_items.values())
    print(f"| all | {sum(mpool.values()):,} | {A:,} | {sum(kept_rows.values()):,} | {K:,} | "
          f"{K / max(1, sum(mpool.values())):.1%} |")


if __name__ == "__main__":
    main()
