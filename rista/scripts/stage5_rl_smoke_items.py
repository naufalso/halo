"""Stage 5 RL smoke items: a small stratified subset of the RL item list (worker L, step 5).

Per task, up to --per-task items in seeded hash order, base-model mixed items (pass rate strictly between 0 and 1)
first, so the smoke sees reward spread on every task. Writes the subset in the trainer view (same columns as the
input) and prints the per-task counts.

Usage: python scripts/stage5_rl_smoke_items.py --items <items_v1_clean.jsonl> --out <smoke.jsonl> [--per-task 8]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-task", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    by_task = collections.defaultdict(list)
    for line in open(a.items, encoding="utf-8"):
        r = json.loads(line)
        by_task[r["task"]].append(r)
    out, counts = [], {}
    for t in sorted(by_task):
        def key(r):
            n, k = r.get("base_n"), r.get("base_n_pass")
            mixed = n is not None and 0 < k < n
            return (not mixed, hashlib.sha256(f"{a.seed}:smoke:{r['id']}".encode()).hexdigest())
        pick = sorted(by_task[t], key=key)[: a.per_task]
        counts[t] = (len(pick), sum(1 for r in pick if r.get("base_n") and 0 < r["base_n_pass"] < r["base_n"]))
        out += pick
    with open(a.out, "x", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print({t: f"{n} ({m} mixed)" for t, (n, m) in counts.items()}, "total", len(out))


if __name__ == "__main__":
    main()
