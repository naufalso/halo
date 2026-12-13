"""All Stage 3 test tasks for several runs: score per task and paired differences.

Item scores are averaged over sampling seeds; means carry 2 SE over items; pairs (A minus B)
are paired item differences on identical items, in points with 2 SE. No tuning on these numbers.

Usage (CPU node): python scripts/stage5_test_all.py --runs NAME=RUN_DIR ... --vs base R2DART R5 --out f.md
The first run listed is the one compared against each name in --vs; others are shown as scores.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import statistics
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("s5eval", REPO / "scripts/stage5_eval_checkpoint.py")
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)


def per_task(spec: str, ids: set[str] | None) -> dict[str, dict[str, float]]:
    """spec is TESTDIR or TESTDIR,FINALDIR (t10 and t11 are taken from the final suite)."""
    parts = spec.split(",")
    run = Path(parts[0])
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    srcs = [(run, "test")] + ([(Path(parts[1]), "final")] if len(parts) > 1 else [])
    rows = [r for d, p in srcs for r in H._rows(d / p) if p == "test" or str(r["task"]) in ("t10", "t11")]
    for r in rows:
        if ids is not None and str(r["id"]) not in ids:
            continue
        by[str(r["task"])][str(r["id"])].append(float(r["score"]))
    return {t: {k: sum(v) / len(v) for k, v in d.items()} for t, d in by.items()}


def mean_se(d: dict[str, float]) -> tuple[float, float]:
    v = list(d.values())
    if len(v) < 2:
        return (v[0] if v else math.nan), math.nan
    return sum(v) / len(v), statistics.stdev(v) / math.sqrt(len(v))


def pair(a: dict[str, float], b: dict[str, float]) -> str:
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return "n/a"
    d = [a[k] - b[k] for k in keys]
    return f"{100 * sum(d) / len(d):+.1f} ({200 * statistics.stdev(d) / math.sqrt(len(d)):.1f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--vs", nargs="*", default=[])
    ap.add_argument("--ids", type=Path, default=None, help="keep only these item ids (one per line)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds-text", default="42, 43, 44", help="seed list written in the header")
    a = ap.parse_args()
    SEEDS_TEXT = a.seeds_text
    runs = dict(r.split("=", 1) for r in a.runs)
    keep = {ln.strip() for ln in a.ids.read_text().splitlines() if ln.strip()} if a.ids else None
    data = {n: per_task(p, keep) for n, p in runs.items()}
    tasks = sorted(set().union(*[set(d) for d in data.values()]))
    names = list(runs)
    focus = names[0]
    md = ["# Stage 3 test split, all tasks", "",
          ("One-shot run, thinking on, sampling seeds " + SEEDS_TEXT + ". t13 and t14 use every item; the other "
          "tasks are capped at 300 items (seed 42) or are smaller. Scores in points, 2 SE over items "
          "in brackets; pairs are paired item differences."), "",
          "| task | items | " + " | ".join(names) + " | "
          + " | ".join(f"{focus} minus {v}" for v in a.vs if v in data) + " |",
          "| --- | ---: | " + " | ".join("---:" for _ in names) + " | "
          + " | ".join("---:" for v in a.vs if v in data) + " |"]
    means = defaultdict(list)
    for t in tasks:
        cells = []
        for n in names:
            m, se = mean_se(data[n].get(t, {}))
            cells.append(f"{100 * m:.1f} ({200 * se:.1f})")
            means[n].append(m)
        pairs = [pair(data[focus].get(t, {}), data[v].get(t, {})) for v in a.vs if v in data]
        md.append(f"| {t} | {len(data[focus].get(t, {}))} | " + " | ".join(cells) + " | "
                  + " | ".join(pairs) + " |")
    md.append("| mean of tasks | | " + " | ".join(f"{100 * sum(means[n]) / len(means[n]):.1f}" for n in names)
              + " | " + " | ".join("" for v in a.vs if v in data) + " |")
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
