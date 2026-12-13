"""Report t13 and t14 from the Stage 3 test runs (or, to check the code, from dev runs).

Per run, item scores are averaged over the sampling seeds. Slices: all items; t13 on the test
items whose gold did not change since ATT&CK 17.1; t14 without the items that need post-cutoff
mitigations. Means carry 2 SE over items; pairs are paired item differences on identical items
(points, 2 SE), the same arithmetic as scripts/stage5_compare_table.py.

Usage (CPU node):
  python scripts/stage5_test_report.py --part test --runs NAME=RUN_DIR ... \
      --ref base_test --ref2 r2_dart_full_test --t13-keep IDS.txt --t14-drop IDS.txt --out report.md
  python scripts/stage5_test_report.py --part dev --runs NAME=RUN_DIR ...   (code check on dev)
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


def item_scores(run: Path, part: str, task: str) -> tuple[dict[str, float], dict[str, float]]:
    """Item means over seeds, and the rate rows of the task: parse fail, truncated."""
    by: dict[str, list[float]] = defaultdict(list)
    n = fail = trunc = err = 0
    for r in H._rows(run / part):
        if str(r["task"]) != task:
            continue
        by[str(r["id"])].append(float(r["score"]))
        n += 1
        fail += bool(r.get("parse_failed"))
        trunc += r.get("finish_reason") == "length"
        err += bool(r.get("api_error") or r.get("scorer_error"))
    means = {k: sum(v) / len(v) for k, v in by.items()}
    return means, {"rows": n, "parse_fail": fail / n if n else math.nan,
                   "trunc": trunc / n if n else math.nan, "errors": err}


def mean_se(d: dict[str, float]) -> tuple[float, float, int]:
    v = list(d.values())
    if len(v) < 2:
        return (v[0] if v else math.nan), math.nan, len(v)
    return sum(v) / len(v), statistics.stdev(v) / math.sqrt(len(v)), len(v)


def paired(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, int]:
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return math.nan, math.nan, len(keys)
    d = [a[k] - b[k] for k in keys]
    return sum(d) / len(d), statistics.stdev(d) / math.sqrt(len(d)), len(keys)


def ids(path: str | None) -> set[str] | None:
    if not path:
        return None
    return {ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()}


def fmt(m: float, se: float) -> str:
    return f"{100 * m:.1f} ({200 * se:.1f})"


def fmtd(t: tuple[float, float, int]) -> str:
    return f"{100 * t[0]:+.1f} ({200 * t[1]:.1f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("test", "dev"), required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="NAME=RUN_DIR")
    ap.add_argument("--ref", default=None, help="NAME of the base run (pairs 'minus base')")
    ap.add_argument("--ref2", default=None, help="NAME of the R2 DART run (pairs 'minus R2 DART')")
    ap.add_argument("--vs", nargs="*", default=[], help="extra pairs A:B (A minus B)")
    ap.add_argument("--t13-keep", default=None, help="t13 test ids whose gold did not change")
    ap.add_argument("--t14-drop", default=None, help="t14 test ids that need post-cutoff mitigations")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    runs = dict(r.split("=", 1) for r in args.runs)
    keep13, drop14 = ids(args.t13_keep), ids(args.t14_drop)
    slices: list[tuple[str, str, set[str] | None, bool]] = [
        ("t13, all items", "t13", None, False),
        ("t13, gold unchanged since 17.1", "t13", keep13, False),
        ("t14, all items", "t14", None, False),
        ("t14, without post-cutoff items", "t14", drop14, True),
    ]
    data: dict[str, dict[str, dict[str, float]]] = {}
    rates: dict[str, dict[str, dict[str, float]]] = {}
    for name, path in runs.items():
        data[name], rates[name] = {}, {}
        for task in ("t13", "t14"):
            data[name][task], rates[name][task] = item_scores(Path(path), args.part, task)

    def view(name: str, task: str, flt: set[str] | None, drop: bool) -> dict[str, float]:
        d = data[name][task]
        if flt is None:
            return d
        return {k: v for k, v in d.items() if (k not in flt if drop else k in flt)}

    md = [f"# t13 and t14, Stage 3 {args.part} split", "",
          "Item scores averaged over sampling seeds; points, 2 SE over items in brackets.", ""]
    for title, task, flt, drop in slices:
        if flt is None and "all items" not in title:
            continue
        md += [f"## {title}", "", "| model | items | score (2 SE) | parse fail % | truncated % |",
               "| --- | ---: | ---: | ---: | ---: |"]
        for name in runs:
            m, se, n = mean_se(view(name, task, flt, drop))
            rt = rates[name][task]
            md.append(f"| {name} | {n} | {fmt(m, se)} | {100 * rt['parse_fail']:.1f} | {100 * rt['trunc']:.1f} |")
        pairs = [(a, b) for a, b in ((n, args.ref) for n in runs) if b and a != b]
        pairs += [(a, b) for a, b in ((n, args.ref2) for n in runs) if b and a != b]
        pairs += [tuple(p.split(":", 1)) for p in args.vs]
        if pairs:
            md += ["", "| pair (A minus B) | items | difference (2 SE) |", "| --- | ---: | ---: |"]
            for a, b in pairs:
                if a not in runs or b not in runs:
                    continue
                t = paired(view(a, task, flt, drop), view(b, task, flt, drop))
                md.append(f"| {a} minus {b} | {t[2]} | {fmtd(t)} |")
        md.append("")
    text = "\n".join(md)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
