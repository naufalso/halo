"""Strict and lenient gaps from stage5_lenient_rescore.py output (final suite).

For each model: item-weighted CTI-15 and equal-weight General, strict and lenient, parse-failure
rate per suite (strict, lenient), and paired differences (A minus B, 2 SE) of the models named in
--pairs. Benchmarks are fixed strata: weight times benchmark SE, root-sum-square.

Usage (CPU node):
  python scripts/stage5_lenient_gaps.py --dir DIR --models base=final_base ... --pairs A:B ... --out f.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ff", REPO / "scripts/stage5_final_full.py")
FF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FF)
GEN = ["ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set"]
CTI = [b for b in FF.ORDER if FF.GROUP_OF[b] not in ("General", "Sigma test (t10, t11)")]


def wmean(res: dict, benches: list[str], key: str, weights: list[float]) -> float:
    return sum(w * FF.ms(res[b][key])[0] for w, b in zip(weights, benches))


def wpair(a: dict, b: dict, benches: list[str], key: str, weights: list[float]) -> tuple[float, float]:
    ps = [FF.pair_stat(a[x][key], b[x][key]) for x in benches]
    return (sum(w * p[0] for w, p in zip(weights, ps)),
            math.sqrt(sum((w * p[1]) ** 2 for w, p in zip(weights, ps))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.models)
    res = {n: json.loads((a.dir / f"{r}.json").read_text())["final"] for n, r in models.items()}
    sizes = {b: len(next(iter(res.values()))[b]["item_strict"]) for b in CTI + GEN}
    w_cti = [sizes[b] / sum(sizes[b] for b in CTI) for b in CTI]
    w_gen = [1 / len(GEN)] * len(GEN)
    md = ["# Strict and lenient gaps (final suite, existing replies)", "",
          "Lenient = the fixed fallback applied to every model (last JSON object, MATH-500 boxed or "
          "'answer:' line, option letter). Replies the strict scorer parsed keep their strict score.", "",
          "## Per model", "", "| model | CTI-15 item-wt strict | lenient | General strict | lenient | "
          "parse fail strict / lenient: AthenaBench | CTIBench | CyberMetric | NER | General |",
          "| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |"]

    def pf(r: dict, bs: list[str], key: str) -> str:
        rows = sum(r[b]["rows"] for b in bs)
        return f"{100 * sum(r[b][key] * r[b]['rows'] for b in bs) / rows:.1f}"

    suites = {"AthenaBench": [b for b in CTI if b.startswith("athenabench")],
              "CTIBench": [b for b in CTI if b.startswith("ctibench")], "CyberMetric": ["cybermetric_500"],
              "NER": [b for b in CTI if b.endswith("_ner")], "General": GEN}
    for n, r in res.items():
        cells = " | ".join(f"{pf(r, bs, 'parse_fail')} / {pf(r, bs, 'parse_fail_lenient')}" for bs in suites.values())
        md.append(f"| {n} | {100 * wmean(r, CTI, 'item_strict', w_cti):.1f} | {100 * wmean(r, CTI, 'item_lenient', w_cti):.1f} | "
                  f"{100 * wmean(r, GEN, 'item_strict', w_gen):.1f} | {100 * wmean(r, GEN, 'item_lenient', w_gen):.1f} | {cells} |")
    if a.pairs:
        md += ["", "## Paired differences (A minus B, points, 2 SE)", "",
               "| pair | CTI-15 item-wt strict | lenient | General strict | lenient |", "| --- | ---: | ---: | ---: | ---: |"]
        for p in a.pairs:
            x, y = p.split(":", 1)
            cells = []
            for bs, w in ((CTI, w_cti), (GEN, w_gen)):
                for key in ("item_strict", "item_lenient"):
                    d, se = wpair(res[x], res[y], bs, key, w)
                    cells.append(f"{100 * d:+.1f} ({200 * se:.1f})")
            md.append(f"| {x} minus {y} | " + " | ".join(cells) + " |")
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
