"""Gemma-it pairs on compare_set_v1 (4,118 ids), each adapted model minus base, from existing replies.

Reads the lenient rescore JSONs (strict and lenient item scores per benchmark; full-set runs are
cut to the ids of the selection set given by --ids-from). Metrics: CTI-15 item-weighted strict and
lenient, CTI-15 equal-weight lenient, General strict and lenient. Benchmarks are fixed strata:
weights times benchmark SE, root-sum-square. Paired differences use identical items.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

CTI = ["athenabench_ckt", "athenabench_rcm", "athenabench_vsp", "athenabench_ate", "athenabench_rms",
       "athenabench_taa", "cybermetric_500", "aptner_ner", "annoctr_ner", "azerg_ner", "ctibench_mcq",
       "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa"]
GEN = ["ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set"]


def load(path: Path) -> dict:
    return json.loads(path.read_text())["final"]


def cut(res: dict, ids: dict[str, set[str]], key: str, b: str) -> dict[str, float]:
    return {k: v for k, v in res[b][key].items() if k in ids[b]}


def mean_se(d: dict[str, float]) -> tuple[float, float]:
    v = list(d.values())
    return sum(v) / len(v), statistics.stdev(v) / math.sqrt(len(v))


def agg(res: dict, ids: dict, benches: list[str], key: str, w: list[float]) -> float:
    return sum(wi * mean_se(cut(res, ids, key, b))[0] for wi, b in zip(w, benches))


def agg_pair(a: dict, b: dict, ids: dict, benches: list[str], key: str, w: list[float]) -> tuple[float, float]:
    diffs, ses = 0.0, 0.0
    for wi, x in zip(w, benches):
        ai, bi = cut(a, ids, key, x), cut(b, ids, key, x)
        d = [ai[k] - bi[k] for k in ai if k in bi]
        diffs += wi * sum(d) / len(d)
        ses += (wi * statistics.stdev(d) / math.sqrt(len(d))) ** 2
    return diffs, math.sqrt(ses)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids-from", type=Path, required=True, help="lenient JSON of a run on the selection set")
    ap.add_argument("--base", required=True, help="NAME=json")
    ap.add_argument("--models", nargs="+", required=True, help="NAME=json (adapted)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sel = load(a.ids_from)
    ids = {b: set(sel[b]["item_strict"]) for b in CTI + GEN}
    n = {b: len(ids[b]) for b in CTI + GEN}
    w_item = [n[b] / sum(n[x] for x in CTI) for b in CTI]
    w_eq = [1 / len(CTI)] * len(CTI)
    w_gen = [1 / len(GEN)] * len(GEN)
    bname, bpath = a.base.split("=", 1)
    base = load(Path(bpath))
    metrics = [("CTI-15 item-wt strict", CTI, "item_strict", w_item), ("CTI-15 item-wt lenient", CTI, "item_lenient", w_item),
               ("CTI-15 equal lenient", CTI, "item_lenient", w_eq), ("General strict", GEN, "item_strict", w_gen),
               ("General lenient", GEN, "item_lenient", w_gen)]
    md = ["# Gemma-it pairs on compare_set_v1 (4,118 ids)", "",
          f"Each adapted model minus {bname}, thinking on, seed 42, existing replies cut to the selection ids "
          f"({sum(n.values())} items). Cells: adapted score / base score / adapted minus base (paired, points, 2 SE). "
          "Lenient = the fixed fallback applied to every model.", "",
          "| model | " + " | ".join(m[0] for m in metrics) + " |", "| --- | " + " | ".join(["---"] * len(metrics)) + " |"]
    for spec in a.models:
        name, path = spec.split("=", 1)
        r = load(Path(path))
        cells = []
        for _, bs, key, w in metrics:
            am, bm = agg(r, ids, bs, key, w), agg(base, ids, bs, key, w)
            d, se = agg_pair(r, base, ids, bs, key, w)
            cells.append(f"{100 * am:.1f} / {100 * bm:.1f} / {100 * d:+.1f} ({200 * se:.1f})")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
