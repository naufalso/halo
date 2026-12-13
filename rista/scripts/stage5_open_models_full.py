"""Does compare_set_v1 track the full sets? Full-set score vs compare-set (sample) score per model and suite.

Reads the lenient-rescoring JSONs (scripts/stage5_lenient_rescore.py), which hold strict and lenient per-task item
means for every run. The full runs cover every item of the 20 external benchmarks (MMLU-Pro is the 500-item sample);
the compare set is the 4,118-item selection. Suite means weight each benchmark equally. Rank correlation is Spearman
over the models that have both runs.

Usage (CPU node): python scripts/stage5_open_models_full.py --models configs/open_models/models.json --lenient DIR --out open_models_full.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SUITES = [
    ("AthenaBench", ["athenabench_ckt", "athenabench_ate", "athenabench_rcm", "athenabench_rms", "athenabench_vsp",
                     "athenabench_taa"]),
    ("CTIBench", ["ctibench_mcq", "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa"]),
    ("CyberMetric", ["cybermetric_500"]),
    ("NER", ["aptner_ner", "annoctr_ner", "azerg_ner"]),
    ("General", ["ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set"]),
]
ALL = [t for _, ts in SUITES for t in ts]
_ATH, _CTB, _CM, _NER = SUITES[0][1], SUITES[1][1], SUITES[2][1], SUITES[3][1]
EXTRA = [("CTIBench-3", _CTB[:3]), ("CTI-13", [*_ATH, *_CTB[:3], *_CM, *_NER]), ("CTI-15", [*_ATH, *_CTB, *_CM, *_NER]), ("CTI-15 item-weighted", [*_ATH, *_CTB, *_CM, *_NER])]


def flat(path: Path) -> dict:
    d = json.loads(path.read_text())
    out: dict = {}
    for part in d.values():
        out.update(part)
    return out


def mean(m: dict, tasks: list[str], key: str, iw: bool = False) -> float | None:
    if not all(t in m for t in tasks):
        return None
    if iw:  # item-weighted: every item counts once
        ns = [len(m[t]["item_" + key]) for t in tasks]
        return 100 * sum(n * m[t][key] for n, t in zip(ns, tasks)) / sum(ns)
    return 100 * sum(m[t][key] for t in tasks) / len(tasks)


def ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--lenient", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfgs = json.loads(a.models.read_text())
    byrun = {Path(c["run"]).name: c["name"] for c in cfgs}
    pairs = []
    for f in sorted(a.lenient.glob("full_*.json")):
        stem = f.stem[len("full_"):]
        cands = [f"cmp1_{stem}", f"pairs_{stem}", f"cmp1_{stem}3"]
        samp = next((a.lenient / f"{c}.json" for c in cands if (a.lenient / f"{c}.json").exists()), None)
        name = next((byrun[c] for c in cands if c in byrun), stem)
        if samp is None:
            continue
        full, sm = flat(f), flat(samp)
        if not all(t in full for t in ALL):
            continue  # full run unfinished
        pairs.append((name, full, sm))
    md = ["# Does compare_set_v1 track the full sets?", "",
          "Full: every item of the 20 external benchmarks (MMLU-Pro is the 500-item sample), one seed. Sample: the same model on "
          "compare_set_v1 (4,118 items). Scores in percent; suite means weight each benchmark equally; difference is full minus sample. "
          "Cells: strict / lenient (lenient re-scores only unparsed replies with one fixed fallback for every model). "
          "Rank correlation is Spearman between the sample and full values over the models listed.", ""]
    if not pairs:
        md.append("No full-set run has finished yet.")
    else:
        for key, label in (("strict", "Strict"), ("lenient", "Lenient")):
            md += [f"## {label}", "", "| model | " + " | ".join(
                f"{s} full | {s} sample | diff" for s, _ in SUITES + EXTRA) + " | 20-benchmark mean full | sample | diff |",
                   "| --- |" + " ---: |" * (3 * (len(SUITES) + len(EXTRA)) + 3)]
            cols: dict[str, tuple[list, list]] = {s: ([], []) for s, _ in SUITES + EXTRA} | {"ALL": ([], [])}
            for name, full, sm in pairs:
                cells = []
                for s, ts in SUITES + EXTRA + [("ALL", ALL)]:
                    iw = s.endswith("item-weighted")
                    f_, s_ = mean(full, ts, key, iw), mean(sm, ts, key, iw)
                    if f_ is None or s_ is None:
                        cells += ["n/a"] * 3
                        continue
                    cells += [f"{f_:.1f}", f"{s_:.1f}", f"{f_ - s_:+.1f}"]
                    cols[s][0].append(s_)
                    cols[s][1].append(f_)
                md.append(f"| {name} | " + " | ".join(cells) + " |")
            rc = []
            for s, _ in SUITES + EXTRA + [("ALL", ALL)]:
                r = spearman(*cols[s])
                rc.append("n/a" if r is None else f"{r:.2f}")
            md += ["", f"Rank correlation sample vs full ({len(pairs)} models): " + "; ".join(
                f"{s} {c}" for (s, _), c in zip(SUITES + EXTRA + [("20 benchmarks", ALL)], rc)), ""]
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
