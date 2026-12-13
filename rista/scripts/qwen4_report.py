"""Qwen4-35B-A3B comparison table with readable names (reporting only).

Table 1: every item of the final suite (20 external benchmarks plus Sigma t10 and t11), Qwen4 next to
RISTA and the current best run, with paired differences (2 SE over items).
Table 2: the same runs restricted to the compare_set_v1 items (4,118 ids), next to the
DeepSeek-V4.1-Flash-1017 scores of open_models.md on those items (no item rows, so no paired SE).

Usage (CPU node):
  python scripts/qwen4_report.py --runs Qwen4=DIR RISTA=DIR Best=DIR --labels "Qwen4=..." ... --out FILE.md
"""

from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ff", REPO / "scripts/stage5_final_full.py")
FF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FF)

LABEL = {
    "athenabench_ckt": "AthenaBench: CKT", "athenabench_rcm": "AthenaBench: RCM", "athenabench_vsp": "AthenaBench: VSP",
    "athenabench_ate": "AthenaBench: ATE", "athenabench_rms": "AthenaBench: RMS", "athenabench_taa": "AthenaBench: Athena TAA",
    "cybermetric_500": "CyberMetric-500", "aptner_ner": "NER: APTNER", "annoctr_ner": "NER: AnnoCTR", "azerg_ner": "NER: AZERG",
    "ctibench_mcq": "CTIBench: CTI MCQ", "ctibench_rcm": "CTIBench: CTI RCM", "ctibench_vsp": "CTIBench: CTI VSP",
    "ctibench_ate": "CTIBench: CTI ATE", "ctibench_taa": "CTIBench: CTI TAA", "ifeval": "General: IFEval",
    "mmlu_pro": "General: MMLU-Pro", "math500": "General: MATH-500", "bfcl": "General: BFCL", "refusal_set": "General: Refusal",
    "t10": "Sigma rule → technique", "t11": "Sigma rule → tactics",
}
SUITES = [("AthenaBench", lambda b: b.startswith("athenabench")), ("CTIBench", lambda b: b.startswith("ctibench")),
          ("CyberMetric", lambda b: b == "cybermetric_500"), ("NER", lambda b: b.endswith("_ner")),
          ("General", lambda b: b in ("ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set")),
          ("Sigma test", lambda b: b in ("t10", "t11"))]
CTI15 = [b for b in FF.ORDER if not FF.GROUP_OF[b] in ("General", "Sigma test (t10, t11)")]


def deepseek_row(md: Path, name: str) -> dict[str, float]:
    head, row = None, None
    for line in md.read_text().splitlines():
        if line.startswith("| model |") and head is None:
            head = [c.strip() for c in line.strip("|").split("|")]
        if head and line.startswith(f"| {name} |"):
            row = [c.strip().strip("*") for c in line.strip("|").split("|")]
            break
    if not head or not row:
        return {}
    inv = {v: k for k, v in LABEL.items()}
    return {inv[h]: float(v) / 100 for h, v in zip(head, row) if h in inv}


def agg(rows: list[tuple[float, float]], w: list[float]) -> tuple[float, float]:
    return sum(wi * m for wi, (m, _) in zip(w, rows)), math.sqrt(sum((wi * s) ** 2 for wi, (_, s) in zip(w, rows)))


def table(items: dict, names: list[str], pairs: list[tuple[str, str]], extra: dict[str, dict[str, float]] | None,
          note_n: str) -> list[str]:
    cols = [*names, *(extra or {})]
    head = ["benchmark", "n", *cols, *(f"{x} minus {y}" for x, y in pairs)]
    md = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(head) - 1)) + " |"]
    per: dict[str, dict] = {}
    for b in FF.ORDER:
        if not items[names[0]].get(b):
            continue
        cells = [FF.ms(items[n].get(b, {})) for n in names]
        ex = [(extra[e].get(b, math.nan), math.nan) for e in (extra or {})]
        pst = [FF.pair_stat(items[x].get(b, {}), items[y].get(b, {})) for x, y in pairs]
        per[b] = {"n": len(items[names[0]][b]), "cells": cells + ex, "pairs": pst}
        md.append(f"| {LABEL[b]} | {per[b]['n']} | "
                  + " | ".join("n/a" if math.isnan(m) else (f"{100 * m:.1f}" if math.isnan(s) else f"{100 * m:.1f} ({200 * s:.1f})")
                               for m, s in cells + ex) + " | " + " | ".join(FF.fmt_pair(p) for p in pst) + " |")

    def summary(label: str, sel: list[str], mode: str) -> None:
        sel = [b for b in sel if b in per]
        if not sel:
            return
        tot = sum(per[b]["n"] for b in sel)
        w = [1 / len(sel)] * len(sel) if mode == "eq" else [per[b]["n"] / tot for b in sel]
        cs = [agg([per[b]["cells"][i] for b in sel], w)[0] for i in range(len(cols))]
        ps = [agg([per[b]["pairs"][j] for b in sel], w) for j in range(len(pairs))]
        md.append(f"| **{label} ({len(sel)})** | {tot} | "
                  + " | ".join("n/a" if math.isnan(c) else f"**{100 * c:.1f}**" for c in cs) + " | "
                  + " | ".join(f"**{100 * d:+.1f} ({200 * s:.1f})**" for d, s in ps) + " |")

    for s, keep in SUITES:
        summary(f"{s} mean", [b for b in FF.ORDER if keep(b)], "eq")
    summary("CTI-15 mean, equal weight", CTI15, "eq")
    summary("CTI-15 mean, item-weighted", CTI15, "item")
    md.append("")
    md.append(note_n)
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--compare-set", type=Path, default=REPO / "configs/subsets/compare_set_v1.txt")
    ap.add_argument("--open-models", type=Path, default=REPO / "outputs/stage5/compare/open_models.md")
    ap.add_argument("--deepseek", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.runs)
    labels = dict(x.split("=", 1) for x in a.labels)
    names = list(runs)
    suites = {n: FF.CMP.runner_suite(Path(p), "final", set()) for n, p in runs.items()}
    full = {n: {b: e["item_ours"] for b, e in s.items()} for n, s in suites.items()}
    pairs = [(names[0], n) for n in names[1:]]
    cmp_ids = {line.split("\t")[1].strip() for line in a.compare_set.read_text().splitlines() if "\t" in line}
    sub = {n: {b: {k: v for k, v in d.items() if k in cmp_ids} for b, d in full[n].items()} for n in names}
    ds = deepseek_row(a.open_models, a.deepseek)
    md = ["# Qwen4-35B-A3B on the final suite (comparison only)", "",
          "Runs: " + "; ".join(f"{n} = {labels.get(n, n)} (`{p}`)" for n, p in runs.items()) + ".",
          "Our scorer, points, one sample per item at seed 42, thinking on. Brackets: 2 SE over items; "
          "differences are paired over the same items. Suite means weight each benchmark equally.", "",
          "## All items", ""]
    md += table(full, names, pairs, None, "")
    md += ["## compare_set_v1 items (4,118 ids), with DeepSeek-V4.1-Flash-1017", "",
           "The same runs restricted to the compare_set_v1 ids (300 per external benchmark, 100 per general "
           "benchmark; no Sigma items). DeepSeek scores come from open_models.md (hosted run on these ids, "
           "no item rows here), so it has no SE or paired difference.", ""]
    md += table(sub, names, pairs, {"DeepSeek-V4.1-Flash": ds} if ds else None, "")
    md += ["## Parse failures, truncation and errors (all items)", "",
           "| run | benchmark | items | parse fail % | truncated % | api or scorer errors |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    for n in names:
        for b in FF.ORDER:
            e = suites[n].get(b)
            if e:
                md.append(f"| {n} | {LABEL[b]} | {e['items']} | {100 * e['parse_fail']:.1f} | {100 * e['trunc']:.1f} | {e['errors']} |")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
