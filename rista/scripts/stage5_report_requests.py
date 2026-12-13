"""Report requests from existing replies (no generation): lenient General, CTI mean without RMS,
Test-19 mean without t14. Writes markdown; numbers only from saved replies.

Usage (CPU node), after stage5_lenient_rescore.py wrote its json per run:
  python scripts/stage5_report_requests.py --lenient-dir DIR --out report_requests.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
E = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
IDS = REPO / "configs/subsets/stage3_test_cap300.txt"
GENERAL = ["ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set"]


def _mod(name: str, f: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FF = _mod("ff", "stage5_final_full.py")
TA = _mod("ta", "stage5_test_all.py")


def mean_of_pairs(rows: list[tuple[float, float]]) -> str:
    k = len(rows)
    d = sum(r[0] for r in rows) / k
    se = math.sqrt(sum(r[1] ** 2 for r in rows)) / k
    return f"{100 * d:+.1f} ({200 * se:.1f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--lenient-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = {"base": "final_base", "DART-CTI": "final_r2_dart", "R9": "final_r9"}
    md = ["# Report requests (existing replies, no new generation)", ""]

    # (1) lenient General mean.
    len_items = {}
    strict_items = {}
    for n, r in runs.items():
        d = json.loads((a.lenient_dir / f"{r}.json").read_text())["final"]
        len_items[n] = {b: d[b]["item_lenient"] for b in GENERAL}
        strict_items[n] = {b: d[b]["item_strict"] for b in GENERAL}
    md += ["## 1. General under the lenient rule (fixed fallback, full sets)", "",
           "| benchmark | n | base strict | base lenient | DART strict | DART lenient | R9 strict | R9 lenient | "
           "DART minus base (lenient) | R9 minus base (lenient) |", "| --- | ---: | " + " | ".join(["---:"] * 8) + " |"]
    rows_d, rows_r = [], []
    for b in GENERAL:
        cells = []
        for n in runs:
            cells += [FF.ms(strict_items[n][b]), FF.ms(len_items[n][b])]
        pd = FF.pair_stat(len_items["DART-CTI"][b], len_items["base"][b])
        pr = FF.pair_stat(len_items["R9"][b], len_items["base"][b])
        rows_d.append(pd)
        rows_r.append(pr)
        md.append(f"| {b} | {len(len_items['base'][b])} | " + " | ".join(f"{100 * m:.1f}" for m, _ in cells)
                  + f" | {FF.fmt_pair(pd)} | {FF.fmt_pair(pr)} |")
    means = []
    for n in runs:
        for src in (strict_items, len_items):
            means.append(sum(FF.ms(src[n][b])[0] for b in GENERAL) / 5)
    md.append("| **General mean (5)** | | " + " | ".join(f"**{100 * m:.1f}**" for m in means)
              + f" | **{mean_of_pairs(rows_d)}** | **{mean_of_pairs(rows_r)}** |")
    pf = []
    for n, r in runs.items():
        rows = [x for x in TA.H._rows(E / r / "final") if x["task"] == "math500"]
        parsed = [float(x["score"]) for x in rows if not x.get("parse_failed")]
        pf.append(f"{n}: {len(parsed)} of {len(rows)} parsed, parsed-only score "
                  f"{100 * sum(parsed) / len(parsed):.1f}, all {100 * sum(float(x['score']) for x in rows) / len(rows):.1f}")
    md += ["", "MATH-500 parsed-only (strict parse): " + "; ".join(pf) + ".", ""]

    # (2) CTI mean without RMS (14), R9 minus base; Test-19 mean without t14.
    suite = {n: FF.CMP.runner_suite(E / r, "final", set()) for n, r in runs.items()}
    cti = [b for b in FF.ORDER if FF.GROUP_OF[b] not in ("General", "Sigma test (t10, t11)")]
    cti14 = [b for b in cti if b != "athenabench_rms"]
    pr = [FF.pair_stat(suite["R9"][b]["item_ours"], suite["base"][b]["item_ours"]) for b in cti14]
    m9 = 100 * sum(FF.ms(suite["R9"][b]["item_ours"])[0] for b in cti14) / 14
    mb = 100 * sum(FF.ms(suite["base"][b]["item_ours"])[0] for b in cti14) / 14
    md += ["## 2. CTI mean without AthenaBench RMS (14 benchmarks, equal weight), full sets", "",
           f"R9 minus base: {mean_of_pairs(pr)} (points, 2 SE; means {m9:.1f} vs {mb:.1f}).", ""]
    ids = {ln.strip() for ln in IDS.read_text().splitlines() if ln.strip()}
    tests = {"R9": f"{E}/r9_midsft_v2tok25label_ep2_full_test,{E}/final_r9", "base": f"{E}/base_test,{E}/final_base"}
    td = {n: TA.per_task(s, ids) for n, s in tests.items()}
    tasks = [t for t in sorted(td["R9"]) if t != "t14"]
    pt = [FF.pair_stat(td["R9"][t], td["base"][t]) for t in tasks]
    t9 = 100 * sum(FF.ms(td["R9"][t])[0] for t in tasks) / len(tasks)
    tb = 100 * sum(FF.ms(td["base"][t])[0] for t in tasks) / len(tasks)
    md += [f"## 3. Test-19 (stage3_test_cap300) mean without t14 ({len(tasks)} tasks, equal weight)", "",
           f"R9 minus base: {mean_of_pairs(pt)} (points, 2 SE; means {t9:.1f} vs {tb:.1f}).", ""]
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
