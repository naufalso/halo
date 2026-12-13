"""Machine-readable results for plots: one row per model x benchmark (full sets) or task (test).

Columns: model, stage, suite, benchmark, n, score, se, diff_base, se_diff_base, diff_r9,
se_diff_r9 (points, se = 1 SE over items; paired differences on identical items).
Score and se are in points. Suite means are not rows here; group by suite in the plot code.

Usage (CPU node):
  python scripts/stage5_results_csv.py full --models "base|base|DIR" "R9|+label rows|DIR" ... --out f.csv
  python scripts/stage5_results_csv.py test --ids IDS.txt --models "base|base|TESTDIR,FINALDIR" ... --out f.csv
Each --models entry is NAME|STAGE|SPEC; the model named base and the one named R9 are the references.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ff", REPO / "scripts/stage5_final_full.py")
FF = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FF)
_spec2 = importlib.util.spec_from_file_location("ta", REPO / "scripts/stage5_test_all.py")
TA = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(TA)


def load(mode: str, spec: str, ids: set[str] | None) -> dict[str, dict[str, float]]:
    if mode == "full":
        suite = FF.CMP.runner_suite(Path(spec), "final", set())
        return {b: e["item_ours"] for b, e in suite.items()}
    return TA.per_task(spec, ids)


def suite_of(mode: str, b: str) -> str:
    return FF.GROUP_OF.get(b, "Sigma test (t10, t11)") if mode == "full" else "Stage 3 test"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("full", "test"))
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ids", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ids = {ln.strip() for ln in a.ids.read_text().splitlines() if ln.strip()} if a.ids else None
    models = [m.split("|") for m in a.models]
    data = {n: load(a.mode, s, ids) for n, _, s in models}
    rows = []
    for n, stage, _ in models:
        for b in sorted(data[n]):
            d = data[n][b]
            m, se = FF.ms(d)
            row = {"model": n, "stage": stage, "suite": suite_of(a.mode, b), "benchmark": b, "n": len(d),
                   "score": round(100 * m, 3), "se": round(100 * se, 3)}
            for ref, key in (("base", "base"), ("R9", "r9")):
                if ref in data and b in data[ref]:
                    dm, dse = FF.pair_stat(d, data[ref][b])
                    row[f"diff_{key}"], row[f"se_diff_{key}"] = round(100 * dm, 3), round(100 * dse, 3)
                else:
                    row[f"diff_{key}"], row[f"se_diff_{key}"] = "", ""
            rows.append(row)
        if a.mode == "full":
            own = [r for r in rows if r["model"] == n]
            cti = [r for r in own if r["suite"] not in ("General", "Sigma test (t10, t11)")]
            for label, sel, wmode in (("CTI-15 mean", cti, "eq"),
                               ("CTI-15 item-weighted", cti, "item"), ("CTI-15 suite-weighted", cti, "suite"),
                               ("CTI-13 mean", [r for r in cti if r["benchmark"] not in FF.DROP13], "eq"),
                               ("CTIBench-3 mean", [r for r in cti if r["benchmark"] in FF.CTIB3], "eq"),
                               ("General mean", [r for r in own if r["suite"] == "General"], "eq"),
                               ("AthenaBench mean", [r for r in own if r["suite"] == "AthenaBench"], "eq"),
                               ("NER mean", [r for r in own if r["suite"] == "NER"], "eq")):
                if not sel:
                    continue
                k = len(sel)
                if wmode == "eq":
                    w = [1 / k] * k
                elif wmode == "item":
                    tot_n = sum(r["n"] for r in sel)
                    w = [r["n"] / tot_n for r in sel]
                else:
                    per = {g: sum(1 for r in sel if r["suite"] == g) for g in {r["suite"] for r in sel}}
                    w = [1 / (len(per) * per[r["suite"]]) for r in sel]
                row = {"model": n, "stage": stage, "suite": "mean", "benchmark": label, "n": "",
                       "score": round(sum(wi * r["score"] for wi, r in zip(w, sel)), 3),
                       "se": round(sum((wi * r["se"]) ** 2 for wi, r in zip(w, sel)) ** 0.5, 3)}
                for key in ("base", "r9"):
                    if all(r[f"diff_{key}"] != "" for r in sel):
                        row[f"diff_{key}"] = round(sum(wi * r[f"diff_{key}"] for wi, r in zip(w, sel)), 3)
                        row[f"se_diff_{key}"] = round(
                            sum((wi * r[f"se_diff_{key}"]) ** 2 for wi, r in zip(w, sel)) ** 0.5, 3)
                    else:
                        row[f"diff_{key}"], row[f"se_diff_{key}"] = "", ""
                rows.append(row)
    cols = ["model", "stage", "suite", "benchmark", "n", "score", "se", "diff_base", "se_diff_base",
            "diff_r9", "se_diff_r9"]
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
