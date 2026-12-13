"""Open models on our own Stage 3 test, all 19 tasks (stage3_test_cap300): per task, task-group and 19-task means.

Strict is the harness scorer. Lenient re-scores only replies the strict scorer could not parse, with one fixed
fallback for every model (scripts/stage5_lenient_rescore.py). Reference rows (R9 and other of our runs) are read
from their existing test and final runs and restricted to the same ids; nothing is rerun.

Usage (CPU node):
  python scripts/stage5_open_models_ours.py --models configs/open_models/models.json --runs RUNS --lenient LENIENT_DIR \
      --ids configs/subsets/stage3_test_cap300.txt --ref R9=TESTDIR,FINALDIR --out open_models_ours.md
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TA = _load("s5testall", "scripts/stage5_test_all.py")
C = _load("s5cmp", "scripts/stage5_compare_table.py")

TASKS = [f"t{n:02d}" for n in range(1, 20)]
GROUPS = [
    ("CVE tasks (t01-t06)", TASKS[0:6]),
    ("Detection rules to ATT&CK (t07-t11)", TASKS[6:11]),
    ("ATT&CK procedures (t12-t14)", TASKS[11:14]),
    ("Attribution and CAPEC (t15-t18)", TASKS[14:18]),
    ("Sigma rule writing (t19)", TASKS[18:19]),
]


def own_run(run: Path, ids: set[str], lenient_file: Path) -> tuple[dict, dict] | None:
    """(strict, lenient) item maps per task for a run with a test19 part."""
    if not (run / "job.json").exists() or not (run / "test19").exists():
        return None
    strict: dict[str, dict[str, float]] = defaultdict(dict)
    for r in TA.H._rows(run / "test19"):
        if str(r["id"]) in ids:
            strict[str(r["task"])][str(r["id"])] = float(r["score"])
    lf = json.loads(lenient_file.read_text()).get("test19", {}) if lenient_file.exists() else {}
    len_ = {t: {k: v for k, v in e["item_lenient"].items() if k in ids} for t, e in lf.items()}
    return dict(strict), (len_ or dict(strict))


def mean_task(d: dict[str, float]) -> float | None:
    return sum(d.values()) / len(d) if d else None


def cell(d: dict[str, float] | None) -> str:
    if not d:
        return "n/a"
    v = list(d.values())
    se = statistics.stdev(v) / math.sqrt(len(v)) if len(v) > 1 else 0.0
    return f"{100 * sum(v) / len(v):.1f} ({200 * se:.1f})"


def suite(maps: dict, tasks: list[str]) -> float | None:
    ms = [mean_task(maps.get(t, {})) for t in tasks]
    return None if any(m is None for m in ms) else sum(ms) / len(ms)


def iw19(maps: dict, tasks: list[str]) -> str:
    """Item-weighted mean over all items of the tasks, with 2 SE (tasks as fixed strata)."""
    if any(not maps.get(t) for t in tasks):
        return "n/a"
    N = sum(len(maps[t]) for t in tasks)
    mean = sum(sum(maps[t].values()) for t in tasks) / N
    var = sum((len(maps[t]) / N) ** 2 * (statistics.variance(list(maps[t].values())) / len(maps[t]) if len(maps[t]) > 1 else 0.0)
              for t in tasks)
    return f"{100 * mean:.1f} ({200 * math.sqrt(var):.1f})"


def sdelta(a: dict, b: dict, tasks: list[str]) -> str:
    ds, ses = [], []
    for t in tasks:
        if a.get(t) and b.get(t):
            d, se, n = C.paired(a[t], b[t])
            if n:
                ds.append(d)
                ses.append(se)
    if not ds:
        return ""
    return C.fd((sum(ds) / len(ds), math.sqrt(sum(s * s for s in ses)) / len(ds)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--lenient", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--ref", nargs="*", default=[], help="NAME=TESTDIR[,FINALDIR]: existing runs of ours")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    ids = {ln.strip() for ln in a.ids.read_text().splitlines() if ln.strip()}
    rows: list[tuple[str, dict, dict]] = []
    for spec in a.ref:
        name, p = spec.split("=", 1)
        m = TA.per_task(p, ids)
        rows.append((name, m, m))
    missing = []
    for c in json.loads(a.models.read_text()):
        if c.get("role") in ("base", "r9"):
            continue
        run = Path(c["run"]) if c["run"].startswith("/") else a.runs / c["run"]
        nm = Path(c["run"]).name.replace("cmp1_", "ours_")
        nm = "ours_mist30b" if nm == "ours_mist30b3" else nm
        runs_dir = a.runs / (nm if Path(c["run"]).name.startswith("cmp1_") else Path(c["run"]).name)
        mine = own_run(runs_dir, ids, a.lenient / f"{runs_dir.name}.json")
        if mine is None:
            missing.append(c["name"])
            continue
        rows.append((c["name"], *mine))
    ref = next((r for r in rows if r[0] == "R9"), None)
    names = [r[0] for r in rows]

    md = ["# Open models on our Stage 3 test, all 19 tasks", "",
          f"Item set stage3_test_cap300: the Stage 3 frozen test split, at most 300 items per task in the rank order of the R9 test run "
          f"({len(ids)} items, 19 tasks; t10 and t11 are the Sigma test files). Same harness, prompts and scorers as compare_set_v1, "
          "per-model vendor sampling (see open_models.md), one seed. Scores in percent, 2 SE over items in brackets. Group means weight each "
          "task equally. Strict is the main table; lenient is below. Our reference rows come from their existing test and final runs on the "
          "same ids (no reruns). Task groups: CVE tasks t01 to t06, detection rules to ATT&CK t07 to t11, ATT&CK procedures t12 to t14, "
          "attribution and CAPEC t15 to t18, Sigma rule writing t19.", ""]
    for label, idx in (("Strict", 1), ("Lenient (same fallback for every model, only unparsed replies change)", 2)):
        md += [f"## {label}", "", "| task | items | " + " | ".join(names) + " |", "| --- | ---: | " + " | ".join("---:" for _ in names) + " |"]
        for t in TASKS:
            n = max((len(r[idx].get(t, {})) for r in rows), default=0)
            md.append(f"| {t} | {n} | " + " | ".join(cell(r[idx].get(t)) for r in rows) + " |")
        for gname, ts in GROUPS:
            md.append(f"| **{gname}** | | " + " | ".join(
                "n/a" if suite(r[idx], ts) is None else f"{100 * suite(r[idx], ts):.1f}" for r in rows) + " |")
        md.append("| **19-task mean** | | " + " | ".join(
            "n/a" if suite(r[idx], TASKS) is None else f"{100 * suite(r[idx], TASKS):.1f}" for r in rows) + " |")
        md.append("| **19-task item-weighted mean** | | " + " | ".join(iw19(r[idx], TASKS) for r in rows) + " |")
        if ref:
            md.append("| **19-task mean, paired diff to R9** | | " + " | ".join(
                "" if r is ref else sdelta(r[idx], ref[idx], TASKS) for r in rows) + " |")
        md.append("")
    if missing:
        md += ["Not finished or no test19 part: " + "; ".join(missing), ""]
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
