"""Final full-set table: every item of 20 external benchmarks plus t10 and t11, one or several seeds.

Per benchmark: n, our scorer's mean (2 SE over items) for each run, paired differences against
base and DART-CTI (points, 2 SE), and the same on the overlap-removed items (items named by the
frozen overlap lists of DART and of our data files; benchmarks with empty or no lists are unchanged).

Usage (CPU node):
  python scripts/stage5_final_full.py --runs R9=DIR base=DIR R2DART=DIR R5=DIR --out compare/final_full.md
  python scripts/stage5_final_full.py --runs V5=DIR_s42+DIR_s4344 base=DIR --vs base --out compare/x.md
The first run is compared with each name in --vs (default base, R2DART); every other run is
compared with the first --vs name. NAME=DIR1+DIR2 reads every final/predictions_seed*.jsonl of both
folders as the seeds of one run (a seed seen twice is an error). Item scores are averaged over a
run's seeds first; the header lists the seeds, and a seed spread table is added for multi-seed runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OVERLAP = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/overlap")
_spec = importlib.util.spec_from_file_location("cmp", REPO / "scripts/stage5_compare_table.py")
CMP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CMP)

ORDER = ["athenabench_ckt", "athenabench_rcm", "athenabench_vsp", "athenabench_ate", "athenabench_rms",
         "athenabench_taa", "cybermetric_500", "aptner_ner", "annoctr_ner", "azerg_ner", "ctibench_mcq",
         "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa", "ifeval", "mmlu_pro", "math500",
         "bfcl", "refusal_set", "t10", "t11"]
DROP13 = ("ctibench_ate", "ctibench_taa")
CTIB3 = ("ctibench_mcq", "ctibench_rcm", "ctibench_vsp")
EXTRA_OVERLAP: list[Path] = []
ONLY_OVERLAP: list[Path] = []  # when set, only the main lists of this folder drop items
GROUP = {"athenabench": "athenabench.txt", "ctibench": "ctibench.txt", "t10": "sigmahq.txt", "t11": "sigmahq.txt"}


def overlap_ids(bench: str) -> set[str]:
    if ONLY_OVERLAP:  # <tag>__<suite>.txt and <tag>__bench_<bench>.txt, main lists only
        ids: set[str] = set()
        for d in ONLY_OVERLAP:
            fs = list(d.glob(f"*__bench_{bench}.txt"))
            fs += [p for pre, f in GROUP.items() for p in d.glob(f"*__{Path(f).stem}.txt") if bench.startswith(pre)]
            for p in fs:
                ids |= CMP.read_set(p)
        return ids
    names = []
    for prefix, f in GROUP.items():
        if bench.startswith(prefix):
            names.append(OVERLAP / f)
    if (OVERLAP / f"bench_{bench}.txt").exists():
        names.append(OVERLAP / f"bench_{bench}.txt")
    names += sorted((OVERLAP / "ours").glob(f"*__{bench}.txt"))
    for d in EXTRA_OVERLAP:  # same file names in another overlap folder (e.g. rsconv)
        names += [d / f.name for f in names[:] if f.parent == OVERLAP and (d / f.name).exists()]
        names += sorted(d.glob(f"*__{bench}.txt"))
    ids: set[str] = set()
    for p in names:
        ids |= CMP.read_set(p)
    return ids


def ms(d: dict[str, float]) -> tuple[float, float]:
    v = list(d.values())
    if len(v) < 2:
        return (v[0] if v else math.nan), math.nan
    return sum(v) / len(v), statistics.stdev(v) / math.sqrt(len(v))


def pair_stat(a: dict[str, float], b: dict[str, float]) -> tuple[float, float]:
    keys = sorted(set(a) & set(b))
    if len(keys) < 2:
        return math.nan, math.nan
    d = [a[k] - b[k] for k in keys]
    return sum(d) / len(d), statistics.stdev(d) / math.sqrt(len(d))


def fmt_pair(p: tuple[float, float]) -> str:
    return "n/a" if math.isnan(p[0]) else f"{100 * p[0]:+.1f} ({200 * p[1]:.1f})"


GROUP_OF = {b: ("AthenaBench" if b.startswith("athenabench") else "CTIBench" if b.startswith("ctibench")
                else "CyberMetric-500" if b == "cybermetric_500"
                else "NER" if b.endswith("_ner")
                else "General" if b in ("ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set")
                else "Sigma test (t10, t11)") for b in ORDER}


SEED_FILE = re.compile(r"predictions_seed(\d+)\.jsonl$")
NOT_CTI = ("General", "Sigma test (t10, t11)")


def load_run(name: str, spec: str) -> dict[int, list[dict]]:
    """Prediction rows per sampling seed for one run. spec is DIR or DIR1+DIR2+...; every
    predictions_seed*.jsonl in each folder's final/ is read. A seed seen twice is an error."""
    by_seed: dict[int, list[dict]] = {}
    where: dict[int, Path] = {}
    dirs = [Path(d) for d in spec.split("+") if d]
    for d in dirs:
        files = sorted((d / "final").glob("predictions_seed*.jsonl"))
        if not files:
            msg = f"run {name}: no final/predictions_seed*.jsonl in {d}"
            if len(dirs) > 1:
                raise SystemExit(f"error: {msg}")
            print(f"warning: {msg}", file=sys.stderr)
        for f in files:
            m = SEED_FILE.search(f.name)
            seed = int(m.group(1)) if m else -1
            if seed in by_seed:
                raise SystemExit(f"error: run {name}: seed {seed} appears twice ({where[seed]} and {f})")
            where[seed] = f
            by_seed[seed] = CMP.read_jsonl(f)
    return by_seed


def check_seed_items(name: str, by_seed: dict[int, list[dict]]) -> None:
    """Every seed of one run must cover the same items per benchmark, else averaging is not like for like."""
    if len(by_seed) < 2:
        return
    sets: dict[str, dict[int, set[str]]] = {}
    for seed, rows in by_seed.items():
        for r in rows:
            sets.setdefault(str(r["task"]), {}).setdefault(seed, set()).add(str(r["id"]))
    for bench, per in sorted(sets.items()):
        ref = per.get(min(by_seed), set())
        for seed in by_seed:
            got = per.get(seed, set())
            if got != ref:
                raise SystemExit(f"error: run {name}: {bench} has {len(got)} items in seed {seed} but "
                                 f"{len(ref)} in seed {min(by_seed)}; seeds must cover the same items")


def seed_spread(by_seed: dict[int, list[dict]]) -> tuple[float, float]:
    """Standard deviation across seeds of the run-level CTI-15 mean and of the General mean (fractions)."""
    cti: list[float] = []
    gen: list[float] = []
    for rows in by_seed.values():
        suite = CMP.suite_from_rows(rows)
        c = [suite[b]["ours"] for b in ORDER if b in suite and GROUP_OF[b] not in NOT_CTI]
        g = [suite[b]["ours"] for b in ORDER if b in suite and GROUP_OF[b] == "General"]
        if c:
            cti.append(sum(c) / len(c))
        if g:
            gen.append(sum(g) / len(g))
    sd = lambda v: statistics.stdev(v) if len(v) > 1 else math.nan  # noqa: E731
    return sd(cti), sd(gen)


def seed_text(seeds: list[int]) -> str:
    return ", ".join(str(s) for s in seeds)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True,
                    help="NAME=DIR, or NAME=DIR1+DIR2 to combine the seeds of several folders")
    ap.add_argument("--vs", nargs="*", default=["base", "R2DART"])
    ap.add_argument("--pairs", nargs="*", default=[], help="extra pairs A:B (A minus B), run names")
    ap.add_argument("--extra-overlap", nargs="*", default=[], help="more overlap folders, unioned")
    ap.add_argument("--only-overlap", nargs="*", default=[], help="drop only the main lists of these folders")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    EXTRA_OVERLAP.extend(Path(p) for p in a.extra_overlap)
    ONLY_OVERLAP.extend(Path(p) for p in a.only_overlap)
    names = []
    runs = {}
    for r in a.runs:
        n, p = r.split("=", 1)
        if n in runs:
            raise SystemExit(f"error: run name {n} given twice in --runs; join folders with + instead")
        runs[n] = p
        names.append(n)
    by_seed = {n: load_run(n, p) for n, p in runs.items()}
    for n in names:
        check_seed_items(n, by_seed[n])
    seeds = {n: sorted(by_seed[n]) for n in names}
    suites = {n: CMP.suite_from_rows([r for s in seeds[n] for r in by_seed[n][s]]) for n in names}
    focus = names[0]
    others = [n for n in names[1:] if n not in a.vs]
    extra = [tuple(p.split(":", 1)) for p in a.pairs]
    pair_names = [(focus, r) for r in a.vs if r in suites] + [(o, a.vs[0]) for o in others] + extra
    for x, y in pair_names:  # paired differences use the items both runs have; say so when they differ
        for b in ORDER:
            kx, ky = set(suites[x].get(b, {}).get("item_ours", {})), set(suites[y].get(b, {}).get("item_ours", {}))
            if kx != ky and (kx or ky):
                print(f"warning: {b}: {x} has {len(kx)} items, {y} has {len(ky)}; the pair uses the "
                      f"{len(kx & ky)} they share", file=sys.stderr)
    if len({tuple(s) for s in seeds.values()}) <= 1:
        seed_note = (f"sampling seed {seed_text(seeds[names[0]])}, one sample per item" if len(seeds[names[0]]) == 1
                     else f"sampling seeds {seed_text(seeds[names[0]])}, one sample per item and seed, item "
                          "scores averaged over the seeds before means and pairs")
    else:
        seed_note = ("sampling seeds " + "; ".join(f"{n} {seed_text(seeds[n])}" for n in names)
                     + ", one sample per item and seed, item scores averaged over each run's seeds before "
                       "means and pairs")
    md = ["# Final full-set suite", "",
          ("Every item of each benchmark's standard eval split (20 external benchmarks) plus the Sigma test "
          "files t10 and t11, same harness, prompts, scorer and serve flags as the capped runs, thinking on, "
          f"{seed_note}. Scores are our scorer in points with 2 SE over items; "
          "pairs are paired item differences (A minus B, 2 SE). 'Clean' drops the items on the frozen overlap "
          "lists of DART and of our data files (including sigmahq.txt for t10 and t11; none exist for the general benchmarks)."), ""]
    for title, clean in (("All items", False), ("Overlap removed", True)):
        md += [f"## {title}", ""]
        head = ["benchmark", "n", *names]
        for ref in a.vs:
            head.append(f"{focus} minus {ref}")
        for o in others:
            head.append(f"{o} minus {a.vs[0]}")
        head += [f"{x} minus {y}" for x, y in extra]
        md += ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] + ["---:"] * (len(head) - 1)) + " |"]
        groups: dict[str, list[str]] = {}
        for b in ORDER:
            groups.setdefault(GROUP_OF[b], []).append(b)
        cti_rows: list = []
        for gname, members in groups.items():
            rows = []
            for b in members:
                ex = overlap_ids(b) if clean else set()
                items = {n: {k: v for k, v in suites[n].get(b, {}).get("item_ours", {}).items() if k not in ex}
                         for n in names}
                if not items[names[0]]:
                    md.append(f"| {b} | 0 |" + " missing |" * (len(head) - 2))
                    continue
                cells = [ms(items[n]) for n in names]
                prs = [(focus, r) for r in a.vs if r in items] + [(o, a.vs[0]) for o in others]
                prs += extra
                pst = [pair_stat(items[x], items[y]) for x, y in prs]
                rows.append((cells, pst))
                if gname not in ("General", "Sigma test (t10, t11)"):
                    cti_rows.append((cells, pst, b, len(items[names[0]]), gname))
                md.append(f"| {b} | {len(items[names[0]])} | "
                          + " | ".join(f"{100 * m:.1f} ({200 * se:.1f})" for m, se in cells) + " | "
                          + " | ".join(fmt_pair(p) for p in pst) + " |")
            if len(rows) > 1:
                k = len(rows)
                mc = [f"**{100 * sum(r[0][i][0] for r in rows) / k:.1f}**" for i in range(len(names))]
                mp = []
                for j in range(len(rows[0][1])):
                    d = sum(r[1][j][0] for r in rows) / k
                    se = math.sqrt(sum(r[1][j][1] ** 2 for r in rows)) / k
                    mp.append(f"**{100 * d:+.1f} ({200 * se:.1f})**")
                md.append(f"| **{gname} mean ({k} tasks)** | | " + " | ".join(mc) + " | " + " | ".join(mp) + " |")
        for label, keep, wmode in (("CTI overall mean (15 benchmarks, equal weight)", None, "eq"),
                                   ("CTI-13 mean (without CTIBench ATE and TAA)", lambda b: b not in DROP13, "eq"),
                                   ("CTIBench-3 mean (MCQ, RCM, VSP)", lambda b: b in CTIB3, "eq"),
                                   ("CTI-15 item-weighted", None, "item"),
                                   ("CTI-15 suite-weighted", None, "suite")):
            sel = [r for r in cti_rows if keep is None or keep(r[2])]
            if not sel:
                continue
            k = len(sel)
            if wmode == "eq":
                w = [1 / k] * k
            elif wmode == "item":
                tot_n = sum(r[3] for r in sel)
                w = [r[3] / tot_n for r in sel]
            else:
                per = {g: sum(1 for r in sel if r[4] == g) for g in {r[4] for r in sel}}
                w = [1 / (len(per) * per[r[4]]) for r in sel]
            mc = [f"**{100 * sum(wi * r[0][i][0] for wi, r in zip(w, sel)):.1f}**" for i in range(len(names))]
            mp = []
            for j in range(len(sel[0][1])):
                d = sum(wi * r[1][j][0] for wi, r in zip(w, sel))
                se = math.sqrt(sum((wi * r[1][j][1]) ** 2 for wi, r in zip(w, sel)))
                mp.append(f"**{100 * d:+.1f} ({200 * se:.1f})**")
            md.append(f"| **{label}, {k} benchmarks** | | " + " | ".join(mc) + " | " + " | ".join(mp) + " |")
        md.append("")
    ok = []
    for n in names:
        for b, e in suites[n].items():
            ok.append((n, b, e["items"], e["parse_fail"], e["trunc"], e["errors"]))
    md += ["## Parse failures, truncation and errors (all items)", "",
           "| run | benchmark | items | parse fail % | truncated % | api or scorer errors |",
           "| --- | --- | ---: | ---: | ---: | ---: |"]
    md += [f"| {n} | {b} | {i} | {100 * p:.1f} | {100 * t:.1f} | {e} |" for n, b, i, p, t, e in ok]
    multi = [n for n in names if len(seeds[n]) > 1]
    if multi:
        md += ["", "## Seed spread", "",
               "Standard deviation across seeds of each run's mean over all items, in points "
               "(CTI-15 equal weight, and the five general benchmarks).", "",
               "| run | seeds | CTI-15 mean sd | General mean sd |", "| --- | --- | ---: | ---: |"]
        for n in multi:
            c, g = seed_spread(by_seed[n])
            md.append(f"| {n} | {seed_text(seeds[n])} | " + " | ".join(
                "n/a" if math.isnan(v) else f"{100 * v:.2f}" for v in (c, g)) + " |")
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md[:60]))


if __name__ == "__main__":
    main()
