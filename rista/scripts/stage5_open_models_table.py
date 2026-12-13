"""Open-weight comparison table (Stage 5): our R9 against existing open-weight models on the
confirmation sample, same columns as the confirmation table of stage5_compare_table.py.

Reads saved predictions only (CPU). Input JSON (list of rows):
  {"name", "family", "tier", "run" (run folder under --runs or an absolute path), "route",
   "sampling", "subset_of" (optional: reference run on the same items, see below)}
Reference rows come first in the file: base Gemma, R2 DART and R9 (stage 4 eval root, read only).
A row with "subset": true ran only part of the confirmation sample (the stratified 700 items of
Kimi); its R9 reference is re-scored on exactly those items and printed as an extra row, and the
"vs" columns pair on the items both runs answered.
Never run on the login node: use srun on the prod partition.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("s5cmp", REPO / "scripts/stage5_compare_table.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)

T1_8 = ("athenabench_ckt", "cybermetric_500", "athenabench_rcm", "athenabench_vsp",
        "athenabench_ate", "athenabench_rms", "aptner_ner", "annoctr_ner", "azerg_ner")
CTI_ALL = ("ctibench_mcq", "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa", "athenabench_taa")
CTI_3 = CTI_ALL[:5]  # headline CTIBench aggregate: the five ctibench_* tasks (as the reference rows and table.md); AthenaBench TAA is listed per benchmark only
GEN_5 = ("ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set")
LAB = {"athenabench_ckt": "CKT", "cybermetric_500": "CyberMetric", "athenabench_rcm": "RCM",
       "athenabench_vsp": "VSP", "athenabench_ate": "ATE", "athenabench_rms": "RMS",
       "aptner_ner": "APTNER", "annoctr_ner": "AnnoCTR", "azerg_ner": "AZERG", "ctibench_mcq": "CTI MCQ",
       "ctibench_rcm": "CTI RCM", "ctibench_vsp": "CTI VSP", "ctibench_ate": "CTI ATE", "ctibench_taa": "CTI TAA", "athenabench_taa": "Athena TAA", "ifeval": "IFEval",
       "mmlu_pro": "MMLU-Pro", "math500": "MATH-500", "bfcl": "BFCL", "refusal_set": "Refusal"}


def load(run: Path, keep: set[str] | None = None, general_run: Path | None = None) -> dict | None:
    """Suites of one confirmation-style run; keep = item ids to keep (None: all)."""
    if not (run / "job.json").exists():
        return None
    out = {}
    for part, fn in (("t1", C.t1_suite), ("cti", lambda r, e: C.runner_suite(r, "cti", e)),
                     ("general", lambda r, e: C.runner_suite(r, "general", e))):
        src = general_run if (part == "general" and general_run) else run
        if not (src / part).exists():
            continue
        excl: set[str] = set()
        if keep is not None:
            allids = {str(r["id"]) for r in C.H._rows(src / part)}
            excl = allids - keep
        s = fn(src, excl)
        for e in s.values():
            e.pop("_rows", None)
        out[part] = s
    return out


def ids_of(run: Path) -> set[str]:
    return {str(r["id"]) for part in ("t1", "cti", "general") if (run / part).exists()
            for r in C.H._rows(run / part)}


def usage(run: Path) -> dict:
    n = comp = prompt = 0
    for part in ("t1", "cti", "general"):
        if (run / part).exists():
            for r in C.H._rows(run / part):
                u = r.get("usage") or {}
                n += 1
                comp += int(u.get("completion_tokens") or 0)
                prompt += int(u.get("prompt_tokens") or 0)
    return {"rows": n, "completion": comp, "prompt": prompt}


def sub(d: dict | None, names: tuple[str, ...], part: str) -> dict | None:
    if not d or part not in d:
        return None
    return {k: v for k, v in d[part].items() if k in names}


def row_cells(v: dict | None) -> list[str]:
    if not v:
        return ["n/a"] * 4
    t1, cti, gen = sub(v, T1_8, "t1"), sub(v, CTI_3, "cti"), sub(v, GEN_5, "general")
    return [C.f(C.suite_mean(t1), True), C.f(C.suite_mean(t1, "theirs"), True),
            C.f(C.suite_mean(cti), True), C.f(C.suite_mean(gen), True)]


def delta_cells(v: dict | None, ref: dict | None) -> list[str]:
    if not v or not ref:
        return [""] * 4
    pairs = (("t1", T1_8, "item_ours"), ("t1", T1_8, "item_theirs"), ("cti", CTI_3, "item_ours"),
             ("general", GEN_5, "item_ours"))
    return [C.fd(C.suite_delta(sub(v, n, p), sub(ref, n, p), k)) for p, n, k in pairs]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfgs = json.loads(a.models.read_text())
    rows = []
    for c in cfgs:
        run = Path(c["run"]) if c["run"].startswith("/") else a.runs / c["run"]
        gen = Path(c["general_run"]) if c.get("general_run") else None
        rows.append({"cfg": c, "run": run, "gen": gen, "v": load(run, None, gen), "u": usage(run) if (run / "job.json").exists() else None})
    base = next(r for r in rows if r["cfg"].get("role") == "base")
    r9 = next(r for r in rows if r["cfg"].get("role") == "r9")

    GROUPS = [
        ("AthenaBench", ("athenabench_ckt", "athenabench_ate", "athenabench_rcm", "athenabench_rms",
                         "athenabench_vsp", "athenabench_taa"), "6-task mean"),
        ("CTIBench", ("ctibench_mcq", "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa"), "5-task mean"),
        ("CyberMetric", ("cybermetric_500",), None),
        ("NER", ("aptner_ner", "annoctr_ner", "azerg_ner"), "3-task mean"),
        ("General", GEN_5, "5-task mean"),
    ]
    _C = GROUPS[1][1]
    _13 = (*GROUPS[0][1], *_C[:3], *GROUPS[2][1], *GROUPS[3][1])
    EXTRA = [("CTIBench-3", _C[:3], None), ("CTI-13", _13, None), ("CTI-15", (*GROUPS[0][1], *_C, *GROUPS[2][1], *GROUPS[3][1]), None)]
    AGG = [*GROUPS, *EXTRA]

    def merged(v: dict | None) -> dict:
        out: dict = {}
        for part in ("t1", "cti", "general"):
            out.update((v or {}).get(part) or {})
        return out

    def gmean(m: dict, names: tuple) -> float | None:
        xs = [m[n]["ours"] for n in names if n in m]
        return sum(xs) / len(xs) if len(xs) == len(names) else None

    def gdelta(va: dict, vb: dict | None, names: tuple) -> str:
        if not vb:
            return ""
        sa = {k: e for k, e in merged(va).items() if k in names}
        sb = {k: e for k, e in merged(vb).items() if k in names}
        return C.fd(C.suite_delta(sa, sb))

    heads, subs = ["model"], []
    for gname, names, meanlab in GROUPS:
        for n in names:
            heads.append(f"{gname}: {LAB.get(n, n)}" if gname != "CyberMetric" else "CyberMetric-500")
            subs.append((n,))
        if meanlab:
            heads.append(f"{gname} mean")
    heads += [f"{g[0]} mean" for g in EXTRA]
    md = ["# Open-weight models on compare_set_v1 (all external benchmarks)", "",
          "Same items, runner, prompts and scorers as the R9 selection-set runs (compare_set_v1: 4,118 items, 20 benchmarks, "
          "seed 42, one reply per item, at most 16,384 new tokens, thinking on where the model has it). Sampling follows each "
          "vendor's recommendation and differs by model (table at the end). Scores in percent (our scorer). Suite means weight "
          "each task equally. Rows served through Nebius run the provider's hosted precision (listed in the last table), not "
          "necessarily the bf16 release. Qwen4-35B-A3B is excluded (needs a newer vLLM than installed) and Muse-Spark-Open-816B "
          "is excluded for cost (projected 60 to 140 USD). MiST-30B-A3B and Nemotron-3.5-Lightning-30B share a base family.", "",
          "## Results by benchmark suite", "",
          "| " + " | ".join(heads) + " |", "|" + " --- |" * len(heads)]
    for r in rows:
        v = r["v"]
        if v is None:
            md.append(f"| {r['cfg']['name']} | not finished |" + " |" * (len(heads) - 2))
            continue
        m = merged(v)
        cells = [r["cfg"]["name"]]
        for gname, names, meanlab in GROUPS:
            cells += [C.f(m[n]["ours"], True) if n in m else "n/a" for n in names]
            if meanlab:
                cells.append("**" + C.f(gmean(m, names), True) + "**")
        cells += ["**" + C.f(gmean(m, g[1]), True) + "**" for g in EXTRA]
        md.append("| " + " | ".join(cells) + " |")

    for ref, lab in ((base, "base Gemma 4 26B-A4B"), (r9, "R9")):
        md += ["", f"## Suite means, paired difference to {lab} (points, 2 SE in brackets)", "",
               "| model | " + " | ".join(g[0] for g in AGG) + " |", "|" + " --- |" * (1 + len(AGG))]
        for r in rows:
            if r["v"] is None or r is ref:
                continue
            md.append(f"| {r['cfg']['name']} | " + " | ".join(gdelta(r["v"], ref["v"], g[1]) for g in AGG) + " |")

    LEN = a.runs.parent / "lenient"

    def lenient_of(r) -> dict:
        p = LEN / f"{r['run'].name}.json"
        if not p.exists():
            return {}
        d = json.loads(p.read_text())
        out: dict = {}
        for pname in ("t1", "cti", "general"):
            out.update(d.get(pname) or {})
        return out

    allb = [n for g in GROUPS for n in g[1]]
    md += ["", "## Lenient scoring (same scorer, one fixed fallback for every model)", "",
           "Strict is the main table. Lenient re-scores only replies the strict scorer could not parse: the answer is taken from the "
           "reply's last JSON object, else the last \\boxed{} or 'final answer' line (MATH-500), else the last option letter "
           "(MCQ). The same rule applies to every row; no model was rerun. Suite means weight each task equally; cells show strict, then lenient.", "",
           "| model | " + " | ".join(g[0] for g in AGG) + " | replies rescued |", "|" + " --- |" * (2 + len(AGG))]
    LD = {id(r): lenient_of(r) for r in rows}
    for r in rows:
        ld = LD[id(r)]
        if not ld:
            continue
        cells = []
        for gname, names, _ in AGG:
            if all(n in ld for n in names):
                s = sum(ld[n]["strict"] for n in names) / len(names)
                l = sum(ld[n]["lenient"] for n in names) / len(names)
                cells.append(f"{100 * s:.1f} / {100 * l:.1f}")
            else:
                cells.append("n/a")
        resc = sum(ld[n]["rescued"] for n in allb if n in ld)
        md.append(f"| {r['cfg']['name']} | " + " | ".join(cells) + f" | {resc} |")

    md += ["", "## Parse-failure rate per benchmark (percent of replies; strict, then after the lenient fallback in brackets)", "",
           "| model | " + " | ".join(LAB.get(n, n) for n in allb) + " |", "|" + " --- |" * (1 + len(allb))]
    for r in rows:
        ld = LD[id(r)]
        if not ld:
            continue
        md.append(f"| {r['cfg']['name']} | " + " | ".join(
            f"{100 * ld[n]['parse_fail']:.1f} ({100 * ld[n]['parse_fail_lenient']:.1f})" if n in ld else "n/a" for n in allb) + " |")

    # CTI-15 item-weighted: every item of the 15 CTI benchmarks counts once (weight n_b / N); SE is the root sum of
    # squares of weight x per-benchmark SE, benchmarks as fixed strata. Deltas are paired item differences per benchmark.
    CTI15 = EXTRA[2][1]

    def iw_stats(ld: dict, key: str) -> tuple[float, float] | None:
        if not all(n in ld for n in CTI15):
            return None
        ms = [ld[n][key] for n in CTI15]
        N = sum(len(m) for m in ms)
        mean = sum(len(m) / N * sum(m.values()) / len(m) for m in ms)
        var = sum((len(m) / N) ** 2 * (statistics.variance(list(m.values())) / len(m) if len(m) > 1 else 0.0) for m in ms)
        return mean, math.sqrt(var)

    def iw_diff(ld: dict, lb: dict, key: str) -> tuple[float, float] | None:
        if not all(n in ld and n in lb for n in CTI15):
            return None
        parts = [C.paired(ld[n][key], lb[n][key]) for n in CTI15]
        N = sum(p[2] for p in parts)
        if not N:
            return None
        return (sum(p[2] / N * p[0] for p in parts), math.sqrt(sum((p[2] / N * p[1]) ** 2 for p in parts)))

    def iw_cell(ld: dict) -> str:
        s, l = iw_stats(ld, "item_strict"), iw_stats(ld, "item_lenient")
        return "n/a" if s is None or l is None else f"{100 * s[0]:.1f} / {100 * l[0]:.1f}"

    def iw_delta(ld: dict, lb: dict) -> str:
        out = []
        for key in ("item_strict", "item_lenient"):
            d = iw_diff(ld, lb, key)
            out.append("n/a" if d is None else C.fd(d))
        return " / ".join(out)
    # Base -> adapted pairs: strict and lenient suite means, and paired deltas to each model's own base (2 SE).
    PG = [*GROUPS[:4], *EXTRA, ("CTI-15 item-weighted", EXTRA[2][1], "iw"), GROUPS[4]]
    byid = {r["cfg"].get("id"): r for r in rows if r["cfg"].get("id")}

    def pseudo(ld: dict, names: tuple, key: str) -> dict:
        return {n: {key: ld[n]["item_" + ("lenient" if key == "item_lenient" else "strict")]} for n in names if n in ld}

    def mean_pair(ld: dict, names: tuple, iw: bool = False) -> str:
        if iw:
            return iw_cell(ld)
        if not all(n in ld for n in names):
            return "n/a"
        s = sum(ld[n]["strict"] for n in names) / len(names)
        l = sum(ld[n]["lenient"] for n in names) / len(names)
        return f"{100 * s:.1f} / {100 * l:.1f}"

    def delta_pair(ld: dict, lb: dict, names: tuple, iw: bool = False) -> str:
        if iw:
            return iw_delta(ld, lb)
        out = []
        for key in ("item_strict", "item_lenient"):
            d = C.suite_delta(pseudo(ld, names, key), pseudo(lb, names, key), key)
            out.append(C.fd(d) if d else "n/a")
        return " / ".join(out)

    md += ["", "## Base to adapted pairs (compare_set_v1)", "",
           "Cells show strict / lenient. CTI-15 is the mean over 15 CTI benchmarks (AthenaBench 6, CTIBench 5, CyberMetric, "
           "NER 3); CTI-13 drops CTIBench ATE and TAA (AthenaBench 6, CTIBench MCQ, RCM, VSP, CyberMetric, NER 3); CTIBench-3 is MCQ, RCM, VSP. Deltas are the adapted model minus its own base, in points, 2 SE in brackets, paired over the same items "
           "(per-task paired differences, averaged over tasks). The Qwen3-8B base runs with thinking off to match RedSage and MiST-8B.", "",
           "| base | adapted model | " + " | ".join(g[0] for g in PG) + " |", "|" + " --- |" * (2 + len(PG))]
    for r in rows:
        pb = r["cfg"].get("pair_base")
        if not pb or pb not in byid:
            continue
        ld, lb = LD.get(id(r)) or {}, LD.get(id(byid[pb])) or {}
        if not ld or not lb:
            continue
        md.append(f"| {byid[pb]['cfg']['name']} | {r['cfg']['name']} | " + " | ".join(mean_pair(ld, g[1], len(g) > 2 and g[2] == "iw") for g in PG) + " |")
        md.append(f"| | delta vs base | " + " | ".join(delta_pair(ld, lb, g[1], len(g) > 2 and g[2] == "iw") for g in PG) + " |")


    md += ["", "## CTI-15, item-weighted (headline CTI mean)", "",
           "Every item of the 15 CTI benchmarks (AthenaBench 6, CTIBench 5, CyberMetric, NER 3) counts once; the SE is the root sum of "
           "squares of weight times per-benchmark SE, benchmarks as fixed strata (as in final_full.md). Cells: strict / lenient, in percent; "
           "paired differences in points with 2 SE in brackets, strict / lenient.", "",
           "| model | CTI-15 item-weighted | 2 SE (strict) | vs base | vs R9 |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        ld = LD.get(id(r)) or {}
        if not ld:
            continue
        st = iw_stats(ld, "item_strict")
        lb = LD.get(id(base)) or {}
        l9 = LD.get(id(r9)) or {}
        md.append(f"| {r['cfg']['name']} | {iw_cell(ld)} | {'n/a' if st is None else f'{200 * st[1]:.1f}'} | "
                  f"{'' if r is base or not lb else iw_delta(ld, lb)} | {'' if r is r9 or not l9 else iw_delta(ld, l9)} |")

    md += ["", "## Appendix: MINERVA Table 1 comparison columns", "",
           "Kept only for comparison with the MINERVA paper. Table 1 part: 9 benchmarks (AthenaBench CKT, RCM, VSP, ATE, RMS, "
           "CyberMetric, APTNER, AnnoCTR, AZERG), our scorer; their rule: the 7 benchmarks where MINERVA's metric is "
           "reproduced.", "",
           "| model | Table 1 part, 9 benchmarks | their rule, 7 | vs base: T1 ours | T1 their rule (5 paired) | vs R9: T1 ours | T1 their rule (5 paired) |",
           "|" + " --- |" * 7]
    for r in rows:
        v = r["v"]
        if v is None:
            continue
        t1 = sub(v, T1_8, "t1")
        def dd(ref):
            if ref is None or ref is r:
                return ["", ""]
            return [C.fd(C.suite_delta(t1, sub(ref["v"], T1_8, "t1"), "item_ours")),
                    C.fd(C.suite_delta(t1, sub(ref["v"], T1_8, "t1"), "item_theirs"))]
        md.append(f"| {r['cfg']['name']} | {C.f(C.suite_mean(t1), True)} | {C.f(C.suite_mean(t1, 'theirs'), True)} | "
                  + " | ".join([*dd(base), *dd(r9)]) + " |")

    md += ["", "## Format and length", "",
           "Parse fail and truncated are the share of replies (all 16 benchmarks pooled). Completion tokens per reply come from "
           "the API or server usage fields (reasoning included). Parse failures here include answers that are right but not "
           "in the single JSON object the prompt asks for; the scorer is the same for every model.", "",
           "| model | replies | parse fail % | truncated % | completion tokens per reply |", "| --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        v = r["v"]
        if v is None:
            continue
        n = pf = tr = 0.0
        for part in ("t1", "cti", "general"):
            for e in (v.get(part) or {}).values():
                n += e["rows"]
                pf += e["parse_fail"] * e["rows"]
                tr += e["trunc"] * e["rows"]
        u = r["u"] or {}
        tok = f"{u['completion'] / u['rows']:.0f}" if u.get("rows") and u.get("completion") else "n/a"
        md.append(f"| {r['cfg']['name']} | {int(n)} | {100 * pf / n:.1f} | {100 * tr / n:.1f} | {tok} |")

    md += ["", "## Where each model ran, sampling, and cost", "",
           "| model | family, tier | route | sampling and thinking | cost or GPU time |", "| --- | --- | --- | --- | --- |"]
    for r in rows:
        c = r["cfg"]
        cost = c.get("cost", "")
        j = r["run"] / "job.json"
        if (r["run"] / "api_cost_total.json").exists():
            t = json.loads((r["run"] / "api_cost_total.json").read_text())
            cost = f"{t['usd']:.2f} USD ({t['calls']} calls, {t['completion_tokens']:,} completion tokens)"
        elif j.exists() and c.get("route", "").startswith("local"):
            sec = json.loads(j.read_text()).get("seconds")
            cost = f"{sec / 3600:.2f} GPU-h (1 H200, wall including server start)" if sec else ""
        md.append(f"| {c['name']} | {c.get('family', '')}, {c.get('tier', '')} | {c.get('route', '')} | "
                  f"{c.get('sampling', '')} | {cost} |")
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
