"""Stage 5 comparison table: one row per model, every suite, paired deltas, overlap removal.

Reads saved predictions only (no GPU, no server). Inputs:

  --models   JSON list of rows: {"name", "dev" (run folder name or null), "ext" (run folder
             name or null), "arm" (e.g. "ours", "dart", "base"), "recipe" (e.g. "R1"), "notes"}.
             Run folders live under --eval-root; "dev" holds dev/ and general/, "ext" holds
             t1/, cti/ and minerva/ (stage5_eval_checkpoint.sbatch PARTS).
  --overlap  Optional folder with per-suite id lists (dev.txt, t1.txt, cti.txt, minerva.txt,
             one item id per line) of items that overlap DART training rows. Every score is
             then also reported with those items removed.

Per suite it reports our scorer and, where MINERVA's rule differs, their rule:
  - Stage 3 dev: mean over 17 tasks (3 seeds); delta vs base with 2 SE (paired by item).
  - t1 (MINERVA Table 1, processed part): CKT, CyberMetric (accuracy); RCM (ours CWE soft
    F1, theirs exact); VSP (ours 0.8 metric credit + 0.2 score gap; theirs 1 - MAD/7.7 over
    parseable replies only, as athena_eval does); ATE (parent level on both sides: our prompt
    asks for the main technique); RMS (ours soft F1, theirs set F1); APTNER (ours mean item F1,
    theirs micro F1); AnnoCTR and AZERG ours only (MINERVA scores four AZERG-format subtasks).
    Their published Table 1 rows are averaged over the same 7 their-rule columns.
  - cti: CTIBench five tasks and AthenaBench TAA, our scorer.
  - minerva: MINERVA dev, their reward code (item mean, their headline) and ours.
  - general: IFEval, MMLU-Pro, MATH-500, BFCL, refusal set (seed 42, 100 items each).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
EVAL_ROOT = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
OUT = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare")
T1_COLS = ("athenabench_ckt", "cybermetric_500", "athenabench_rcm", "athenabench_vsp",
           "athenabench_ate", "athenabench_rms", "aptner_ner", "annoctr_ner", "azerg_ner")
T1_LABEL = dict(zip(T1_COLS, ("CKT", "CyberMetric", "RCM", "VSP", "ATE", "RMS", "APTNER",
                              "AnnoCTR", "AZERG"), strict=True))
# MINERVA Table 1 (p. 9), same 9 columns; greedy decoding, 2,048 tokens, full test sets.
PUBLISHED = {
    "Llama-3.1-8B-Instruct (MINERVA Table 1)": (67.6, 83.2, 48.4, 76.0, 17.4, 6.7, 33.5, 50.7, 42.8),
    "Llama-3.1-8B DART-CTI (MINERVA Table 1)": (71.3, 82.4, 64.0, 73.0, 37.8, 27.7, 34.0, 47.1, 39.3),
    "Llama-3.1-8B MinervaRL (MINERVA Table 1)": (73.9, 84.2, 68.8, 87.6, 48.4, 42.1, 34.1, 50.3, 43.7),
    "Qwen3-8B MinervaRL (MINERVA Table 1)": (77.8, 88.2, 64.8, 79.4, 32.0, 20.1, 37.4, 43.0, 33.1),
}
GENERAL = ("ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set")


def _load_harness() -> Any:
    spec = importlib.util.spec_from_file_location(
        "s5eval", REPO / "scripts/stage5_eval_checkpoint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _load_harness()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def paired(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, int]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return math.nan, math.nan, 0
    d = [a[k] - b[k] for k in keys]
    se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return sum(d) / len(d), se, len(keys)


# ------------------------------------------------------------------------ per-suite loaders


def runner_suite(run: Path, part: str, exclude: set[str]) -> dict[str, dict[str, Any]]:
    """Per benchmark: item means (ours, Minerva rule), rates, from runner predictions."""
    return suite_from_rows(H._rows(run / part), exclude)


def suite_from_rows(all_rows: list[dict[str, Any]], exclude: set[str] = frozenset()) -> dict[str, dict[str, Any]]:
    """Same as runner_suite for rows already read (any number of seeds, item scores averaged over them)."""
    rows = [r for r in all_rows if str(r["id"]) not in exclude]
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[str(r["task"])].append(r)
    out = {}
    for task, rs in sorted(by.items()):
        ours: dict[str, list[float]] = defaultdict(list)
        mine: dict[str, list[float]] = defaultdict(list)
        for r in rs:
            ours[str(r["id"])].append(float(r["score"]))
            if r.get("minerva_score") is not None:
                mine[str(r["id"])].append(float(r["minerva_score"]))
        om = {k: sum(v) / len(v) for k, v in ours.items()}
        mm = {k: sum(v) / len(v) for k, v in mine.items()}
        out[task] = {
            "items": len(om), "rows": len(rs),
            "ours": sum(om.values()) / len(om), "item_ours": om,
            "theirs": (sum(mm.values()) / len(mm)) if mm else None, "item_theirs": mm,
            "parse_fail": sum(1 for r in rs if r.get("parse_failed")) / len(rs),
            "trunc": sum(1 for r in rs if r.get("finish_reason") == "length") / len(rs),
            "errors": sum(1 for r in rs if r.get("api_error") or r.get("scorer_error")),
            "_rows": rs,
        }
    return out


def _gold_scores(run: Path, part: str, bench: str) -> dict[str, float]:
    sys.path.insert(0, str(REPO / "src"))
    from cybercti.catalogs.cvss import parse_cvss31

    gold = {}
    for it in read_jsonl(run / f"inputs/{part}/subset/{bench}.jsonl"):
        vecs = [json.loads(it["answer"])["vector"], *it["meta"].get("extra", {}).get("valid_vectors", [])]
        scores = [v.base_score for g in vecs if (v := parse_cvss31(str(g))) is not None]
        if scores:
            gold[it["id"]] = scores[0]
    return gold


# Columns where MINERVA scores a different task, so no their-rule value exists (ner_metric_check.md):
# their AnnoCTR (1,230 items) and AZERG (1,333) are the four STIX subtasks T1 to T4 of
# QCRI/AZERG-Dataset (old/test/annoctr_T*_test.json, old/test/azerg_T*_test.json), averaged;
# ours are entity extraction on the original AnnoCTR NER file and on AZERG consolidated paragraphs.
OURS_ONLY = {
    "annoctr_ner": "ours only: MINERVA averages four AZERG-format subtasks on another item set",
    "azerg_ner": "ours only: MINERVA averages four AZERG subtasks (1,333 items) on another item set",
}


def t1_suite(run: Path, exclude: set[str]) -> dict[str, dict[str, Any]]:
    """Runner suite plus MINERVA's protocol for VSP (1 - MAD/7.7 parseable) and NER (micro F1)."""
    suite = runner_suite(run, "t1", exclude)
    for bench, e in suite.items():
        rs = e.pop("_rows")
        if bench == "athenabench_vsp":
            gold = _gold_scores(run, "t1", bench)
            gaps = [abs(float(r["details"]["pred_score"]) - gold[str(r["id"])])
                    for r in rs if (r.get("details") or {}).get("valid") and str(r["id"]) in gold]
            e["theirs"] = 1 - (sum(gaps) / len(gaps)) / 7.7 if gaps else None
            e["theirs_note"] = f"1 - MAD/7.7 over {len(gaps)} of {len(rs)} parseable replies"
            e["vsp_parseable"] = len(gaps)
            e["vsp_rows"] = len(rs)
            # Same metric with an invalid or missing vector counted as a gap of 7.7 (score 0).
            e["theirs_invalid0"] = 1 - ((sum(gaps) + 7.7 * (len(rs) - len(gaps))) / len(rs)) / 7.7
            e["item_theirs"] = {}
        elif bench in OURS_ONLY:
            e["theirs"], e["item_theirs"] = None, {}
            e["theirs_note"] = OURS_ONLY[bench]
        elif bench.endswith("_ner"):
            inter = p = g = 0.0
            for r in rs:
                d = r.get("details") or {}
                if "pred_count" in d:
                    inter += float(r["score"]) * (d["pred_count"] + d["gold_count"]) / 2
                    p += d["pred_count"]
                    g += d["gold_count"]
            e["theirs"] = 2 * inter / (p + g) if p + g else None
            e["theirs_note"] = "micro F1 over items (our matching: lowercased text and type, set per item)"
            e["item_theirs"] = {}
        elif e["theirs"] is None:
            e["theirs"], e["item_theirs"] = e["ours"], e["item_ours"]
    return suite


def minerva_suite(run: Path, exclude: set[str]) -> dict[str, Any] | None:
    f = run / "minerva/scored/scored.jsonl"
    if not f.exists():
        return None
    rows = [r for r in read_jsonl(f) if r["id"] not in exclude]
    ours = [r["ours"] for r in rows if r.get("ours") is not None]
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    return {
        "tasks": {t: {"items": len(rs), "theirs": sum(r["theirs"] for r in rs) / len(rs),
                      "no_box": sum(1 for r in rs if r["no_box"])}
                  for t, rs in sorted(by_task.items())},
        "items": len(rows),
        "theirs": sum(r["theirs"] for r in rows) / len(rows),
        "ours": sum(ours) / len(ours) if ours else None,
        "item_theirs": {r["id"]: r["theirs"] for r in rows},
        "item_ours": {r["id"]: r["ours"] for r in rows if r.get("ours") is not None},
        "no_box": sum(1 for r in rows if r["no_box"]) / len(rows),
        "empty": sum(1 for r in rows if r["empty"]) / len(rows),
        "trunc": sum(1 for r in rows if r["truncated"]) / len(rows),
        "parse_fail": sum(1 for r in rows if r.get("ours_parse_failed")) / len(rows),
    }


# --------------------------------------------------------------------------------- model


def load_model(m: dict[str, Any], root: Path, overlap: dict[str, set[str]]) -> dict[str, Any]:
    res: dict[str, Any] = {"cfg": m}
    # A run counts only when its job finished (job.json is written last), so the table never
    # shows a half-done run.
    runs = {m.get(k) for k in ("dev", "ext") if m.get(k)}
    if any(not (root / r / "job.json").exists() for r in runs):
        return res
    for variant, excl in (("full", {}), ("clean", overlap)):
        if variant == "clean" and not overlap:
            continue
        v: dict[str, Any] = {}
        if m.get("dev"):
            run = root / m["dev"]
            v["dev"] = runner_suite(run, "dev", excl.get("dev", set()))
            if (run / "general").exists():
                v["general"] = runner_suite(run, "general", set())
        if m.get("ext"):
            run = root / m["ext"]
            if (run / "t1").exists():
                v["t1"] = t1_suite(run, excl.get("t1", set()))
            if (run / "cti").exists():
                v["cti"] = runner_suite(run, "cti", excl.get("cti", set()))
            v["minerva"] = minerva_suite(run, excl.get("minerva", set()))
        if m.get("stix") and (root / m["stix"] / "job.json").exists():
            v["stix"] = stix_suite(root / m["stix"], excl.get("stix", set()))
        if variant == "full" and m.get("conf") and (root / m["conf"] / "job.json").exists():
            run = root / m["conf"]  # confirmation sample: already free of every overlap list
            res["conf"] = {"t1": t1_suite(run, set()), "cti": runner_suite(run, "cti", set()),
                           "general": runner_suite(run, "general", set())}
        for suite in v.values():
            if isinstance(suite, dict):
                for e in suite.values():
                    if isinstance(e, dict):
                        e.pop("_rows", None)
        res[variant] = v
    return res


def suite_mean(suite: dict[str, dict[str, Any]] | None, key: str = "ours") -> float | None:
    if not suite:
        return None
    vals = [e[key] for e in suite.values() if e.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def suite_delta(a: dict[str, Any] | None, b: dict[str, Any] | None,
                key: str = "item_ours") -> tuple[float, float] | None:
    """Mean over benchmarks of paired deltas; SE = sqrt(sum SE^2) / k."""
    if not a or not b:
        return None
    ds, ses = [], []
    for bench in sorted(set(a) & set(b)):
        if not a[bench].get(key) or not b[bench].get(key):
            continue
        d, se, n = paired(a[bench][key], b[bench][key])
        if n:
            ds.append(d)
            ses.append(se)
    if not ds:
        return None
    return sum(ds) / len(ds), math.sqrt(sum(s * s for s in ses)) / len(ds)


def rate(suite: dict[str, Any] | None, key: str) -> float | None:
    if not suite:
        return None
    rows = sum(e["rows"] for e in suite.values())
    return sum(e[key] * e["rows"] for e in suite.values()) / rows if rows else None


def f(x: float | None, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{100 * x:.1f}" if pct else f"{x:.4f}"


def fd(d: tuple[float, float] | None) -> str:
    return "n/a" if d is None else f"{100 * d[0]:+.1f} ({100 * 2 * d[1]:.1f})"


# --------------------------------------------------------------------------------- write

HEADLINE_REF = "r2_v1tok25_full"  # second reference row of the headline (R2 ours, v1-tok25)


CONF_NOTE = (
    "Items disjoint from the selection set (the cap-300 picks every row above was ranked on) and "
    "from every overlap list, DART's and ours: per benchmark the next 300 by the same seed-42 "
    "sha256 rank (selection/confirmation_set.txt). Same columns as the headline, with fewer "
    "benchmarks: Table 1 part 8 (no AZERG items remain), their rule 7, CTIBench 3 (MCQ, RCM, VSP; "
    "ATE and TAA have no items left), general slice 5 x 100. Items ranked 301 to 500 lie inside the "
    "Stage 2 cap500 slice, where base-model candidates were scored.")


STIX = (("annoctr_stix", "AnnoCTR (MINERVA task)"), ("azerg_stix", "AZERG (MINERVA task)"))


def stix_suite(run: Path, exclude: set[str]) -> dict[str, Any] | None:
    """MINERVA's AnnoCTR and AZERG (four AZERG-format subtasks, scripts/stage5_stix_score.py):
    per benchmark the mean of its four subtask means, strict parse; lenient for the format check."""
    f = run / "stix/scored/scored.jsonl"
    if not f.exists():
        return None
    rows = [r for r in read_jsonl(f) if r["id"] not in exclude]
    out: dict[str, Any] = {}
    for bench, _ in STIX:
        rs = [r for r in rows if r["task"].startswith(bench)]
        tasks = sorted({r["task"] for r in rs})
        if len(tasks) != 4:
            continue

        def mean_of(key: str, rs: list[dict[str, Any]] = rs, tasks: list[str] = tasks) -> float:
            return sum(sum(r[key] for r in rs if r["task"] == t) / sum(1 for r in rs if r["task"] == t)
                       for t in tasks) / 4

        out[bench] = {"theirs": mean_of("score"), "lenient": mean_of("lenient"),
                      "parse_fail": sum(r["parse_failed"] for r in rs) / len(rs), "items": len(rs),
                      "rows": {r["id"]: (r["task"], r["passage_id"], r["score"]) for r in rs}}
    return out


def stix_delta(a: dict[str, Any] | None, b: dict[str, Any] | None) -> tuple[float, float] | None:
    """Paired difference of the subtask-mean column; SE clustered by passage within each subtask."""
    if not a or not b:
        return None
    ids = set(a["rows"]) & set(b["rows"])
    tasks = sorted({a["rows"][i][0] for i in ids})
    if len(tasks) != 4:
        return None
    ds, ses = [], []
    for t in tasks:
        d = {i: a["rows"][i][2] - b["rows"][i][2] for i in ids if a["rows"][i][0] == t}
        n, m = len(d), sum(d.values()) / len(d)
        sums: dict[str, float] = defaultdict(float)
        for i, x in d.items():
            sums[a["rows"][i][1]] += x - m
        g = len(sums)
        var = sum(s * s for s in sums.values()) / (n * n) * (g / (g - 1) if g > 1 else 1)
        ds.append(m)
        ses.append(math.sqrt(var))
    return sum(ds) / 4, math.sqrt(sum(s * s for s in ses)) / 4  # fractions and SE, as fd() expects


def stix_table(models: list[dict[str, Any]], variant: str) -> list[str]:
    base = next((m for m in models if m["cfg"].get("arm") == "base"), None)
    ref = next((m for m in models if m["cfg"].get("dev") == HEADLINE_REF), None)
    out = [("| model | AnnoCTR (MINERVA task) | AZERG (MINERVA task) | parse fail, strict | lenient parse "
            "AnnoCTR / AZERG | their rule, 7 | their rule, 9 | vs base: AnnoCTR | AZERG | "
            "vs R2 ours: AnnoCTR | AZERG |"), "|" + " --- |" * 11]
    for m in models:
        v = m.get(variant) or {}
        s = v.get("stix")
        if not s or len(s) < 2:
            continue
        t7 = suite_mean(v.get("t1"), "theirs")
        t9 = (7 * t7 + s["annoctr_stix"]["theirs"] + s["azerg_stix"]["theirs"]) / 9 if t7 is not None else None
        pf = sum(s[b]["parse_fail"] * s[b]["items"] for b, _ in STIX) / sum(s[b]["items"] for b, _ in STIX)
        cells = []
        for other in (base, ref):
            os_ = (other.get(variant) or {}).get("stix") if other and other is not m else None
            cells += [fd(stix_delta(s.get(b), (os_ or {}).get(b))) if os_ else "" for b, _ in STIX]
        out.append(f"| {m['cfg']['name']} | {f(s['annoctr_stix']['theirs'], True)} | "
                   f"{f(s['azerg_stix']['theirs'], True)} | {f(pf, True)} | "
                   f"{f(s['annoctr_stix']['lenient'], True)} / {f(s['azerg_stix']['lenient'], True)} | "
                   f"{f(t7, True)} | {f(t9, True)} | " + " | ".join(cells) + " |")
    return out


STIX_NOTE = (
    "MINERVA's AnnoCTR and AZERG columns are four AZERG-format subtasks (QCRI/AZERG-Dataset rev "
    "7c2abf6, old/test; ner_metric_check.md): T1 entity extraction (set F1), T2 entity type, T3 "
    "related yes/no, T4 relation label (exact match); the metrics are our reading, as MINERVA does "
    "not state them. Column = mean of the four subtask means, at most 300 items per subtask "
    "(AnnoCTR 973, AZERG 893; AZERG T1 has 25 items and 25 source passages in all). Strict parse "
    "of the expected tag in the reply (a missing tag scores 0); the lenient parse also accepts "
    "\\boxed{} or bare text and is a format check only. 2 SE clustered by source passage. Their "
    "rule, 9 = the 7-column their-rule mean with these two added. Majority baselines: AnnoCTR T3 "
    "51.7, T4 58.0; AZERG T3 50.3, T4 42.5.")
def headline(models: list[dict[str, Any]], variant: str) -> list[str]:
    """Selected benchmarks: Table 1 part (9), CTIBench (5), general slice (5), with paired
    differences against base and against R2 ours."""
    base = next((m for m in models if m["cfg"].get("arm") == "base"), None)
    ref = next((m for m in models if m["cfg"].get("dev") == HEADLINE_REF), None)

    def ctib(v: dict[str, Any]) -> dict[str, Any] | None:
        s = v.get("cti")
        return {k: e for k, e in s.items() if k.startswith("ctibench_")} if s else None

    def cells(v: dict[str, Any], other: dict[str, Any] | None, me: dict[str, Any]) -> list[str]:
        if other is None or other is me:
            return ["", "", "", ""]
        ov = other.get(variant) or {}
        return [fd(suite_delta(v.get("t1"), ov.get("t1"))),
                fd(suite_delta(v.get("t1"), ov.get("t1"), "item_theirs")),
                fd(suite_delta(ctib(v), ctib(ov))),
                fd(suite_delta(v.get("general"), ov.get("general")))]

    out = [("| model | Table 1 part, 9 benchmarks, ours | their rule, 7 | CTIBench, 5 | "
            "general slice, 5 | vs base: T1 ours | T1 their rule (5 paired) | CTIBench | general | "
            "vs R2 ours: T1 ours | T1 their rule (5 paired) | CTIBench | general |"),
           "|" + " --- |" * 13]
    if variant == "conf":  # fewer benchmarks have items outside the selection set
        out[0] = out[0].replace("9 benchmarks", "8 benchmarks").replace("CTIBench, 5", "CTIBench, 3")
    for m in models:
        v = m.get(variant) or {}
        out.append(f"| {m['cfg']['name']} | {f(suite_mean(v.get('t1')), True)} | "
                   f"{f(suite_mean(v.get('t1'), 'theirs'), True)} | {f(suite_mean(ctib(v)), True)} | "
                   f"{f(suite_mean(v.get('general')), True)} | "
                   + " | ".join([*cells(v, base, m), *cells(v, ref, m)]) + " |")
    return out


def _ctib(v: dict[str, Any]) -> dict[str, Any] | None:
    s = v.get("cti")
    return {k: e for k, e in s.items() if k.startswith("ctibench_")} if s else None


def build_pairs(models: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    """Data arms under the same recipe (ours* minus DART), and each row against every row its
    "comparator" names (a dev run name or a list of them)."""
    pairs = [(f"{x['cfg']['recipe']}: {x['cfg']['dev']} minus DART ({y['cfg']['dev']})", x, y)
             for x in models for y in models
             if x["cfg"].get("recipe") and x["cfg"].get("recipe") == y["cfg"].get("recipe")
             and str(x["cfg"].get("arm")).startswith("ours") and y["cfg"].get("arm") == "dart"]

    def comps(cfg: dict[str, Any]) -> list[str]:
        c = cfg.get("comparator") or []
        return [c] if isinstance(c, str) else list(c)

    pairs += [(f"{x['cfg']['dev']} minus {y['cfg']['dev']}", x, y)
              for x in models for y in models if y["cfg"].get("dev") in comps(x["cfg"])]
    return pairs


def headline_pairs(pairs: list[tuple[str, dict[str, Any], dict[str, Any]]],
                   variants: tuple[str, ...]) -> list[str]:
    out = [("| pair | items | Table 1 part, ours | T1 their rule (5 paired) | CTIBench, 5 | "
            "general slice, 5 |"), "| --- | --- | ---: | ---: | ---: | ---: |"]
    for variant in variants:
        for label, x, y in pairs:
            if variant not in x or variant not in y:
                continue
            xv, yv = x[variant], y[variant]
            out.append(f"| {label} | {variant} | {fd(suite_delta(xv.get('t1'), yv.get('t1')))} | "
                       f"{fd(suite_delta(xv.get('t1'), yv.get('t1'), 'item_theirs'))} | "
                       f"{fd(suite_delta(_ctib(xv), _ctib(yv)))} | "
                       f"{fd(suite_delta(xv.get('general'), yv.get('general')))} |")
    return out


# Table 3 columns for the per-column paired differences: (label, suite, benchmark, key).
T3_COLS = (("CKT", "t1", "athenabench_ckt", "item_ours"),
           ("RCM exact", "t1", "athenabench_rcm", "item_theirs"),
           ("VSP (ours, per item)", "t1", "athenabench_vsp", "item_ours"),
           ("ATE parent", "t1", "athenabench_ate", "item_theirs"),
           ("RMS set F1", "t1", "athenabench_rms", "item_theirs"),
           ("TAA, their rule", "cti", "athenabench_taa", "item_theirs"),
           ("CyberMetric", "t1", "cybermetric_500", "item_ours"),
           ("APTNER (ours, per item F1)", "t1", "aptner_ner", "item_ours"),
           ("AnnoCTR (ours only, per item F1)", "t1", "annoctr_ner", "item_ours"),
           ("AZERG (ours only, per item F1)", "t1", "azerg_ner", "item_ours"))
TABLE3_PAIRED_NOTE = (
    "Each cell is the mean paired item difference (row minus reference) on the same items, with "
    "2 SE in brackets. CKT, RCM exact, ATE parent, RMS set F1, TAA and CyberMetric use MINERVA's "
    "per-item rule (equal to ours for CKT and CyberMetric). VSP and APTNER have corpus-level "
    "MINERVA metrics (1 - MAD/7.7, micro F1), which cannot be paired per item; their cells pair "
    "our per-item scores instead (VSP: 0.8 x vector metric credit + 0.2 x (1 - |base score "
    "error|/10), 0 for an unparseable vector; APTNER: per-item F1, lowercased text and type). "
    "AnnoCTR and AZERG are ours only: MINERVA scores four AZERG-format subtasks on other items "
    "(ner_metric_check.md). The level of each column under MINERVA's rule is in the tables above.")


def table3_paired(models: list[dict[str, Any]], ref: dict[str, Any], variant: str) -> list[str]:
    out = ["| model | " + " | ".join(c[0] for c in T3_COLS) + " |", "|" + " --- |" * (1 + len(T3_COLS))]
    rv = ref.get(variant) or {}
    for m in models:
        v = m.get(variant) or {}
        if m is ref or not v:
            continue
        cells = []
        for _label, suite, bench, key in T3_COLS:
            a = ((v.get(suite) or {}).get(bench) or {}).get(key)
            b = ((rv.get(suite) or {}).get(bench) or {}).get(key)
            d = paired(a, b) if a and b else None
            cells.append(fd(d[:2]) if d and d[2] else "n/a")
        out.append(f"| {m['cfg']['name']} | " + " | ".join(cells) + " |")
    return out


HEADLINE_NOTE = (
    "Selected benchmarks, thinking on, our serving (temperature 1.0, top_p 0.95, top_k 64, "
    "16,384 tokens), cap 300 per benchmark, seed 42, one sampling seed. Table 1 part: CKT, "
    "CyberMetric, RCM, VSP, ATE, RMS, APTNER, AnnoCTR, AZERG (9 of MINERVA's 12 Table 1 columns; "
    "LANCE, ElasticRule and CyberSOCEval are not available). 'Their rule' uses MINERVA's metric on "
    "7 of them (VSP 1 - MAD/7.7 over parseable replies, APTNER micro F1, RCM exact, ATE parent, RMS set "
    "F1); its paired differences cover the 5 benchmarks scored per item (CKT, CyberMetric, RCM, "
    "ATE, RMS), since VSP and APTNER are corpus-level metrics. AnnoCTR and AZERG are ours only: "
    "MINERVA scores four AZERG-format subtasks there, a different task and item set "
    "(ner_metric_check.md); published rows are averaged over the same 7. "
    "CTIBench: MCQ, RCM, VSP, ATE, TAA. "
    "General slice: IFEval, MMLU-Pro, MATH-500, BFCL, refusal (100 items each). Differences are "
    "means over benchmarks of paired item differences, in points with 2 SE in brackets. "
    "MINERVA dev is a diagnostic and sits below.")


def main_table(models: list[dict[str, Any]], variant: str) -> list[str]:
    base = next((m for m in models if m["cfg"].get("arm") == "base"), None)
    head = ("| model | Stage 3 dev, 17 tasks | vs base (2 SE) | MINERVA dev (diagnostic), theirs | ours | "
            "Table 1 part, 9 cols, ours | their rule, 7 cols | vs base (2 SE) | CTIBench+TAA | "
            "vs base (2 SE) | IFEval | MMLU-Pro | MATH-500 | BFCL | refusal | parse fail "
            "dev / t1 / cti / MINERVA no box |")
    lines = [head, "|" + " --- |" * 16]
    for m in models:
        v = m.get(variant) or {}
        bv = (base or {}).get(variant) or {}
        mv = v.get("minerva")
        gen = v.get("general") or {}
        mins = [
            f(suite_mean(v.get("dev")), True),
            fd(suite_delta(v.get("dev"), bv.get("dev"))) if m is not base else "",
            f(mv and mv["theirs"], True), f(mv and mv["ours"], True),
            f(suite_mean(v.get("t1")), True), f(suite_mean(v.get("t1"), "theirs"), True),
            fd(suite_delta(v.get("t1"), bv.get("t1"))) if m is not base else "",
            f(suite_mean(v.get("cti")), True),
            fd(suite_delta(v.get("cti"), bv.get("cti"))) if m is not base else "",
            *[f(gen[g]["ours"], True) if g in gen else "n/a" for g in GENERAL],
            " / ".join(f(rate(v.get(s), "parse_fail"), True) for s in ("dev", "t1", "cti"))
            + " / " + f(mv and mv["no_box"], True),
        ]
        lines.append(f"| {m['cfg']['name']} | " + " | ".join(mins) + " |")
    for name, cols in PUBLISHED.items():
        theirs = [c for c, b in zip(cols, T1_COLS, strict=True) if b not in OURS_ONLY]
        lines.append(f"| {name} | | | | | | {sum(theirs) / len(theirs):.1f} |" + " |" * 9)
    return lines


def model_detail(m: dict[str, Any], base: dict[str, Any] | None, variant: str) -> list[str]:
    v = m.get(variant) or {}
    bv = (base or {}).get(variant) or {}
    out = [f"# {m['cfg']['name']} ({variant})", "", f"Config: `{json.dumps(m['cfg'])}`", ""]
    for suite, title in (("t1", "MINERVA Table 1 part"), ("cti", "CTIBench and AthenaBench TAA"),
                         ("dev", "Stage 3 dev"), ("general", "General slice")):
        s = v.get(suite)
        if not s:
            continue
        out += [f"## {title}", "",
                ("| benchmark | items | ours | their rule | vs base, ours (2 SE) | parse fail | "
                 "truncated | note |"), "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for b, e in s.items():
            d = None
            if bv.get(suite) and b in bv[suite] and m is not base:
                dd, se, n = paired(e["item_ours"], bv[suite][b]["item_ours"])
                d = (dd, se) if n else None
            out.append(f"| {T1_LABEL.get(b, b)} | {e['items']} | {f(e['ours'], True)} | "
                       f"{f(e.get('theirs'), True)} | {fd(d) if d else ''} | "
                       f"{f(e['parse_fail'], True)} | {f(e['trunc'], True)} | "
                       f"{e.get('theirs_note', '')} |")
        out.append("")
    mv = v.get("minerva")
    if mv:
        bm = bv.get("minerva")
        d = paired(mv["item_theirs"], bm["item_theirs"]) if bm and m is not base else None
        out += ["## MINERVA dev", "",
                f"Their reward (item mean) {f(mv['theirs'], True)}; ours {f(mv['ours'], True)}; "
                f"no box {f(mv['no_box'], True)}%, empty answer {f(mv['empty'], True)}%, "
                f"truncated {f(mv['trunc'], True)}%"
                + (f"; vs base (theirs) {fd(d[:2])}" if d and d[2] else ""), "",
                "| task | items | theirs | no box |", "| --- | ---: | ---: | ---: |",
                *[f"| {t} | {e['items']} | {f(e['theirs'], True)} | {e['no_box']} |"
                  for t, e in mv["tasks"].items()], ""]
    return out


def table3(models: list[dict[str, Any]], variant: str) -> list[str]:
    """MINERVA-metric columns for the report (Table 3), plus our scores and format rates."""
    def ent(v: dict[str, Any], suite: str, bench: str) -> dict[str, Any]:
        return ((v.get(suite) or {}).get(bench)) or {}

    head = ("| model | CKT acc | RCM exact | VSP 1-MAD/7.7, parseable (n) | VSP, invalid = 0 | "
            "ATE parent acc | RMS set F1 | TAA, their rule | TAA, ours | MINERVA dev (theirs) | "
            "CTIBench mean (ours) | parse fail t1 / cti | truncated t1 / cti |")
    lines = [head, "|" + " --- |" * 13]
    for m in models:
        v = m.get(variant) or {}
        vsp = ent(v, "t1", "athenabench_vsp")
        taa = ent(v, "cti", "athenabench_taa")
        cti = {k: e for k, e in (v.get("cti") or {}).items() if k.startswith("ctibench_")}
        mv = v.get("minerva")
        cols = [
            f(ent(v, "t1", "athenabench_ckt").get("ours"), True),
            f(ent(v, "t1", "athenabench_rcm").get("theirs"), True),
            (f"{f(vsp.get('theirs'), True)} ({vsp.get('vsp_parseable')}/{vsp.get('vsp_rows')})"
             if vsp else "n/a"),
            f(vsp.get("theirs_invalid0"), True),
            f(ent(v, "t1", "athenabench_ate").get("theirs"), True),
            f(ent(v, "t1", "athenabench_rms").get("theirs"), True),
            f(taa.get("theirs"), True), f(taa.get("ours"), True),
            f(mv and mv["theirs"], True),
            f(suite_mean(cti), True),
            f"{f(rate(v.get('t1'), 'parse_fail'), True)} / {f(rate(v.get('cti'), 'parse_fail'), True)}",
            f"{f(rate(v.get('t1'), 'trunc'), True)} / {f(rate(v.get('cti'), 'trunc'), True)}",
        ]
        lines.append(f"| {m['cfg']['name']} | " + " | ".join(cols) + " |")
    items = {}
    for m in models:
        v = m.get(variant) or {}
        for s in ("t1", "cti"):
            for b, e in (v.get(s) or {}).items():
                items.setdefault(b, e["items"])
        if v.get("minerva"):
            items.setdefault("minerva_dev", v["minerva"]["items"])
    lines += ["", "Items per benchmark (cap 300, seed 42, one sampling seed): "
              + ", ".join(f"{T1_LABEL.get(b, b)} {n}" for b, n in sorted(items.items())) + ".",
              ("Scores in percent. CKT accuracy and RCM exact CWE match their rules; ATE is "
               "parent level on both sides; RMS is set F1; VSP uses base scores only "
               "(parseable: an unparseable vector is left out, as athena_eval does; invalid = "
               "0: it counts as the full 7.7 gap). TAA, their rule: their verifier as our "
               "scorer reimplements it (docs/03_rewards.md: any alias in a comma list scores "
               "1); ours: ranked list of at most 3, 1.0 / 0.3 / 0.1. MINERVA dev: their "
               "reward code, item mean.")]
    return lines


NOTES = """Notes

- Protocol: our serving for every model (vLLM, thinking on, temperature 1.0, top_p 0.95,
  top_k 64, 16,384 new tokens). MINERVA's published numbers use greedy decoding, at most
  2,048 new tokens and full test sets, so their rows are a reference, not a paired comparison.
- Table 1 part: 9 of their 12 columns. LANCE and ElasticRule are not available to us;
  CyberSOCEval is not processed (the raw file has the 588 questions but only URLs of the 45
  source reports, which the protocol gives to the model). The 9-column mean of their rows
  is computed here from their per-column numbers; their own 12-column averages are 48.6
  (Llama-3.1-8B), 53.7 (DART-CTI), 60.2 (MinervaRL).
- Caps: Table 1 part and CTIBench at 300 items per benchmark (AZERG 108, CTIBench ATE 60,
  CTIBench TAA 50, AthenaBench TAA 100), seed 42, nested inside the Stage 2 cap500 slice;
  one seed. MINERVA dev all 1,200 items, one seed. Stage 3 dev 300 per task, 3 seeds.
- Format: Table 1 part, CTIBench and Stage 3 dev use our prompts and JSON replies, so they
  are not format-neutral for a DART-trained model; MINERVA dev uses their prompts and
  \\boxed{} answers, which is DART's own format. Compare parse failures before reading a gap.
- Their rule: RCM exact CWE, RMS set F1, VSP 1 - MAD/7.7 over parseable replies only (an
  unparseable reply does not lower it; ours scores it 0), APTNER micro F1; AnnoCTR and AZERG have
  no their-rule value (MINERVA scores other subtasks, ner_metric_check.md). CVSS credit under
  their rule depends only on the base score. AthenaBench ATE asks for the main technique, so
  both rules are parent level. MINERVA dev threat-actor names use their
  threat_actor_lookup.json; their reward needs PyPI cvss 3.6 (LGPLv3+), unpacked outside our
  repo; their code reproduces all 1,200 stored rewards in minerva_dev_v2 (dev split).
- DART reasoning is much shorter than ours: median 1,046 characters (204 tokens) against
  3,210 characters (888 tokens) for v1-tok25, over the full files (worker T). Trained tokens
  (reasoning plus reply): DART 14.66M (62,800 rows), v1-tok25 11.13M, v1-large-tok25 22.21M.
  Differences between the data arms may partly reflect reasoning length.
- vs base: paired by item, mean over benchmarks of the per-benchmark deltas, 2 SE in
  brackets (SE = sqrt(sum SE^2) / k). Points are percentage points.
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, default=OUT / "models.json")
    ap.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    ap.add_argument("--overlap", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--seed", type=int, default=42, help="unused; no sampling")
    ap.add_argument("--freeze-minerva-clean", action="store_true",
                    help=f"write the current MINERVA dev clean set to <overlap>/{CLEAN_SET} (once)")
    ap.add_argument("--freeze-clean-v2-minus", type=Path, nargs="*", default=None,
                    help=f"write <overlap>/{CLEAN_SET_V2} = {CLEAN_SET} minus these lists (once)")
    ap.add_argument("--freeze-clean-minus", nargs="+", default=None, metavar=("NAME", "LIST"),
                    help=f"write <overlap>/NAME = {CLEAN_SET} minus the LIST files (once)")
    a = ap.parse_args(argv)
    cfgs = json.loads(a.models.read_text())
    overlap = load_overlap(a.overlap) if a.overlap else {}
    if a.freeze_minerva_clean:
        if not a.overlap:
            raise SystemExit("--freeze-minerva-clean needs --overlap")
        freeze_minerva_clean(a.overlap, overlap["minerva"])
    if a.freeze_clean_v2_minus:
        freeze_clean_v2(a.overlap, a.freeze_clean_v2_minus)
    if a.freeze_clean_minus:
        freeze_clean_v2(a.overlap, [Path(p) for p in a.freeze_clean_minus[1:]], a.freeze_clean_minus[0])
    models = [load_model(c, a.eval_root, overlap) for c in cfgs]
    base = next((m for m in models if m["cfg"].get("arm") == "base"), None)
    pairs = build_pairs(models)
    a.out.mkdir(parents=True, exist_ok=True)
    md = ["# Stage 5 comparison", "",
          f"Generated by scripts/stage5_compare_table.py (git {H.__name__ and _git()}).", "",
          "## Headline: selected benchmarks (all items)", "", HEADLINE_NOTE, "",
          *headline(models, "full"), ""]
    if overlap:
        md += ["## Headline: selected benchmarks, overlap removed (DART and ours)", "",
               *headline(models, "clean"), ""]
    if any((m.get("full") or {}).get("stix") for m in models):
        md += ["## AnnoCTR and AZERG as MINERVA scores them, and the their-rule mean over 9", "", STIX_NOTE, "",
               "All items:", "", *stix_table(models, "full"), ""]
        if overlap:
            md += ["Overlap removed (DART and ours):", "", *stix_table(models, "clean"), ""]
    conf = [m for m in models if m.get("conf")]
    if conf:
        md += ["## Confirmation sample (the report headline)", "", CONF_NOTE, "", *headline(conf, "conf"), ""]
        dart = next((m for m in conf if m["cfg"].get("dev") == "r2_dart_full"), None)
        vs_dart = [(f"{m['cfg']['dev']} minus r2_dart_full", m, dart) for m in conf
                   if dart is not None and m is not dart and str(m["cfg"].get("arm")).startswith("ours")]
        if vs_dart:
            md += [("Each row of ours minus R2 DART on the confirmation sample (points, 2 SE; CTIBench "
                    "covers 3 tasks here):"), "", *headline_pairs(vs_dart, ("conf",)), ""]
    md += ["## Headline pairs: data arms under the same recipe, and each row against its comparator",
           "", ("Same columns as the headline; points, 2 SE in brackets. Items 'conf' is the "
                "confirmation sample, for pairs where both rows have run it; there the CTIBench "
                "column covers 3 tasks (MCQ, RCM, VSP)."), "",
           *headline_pairs(pairs, ("full", "clean", "conf") if overlap else ("full", "conf")), ""]
    if a.overlap:
        md += minerva_diagnostic(models, a.eval_root, a.overlap, pairs)
    md += ["## All suites (all items; MINERVA dev columns are diagnostic)", "",
           *main_table(models, "full"), ""]
    if overlap:
        md += ["## All suites, overlap removed (DART and ours)", "",
               ("Overlap lists, DART's and ours (ids over the full files, before our caps; MINERVA "
                "dev uses the frozen clean_set_v1): "
                + ", ".join(f"{k} {len(v)}" for k, v in overlap.items())
                + ". Item counts after removal are in the detail files."),
               "", *main_table(models, "clean"), ""]
    t3 = ["# Table 3 columns: MINERVA metrics and ours", "", "## All items", "",
          *table3(models, "full"), ""]
    if overlap:
        t3 += ["## Overlap removed (DART and ours)", "", *table3(models, "clean"), ""]
    ref = next((m for m in models if m["cfg"].get("dev") == HEADLINE_REF), None)
    t3 += ["## Paired differences per column (points, 2 SE)", "", TABLE3_PAIRED_NOTE, ""]
    for variant in ("full", "clean") if overlap else ("full",):
        for other, label in ((base, "base"), (ref, "R2 ours (r2_v1tok25_full)")):
            if other:
                t3 += [f"### Against {label}, {'all items' if variant == 'full' else 'overlap removed (DART and ours)'}",
                       "", *table3_paired(models, other, variant), ""]
    (a.out / "table3.md").write_text("\n".join(t3) + "\n")
    md += [("Report Table 3 columns (MINERVA metrics, full and overlap-removed): "
            "[table3.md](table3.md)"), "",
           ("Parsed-only scores, truncation, reasoning length (characters and Gemma tokens) and "
            "the MINERVA CWE-mention penalty per model: [format_and_length.md](format_and_length.md) "
            "(scripts/stage5_format_and_length.py)."), "",
           ("Mitigation tasks (t14, AthenaBench RMS, MINERVA dev mitigations) with thinking on and "
            "off: [mitigation_modes.md](mitigation_modes.md) (scripts/stage5_mitigation_modes.py)."),
           "", "## Per-model detail", ""]
    for m in models:
        slug = "".join(c if c.isalnum() else "_" for c in m["cfg"]["name"]).strip("_")
        for variant in ("full", "clean"):
            if variant in m:
                path = a.out / f"detail_{slug}_{variant}.md"
                path.write_text("\n".join(model_detail(m, base, variant)) + "\n")
                md.append(f"- [{m['cfg']['name']} ({variant})]({path.name})")
    if pairs:
        md += ["", "## Paired comparisons between trained rows (points, 2 SE)", "",
               "Data arms under the same recipe, and each row against its named comparator.", "",
               ("| pair | items | Stage 3 dev | Table 1 part, ours | Table 1 part, their rule | "
                "CTIBench+TAA | MINERVA dev (theirs) |"),
               "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for variant in ("full", "clean"):
            for label, x, y in pairs:
                if variant not in x or variant not in y:
                    continue
                xv, yv = x[variant], y[variant]
                mx, my = xv.get("minerva"), yv.get("minerva")
                dm = paired(mx["item_theirs"], my["item_theirs"]) if mx and my else None
                md.append(
                    f"| {label} | {variant} | "
                    f"{fd(suite_delta(xv.get('dev'), yv.get('dev')))} | "
                    f"{fd(suite_delta(xv.get('t1'), yv.get('t1')))} | "
                    f"{fd(suite_delta(xv.get('t1'), yv.get('t1'), 'item_theirs'))} | "
                    f"{fd(suite_delta(xv.get('cti'), yv.get('cti')))} | "
                    f"{fd(dm[:2]) if dm and dm[2] else 'n/a'} |")
    md += ["", NOTES]
    (a.out / "table.md").write_text("\n".join(md))
    print("\n".join(md))


# Worker T's main overlap lists (full files, one id per line) feeding each suite, plus, for t1 and
# cti, every one of our lists ours/<file>__<benchmark>.txt (SFT files, label file, mid-training
# corpus, R6 label rows): DART and ours, one shared item set for every model. The .any13gram and
# .label_only lists are not used.
OVERLAP_FILES = {
    "dev": ("stage3_dev.txt",),
    "t1": ("athenabench.txt", "bench_cybermetric_500.txt", "bench_aptner_ner.txt",
           "bench_annoctr_ner.txt", "bench_azerg_ner.txt"),
    "cti": ("ctibench.txt", "athenabench.txt"),
    # Union of DART's list and every one of our data files' main lists (ours/*__minerva_dev.txt,
    # v1 and v2): one shared item set for every model. Added by load_overlap from the folder.
    "minerva": ("minerva_dev.txt",),
}


OURS_BENCHES = {"t1": T1_COLS, "cti": ("ctibench_mcq", "ctibench_rcm", "ctibench_vsp", "ctibench_ate",
                                     "ctibench_taa", "athenabench_taa")}


def load_overlap(folder: Path) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for suite, names in OVERLAP_FILES.items():
        if suite == "minerva":
            names = (*names, *sorted(f"ours/{p.name}" for p in (folder / "ours").glob("*__minerva_dev.txt")
                                     if not p.name.endswith((".any13gram.txt", ".label_only.txt"))))
            print(f"MINERVA dev overlap lists: {', '.join(names)}", file=sys.stderr)
        if suite in OURS_BENCHES:
            names = (*names, *sorted(f"ours/{p.name}" for b in OURS_BENCHES[suite]
                                     for p in (folder / "ours").glob(f"*__{b}.txt")))
            print(f"{suite} overlap lists: {', '.join(names)}", file=sys.stderr)
        if suite == "dev" and (folder / DEV_EXCLUDE_V2).exists():
            names = (DEV_EXCLUDE_V2,)  # frozen v2: stage3_dev.txt plus the label file's t14 items
            print(f"Stage 3 dev exclusion: {DEV_EXCLUDE_V2}", file=sys.stderr)
        ids: set[str] = set()
        for name in names:
            p = folder / name
            if not p.exists():
                raise SystemExit(f"overlap list {p} missing")
            ids |= read_set(p)
        if suite == "minerva":  # worker T writes minerva_dev_<index>; ours pad to 4 digits
            ids = {f"minerva_dev_{int(i.rsplit('_', 1)[1]):04d}" for i in ids}
            unmatched = ids - minerva_ids()
            if unmatched:
                raise SystemExit(f"MINERVA dev overlap ids matching no item: {sorted(unmatched)[:5]}")
            print(f"MINERVA dev overlap ids: {len(ids)}, unmatched 0", file=sys.stderr)
        out[suite] = ids
    stix = folder / "stix/stix_items.txt"  # passage-level overlap mapped to items (DART and ours)
    if stix.exists():
        out["stix"] = read_set(stix)
        print(f"stix overlap items: {len(out['stix'])}", file=sys.stderr)
    frozen = folder / CLEAN_SET
    if frozen.exists():  # the frozen clean set wins over the lists
        keep = {ln.strip() for ln in frozen.read_text().splitlines()
                if ln.strip() and not ln.startswith("#")}
        out["minerva"] = minerva_ids() - keep
        print(f"MINERVA dev clean set frozen: {frozen} ({len(keep)} items)", file=sys.stderr)
    return out


# Frozen MINERVA dev clean set (item ids kept), written once with --freeze-minerva-clean.
CLEAN_SET = "clean_set_v1.txt"
CLEAN_SET_V2 = "clean_set_v2.txt"
CLEAN_SET_V3 = "clean_set_v3.txt"  # v1 minus the mid-training corpus and R6 label rows lists
# Stage 3 dev items removed for the clean column, v2: worker T's stage3_dev.txt (kept as is)
# plus ours/label_arm_t14_precut__stage3_dev_t14.txt. Used instead of stage3_dev.txt when present.
DEV_EXCLUDE_V2 = "stage3_dev_exclude_v2.txt"


def read_set(path: Path) -> set[str]:
    return {ln.strip() for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")}


def freeze_clean_v2(folder: Path, minus: list[Path], name: str = CLEAN_SET_V2) -> None:
    """Write <folder>/<name> = clean_set_v1 minus the given lists (v2, v3: diagnostics)."""
    path, v1 = folder / name, folder / CLEAN_SET
    if path.exists():
        raise SystemExit(f"{path} exists; it is frozen")
    drop: set[str] = set()
    for p in minus:
        drop |= {f"minerva_dev_{int(i.rsplit('_', 1)[1]):04d}" for i in read_set(p)}
    unmatched = drop - minerva_ids()
    if unmatched or not read_set(v1) <= minerva_ids():
        raise SystemExit(f"ids matching no MINERVA dev item: {sorted(unmatched)[:5]}")
    keep = sorted(read_set(v1) - drop)
    head = [f"# MINERVA dev clean set {name.removesuffix('.txt').rsplit('_', 1)[1]}: {len(keep)} of 1,200 items kept (item ids, one per line).",
            (f"# {CLEAN_SET} minus: {', '.join(str(p.relative_to(folder)) for p in minus)} "
             f"({len(drop)} ids, {len(read_set(v1) & drop)} of them in v1)."),
            (f"# Frozen {datetime.now(UTC).isoformat(timespec='seconds')} by "
             f"scripts/stage5_compare_table.py --freeze-clean-minus {name}.")]
    path.write_text("\n".join([*head, *keep]) + "\n")
    print(f"froze {path}: {len(keep)} items", file=sys.stderr)


def minerva_diagnostic(models: list[dict[str, Any]], root: Path, folder: Path,
                       pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] | None = None) -> list[str]:
    """MINERVA dev (diagnostic): all items and each frozen clean set, paired against base; the
    per-task item counts of each set; and the between-row pairs on every set."""
    sets = [("all items", None)] + [(name, read_set(folder / name)) for name in (CLEAN_SET, CLEAN_SET_V2, CLEAN_SET_V3)
                                    if (folder / name).exists()]
    allids = minerva_ids()
    res: dict[str, dict[str, Any]] = {}
    for m in models:
        if not m.get("full") or not m["cfg"].get("ext"):
            continue
        res[m["cfg"]["dev"]] = {name: minerva_suite(root / m["cfg"]["ext"], allids - keep if keep else set())
                                for name, keep in sets}
    base = next((m for m in models if m["cfg"].get("arm") == "base"), None)
    bkey = base["cfg"]["dev"] if base else None
    head = "| model | " + " | ".join(f"{n} ({len(k) if k else 1200}) | vs base (2 SE)" for n, k in sets) + " |"
    out = ["## MINERVA dev (diagnostic)", "",
           ("Their reward code, item mean, thinking on. Sets: all 1,200 items, and the frozen "
            "overlap-removed sets in overlap/ (v1: DART plus our v1 and v2 data files; v2: v1 minus "
            "the R4 label file's list; v3: v1 minus the mid-training corpus and R6 label rows lists). "
            "Rows sent before v2 existed were quoted on v1."), "",
           head, "|" + " --- |" * (1 + 2 * len(sets))]
    for m in models:
        r = res.get(m["cfg"].get("dev"))
        if not r:
            continue
        cells = []
        for name, _ in sets:
            s = r[name]
            b = res.get(bkey, {}).get(name) if bkey else None
            d = paired(s["item_theirs"], b["item_theirs"]) if s and b and m is not base else None
            cells += [f(s and s["theirs"], True), fd(d[:2]) if d and d[2] else ""]
        out.append(f"| {m['cfg']['name']} | " + " | ".join(cells) + " |")
    with Path(H.MINERVA_ITEMS).open(encoding="utf-8") as fh:
        task_of = {(r := json.loads(ln))["id"]: r["task"] for ln in fh if ln.strip()}
    tasks = sorted(set(task_of.values()))
    out += ["", "Items per task in each set:", "",
            "| task | " + " | ".join(n for n, _ in sets) + " |", "| --- |" + " ---: |" * len(sets)]
    for t in [*tasks, None]:
        cells = [str(sum(1 for i, tt in task_of.items() if (t is None or tt == t) and (k is None or i in k)))
                 for _, k in sets]
        out.append(f"| {t or 'all tasks'} | " + " | ".join(cells) + " |")
    if pairs:
        out += ["", "Between-row pairs on each set (their reward, points, 2 SE):", "",
                "| pair | " + " | ".join(n for n, _ in sets) + " |", "| --- |" + " ---: |" * len(sets)]
        for label, x, y in pairs:
            rx, ry = res.get(x["cfg"].get("dev")), res.get(y["cfg"].get("dev"))
            if not rx or not ry:
                continue
            cells = []
            for name, _ in sets:
                d = (paired(rx[name]["item_theirs"], ry[name]["item_theirs"])
                     if rx[name] and ry[name] else None)
                cells.append(fd(d[:2]) if d and d[2] else "n/a")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
    return [*out, ""]


def minerva_ids() -> set[str]:
    with Path(H.MINERVA_ITEMS).open(encoding="utf-8") as fh:
        return {json.loads(ln)["id"] for ln in fh if ln.strip()}


def freeze_minerva_clean(folder: Path, removed: set[str]) -> None:
    path = folder / CLEAN_SET
    if path.exists():
        raise SystemExit(f"{path} exists; the clean set is frozen (a new set needs a new name)")
    keep = sorted(minerva_ids() - removed)
    lists = ", ".join(["minerva_dev.txt", *sorted(
        f"ours/{p.name}" for p in (folder / "ours").glob("*__minerva_dev.txt"))])
    head = [f"# MINERVA dev clean set v1: {len(keep)} of 1,200 items kept (item ids, one per line).",
            f"# Removed the union of: {lists} ({len(removed)} ids).",
            (f"# Frozen {datetime.now(UTC).isoformat(timespec='seconds')} by "
             "scripts/stage5_compare_table.py --freeze-minerva-clean.")]
    path.write_text("\n".join([*head, *keep]) + "\n")
    print(f"froze {path}: {len(keep)} items", file=sys.stderr)


def _git() -> str:
    sys.path.insert(0, str(REPO / "src"))
    from cybercti.provenance import git_info

    c, d = git_info()
    return f"{c[:7]}{'+dirty' if d else ''}"


if __name__ == "__main__":
    main()
