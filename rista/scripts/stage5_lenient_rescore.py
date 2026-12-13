"""Lenient re-scoring of saved replies (stage 5 open-model comparison). No model calls.

For every reply the strict scorer could not parse, one fixed fallback is applied to all models
(no per-model tweaks) and the reply is scored again with the same scorer:
  1. the last JSON object found in the reply text (after the reasoning is removed; // and /* */ comments outside strings are stripped if needed);
  2. else, MATH-500: the last \\boxed{...}, else the line after 'final answer' / 'answer:';
  3. else, option-letter tasks (reply key `choice`): the last standalone option letter A to J.
Replies the strict scorer parsed keep their strict score. Output: one JSON per run with, per
benchmark, strict and lenient means (item level), parse-failure rates, and the counts rescued.

Second fallback level (flag --reasoning, off by default; with it off the output is exactly as
before). A reply that is empty, or that the first level could not turn into a scorable answer, is
tried once more on the row's separate "reasoning" text (mid-training checkpoints often write the
final answer inside the reasoning and return an empty reply). The same kinds of rule apply, but
stricter because reasoning mentions many candidates, and the LAST match counts (the final answer):
  1. the last JSON object that has the task's reply key (so a prompt echo or a stray dict is skipped);
  2. else, MATH-500: the last \\boxed{...}, else the last 'final answer' / 'answer:' line;
  3. else, option-letter tasks: the last explicit statement 'answer is X', 'Answer: X', 'correct
     choice is X' and the like. A bare letter in the text is never taken.
Tasks whose reply is free text (IFEval, refusal) have no reasoning fallback. Level 2 only ever
adds to level 1: the lenient (reply + reasoning) score equals the lenient (reply) score except on
rows rescued at level 2. The extra JSON fields per benchmark are `lenient_reasoning`,
`parse_fail_lenient_reasoning`, `rescued_reasoning` (rows rescued at level 2 only) and
`item_lenient_reasoning`.

Several seeds per run: a run is DIR or DIR1+DIR2 (like scripts/stage5_final_full.py); every
`<part>/predictions_seed*.jsonl` of every folder is read as one seed, a seed seen twice is an
error, and item scores are averaged over the seeds before the means. Use --run NAME=SPEC
(repeatable) with --part (default final) instead of --models and --runs, and --table-md to write
the markdown table (general mean, CTI-15 equal-weight mean, MMLU-Pro and MATH-500 rows).

Reply keys: the key of each benchmark (`choice`, `answer`, ...) comes from tasks.yaml. The original
script read only its `tasks:` section, so the boxed and option-letter fallbacks never ran for the
external benchmarks in `benchmarks:` (MMLU-Pro, MATH-500, CTIBench MCQ, ...); only the JSON-object
fallback did. --run mode always reads both sections. The models/runs mode keeps the old behaviour
unless --benchmark-keys is given, so earlier lenient outputs can be reproduced.

Usage (CPU node):
  python scripts/stage5_lenient_rescore.py --run "v5=DIR_s42+DIR_s4344" --reasoning \\
      --tasks configs/tasks.yaml --catalog-dir data/raw/catalogs --out outdir --table-md table.md
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from cybercti.catalogs import CatalogBundle
from cybercti.schema import Item
from cybercti.scoring import score
from cybercti.scoring.parsing import strip_reasoning

DEC = json.JSONDecoder()
BOXED = re.compile(r"\\boxed\s*\{")
FINAL = re.compile(r"(?:final answer|answer)\s*(?:is|:)\s*(.+)", re.I)
LETTER = re.compile(r"(?<![A-Za-z0-9])([A-J])(?![A-Za-z0-9])")
# Explicit option statement for the reasoning level: a lead-in (any case), then an upper-case
# letter that ends a clause ("answer is B.", "Answer: **B**", "answer is C) text"), so that
# "the answer is I think" or "answer is A bit" do not count.
EXPLICIT_LETTER = re.compile(
    r"(?i:final answer|correct answer|correct option|correct choice|answer|choice|option)"
    r"\s*(?i:is|:|=)\s*[\*\(\"'`\s]*([A-J])"
    r"(?=\)|[\*\"'`\]\)]*(?:[.,;:!\n]|\s*\(|$))",
    re.M,
)
SKIP_REASONING_KEYS = ("instruction_id_list", "should_refuse")  # free-text replies


def strip_comments(text: str) -> str:
    """Remove // line and /* */ block comments that lie outside JSON strings."""
    out, i, n, in_str = [], 0, len(text), False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 1
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j - 1
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            i = n if j < 0 else j + 1
        else:
            out.append(c)
        i += 1
    return "".join(out)


def last_json_object(text: str, key: str | None = None) -> dict | None:
    """Last top-level JSON object in text; with key, the last one that has that key."""
    last, i = None, 0
    while True:
        j = text.find("{", i)
        if j < 0:
            return last
        try:
            obj, end = DEC.raw_decode(text, j)
        except json.JSONDecodeError:
            i = j + 1
            continue
        if isinstance(obj, dict) and (key is None or key in obj):
            last = obj
        i = end


def boxed_last(text: str) -> str | None:
    best = None
    for m in BOXED.finditer(text):
        depth, k = 1, m.end()
        while k < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            k += 1
        if depth == 0:
            best = text[m.end():k - 1].strip()
    return best


def lenient_completion(task_key: str, text: str) -> str | None:
    obj = last_json_object(text) or last_json_object(strip_comments(text))
    if obj is not None:
        return json.dumps(obj)
    if task_key == "answer":
        b = boxed_last(text)
        if b is None:
            ms = FINAL.findall(text)
            b = ms[-1].strip().strip("*$ .") if ms else None
        return json.dumps({"answer": b}) if b else None
    if task_key == "choice":
        ls = LETTER.findall(text)
        return json.dumps({"choice": ls[-1]}) if ls else None
    return None


def reasoning_completion(task_key: str, text: str) -> str | None:
    """Second-level extraction from the reasoning text; the last match counts (see module docstring)."""
    if not task_key or task_key in SKIP_REASONING_KEYS or not text.strip():
        return None
    obj = last_json_object(text, task_key) or last_json_object(strip_comments(text), task_key)
    if obj is not None:
        return json.dumps(obj)
    if task_key == "answer":
        b = boxed_last(text)
        if b is None:
            ms = FINAL.findall(text)
            b = ms[-1].strip().strip("*$ .") if ms else None
        return json.dumps({"answer": b}) if b else None
    if task_key == "choice":
        ls = EXPLICIT_LETTER.findall(text)
        return json.dumps({"choice": ls[-1]}) if ls else None
    return None


def reply_keys(spec: dict | list, benchmarks: bool = True) -> dict[str, str]:
    """Reply key per task id from the parsed tasks.yaml. The external benchmarks (MMLU-Pro, MATH-500,
    CTIBench, ...) sit in the `benchmarks:` section; the original script read only `tasks:`, so its
    boxed and option-letter fallbacks never ran for them. benchmarks=False keeps that old behaviour."""
    sections = [spec] if isinstance(spec, list) else [spec.get("tasks", [])] + ([spec.get("benchmarks", [])] if benchmarks else [])
    return {t["id"]: t.get("reply_key", "") for sec in sections for t in sec}


def item_map(items_root: Path) -> dict[str, dict]:
    out = {}
    for f in items_root.glob("*/subset/*.jsonl"):
        for ln in f.open(encoding="utf-8"):
            if ln.strip():
                d = json.loads(ln)
                out[str(d["id"])] = d
    return out


def _try_score(item: dict | None, alt: str | None, cat: CatalogBundle):
    """Score the extracted reply; the result when it parses, else None."""
    if alt is None or item is None:
        return None
    try:
        res = score(Item.model_validate(item), alt, catalogs=cat, reasoning_separated=True, truncated=False)
    except Exception:  # noqa: BLE001 - a failed rescore keeps the strict score
        return None
    return None if res.parse_failed else res


def rescore_part(pred_file: Path | list[Path], items: dict, cat: CatalogBundle, keys: dict[str, str],
                 reasoning: bool = False) -> dict:
    """Strict and lenient means per benchmark from one or several prediction files (one per seed).

    Item scores are averaged over the files first. With reasoning=True the extra level-2 fields are
    added; otherwise the result has exactly the fields of the original script."""
    files = [pred_file] if isinstance(pred_file, Path) else list(pred_file)
    by: dict[str, dict] = defaultdict(lambda: {"strict": defaultdict(list), "lenient": defaultdict(list),
                                               "lenient_r": defaultdict(list), "n": 0, "pf": 0, "pf_len": 0,
                                               "pf_len_r": 0, "rescued": 0, "rescued_r": 0})
    for pf in files:
        for ln in pf.open(encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            e = by[r["task"]]
            e["n"] += 1
            s = float(r["score"])
            lenient = lenient_r = s
            if r.get("parse_failed"):
                e["pf"] += 1
                comp = r.get("completion") or ""
                text = comp.strip() if r.get("reasoning") is not None else strip_reasoning(comp)
                key = keys.get(r["task"], "")
                item = items.get(str(r["id"]))
                res = _try_score(item, lenient_completion(key, text), cat)
                still = still_r = True
                if res is not None:
                    lenient = lenient_r = res.score
                    still = still_r = False
                    e["rescued"] += 1
                elif reasoning and r.get("reasoning"):
                    res2 = _try_score(item, reasoning_completion(key, str(r["reasoning"])), cat)
                    if res2 is not None:
                        lenient_r = res2.score
                        still_r = False
                        e["rescued_r"] += 1
                e["pf_len"] += 1 if still else 0
                e["pf_len_r"] += 1 if still_r else 0
            e["strict"][str(r["id"])].append(s)
            e["lenient"][str(r["id"])].append(lenient)
            e["lenient_r"][str(r["id"])].append(lenient_r)
    out = {}
    for task, e in by.items():
        mean = {k: {i: sum(v) / len(v) for i, v in e[k].items()} for k in ("strict", "lenient", "lenient_r")}
        k = len(mean["strict"])
        out[task] = {"items": k, "rows": e["n"], "strict": sum(mean["strict"].values()) / k,
                     "lenient": sum(mean["lenient"].values()) / k, "parse_fail": e["pf"] / e["n"],
                     "parse_fail_lenient": e["pf_len"] / e["n"], "rescued": e["rescued"],
                     "item_strict": mean["strict"], "item_lenient": mean["lenient"]}
        if reasoning:
            out[task].update({"lenient_reasoning": sum(mean["lenient_r"].values()) / k,
                              "parse_fail_lenient_reasoning": e["pf_len_r"] / e["n"],
                              "rescued_reasoning": e["rescued_r"], "item_lenient_reasoning": mean["lenient_r"]})
    return out


# ---------------------------------------------------------------------------- seeds and runs

SEED_FILE = re.compile(r"predictions_seed(\d+)\.jsonl$")
# Same benchmark lists as scripts/stage5_final_full.py (checked by a test).
GENERAL = ("ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set")
CTI15 = ("athenabench_ckt", "athenabench_rcm", "athenabench_vsp", "athenabench_ate", "athenabench_rms",
         "athenabench_taa", "cybermetric_500", "aptner_ner", "annoctr_ner", "azerg_ner", "ctibench_mcq",
         "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa")


def seed_files(spec: str, part: str) -> list[Path]:
    """Every <part>/predictions_seed*.jsonl of every folder of spec (DIR or DIR1+DIR2), one per seed."""
    found: dict[int, Path] = {}
    for d in (Path(x) for x in spec.split("+") if x):
        fs = sorted((d / part).glob("predictions_seed*.jsonl"))
        if not fs:
            raise SystemExit(f"error: no {part}/predictions_seed*.jsonl in {d}")
        for f in fs:
            m = SEED_FILE.search(f.name)
            seed = int(m.group(1)) if m else -1
            if seed in found:
                raise SystemExit(f"error: seed {seed} appears twice ({found[seed]} and {f})")
            found[seed] = f
    return [found[s] for s in sorted(found)]


def spec_items(spec: str, fallback: Path | None) -> dict[str, dict]:
    items: dict[str, dict] = {}
    for d in (Path(x) for x in spec.split("+") if x):
        if (d / "inputs").exists():
            items = {**item_map(d / "inputs"), **items}
    if not items and fallback is not None:
        items = item_map(fallback)
    return items


def group_mean(res: dict, benchmarks: tuple[str, ...], field: str) -> float | None:
    vals = [res[b][field] for b in benchmarks if b in res]
    return sum(vals) / len(vals) if len(vals) == len(benchmarks) else None


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.1f}"


def table_md(runs: dict[str, dict], reasoning: bool) -> str:
    """Markdown tables from {model name: {benchmark: rescore_part result}}."""
    lv = [("strict", "strict"), ("lenient", "lenient reply")]
    if reasoning:
        lv.append(("lenient_reasoning", "lenient reply + reasoning"))
    md = ["# Lenient re-scoring of saved replies", "",
          "Means over items (item scores averaged over the seeds of a run), x100. Strict is the headline "
          "score. Lenient (reply) applies one fixed fallback to replies the strict scorer could not parse "
          "(last JSON object, MATH-500 last boxed or final answer line, last option letter). "
          + ("Lenient (reply + reasoning) additionally reads the reasoning text of a reply still unparsed, "
             "taking the last JSON object with the task's key, the last boxed or final answer line, or an "
             "explicit 'answer is X' statement for option letters; free-text tasks (IFEval, refusal) get no "
             "reasoning fallback. " if reasoning else "")
          + "No per-model rules. Lenient scores are a diagnostic of output format, not a replacement for strict.",
          "", "## Headline means", ""]
    head = ["model"]
    for g in ("General (5 benchmarks)", "CTI-15 (equal weight)"):
        head += [f"{g} {n}" for _, n in lv]
    md += ["| " + " | ".join(head) + " |", "| --- | " + " | ".join(["---:"] * (len(head) - 1)) + " |"]
    for name, res in runs.items():
        cells = [pct(group_mean(res, grp, f)) for grp in (GENERAL, CTI15) for f, _ in lv]
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md += ["", "## MMLU-Pro and MATH-500", ""]
    head = ["model", "benchmark", "items"] + [n for _, n in lv] + ["parse fail strict %", "parse fail lenient reply %"]
    if reasoning:
        head.append("parse fail lenient reply + reasoning %")
    head += ["rescued by reply", "rescued by reasoning"] if reasoning else ["rescued by reply"]
    md += ["| " + " | ".join(head) + " |", "| --- | --- | " + " | ".join(["---:"] * (len(head) - 2)) + " |"]
    for name, res in runs.items():
        for b in ("mmlu_pro", "math500"):
            e = res.get(b)
            if e is None:
                md.append(f"| {name} | {b} | missing |" + " |" * (len(head) - 3))
                continue
            cells = [str(e["items"])] + [pct(e[f]) for f, _ in lv]
            cells += [f"{100 * e['parse_fail']:.1f}", f"{100 * e['parse_fail_lenient']:.1f}"]
            if reasoning:
                cells.append(f"{100 * e['parse_fail_lenient_reasoning']:.1f}")
            cells.append(str(e["rescued"]))
            if reasoning:
                cells.append(str(e["rescued_reasoning"]))
            md.append(f"| {name} | {b} | " + " | ".join(cells) + " |")
    md += ["", "## Parse failures and rescued rows over all benchmarks", "",
           "Rows are all rows of the run (items times seeds). Rescued rows are counted per row; a rescued "
           "row can still be wrong.", ""]
    head = ["model", "rows", "parse fail strict %", "parse fail lenient reply %"]
    if reasoning:
        head.append("parse fail lenient reply + reasoning %")
    head += ["rescued by reply", "rescued by reasoning"] if reasoning else ["rescued by reply"]
    md += ["| " + " | ".join(head) + " |", "| --- | " + " | ".join(["---:"] * (len(head) - 1)) + " |"]
    for name, res in runs.items():
        n = sum(e["rows"] for e in res.values()) or 1
        pfr = lambda f: 100 * sum(e[f] * e["rows"] for e in res.values()) / n  # noqa: E731
        cells = [str(sum(e["rows"] for e in res.values())), f"{pfr('parse_fail'):.1f}", f"{pfr('parse_fail_lenient'):.1f}"]
        if reasoning:
            cells.append(f"{pfr('parse_fail_lenient_reasoning'):.1f}")
        cells.append(str(sum(e["rescued"] for e in res.values())))
        if reasoning:
            cells.append(str(sum(e["rescued_reasoning"] for e in res.values())))
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    md += ["", "## Benchmarks where a lenient level changed the mean", ""]
    head = ["model", "benchmark", "items"] + [n for _, n in lv]
    md += ["| " + " | ".join(head) + " |", "| --- | --- | " + " | ".join(["---:"] * (len(head) - 2)) + " |"]
    for name, res in runs.items():
        for b, e in sorted(res.items()):
            if any(abs(e[f] - e["strict"]) > 1e-12 for f, _ in lv[1:]):
                md.append(f"| {name} | {b} | {e['items']} | " + " | ".join(pct(e[f]) for f, _ in lv) + " |")
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, help="models json (open-model comparison mode)")
    ap.add_argument("--runs", type=Path, help="folder of runs (open-model comparison mode)")
    ap.add_argument("--run", action="append", default=[], metavar="NAME=DIR[+DIR]",
                    help="a named run, several seeds as DIR1+DIR2 (repeatable; replaces --models and --runs)")
    ap.add_argument("--part", default="final", help="prediction folder of --run runs (default final)")
    ap.add_argument("--reasoning", action="store_true",
                    help="second fallback level: reasoning text of rows the reply fallback could not rescue")
    ap.add_argument("--benchmark-keys", action="store_true",
                    help="models/runs mode: also read the reply keys of the `benchmarks:` section of tasks.yaml "
                         "(always on with --run); without it the fallbacks that need a key do not run for them")
    ap.add_argument("--table-md", type=Path, help="write the markdown table of the --run runs here")
    ap.add_argument("--items-from", type=Path, default=Path("."), help="a run's inputs folder (same ids for all runs)")
    ap.add_argument("--catalog-dir", required=True)
    ap.add_argument("--tasks", type=Path, required=True, help="configs/tasks.yaml")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import yaml

    spec = yaml.safe_load(a.tasks.read_text())
    keys = reply_keys(spec, benchmarks=bool(a.run) or a.benchmark_keys)
    cat = CatalogBundle.load_default(a.catalog_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.run:
        named: dict[str, dict] = {}
        for r in a.run:
            name, sep, sp = r.partition("=")
            if not sep or not sp or name in named:
                raise SystemExit(f"error: --run needs a unique NAME=DIR[+DIR], got {r!r}")
            res = rescore_part(seed_files(sp, a.part), spec_items(sp, a.items_from), cat, keys, reasoning=a.reasoning)
            (a.out / f"{name}.json").write_text(json.dumps(res))
            named[name] = res
            print(name, "rescued", sum(e["rescued"] for e in res.values()),
                  "reasoning", sum(e.get("rescued_reasoning", 0) for e in res.values()))
        if a.table_md:
            a.table_md.write_text(table_md(named, a.reasoning))
        return
    if a.models is None or a.runs is None:
        raise SystemExit("error: give --run NAME=DIR, or --models and --runs")
    cfgs = json.loads(a.models.read_text())
    runs: list[tuple[Path, Path | None]] = []
    seen: set[str] = set()
    for c in cfgs:
        run = Path(c["run"]) if c["run"].startswith("/") else a.runs / c["run"]
        runs.append((run, Path(c["general_run"]) if c.get("general_run") else None))
        seen.add(str(run))
    for d in sorted(a.runs.iterdir()):
        if d.name.startswith(("ours_", "pairs_", "full_")) and not d.name.endswith("_retry") and str(d) not in seen:
            runs.append((d, None))
    for run, gen in runs:
        if not (run / "job.json").exists():
            continue
        items = item_map(run / "inputs") if (run / "inputs").exists() else item_map(a.items_from)
        res = {}
        for part in ("t1", "cti", "general", "final", "test19"):
            src = gen if (part == "general" and gen) else run
            f = src / part / "predictions_seed42.jsonl"
            if f.exists():
                res[part] = rescore_part(f, items, cat, keys, reasoning=a.reasoning)
        (a.out / f"{run.name}.json").write_text(json.dumps(res))
        tot = sum(e["rescued"] for p in res.values() for e in p.values())
        print(run.name, "rescued", tot)


if __name__ == "__main__":
    main()
