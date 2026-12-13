"""One table of every scored model on the full CTI-19 benchmark (benchmark v2, 4,011 items, 19 tasks).

Per-task means in points (our scorer's mean per item x 100, sampling seed 42) and two equal-weight
overall means per model: CTI-19 (all 19 tasks, blank unless all 19 are present) and CTI-17 (the 17 tasks
without t10 and t11, available for every model with a complete score file). Rows are sorted by CTI-17.

Sources (stdlib only, read-only):
  - build rv_v2p_*   results.json, key "task_mean": t01, t02, t03, t15, t18, t19 (these include the new items).
  - build frozen_test_v1 results.json, key "task_mean": t04-t09, t12-t14, t16, t17. Its t01-t03, t15, t18, t19
    are not used (the frozen files hold fewer items for t15, t18, t19); capec_family is not used.
  - t10 and t11 (SigmaHQ test files) are in neither build. They are taken from the per-row "score" of the
    seed-42 predictions file of the model's run (the mean of one score per item id, as
    scripts/stage5_compare_table.py suite_from_rows does; nothing is rescored). The file is the first of:
    our final full-set run (final_<model>, <model>_final, or an explicit name in FINAL_DIR_NAMES), a
    full_<model> open-model run, then the prediction file each reply-store import of the model came from
    (replies/<model>/import_*/source.json, which is how the open models' test19 runs are found). A file counts
    only when it has exactly 174 t10 rows and 180 t11 rows of unique ids and seed 42. Partial files never count.
  - Bootstrap intervals: the 95% percentile interval in each build's results.json is carried into the CSV
    for the 17 tasks that have one. t10, t11 and the overall means have no interval (no per-item bootstrap of
    them exists), so none is given.

Item counts are checked against the benchmark v2 table (docs/stages/benchmark_scaleup_phase2.md, 4,011 items).
A mismatch is listed in the output and the cell is left blank; nothing is corrected silently.

Usage (CPU node; never on the login node):
  srun -p prod -A "$SLURM_ACCOUNT" -c 2 --mem 16G -t 30 .venv/bin/python scripts/cti19_table.py \
      --rv-stamp latest --frozen-stamp latest
  --rv-stamp / --frozen-stamp take one stamp, "latest" (the newest folder), or a comma list; with a list,
  a later stamp wins per model. Pass a list when a newer stamp holds only the models scored since
  (for example 20261212T094533Z,<newer stamp>). The script warns when a model exists in an unselected stamp
  of the same build but not in the selected ones.
Outputs: outputs/coordinator/cti19/cti19_table.md and cti19_table.csv (change with --out-dir).

Several seeds (--seeds 42,43,44): the seed-42 table above is written unchanged, and cti19_seeds.md / .csv as well.
Seeds other than 42 come from scores_seedN/ (bsu_reeval.py --seed N; --seed-stamps, default all, later wins per
model); t10 and t11 of seed N from predictions_seedN.jsonl of the same final run or of <run>_s4344, else from the
reeval build sigma_test19 of that seed. Per model and task, each item score is averaged over the seeds that have the
task; CTI-17 / CTI-19 are the equal-weight means of those task means, with 2 SE (item sampling, stratified by task:
sqrt(sum_t var_t / n_t) / T on the seed-averaged item scores) when every task of the mean has every seed. --pairs
gives paired differences a minus b on the same items with the same 2 SE.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCORES = REPO / "outputs/benchmark_scaleup/phase2/reeval/scores"
WORK = REPO.parent  # $PROJECT_DIR/workspace
EVAL_ROOTS = [WORK / "CyberCTI-stage4/outputs/stage5/eval"]
FULL_ROOTS = [WORK / "CyberCTI/outputs/coordinator/open_full/runs",
              WORK / "CyberCTI-s5-eval/outputs/stage5/open_models/runs"]
SEED = 42

# Benchmark v2 table: docs/stages/benchmark_scaleup_phase2.md, "Which items v2 holds" (4,011 items).
EXPECTED = {"t01": 118, "t02": 117, "t03": 44, "t04": 300, "t05": 300, "t06": 300, "t07": 300, "t08": 300,
            "t09": 300, "t10": 174, "t11": 180, "t12": 300, "t13": 300, "t14": 300, "t15": 307, "t16": 39,
            "t17": 31, "t18": 181, "t19": 120}
assert sum(EXPECTED.values()) == 4011
TASKS = sorted(EXPECTED)
TASKS17 = [t for t in TASKS if t not in ("t10", "t11")]
RV_TASKS = ["t01", "t02", "t03", "t15", "t18", "t19"]
FROZEN_TASKS = ["t04", "t05", "t06", "t07", "t08", "t09", "t12", "t13", "t14", "t16", "t17"]
SIGMA_TASKS = ["t10", "t11"]
assert sorted(RV_TASKS + FROZEN_TASKS + SIGMA_TASKS) == TASKS

TASK_NAMES = {
    "t01": "CVE→Technique", "t02": "CVE→Primary impact", "t03": "CVE→Secondary impact", "t04": "CVE→CWE",
    "t05": "CVSS v3.1", "t06": "CVSS v4.0", "t07": "KQL→Technique", "t08": "SPL→Technique",
    "t09": "Atomic→Technique", "t10": "SigmaHQ rule→Technique", "t11": "SigmaHQ rule→Tactics",
    "t12": "Procedure→Technique", "t13": "Procedure→Tactics", "t14": "Procedure→Mitigations",
    "t15": "Attribution", "t16": "CAPEC example→Pattern", "t17": "CAPEC→CWE", "t18": "Actor profile",
    "t19": "Sigma rule writing",
}

# Display names: scripts/bsu_reeval.py MODEL_ALIASES and docs/model_aliases.md (RISTA-PoC = MT-v1 + SFT-v2).
# Nothing here is called "RISTA": the release model is decided from the dev pick.
ALIASES = {
    "gemma_base": "Gemma base",
    "r3_midtrain": "MT-v1",
    "r9": "RISTA-PoC (MT-v1 + SFT-v2)",
    "rl_ck40": "MT-v1 + SFT-v2 + RL (40 steps)",
    "rl_ck60": "MT-v1 + SFT-v2 + RL (60 steps)",
    "su_midtrain_1ep": "MT-v2",
    "su_midtrain_2ep": "MT-v2 (2 ep)",
    "su_s1v3": "MT-v2 + SFT-v3 Stage 1",
    "su_v3a": "MT-v2 + SFT-v3",
    "su_v3a_ep2": "MT-v2 + SFT-v3 (S2 2 ep)",
    "su_v3a_ep2_rl": "MT-v2 + SFT-v3 (S2 2 ep) + RL",
    "su_v3b": "MT-v2 + K + SFT-v3",
    "su_v3split": "MT-v2 + SFT-v3 (split S1)",
    "su_v4": "MT-v2 + SFT-v3 (Baseten traces)",
    "su_v5_ep2": "MT-v2 + SFT-v5 (S2 2 ep)",
    "su_v5nsm_ep2": "MT-v2 + SFT-v5 (S2 2 ep, no short mitigation rows)",
    "su_v51_ep2": "MT-v2 + SFT-v5.1 (S2 2 ep)",
    "su_v51nt_ep2": "MT-v2 + SFT-v5.1 + NER (S2 2 ep)",
    "redsage8b": "RedSage-Qwen3-8B",
    "foundationsec8b": "Foundation-Sec-8B-Instruct",
    "foundationsec11": "Foundation-Sec-1.1-8B-Instruct",
    "foundationsec8b_reasoning": "Foundation-Sec-8B-Reasoning",
    "qwen35_9b": "Qwen3.5-9B",
    "qwen38_27b": "Qwen3.8-27B",
    "qwen3_8b_nothink": "Qwen3-8B (thinking off)",
    "qwen3_8b_think": "Qwen3-8B (thinking on)",
    "llama31_8b": "Llama-3.1-8B-Instruct",
    "primus_merged": "Llama-Primus-Merged",
    "primus_reasoning": "Llama-Primus-Reasoning",
    "mist8b": "MiST-8B",
    "mist30b": "MiST-30B-A3B",
    "muse_glimmer30b": "Muse-Glimmer-30B",
    "nemotron35_lightning": "Nemotron-3.5-Lightning-30B-A3B",
    "gptoss120b": "gpt-oss-120b",
    "nemotron35super": "Nemotron-3.5-Super",
    "dsv41flash": "DeepSeek-V4.1-Flash",
    "glm53flash": "GLM-5.3-Flash",
}

# Run folder name (under EVAL_ROOTS) of our final full-set run when it is not final_<model> or <model>_final.
FINAL_DIR_NAMES = {"gemma_base": ["final_base"]}


# Left out of the table by user decision (obsolete model): SEVENLLM-Qwen1.5-14B.
EXCLUDED = {"sevenllm14b", "sevenllm"}


def display_name(m: str) -> str:
    if m in ALIASES:
        return ALIASES[m]
    hit = re.fullmatch(r"su_v5_rl_ck(\d+)", m)
    if hit:
        return f"MT-v2 + SFT-v5 (S2 2 ep) + RL ({hit.group(1)} steps)"
    hit = re.fullmatch(r"su_v5_sdpg_ck(\d+)", m)
    if hit:
        return f"MT-v2 + SFT-v5 (S2 2 ep) + SDPG ({hit.group(1)} steps)"
    return m


# ------------------------------------------------------------------------------------------ build files

def pick_stamps(build: str, spec: str, scores: Path = SCORES) -> list[str]:
    folder = scores / build
    have = sorted(p.name for p in folder.iterdir() if p.is_dir() and (p / "results.json").exists())
    if not have:
        raise SystemExit(f"error: no stamp with results.json under {folder}")
    stamps = [have[-1]] if spec == "latest" else have if spec == "all" else [s for s in spec.split(",") if s]
    for s in stamps:
        if s not in have:
            raise SystemExit(f"error: stamp {s} not found under {folder} (have: {', '.join(have)})")
    return stamps


def stamp_models(build: str, stamp: str, scores: Path = SCORES) -> set[str]:
    d = scores / build / stamp
    return {p.name for p in d.iterdir() if p.is_dir()}


def load_build(build: str, stamps: list[str], notes: list[str], scores: Path = SCORES):
    """{model: {"results": {...}, "coverage": {...}, "stamp": s}}, later stamps win per model."""
    out: dict[str, dict] = {}
    for stamp in stamps:
        data = json.loads((scores / build / stamp / "results.json").read_text(encoding="utf-8"))
        if data["meta"].get("build_id") != build:
            raise SystemExit(f"error: {build}/{stamp} has build_id {data['meta'].get('build_id')}")
        for m, res in data["results"].items():
            out[m] = {"results": res, "coverage": data["meta"].get("coverage", {}).get(m, {}), "stamp": stamp}
    all_stamps = sorted(p.name for p in (scores / build).iterdir() if p.is_dir() and (p / "results.json").exists())
    extra: dict[str, list[str]] = {}
    for s in all_stamps:
        if s in stamps:
            continue
        for m in stamp_models(build, s, scores):
            if m not in out:
                extra.setdefault(m, []).append(s)
    if extra:
        notes.append(f"warning: {build}: models in unselected stamps but not in the selection "
                     f"{', '.join(stamps)}: " + "; ".join(f"{m} ({', '.join(v)})" for m, v in sorted(extra.items())))
    return out


# ------------------------------------------------------------------------------------------ t10 and t11

def read_sigma_rows(path: Path, seed: int = SEED) -> dict[str, dict[str, float]] | None:
    """{task: {id: score}} for t10 and t11 from a predictions file, seed 42 rows only; None if no such rows.
    Lines are filtered on the task key before JSON parsing (the files hold long reasoning text)."""
    pat = re.compile(r'"task":\s*"(t10|t11)"')
    got: dict[str, dict[str, float]] = {}
    errs = {t: 0 for t in SIGMA_TASKS}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            head = line[:300]
            hit = pat.search(head)
            task = hit.group(1) if hit else None
            if task is None:
                continue
            r = json.loads(line)
            if r.get("task") != task or int(r.get("seed", seed)) != seed:
                continue
            rid = str(r["id"])
            if rid in got.setdefault(task, {}):
                raise ValueError(f"duplicate id {rid} in {task}")
            if r.get("api_error") or r.get("scorer_error") or r.get("score") is None:
                errs[task] += 1
            got[task][rid] = float(r["score"]) if r.get("score") is not None else 0.0
    return {"scores": got, "errors": errs} if got else None


def summary_says_no_sigma(run_dir: Path) -> bool:
    """A finished run whose summary.json has no t10 entry cannot hold t10 rows (skip scanning a big file)."""
    f = run_dir / "final/summary.json"
    if not f.exists():
        return False
    try:
        agg = json.loads(f.read_text(encoding="utf-8")).get("aggregated", {})
    except (OSError, ValueError):
        return False
    return agg.get("t10") is None


def sigma_candidates(model: str, replies: Path, seed: int = SEED) -> list[tuple[Path, str]]:
    cands: list[tuple[Path, str]] = []
    names = FINAL_DIR_NAMES.get(model, []) + [f"final_{model}", f"{model}_final"]
    for root in EVAL_ROOTS:
        for n in names:
            cands.append((root / n / f"final/predictions_seed{seed}.jsonl", f"final run {n}"))
            if seed != SEED:  # seeds 43 and 44 of a seed-42 final run are in <run>_s4344
                cands.append((root / f"{n}_s4344" / f"final/predictions_seed{seed}.jsonl", f"final run {n}_s4344"))
    for root in FULL_ROOTS:
        cands.append((root / f"full_{model}/final/predictions_seed{seed}.jsonl", f"full run full_{model}"))
    for src in sorted((replies / model).glob("import_*/source.json")) if seed == SEED else []:
        try:
            p = Path(json.loads(src.read_text(encoding="utf-8"))["source_predictions"])
        except (OSError, ValueError, KeyError):
            continue
        cands.append((p, f"reply-store import {src.parent.name}"))
    seen, out = set(), []
    for p, why in cands:
        if p not in seen:
            seen.add(p)
            out.append((p, why))
    return out


def sigma_for_model(model: str, replies: Path, cache: dict, notes: list[str], seed: int = SEED) -> dict:
    """{"means": {t10, t11}, "source": str, "why": str}; means empty when no file qualifies."""
    tried: list[str] = []
    for path, why in sigma_candidates(model, replies, seed):
        if not path.exists():
            continue
        if summary_says_no_sigma(path.parent.parent):
            tried.append(f"{why}: no t10/t11 in its summary")
            continue
        if path not in cache:
            try:
                cache[path] = read_sigma_rows(path, seed)
            except (OSError, ValueError) as e:
                cache[path] = None
                notes.append(f"warning: {model}: could not read {path}: {e}")
        got = cache[path]
        if not got:
            tried.append(f"{why}: no t10/t11 rows")
            continue
        sc, errs = got["scores"], got["errors"]
        bad = {t: len(sc.get(t, {})) for t in SIGMA_TASKS if len(sc.get(t, {})) != EXPECTED[t]}
        if bad:
            notes.append(f"count mismatch: {model} {why} ({path}) has " + ", ".join(
                f"{t} n={n} (v2 table {EXPECTED[t]})" for t, n in sorted(bad.items())) + "; file not used")
            tried.append(f"{why}: item count mismatch")
            continue
        if any(errs.values()):
            notes.append(f"note: {model} {path}: rows with api or scorer errors scored 0 (t10 {errs['t10']}, "
                         f"t11 {errs['t11']}); included as stored")
        means = {t: sum(sc[t].values()) / len(sc[t]) for t in SIGMA_TASKS}
        for sf in (path.parent / "summary.json",):  # self-check against the run's own single-seed summary
            if sf.exists():
                try:
                    sj = json.loads(sf.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if sj.get("seeds") == [seed]:
                    for t in SIGMA_TASKS:
                        ref = (sj.get("aggregated", {}).get(t) or {}).get("our_score_mean")
                        if ref is not None and abs(ref - means[t]) > 1e-6:
                            notes.append(f"warning: {model} {t}: rows give {means[t]:.6f}, {sf} says {ref:.6f}")
        return {"means": means, "source": str(path), "why": why, "items": sc}
    return {"means": {}, "source": "", "why": f"no seed-{seed} prediction file with t10 and t11 found"
            + (" (" + "; ".join(tried) + ")" if tried else "")}


# ------------------------------------------------------------------------------------------ table

def task_stat(entry: dict, task: str, model: str, build: str, mism: list[str]) -> dict | None:
    cell = (entry["results"].get(task) or {}).get("task_mean")
    if not cell or cell.get("mean") is None:
        mism.append(f"missing: {model} {task} has no task_mean in {build} {entry['stamp']}")
        return None
    miss = (entry["coverage"].get(task) or {}).get("missing", 0)
    if cell["n"] != EXPECTED[task] or miss:
        mism.append(f"count mismatch: {model} {task} has n={cell['n']} (v2 table {EXPECTED[task]}), "
                    f"{miss} items without a reply, in {build} {entry['stamp']}; cell left blank")
        return None
    return {"mean": 100 * cell["mean"], "lo": 100 * cell["lo"], "hi": 100 * cell["hi"]}


def build_rows(rv: dict, fz: dict, replies: Path, mism: list[str], notes: list[str]) -> list[dict]:
    models = sorted((set(rv) | set(fz)) - EXCLUDED)
    cache: dict = {}
    rows = []
    for m in models:
        row = {"model": m, "name": display_name(m), "task": {}, "rv_stamp": rv.get(m, {}).get("stamp", ""),
               "frozen_stamp": fz.get(m, {}).get("stamp", "")}
        for t in RV_TASKS:
            row["task"][t] = task_stat(rv[m], t, m, "rv build", mism) if m in rv else None
        for t in FROZEN_TASKS:
            row["task"][t] = task_stat(fz[m], t, m, "frozen build", mism) if m in fz else None
        if m not in rv:
            mism.append(f"missing: {m} is not in the selected rv build stamps (t01-t03, t15, t18, t19 blank)")
        if m not in fz:
            mism.append(f"missing: {m} is not in the selected frozen build stamps (t04-t09, t12-t14, t16, t17 blank)")
        sg = sigma_for_model(m, replies, cache, notes)
        for t in SIGMA_TASKS:
            row["task"][t] = {"mean": 100 * sg["means"][t], "lo": None, "hi": None} if t in sg["means"] else None
        row["sigma_source"], row["sigma_why"] = sg["source"], sg["why"]
        v17 = [row["task"][t]["mean"] for t in TASKS17 if row["task"][t]]
        row["cti17"] = sum(v17) / 17 if len(v17) == 17 else None
        v19 = [row["task"][t]["mean"] for t in TASKS if row["task"][t]]
        row["cti19"] = sum(v19) / 19 if len(v19) == 19 else None
        rows.append(row)
    rows.sort(key=lambda r: (r["cti17"] is None, -(r["cti17"] or 0.0), r["name"]))
    return rows


def f1(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.1f}"


def write_md(path: Path, rows: list[dict], args, stamps_rv, stamps_fz, mism, notes) -> None:
    head = ["Model", "CTI-17", "CTI-19"] + [f"{TASK_NAMES[t]} ({t})" for t in TASKS]
    md = ["# CTI-19: every scored model on the full benchmark v2", "",
          "Points (our scorer's mean per item x 100), one sampling seed (42). Benchmark v2: 19 tasks, 4,011 items "
          f"(item counts: {', '.join(f'{t} {EXPECTED[t]}' for t in TASKS)}). CTI-19 is the equal-weight mean of the "
          "19 task means and is given only when all 19 are present; CTI-17 is the same mean over the 17 tasks "
          "without t10 and t11 (the two SigmaHQ test files) and needs all 17. Rows are sorted by CTI-17. "
          "n/a means the cell is missing.", "",
          f"Score files: rv build {args.rv_build} stamp(s) {', '.join(stamps_rv)} (t01, t02, t03, t15, t18, t19, key "
          f"task_mean, new items included); frozen build {args.frozen_build} stamp(s) {', '.join(stamps_fz)} "
          "(t04-t09, t12-t14, t16, t17, key task_mean). t10 and t11: mean of the stored per-item scores of the "
          "seed-42 predictions file named in the provenance table, nothing rescored.", "",
          "No interval is given in this table. The CSV carries the 95% percentile bootstrap interval of each "
          "build task (17 tasks). t10, t11 and the two overall means have no bootstrap, so no interval is "
          "given for them.", "",
          "| " + " | ".join(head) + " |", "| --- | " + " | ".join(["---:"] * (len(head) - 1)) + " |"]
    for r in rows:
        md.append(f"| {r['name']} | **{f1(r['cti17'])}** | **{f1(r['cti19'])}** | "
                  + " | ".join(f1(r["task"][t]["mean"] if r["task"][t] else None) for t in TASKS) + " |")
    md += ["", "## Where t10 and t11 come from", "",
           "| Model | Run id | t10 and t11 source | Note |", "| --- | --- | --- | --- |"]
    for r in rows:
        src = r["sigma_source"] or "n/a"
        md.append(f"| {r['name']} | {r['model']} | {src} | {'' if r['sigma_source'] else r['sigma_why']} |")
    missing_sigma = [r["name"] for r in rows if not r["sigma_source"]]
    md += ["", f"Models without t10 and t11 (CTI-19 blank): {', '.join(missing_sigma) if missing_sigma else 'none'}.", ""]
    md += ["## Item count checks", ""]
    cm = [x for x in mism if x.startswith("count mismatch")]
    cm += [n for n in notes if n.startswith("count mismatch")]
    present = sum(1 for r in rows for t in TASKS if r["task"][t])
    md += [f"All {present} cells present in the table match the benchmark v2 item counts."
           if not cm else f"{len(cm)} count mismatches (the cell is left blank):", ""]
    md += [f"- {x}" for x in mism + [n for n in notes if n.startswith("count mismatch")]]
    other = [n for n in notes if not n.startswith("count mismatch")]
    if other:
        md += ["", "## Other notes", ""] + [f"- {n}" for n in other]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    cols = ["model", "name", "cti17", "cti19", "n_tasks_present"]
    for t in TASKS:
        cols += [t, f"{t}_lo", f"{t}_hi"]
    cols += ["rv_stamp", "frozen_stamp", "t10_t11_source", "t10_t11_note"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            def c(v):
                return "" if v is None else f"{v:.3f}"
            line = [r["model"], r["name"], c(r["cti17"]), c(r["cti19"]),
                    sum(1 for t in TASKS if r["task"][t])]
            for t in TASKS:
                s = r["task"][t]
                line += [c(s["mean"]), c(s["lo"]), c(s["hi"])] if s else ["", "", ""]
            line += [r["rv_stamp"], r["frozen_stamp"], r["sigma_source"], "" if r["sigma_source"] else r["sigma_why"]]
            w.writerow(line)


# ------------------------------------------------------------------------------------------ several seeds

def scores_root(seed: int) -> Path:
    """Score folders of a sampling seed: seed 42 in scores/, seed N in scores_seedN/ (bsu_reeval.py --seed)."""
    return SCORES if seed == SEED else SCORES.parent / f"scores_seed{seed}"


def load_item_scores(path: Path, cache: dict) -> dict:
    """{model: {task: {id: score}}} of the task-mean items (in_task_mean) of one item_scores.jsonl."""
    if path not in cache:
        out: dict = {}
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("in_task_mean", True):
                    out.setdefault(r["model"], {}).setdefault(r["task"], {})[str(r["id"])] = float(r["score"])
        cache[path] = out
    return cache[path]


def sigma_build_items(model: str, seed: int, cache: dict) -> tuple[dict, str]:
    """t10 and t11 of a model from the reeval build sigma_test19 of a seed (the open and API models' seeds
    43 and 44; bsu_reeval.py score --build-id sigma_test19), later stamps win. ({}, "") when absent."""
    folder = scores_root(seed) / "sigma_test19"
    best: tuple[dict, str] = ({}, "")
    if not folder.is_dir():
        return best
    for d in sorted(p for p in folder.iterdir() if (p / "item_scores.jsonl").exists()):
        got = load_item_scores(d / "item_scores.jsonl", cache).get(model, {})
        if all(len(got.get(t, {})) == EXPECTED[t] for t in SIGMA_TASKS):
            best = ({t: got[t] for t in SIGMA_TASKS}, str(d / "item_scores.jsonl"))
    return best


def seed_items(seed: int, args, models: list[str], cache: dict, notes: list[str]) -> dict:
    """{model: {"task": {task: {id: score}}, "src": {...}}} for one seed; a task is kept only when its item
    count is the benchmark v2 count (same check as the seed-42 table)."""
    out: dict = {}
    srcs = {}
    for build, tasks, spec in ((args.rv_build, RV_TASKS, args.rv_stamp), (args.frozen_build, FROZEN_TASKS, args.frozen_stamp)):
        root = scores_root(seed)
        if not (root / build).is_dir():
            notes.append(f"seed {seed}: no score folder {root / build}")
            continue
        stamps = pick_stamps(build, spec if seed == SEED else args.seed_stamps, root)
        ent = load_build(build, stamps, [], root)
        srcs[build] = (root, ent)
    sig_cache: dict = {}
    for m in models:
        row = {"task": {}, "src": {}}
        for build, tasks in ((args.rv_build, RV_TASKS), (args.frozen_build, FROZEN_TASKS)):
            if build not in srcs or m not in srcs[build][1]:
                continue
            root, ent = srcs[build]
            e = ent[m]
            items = load_item_scores(root / build / e["stamp"] / "item_scores.jsonl", cache).get(m, {})
            for t in tasks:
                mism: list[str] = []
                if task_stat(e, t, m, build, mism) is None or len(items.get(t, {})) != EXPECTED[t]:
                    notes.append(f"seed {seed}: {m} {t} left out ({'; '.join(mism) or 'item count'})")
                    continue
                row["task"][t] = items[t]
                row["src"][t] = f"{build}/{e['stamp']}"
        sg = sigma_for_model(m, args.replies, sig_cache, notes, seed)
        if sg["means"]:
            for t in SIGMA_TASKS:
                row["task"][t] = sg["items"][t]
                row["src"][t] = sg["source"]
        elif seed != SEED:
            got, src = sigma_build_items(m, seed, cache)
            for t in got:
                row["task"][t] = got[t]
                row["src"][t] = src
        out[m] = row
    return out


def mean_se(per_task: dict[str, dict[str, float]], tasks: list[str]) -> tuple[float, float]:
    """Equal-weight mean over tasks of the task means of per-item values (points), and its standard error
    stratified by task: sqrt(sum_t var_t / n_t) / T (sample variance of the item values of task t)."""
    m = v = 0.0
    for t in tasks:
        x = list(per_task[t].values())
        n = len(x)
        mu = sum(x) / n
        m += mu
        v += (sum((a - mu) ** 2 for a in x) / (n - 1)) / n if n > 1 else 0.0
    k = len(tasks)
    return m / k, (v ** 0.5) / k


def multi_seed_rows(by_seed: dict[int, dict], seeds: list[int], models: list[str]) -> list[dict]:
    """Per model and task, the item scores averaged over the seeds that have the task (x 100); CTI-17 and
    CTI-19 over the task means, and 2 SE when every task of the mean has every requested seed."""
    rows = []
    for m in models:
        task_seeds = {t: [s for s in seeds if t in by_seed.get(s, {}).get(m, {}).get("task", {})] for t in TASKS}
        avg: dict[str, dict[str, float]] = {}
        for t, ss in task_seeds.items():
            if not ss:
                continue
            ids = set(by_seed[ss[0]][m]["task"][t])
            if any(set(by_seed[s][m]["task"][t]) != ids for s in ss):
                continue  # item sets differ between seeds: no average
            avg[t] = {i: 100 * sum(by_seed[s][m]["task"][t][i] for s in ss) / len(ss) for i in ids}
        row = {"model": m, "name": display_name(m), "task_seeds": task_seeds, "avg": avg,
               "task_mean": {t: sum(v.values()) / len(v) for t, v in avg.items()}}
        for key, tasks in (("cti17", TASKS17), ("cti19", TASKS)):
            if all(t in avg for t in tasks):
                mu, se = mean_se(avg, tasks)
                full = all(len(task_seeds[t]) == len(seeds) for t in tasks)
                row[key], row[key + "_2se"] = mu, (2 * se if full and len(seeds) > 1 else None)
                common = sorted(set.intersection(*(set(task_seeds[t]) for t in tasks)))
                row[key + "_seeds"] = ",".join(map(str, common)) if all(
                    len(task_seeds[t]) == len(common) for t in tasks) else "mixed"
            else:
                row[key] = row[key + "_2se"] = None
                row[key + "_seeds"] = ""
        rows.append(row)
    rows.sort(key=lambda r: (r["cti17"] is None, -(r["cti17"] or 0.0), r["name"]))
    return rows


def paired(rows: list[dict], a: str, b: str, seeds: list[int]) -> dict | None:
    """a minus b on CTI-17 and CTI-19, item by item (seed-averaged), 2 SE stratified by task. Only when both
    have every requested seed on every task of the mean."""
    ra = next((r for r in rows if r["model"] == a), None)
    rb = next((r for r in rows if r["model"] == b), None)
    if not ra or not rb:
        return None
    out = {"a": a, "b": b}
    for key, tasks in (("cti17", TASKS17), ("cti19", TASKS)):
        ok = all(t in ra["avg"] and t in rb["avg"] and len(ra["task_seeds"][t]) == len(seeds)
                 and len(rb["task_seeds"][t]) == len(seeds) and set(ra["avg"][t]) == set(rb["avg"][t]) for t in tasks)
        if not ok:
            out[key] = out[key + "_2se"] = None
            continue
        d = {t: {i: ra["avg"][t][i] - rb["avg"][t][i] for i in ra["avg"][t]} for t in tasks}
        mu, se = mean_se(d, tasks)
        out[key], out[key + "_2se"] = mu, 2 * se
    return out


def pm(v: float | None, se: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{v:.1f} ± {se:.1f}" if se is not None else f"{v:.1f}"


def write_multi(out_dir: Path, rows: list[dict], pairs: list[dict], seeds: list[int], by_seed: dict, args,
                notes: list[str]) -> None:
    head = ["Model", "Seeds (CTI-17)", "CTI-17", "Seeds (CTI-19)", "CTI-19"] + [f"{TASK_NAMES[t]} ({t})" for t in TASKS]
    md = [f"# CTI-19 over sampling seeds {', '.join(map(str, seeds))}", "",
          "Points (our scorer's mean per item x 100). Per model and task, each item's score is averaged over the seeds "
          "that have the task, and the task mean is the mean of those item averages. CTI-17 and CTI-19 are the "
          "equal-weight means of the 17 (without t10 and t11) and 19 task means. ± is 2 SE, given only when every task "
          "of the mean has every seed: SE = sqrt(sum over tasks of var_t / n_t) / T, with var_t the sample variance "
          "of the seed-averaged item scores of task t (item sampling, stratified by task; clusters and the finite "
          "test set are not modelled). A seeds column of \"mixed\" means the tasks of that mean do not share the same "
          "seeds (no 2 SE). Rows are sorted by CTI-17; per-task cells are seed means.", "",
          f"Sources: seed 42 as in cti19_table.md (rv stamp(s) {args.rv_stamp}, frozen stamp(s) {args.frozen_stamp}); "
          f"seeds other than 42 from scores_seedN/ ({args.seed_stamps} stamps, later wins per model). t10 and t11: "
          "the final or test19 run predictions file of the seed (seeds 43 and 44 of a final run are in <run>_s4344), "
          "else the reeval build sigma_test19 of the seed.", "",
          "| " + " | ".join(head) + " |", "| --- | " + " | ".join(["---"] * 4 + ["---:"] * (len(head) - 5)) + " |"]
    for r in rows:
        md.append(f"| {r['name']} | {r['cti17_seeds']} | **{pm(r['cti17'], r['cti17_2se'])}** | {r['cti19_seeds']} | "
                  f"**{pm(r['cti19'], r['cti19_2se'])}** | "
                  + " | ".join(f1(r["task_mean"].get(t)) for t in TASKS) + " |")
    md += ["", "## Paired differences (seed-averaged items, 2 SE stratified by task)", "",
           "| Difference | CTI-17 | CTI-19 |", "| --- | ---: | ---: |"]
    for p in pairs:
        md.append(f"| {display_name(p['a'])} minus {display_name(p['b'])} | {pm(p['cti17'], p['cti17_2se'])} | "
                  f"{pm(p['cti19'], p['cti19_2se'])} |")
    md += ["", "## Sources per seed", "", "| Model | Seed | Tasks | t10 and t11 source |", "| --- | --- | ---: | --- |"]
    for r in rows:
        for s in seeds:
            got = by_seed.get(s, {}).get(r["model"], {"task": {}, "src": {}})
            md.append(f"| {r['name']} | {s} | {len(got['task'])} | {got['src'].get('t10', 'n/a')} |")
    if notes:
        md += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    (out_dir / "cti19_seeds.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    cols = ["model", "name", "cti17", "cti17_2se", "cti17_seeds", "cti19", "cti19_2se", "cti19_seeds"]
    cols += [c for t in TASKS for c in (t, f"{t}_seeds")]
    with (out_dir / "cti19_seeds.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            def c(v):
                return "" if v is None else f"{v:.3f}"
            line = [r["model"], r["name"], c(r["cti17"]), c(r["cti17_2se"]), r["cti17_seeds"], c(r["cti19"]),
                    c(r["cti19_2se"]), r["cti19_seeds"]]
            for t in TASKS:
                line += [c(r["task_mean"].get(t)), ",".join(map(str, r["task_seeds"][t]))]
            w.writerow(line)
        w.writerow([])
        w.writerow(["paired", "a", "b", "cti17_diff", "cti17_2se", "cti19_diff", "cti19_2se"])
        for p in pairs:
            w.writerow(["paired", p["a"], p["b"], c(p["cti17"]), c(p["cti17_2se"]), c(p["cti19"]), c(p["cti19_2se"])])


def run_multi(args, models: list[str]) -> None:
    seeds = [int(s) for s in args.seeds.split(",") if s]
    notes: list[str] = []
    cache: dict = {}
    by_seed = {s: seed_items(s, args, models, cache, notes) for s in seeds}
    rows = multi_seed_rows(by_seed, seeds, models)
    pairs = [p for spec in args.pairs.split(",") if spec for p in [paired(rows, *spec.split(":"), seeds)] if p]
    write_multi(args.out_dir, rows, pairs, seeds, by_seed, args, notes)
    print(f"wrote {args.out_dir}/cti19_seeds.md and .csv")
    for r in rows:
        print(f"{r['model']:28s} CTI-17 {pm(r['cti17'], r['cti17_2se']):>13s} [{r['cti17_seeds']}]  "
              f"CTI-19 {pm(r['cti19'], r['cti19_2se']):>13s} [{r['cti19_seeds']}]")
    for p in pairs:
        print(f"{p['a']} - {p['b']}: CTI-17 {pm(p['cti17'], p['cti17_2se'])}  CTI-19 {pm(p['cti19'], p['cti19_2se'])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rv-build", default="rv_v2p_20261212a")
    ap.add_argument("--rv-stamp", default="latest", help="stamp, comma list (later wins per model) or latest")
    ap.add_argument("--frozen-build", default="frozen_test_v1")
    ap.add_argument("--frozen-stamp", default="latest")
    ap.add_argument("--out-dir", type=Path, default=REPO / "outputs/coordinator/cti19")
    ap.add_argument("--replies", type=Path, default=SCORES.parent / "replies")
    ap.add_argument("--seeds", default=str(SEED), help="sampling seeds, comma list. 42 alone (default) writes only the "
                    "seed-42 table; with more seeds cti19_seeds.md and .csv are written as well")
    ap.add_argument("--seed-stamps", default="all", help="stamps of scores_seedN/ for seeds other than 42 (all, latest "
                    "or a comma list; later wins per model)")
    ap.add_argument("--pairs", default="su_v5_ep2:r9,su_v5_ep2:gemma_base,su_v5_rl_ck150:su_v5_ep2,"
                    "su_v5_rl_ck200:su_v5_ep2", help="paired differences a:b (a minus b), comma list")
    args = ap.parse_args()
    notes: list[str] = []
    mism: list[str] = []
    stamps_rv = pick_stamps(args.rv_build, args.rv_stamp)
    stamps_fz = pick_stamps(args.frozen_build, args.frozen_stamp)
    rv = load_build(args.rv_build, stamps_rv, notes)
    fz = load_build(args.frozen_build, stamps_fz, notes)
    rows = build_rows(rv, fz, args.replies, mism, notes)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_md(args.out_dir / "cti19_table.md", rows, args, stamps_rv, stamps_fz, mism, notes)
    write_csv(args.out_dir / "cti19_table.csv", rows)
    print(f"{len(rows)} models; wrote {args.out_dir}/cti19_table.md and .csv")
    for r in rows:
        print(f"{r['model']:28s} CTI-17 {f1(r['cti17']):>5s}  CTI-19 {f1(r['cti19']):>5s}  "
              f"{'sigma: ' + Path(r['sigma_source']).parts[-3] + '/' + Path(r['sigma_source']).parts[-2] if r['sigma_source'] else 'sigma: missing'}")
    if args.seeds != str(SEED):
        run_multi(args, [r["model"] for r in rows])
    for x in mism + notes:
        print(x, file=sys.stderr)


if __name__ == "__main__":
    main()
