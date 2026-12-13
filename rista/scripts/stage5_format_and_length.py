"""Format and length numbers for every model in compare/models.json, from saved replies.

Writes format_and_length.md and format_and_length.json with, per model and per suite:
  - items, mean over all items, parse failure rate, truncation rate, empty-answer rate,
    mean over parsed items only, and that mean minus base's parsed mean;
  - median and p90 reasoning length in characters and in Gemma tokens (the server's
    usage.reasoning_tokens; full checkpoints are served with the base tokenizer);
  - the same per task;
  - the MINERVA CWE-mention penalty: replies it hit and the CWE-task mean with and without it.

Suites: dev (Stage 3 dev, 3 seeds), general, t1 (MINERVA Table 1 part), cti (CTIBench and
AthenaBench TAA), minerva (MINERVA dev; parse failure there means no \\boxed{} answer, and the
score is their reward code, which still tries a fallback extraction on those replies).
No generation; scoring only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Any

EVAL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
COMPARE = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare")
SUITES = (("dev", "dev"), ("general", "dev"), ("t1", "ext"), ("cti", "ext"), ("minerva", "ext"))
SUITE_TITLE = {"dev": "Stage 3 dev (17 tasks, 3 seeds)", "general": "general slice",
               "t1": "MINERVA Table 1 part (9 benchmarks)", "cti": "CTIBench and AthenaBench TAA",
               "minerva": "MINERVA dev (their prompts and reward code)"}
CWE_RE = re.compile(r"CWE-\d+(?:\.\d+)?", re.IGNORECASE)
PENALTY_SITE = ("rlvr/verl/utils/reward_score/reward_minerva.py lines 446-454 at commit 6e19415 "
                "(inside reward_minerva, branch data_source == 'reward_cwe_ids')")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def rtokens(r: dict[str, Any]) -> float | None:
    u = r.get("usage") or {}
    v = u.get("reasoning_tokens", r.get("reasoning_tokens"))
    return float(v) if v is not None else None


def runner_rows(run: Path, part: str) -> list[dict[str, Any]]:
    out = []
    for p in sorted((run / part).glob("predictions_seed*.jsonl")):
        for r in read_jsonl(p):
            out.append({"task": r["task"], "score": float(r.get("score") or 0),
                        "parsed": not r.get("parse_failed"),
                        "trunc": r.get("finish_reason") == "length",
                        "empty": not (r.get("completion") or "").strip(),
                        "rchars": len(r.get("reasoning") or ""), "rtok": rtokens(r)})
    return out


def minerva_rows(run: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    preds = {(r["id"], int(r["seed"])): r for p in sorted((run / "minerva").glob("predictions_seed*.jsonl"))
             for r in read_jsonl(p)}
    scored = read_jsonl(run / "minerva/scored/scored.jsonl")
    items_path = Path(json.loads((run / "run_meta.json").read_text())["minerva"]["items"])
    items = {it["id"]: it for it in read_jsonl(items_path)}
    out, cwe = [], {"rows": 0, "hit": 0, "theirs": [], "theirs_no_penalty": []}
    for s in scored:
        p = preds[(s["id"], int(s["seed"]))]
        out.append({"task": s["task"], "score": float(s["theirs"]), "parsed": not s["no_box"],
                    "trunc": bool(s["truncated"]), "empty": bool(s["empty"]),
                    "rchars": len(p.get("reasoning") or ""), "rtok": rtokens(p)})
        if s["data_source"] == "reward_cwe_ids":
            gt = items[s["id"]]["ground_truth"]
            gold = {m.upper() for m in CWE_RE.findall(gt if isinstance(gt, str) else " ".join(gt))}
            mentions = {m.upper() for m in CWE_RE.findall(p.get("completion") or "")}
            theirs = float(s["theirs"])
            cwe["rows"] += 1
            cwe["theirs"].append(theirs)
            if gold and len(mentions) > len(gold):
                cwe["hit"] += 1
                theirs = theirs * len(mentions) / len(gold)
            cwe["theirs_no_penalty"].append(min(1.0, theirs))
    return out, cwe


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = [r for r in rows if r["parsed"]]
    toks = [r["rtok"] for r in rows if r["rtok"] is not None]
    chars = [float(r["rchars"]) for r in rows]
    return {"n": n, "all": 100 * st.mean(r["score"] for r in rows),
            "parse_fail": 100 * (1 - len(ok) / n), "trunc": 100 * sum(r["trunc"] for r in rows) / n,
            "empty": 100 * sum(r["empty"] for r in rows) / n,
            "parsed": 100 * st.mean(r["score"] for r in ok) if ok else float("nan"),
            "rchars_median": st.median(chars), "rchars_p90": pct(chars, 0.9),
            "rtok_median": st.median(toks) if toks else float("nan"), "rtok_p90": pct(toks, 0.9)}


def model_numbers(cfg: dict[str, Any], root: Path) -> dict[str, Any]:
    res: dict[str, Any] = {"name": cfg["name"], "suites": {}, "tasks": {}}
    if any(not (root / cfg[k] / "job.json").exists() for k in ("dev", "ext")):
        return res  # a run counts only when its job finished
    for suite, key in SUITES:
        run = root / cfg[key]
        try:
            if suite == "minerva":
                if not (run / "minerva/scored/scored.jsonl").exists():
                    continue
                rows, cwe = minerva_rows(run)
                res["cwe_penalty"] = {
                    "replies": cwe["rows"], "hit": cwe["hit"],
                    "theirs": 100 * st.mean(cwe["theirs"]) if cwe["theirs"] else None,
                    "theirs_without_penalty": (100 * st.mean(cwe["theirs_no_penalty"])
                                               if cwe["theirs_no_penalty"] else None)}
            else:
                if not list((run / suite).glob("predictions_seed*.jsonl")):
                    continue
                rows = runner_rows(run, suite)
        except FileNotFoundError:
            continue
        by: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by[r["task"]].append(r)
        tasks = {t: summarise(rs) for t, rs in sorted(by.items())}
        s = summarise(rows)
        s["all_task_mean"] = st.mean(v["all"] for v in tasks.values())
        parsed = [v["parsed"] for v in tasks.values() if not math.isnan(v["parsed"])]
        s["parsed_task_mean"] = st.mean(parsed) if parsed else float("nan")
        res["suites"][suite] = s
        res["tasks"][suite] = tasks
    return res


def f(x: float | None, d: int = 1) -> str:
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, default=COMPARE / "models.json")
    ap.add_argument("--eval-root", type=Path, default=EVAL)
    ap.add_argument("--out", type=Path, default=COMPARE)
    a = ap.parse_args(argv)
    cfgs = json.loads(a.models.read_text())
    models = [model_numbers(c, a.eval_root) for c in cfgs]
    base = next((m for m, c in zip(models, cfgs, strict=True) if c.get("arm") == "base"), None)
    md = ["# Format and length per model", "",
          ("Scores in percent. 'parsed' is the mean over replies that parsed; 'parsed vs base' "
           "compares that with base's parsed mean, so a gap that stays there is not format. "
           "Reasoning length is the hidden reasoning channel: characters, and Gemma tokens as "
           "the vLLM server counted them (usage.reasoning_tokens). Dev pools 3 sampling seeds; "
           "the other suites use seed 42. Sampling: thinking on, temperature 1.0, top_p 0.95, "
           "top_k 64, at most 16,384 new tokens. On MINERVA dev a parse failure means no "
           "\\boxed{} answer; their reward code still tries a fallback extraction there. "
           "Item mean pools all replies; task mean averages the per-task means with equal "
           "weight, as table.md does for Stage 3 dev, the Table 1 part and CTIBench. These "
           "numbers use the full item sets; table.md also gives the overlap-removed sets. The "
           "Table 1 part here uses our scorer; table.md and table3.md add their rules."), ""]
    md += ["## Format watch: mitigation empty answers and NER parse failures", "",
           ("Percent of replies, thinking on. Empty answer: the turn ended with no answer text "
            "(t14 pools 3 seeds; the others use seed 42); it includes replies cut at the token "
            "limit, which the per-suite truncated column counts separately (base's 2.3% on MINERVA "
            "mitigations is all truncation). NER: parse failures, and truncations at the token "
            "limit."), "",
           ("| model | t14 empty | AthenaBench RMS empty | MINERVA mitigations empty | "
            "APTNER parse fail | AnnoCTR parse fail | AZERG parse fail | NER truncated |"),
           "| --- |" + " ---: |" * 7]
    for m in models:
        tk = m["tasks"]

        def g(suite: str, task: str, key: str, tk: dict[str, Any] = tk) -> float | None:
            return (tk.get(suite) or {}).get(task, {}).get(key)

        ner = [tk.get("t1", {}).get(t) for t in ("aptner_ner", "annoctr_ner", "azerg_ner")]
        ner = [x for x in ner if x]
        ner_tr = (sum(x["trunc"] * x["n"] for x in ner) / sum(x["n"] for x in ner)) if ner else None
        if not tk:
            md.append(f"| {m['name']} | n/a |" + " |" * 6)
            continue
        md.append(f"| {m['name']} | {f(g('dev', 't14', 'empty'))} | "
                  f"{f(g('t1', 'athenabench_rms', 'empty'))} | "
                  f"{f(g('minerva', 'scenario_to_attack_mitigations', 'empty'))} | "
                  f"{f(g('t1', 'aptner_ner', 'parse_fail'))} | {f(g('t1', 'annoctr_ner', 'parse_fail'))} | "
                  f"{f(g('t1', 'azerg_ner', 'parse_fail'))} | {f(ner_tr)} |")
    md.append("")
    for suite, _ in SUITES:
        md += [f"## {SUITE_TITLE[suite]}", "",
               ("| model | items | all, item mean | all, task mean | parse fail | truncated | "
                "empty answer | parsed, item mean | parsed, task mean | parsed task mean vs base | "
                "reasoning chars median | p90 | reasoning tokens median | p90 |"),
               "| --- |" + " ---: |" * 13]
        for m in models:
            s = m["suites"].get(suite)
            if not s:
                md.append(f"| {m['name']} | n/a |" + " |" * 12)
                continue
            b = base["suites"].get(suite) if base else None
            dv = f(s["parsed_task_mean"] - b["parsed_task_mean"]) if b and m is not base else ""
            md.append(f"| {m['name']} | {s['n']} | {f(s['all'])} | {f(s['all_task_mean'])} | "
                      f"{f(s['parse_fail'])} | {f(s['trunc'])} | {f(s['empty'])} | "
                      f"{f(s['parsed'])} | {f(s['parsed_task_mean'])} | {dv} | "
                      f"{f(s['rchars_median'], 0)} | {f(s['rchars_p90'], 0)} | "
                      f"{f(s['rtok_median'], 0)} | {f(s['rtok_p90'], 0)} |")
        md.append("")
    md += ["## MINERVA CWE-mention penalty", "",
           (f"Where: {PENALTY_SITE}. When the split is not 'train' (their evaluation mode, which "
            "this harness uses, as their validation does), the CWE score (set F1 of the boxed "
            "CWE IDs against gold) is multiplied by expected / mentions, where expected is the "
            "number of distinct gold CWE IDs and mentions is the number of distinct CWE IDs "
            "matching CWE-\\d+ anywhere in the scored text, if mentions > expected. The scored "
            "text is the answer channel only: our serving splits off the reasoning, so CWE IDs "
            "named while reasoning are not counted. Tasks: cve_to_cwe and capec_example_to_cwe "
            "(240 items). 'Without penalty' undoes the multiplier on the replies it hit "
            "(capped at 1); it changes no other reply."), "",
           "| model | CWE replies | hit by the penalty | CWE-task mean, their code | without the penalty |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for m in models:
        c = m.get("cwe_penalty")
        if c:
            md.append(f"| {m['name']} | {c['replies']} | {c['hit']} | {f(c['theirs'])} | "
                      f"{f(c['theirs_without_penalty'])} |")
    md.append("")
    md += ["## Per task", ""]
    for m in models:
        md += [f"### {m['name']}", ""]
        for suite, _ in SUITES:
            ts = m["tasks"].get(suite)
            if not ts:
                continue
            bt = (base or {}).get("tasks", {}).get(suite, {})
            md += [f"{SUITE_TITLE[suite]}", "",
                   ("| task | items | all | parse fail | truncated | parsed | base parsed | "
                    "parsed vs base | reasoning chars median | p90 | tokens median | p90 |"),
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
            for t, s in ts.items():
                b = bt.get(t)
                bp = f(b["parsed"]) if b else ""
                dv = f(s["parsed"] - b["parsed"]) if b and m is not base else ""
                md.append(f"| {t} | {s['n']} | {f(s['all'])} | {f(s['parse_fail'])} | "
                          f"{f(s['trunc'])} | {f(s['parsed'])} | {bp} | {dv} | "
                          f"{f(s['rchars_median'], 0)} | {f(s['rchars_p90'], 0)} | "
                          f"{f(s['rtok_median'], 0)} | {f(s['rtok_p90'], 0)} |")
            md.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "format_and_length.md").write_text("\n".join(md) + "\n")
    (a.out / "format_and_length.json").write_text(json.dumps(
        {"penalty_site": PENALTY_SITE, "models": models}, indent=1) + "\n")
    print(f"wrote {a.out / 'format_and_length.md'} for {len(models)} models")


if __name__ == "__main__":
    main()
