"""Mitigation tasks with thinking on and thinking off, for rows of compare/models.json that
name a thinking-off run ("thinkoff": run name).

Items: Stage 3 dev t14 (300 items, 3 sampling seeds, averaged per item), AthenaBench RMS
(300 items, seed 42) and MINERVA dev scenario_to_attack_mitigations (220 items, seed 42; also
the items of the frozen clean set). Thinking on comes from the row's main runs, thinking off
from its thinkoff run (same items, same sampling, enable_thinking false per request).
Per model and mode: mean score (our scorer; MINERVA items with their reward code), 2 SE,
parse failure rate, median reasoning tokens, and from rms_errors_*.json the gold IDs missed and
the replies whose IDs all lie in the technique's catalog list. Paired differences (same items):
thinking off minus on per model, and each row minus its comparator in the same mode.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Any

EVAL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
COMPARE = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare")
TASKS = (("t14", "dev", "Stage 3 dev t14"), ("athenabench_rms", "t1", "AthenaBench RMS"),
         ("minerva_mit", "minerva", "MINERVA dev mitigations"),
         ("minerva_mit_clean", "minerva", "MINERVA dev mitigations, clean set"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def per_item(run: Path, task: str, clean: set[str]) -> dict[str, dict[str, float]] | None:
    """item id -> {score, pf, rtok}, averaged over seeds."""
    acc: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    if task.startswith("minerva_mit"):
        sp = run / "minerva/scored/scored.jsonl"
        if not sp.exists():
            return None
        preds = {(r["id"], int(r["seed"])): r for r in read_jsonl(run / "minerva/predictions_seed42.jsonl")}
        for s in read_jsonl(sp):
            if s["task"] != "scenario_to_attack_mitigations":
                continue
            if task.endswith("clean") and s["id"] not in clean:
                continue
            p = preds[(s["id"], int(s["seed"]))]
            rt = (p.get("usage") or {}).get("reasoning_tokens") or 0
            acc[s["id"]].append((float(s["theirs"]), float(bool(s["no_box"])), float(rt)))
    else:
        part = "dev" if task == "t14" else "t1"
        files = sorted((run / part).glob("predictions_seed*.jsonl"))
        if not files:
            return None
        for f in files:
            for r in read_jsonl(f):
                if r["task"] != task:
                    continue
                rt = (r.get("usage") or {}).get("reasoning_tokens") or 0
                acc[r["id"]].append((float(r.get("score") or 0), float(bool(r.get("parse_failed"))), float(rt)))
    if not acc:
        return None
    return {i: {"score": st.mean(v[0] for v in vs), "pf": st.mean(v[1] for v in vs),
                "rtok": st.median(v[2] for v in vs)} for i, vs in acc.items()}


def summ(items: dict[str, dict[str, float]]) -> dict[str, float]:
    xs = [v["score"] for v in items.values()]
    se = st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return {"n": len(xs), "mean": 100 * st.mean(xs), "se2": 200 * se,
            "pf": 100 * st.mean(v["pf"] for v in items.values()),
            "rtok_median": st.median(v["rtok"] for v in items.values())}


def paired(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]]) -> tuple[float, float, int]:
    ids = sorted(set(a) & set(b))
    d = [a[i]["score"] - b[i]["score"] for i in ids]
    se = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return 100 * st.mean(d), 200 * se, len(d)


def errors(run: Path, task: str) -> dict[str, Any] | None:
    name = {"t14": "rms_errors_t14.json", "athenabench_rms": "rms_errors_athenabench_rms.json"}.get(task)
    p = run / name if name else None
    if not p or not p.exists():
        return None
    e = json.loads(p.read_text())
    c = e["classes"]
    return {"missed": c.get("c_missed", 0) + c.get("a_named_only", 0), "named_only": c.get("a_named_only", 0),
            "wrong": c.get("b_wrong", 0), "in_list": e["pred_inside_technique_list"], "gold_ids": e["gold_ids"]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, default=COMPARE / "models.json")
    ap.add_argument("--eval-root", type=Path, default=EVAL)
    ap.add_argument("--clean-set", type=Path, default=COMPARE / "overlap/clean_set_v1.txt")
    ap.add_argument("--out", type=Path, default=COMPARE)
    a = ap.parse_args(argv)
    clean = {ln.strip() for ln in a.clean_set.read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    cfgs = [c for c in json.loads(a.models.read_text()) if c.get("thinkoff")]
    data: dict[str, Any] = {}
    for c in cfgs:
        modes = {"on": (a.eval_root / c["dev"], a.eval_root / c["ext"]),
                 "off": (a.eval_root / c["thinkoff"], a.eval_root / c["thinkoff"])}
        if any(not (r / "job.json").exists() for pair in modes.values() for r in pair):
            continue  # a run counts only when its job finished
        d: dict[str, Any] = {}
        for mode, (dev, ext) in modes.items():
            for task, part, _ in TASKS:
                run = dev if part == "dev" else ext
                items = per_item(run, task, clean)
                if items is not None:
                    d[(mode, task)] = {"items": items, "summary": summ(items), "errors": errors(run, task)}
        data[c["dev"]] = {"cfg": c, "d": d}
    md = ["# Mitigation tasks, thinking on and off", "",
          ("Scores in percent: our scorer on t14 and AthenaBench RMS (set F1), their reward code on "
           "MINERVA dev scenario_to_attack_mitigations (220 items; clean = items in "
           f"{a.clean_set.name}). t14 averages 3 sampling seeds per item; the others use seed 42. "
           "Thinking on: the row's main runs (server default enable_thinking true). Thinking off: "
           "enable_thinking false per request, same items and sampling. 2 SE over items. Missed = "
           "gold IDs not in the answer (named in the reasoning or not), from rms_errors_*.json "
           "(seed 42); in list = replies whose IDs all belong to the technique's catalog list."), ""]
    for task, _, title in TASKS:
        md += [f"## {title}", "",
               ("| model | mode | items | score (2 SE) | parse fail | reasoning tokens median | "
                "missed gold IDs (named only) | wrong IDs | replies in list | off minus on (2 SE) |"),
               "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for m in data.values():
            for mode in ("on", "off"):
                x = m["d"].get((mode, task))
                if not x:
                    continue
                s, e = x["summary"], x["errors"]
                diff = ""
                if mode == "off" and ("on", task) in m["d"]:
                    dv, se, _n = paired(x["items"], m["d"][("on", task)]["items"])
                    diff = f"{dv:+.1f} ({se:.1f})"
                es = (f"{e['missed']} of {e['gold_ids']} ({e['named_only']}) | {e['wrong']} | {e['in_list']}"
                      if e else " | | ")
                md.append(f"| {m['cfg']['name']} | {mode} | {s['n']} | {s['mean']:.1f} ({s['se2']:.1f}) | "
                          f"{s['pf']:.1f} | {s['rtok_median']:.0f} | {es} | {diff} |")
        md.append("")
    md += ["## Paired against the comparator, same mode (points, 2 SE)", "",
           "| row minus comparator | mode | " + " | ".join(t[2] for t in TASKS) + " |",
           "| --- | --- |" + " ---: |" * len(TASKS)]
    for key, m in data.items():
        comps = m["cfg"].get("comparator") or []
        comps = [comps] if isinstance(comps, str) else comps
        for comp in comps:
            if comp not in data:
                continue
            for mode in ("on", "off"):
                cells = []
                for task, _, _ in TASKS:
                    x, y = m["d"].get((mode, task)), data[comp]["d"].get((mode, task))
                    if x and y:
                        dv, se, _n = paired(x["items"], y["items"])
                        cells.append(f"{dv:+.1f} ({se:.1f})")
                    else:
                        cells.append("n/a")
                md.append(f"| {key} minus {comp} | {mode} | " + " | ".join(cells) + " |")
    md.append("")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "mitigation_modes.md").write_text("\n".join(md) + "\n")
    out = {k: {"name": v["cfg"]["name"], **{f"{mo}:{t}": {"summary": x["summary"], "errors": x["errors"]}
                                            for (mo, t), x in v["d"].items()}} for k, v in data.items()}
    (a.out / "mitigation_modes.json").write_text(json.dumps(out, indent=1) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
