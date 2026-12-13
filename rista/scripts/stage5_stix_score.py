"""Score the AZERG-format subtasks (MINERVA's AnnoCTR and AZERG columns) from saved replies.

Metrics are our reading; MINERVA does not state them: T1 entity set F1 (names split on '|',
whitespace-normalised and lowercased, both empty = 1), T2 to T4 exact match (T2 entity type and
T3 YES/NO upper-cased, T4 relation label lower-cased). The benchmark column is the unweighted
mean of its four subtask means.

Parsing (strict, the scored one): the expected tag in the reply content only (not the
reasoning); no tag, or several tags with different values, is a parse failure scored 0. A
lenient parse is reported as a diagnostic only: strict, else the last \\boxed{...}, else the
reply with any tags stripped. Standard errors are clustered by source passage (T2 to T4 items
of one passage are correlated); paired differences use the same clustering.

Usage:
  stage5_stix_score.py score --items stix_items.jsonl --preds predictions_seed42.jsonl --out DIR
  stage5_stix_score.py selftest --items stix_items.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TAGS = {"1": "entities", "2": "entity_type", "3": "related", "4": "label"}
_WS = re.compile(r"\s+")
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def kind(task: str) -> str:
    return task.rsplit("_t", 1)[1]


def tag_value(text: str, tag: str) -> str | None:
    vals = {v.strip() for v in re.findall(rf"<{tag}>(.*?)</{tag}>", text or "", re.DOTALL)}
    return vals.pop() if len(vals) == 1 else None


def lenient_value(text: str, tag: str) -> str:
    v = tag_value(text, tag)
    if v is not None:
        return v
    boxed = _BOXED.findall(text or "")
    if boxed:
        return boxed[-1].strip()
    return re.sub(r"</?\w+>", "", text or "").strip()


def norm_names(v: str) -> set[str]:
    return {_WS.sub(" ", x).strip().lower() for x in v.split("|") if x.strip()}


def score_one(task: str, value: str | None, gold_out: str) -> float:
    k = kind(task)
    gold = tag_value(gold_out, TAGS[k])
    if gold is None:
        raise ValueError(f"gold without its tag: {gold_out!r}")
    if value is None:
        return 0.0
    if k == "1":
        p, g = norm_names(value), norm_names(gold)
        if not p and not g:
            return 1.0
        return 2 * len(p & g) / (len(p) + len(g)) if p and g else 0.0
    if k in ("2", "3"):
        return float(_WS.sub(" ", value).strip().upper() == gold.strip().upper())
    return float(_WS.sub(" ", value).strip().lower() == gold.strip().lower())


def cluster_mean_se(vals: dict[str, float], cluster: dict[str, str]) -> tuple[float, float, int]:
    """Mean over items and its cluster-robust SE (clusters = passages)."""
    n = len(vals)
    if not n:
        return float("nan"), float("nan"), 0
    mean = sum(vals.values()) / n
    sums: dict[str, float] = defaultdict(float)
    for i, v in vals.items():
        sums[cluster[i]] += v - mean
    g = len(sums)
    var = sum(s * s for s in sums.values()) / (n * n)
    if g > 1:
        var *= g / (g - 1)
    return mean, math.sqrt(var), g


def summarize(rows: dict[str, dict[str, Any]], items: list[dict[str, Any]], key: str = "score") -> dict[str, Any]:
    cluster = {it["id"]: it["passage_id"] for it in items}
    by_task: dict[str, dict[str, float]] = defaultdict(dict)
    for it in items:
        if it["id"] in rows:
            by_task[it["task"]][it["id"]] = rows[it["id"]][key]
    out: dict[str, Any] = {"tasks": {}, "benchmarks": {}}
    for task, vals in sorted(by_task.items()):
        m, se, g = cluster_mean_se(vals, cluster)
        out["tasks"][task] = {"items": len(vals), "passages": g, "mean": m, "se": se,
                              "parse_fail": sum(1 for i in vals if rows[i]["parse_failed"]) / len(vals)}
    for bench in sorted({it["data_source"] for it in items}):
        ts = [t for t in out["tasks"] if t.startswith(bench)]
        if len(ts) == 4:
            out["benchmarks"][bench] = {
                "mean": sum(out["tasks"][t]["mean"] for t in ts) / 4,
                "se": math.sqrt(sum(out["tasks"][t]["se"] ** 2 for t in ts)) / 4,
                "items": sum(out["tasks"][t]["items"] for t in ts)}
    return out


def cmd_score(a: argparse.Namespace) -> None:
    items = read_jsonl(a.items)
    gold = {it["id"]: it for it in items}
    preds = {r["id"]: r for r in read_jsonl(a.preds)}
    rows: dict[str, dict[str, Any]] = {}
    for i, it in gold.items():
        p = preds.get(i)
        text = (p or {}).get("completion") or ""
        tag = TAGS[kind(it["task"])]
        v = tag_value(text, tag)
        rows[i] = {"id": i, "task": it["task"], "passage_id": it["passage_id"],
                   "score": score_one(it["task"], v, it["ground_truth"]),
                   "lenient": score_one(it["task"], lenient_value(text, tag), it["ground_truth"]),
                   "parse_failed": v is None, "missing": p is None,
                   "finish_reason": (p or {}).get("finish_reason"),
                   "reasoning_tokens": ((p or {}).get("usage") or {}).get("reasoning_tokens")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "scored.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    summ = summarize(rows, items)
    summ["lenient"] = summarize(rows, items, "lenient")["benchmarks"]
    summ["missing"] = sum(1 for r in rows.values() if r["missing"])
    summ["truncated"] = sum(1 for r in rows.values() if r["finish_reason"] == "length")
    summ["majority_baseline"] = majority(items)
    (a.out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    for t, s in summ["tasks"].items():
        print(f"{t}: {100 * s['mean']:.1f} (2 SE {200 * s['se']:.1f}, {s['items']} items, "
              f"{s['passages']} passages, parse fail {100 * s['parse_fail']:.1f}%)")
    for b, s in summ["benchmarks"].items():
        print(f"{b}: {100 * s['mean']:.1f} (2 SE {200 * s['se']:.1f}); lenient {100 * summ['lenient'][b]['mean']:.1f}")


def majority(items: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for task in sorted({it["task"] for it in items}):
        k = kind(task)
        if k not in ("3", "4"):
            continue
        golds = Counter(tag_value(it["ground_truth"], TAGS[k]) for it in items if it["task"] == task)
        lab, n = golds.most_common(1)[0]
        out[task] = {"label": lab, "accuracy": n / sum(golds.values())}
    return out


def cmd_selftest(a: argparse.Namespace) -> None:
    items = read_jsonl(a.items)
    rows = {it["id"]: {"score": score_one(it["task"], tag_value(it["ground_truth"], TAGS[kind(it["task"])]),
                                         it["ground_truth"]), "parse_failed": False} for it in items}
    s = summarize(rows, items)
    bad = {t: v["mean"] for t, v in s["tasks"].items() if v["mean"] != 1.0}
    print("gold as prediction:", {t: round(100 * v["mean"], 1) for t, v in s["tasks"].items()})
    print("majority baselines:", {t: f"{v['label']} {100 * v['accuracy']:.1f}" for t, v in majority(items).items()})
    if bad:
        raise SystemExit(f"self-test failed: {bad}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("score")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("selftest")
    p.add_argument("--items", type=Path, required=True)
    a = ap.parse_args(argv)
    {"score": cmd_score, "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    main()
