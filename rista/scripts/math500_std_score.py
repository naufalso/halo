"""Score saved MATH-500 replies to the standard boxed prompt with the last \\boxed{...}. No model calls.

Replies come from a harness run whose items were built by scripts/build_math500_std.py
(<run>/mmlu_full/predictions_seed42.jsonl; the part is named mmlu_full because the file is fed through the
MMLU_FULL_MANIFEST override). The harness JSON scorer is not used. For each reply:
  1. the last non-empty \\boxed{...} of the reply text (balanced braces; "\\boxed 5" also counts) is the predicted
     answer; a reply without one is an extraction failure and counts as wrong (headline, "strict");
  2. the answer is compared with the gold answer by score_math_exact of src/cybercti/scoring/benchmarks.py, the
     checker of the harness math_exact scorer (the MATH authors' string equivalence, our canonical form, numbers);
  3. a second figure ("with reasoning") also reads the last \\boxed{...} of the separate reasoning text when the
     reply has none (thinking-on runs whose reply was cut or left empty).
Accuracy SE = sqrt(p(1-p)/n) over the 500 items. With --json-rescore (a rescore JSON of the JSON-prompt run, key
math500.item_lenient_reasoning: lenient, falls back to the reasoning text, item scores averaged over its seeds)
the paired differences standard strict minus JSON prompt and standard "with reasoning" minus JSON prompt (like for
like, both sides read the reasoning text when the reply has no answer) and their SEs are added.

Usage (CPU node, .venv, PYTHONPATH=src):
  python scripts/math500_std_score.py --items outputs/coordinator/math500_std/math500_std.jsonl \\
      --preds <run>/mmlu_full/predictions_seed42.jsonl --out result.json [--items-out items.jsonl] [--json-rescore FILE]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path

BOXED = re.compile(r"\\boxed(?:\s*\{|[ \t]+(?=[^\s{]))")
BARE = re.compile(r"[^\s$]+")


def boxed_all(text: str) -> list[str]:
    """Contents of every \\boxed{...} with balanced braces and every \\boxed 5 style answer, in order."""
    out = []
    for m in BOXED.finditer(text):
        if text[m.end() - 1] == "{":
            depth, k = 1, m.end()
            while k < len(text) and depth:
                depth += {"{": 1, "}": -1}.get(text[k], 0)
                k += 1
            if depth == 0:
                out.append(text[m.end():k - 1].strip())
        else:  # "\boxed 5" (the MATH reference code also accepts it): up to the next space or "$"
            b = BARE.match(text, m.end())
            if b:
                out.append(b.group(0))
    return out


def boxed_last(text: str) -> str | None:
    """The last non-empty boxed answer, or None. An empty last \\boxed{} falls back to the one before it."""
    found = [c for c in boxed_all(text) if c]
    return found[-1] if found else None


def se(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n) if n else float("nan")


def score(items: list[dict], preds: dict[str, dict], json_scores: dict[str, float] | None = None):
    from cybercti.schema import Item
    from cybercti.scoring.benchmarks import score_math_exact

    rows = []
    for raw in items:
        item = Item.model_validate(raw)
        p = preds.get(item.id)
        row = {"id": item.id, "missing": p is None, "api_error": bool(p and p.get("api_error")),
               "finish": p.get("finish_reason") if p else None,
               "tokens": (p.get("usage") or {}).get("completion_tokens") if p else None,
               "pred": None, "pred_reasoning": None, "ok": False, "ok_reasoning": False}
        if p is not None and not p.get("api_error"):
            row["pred"] = boxed_last(p.get("completion") or "")
            row["pred_reasoning"] = row["pred"] or boxed_last(str(p.get("reasoning") or ""))
        for key, flag in (("pred", "ok"), ("pred_reasoning", "ok_reasoning")):
            if row[key] is not None:
                row[flag] = bool(score_math_exact(item, {"answer": row[key]})[2])
        rows.append(row)
    n = len(rows)
    acc = sum(r["ok"] for r in rows) / n
    acc_r = sum(r["ok_reasoning"] for r in rows) / n
    toks = [r["tokens"] for r in rows if r["tokens"] is not None]
    res = {
        "items": n, "api_errors": sum(r["api_error"] for r in rows), "missing": sum(r["missing"] for r in rows),
        "strict": acc, "strict_se": se(acc, n), "with_reasoning": acc_r, "with_reasoning_se": se(acc_r, n),
        "extraction_failures": sum(r["pred"] is None and not r["missing"] and not r["api_error"] for r in rows),
        "truncated": sum(r["finish"] == "length" for r in rows),
        "tokens_mean": statistics.fmean(toks) if toks else None,
        "tokens_median": statistics.median(toks) if toks else None,
    }
    if json_scores is not None:
        d = [float(r["ok"]) - float(json_scores[r["id"]]) for r in rows]
        d2 = [float(r["ok_reasoning"]) - float(json_scores[r["id"]]) for r in rows]
        res["json_prompt"] = {"acc": statistics.fmean(float(json_scores[r["id"]]) for r in rows),
                              "diff": statistics.fmean(d), "diff_se": statistics.stdev(d) / math.sqrt(n),
                              "diff_with_reasoning": statistics.fmean(d2),
                              "diff_with_reasoning_se": statistics.stdev(d2) / math.sqrt(n)}
    return res, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--items-out", type=Path, default=None)
    ap.add_argument("--json-rescore", type=Path, default=None)
    args = ap.parse_args()
    items = [json.loads(ln) for ln in args.items.read_text(encoding="utf-8").split("\n") if ln.strip()]
    preds = {}
    for ln in args.preds.read_text(encoding="utf-8").split("\n"):
        if ln.strip():
            d = json.loads(ln)
            preds[str(d["id"])] = d
    js = json.loads(args.json_rescore.read_text())["math500"]["item_lenient_reasoning"] if args.json_rescore else None
    res, rows = score(items, preds, js)
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    if args.items_out:
        args.items_out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
