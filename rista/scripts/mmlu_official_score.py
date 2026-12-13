"""Score saved replies to the official-form MMLU-Pro prompt with the official TIGER-Lab extraction. No model calls.

Replies come from a harness run whose items were built by scripts/build_mmlu_pro_official.py
(<run>/mmlu_full/predictions_seed42.jsonl). The harness JSON scorer is not used here. Extraction is the one in
evaluate_from_local.py of github.com/TIGER-AI-Lab/MMLU-Pro, applied to the reply text (completion; the separate
reasoning text of a thinking-on run is not read):
  1. first match of  answer is \\(?([A-J])\\)?   (re.search, case sensitive);
  2. else  .*[aA]nswer:\\s*([A-J])  ;
  3. else the last standalone letter A to J of the text (pattern \\b[A-J]\\b(?!.*\\b[A-J]\\b), DOTALL);
  4. else no prediction.
The official run stops generation at "Question:"; the harness has no stop string, so a reply is cut at its first
"Question:" before extraction.
Accuracies, all over all 12,032 items:
  strict   = no prediction, an API error or a missing reply counts as wrong (the headline number);
  official = no prediction is replaced by a random option index, as in the official save_res. The expected value
             matches the official one but the exact draws differ: here random.Random(12345) is drawn once per
             failure, categories sorted, items in dataset order within a category, while the official script seeds
             once and its eval_cot calls save_res twice per subject, so the RNG advances twice per subject;
  cap2048  = strict, but every reply with more than 2,048 completion tokens counts as wrong. A sensitivity figure for
             the official generation limit (max_new_tokens 2,048, greedy); our runs sample at temperature 1.0 with up to
             16,384 new tokens, so this is not the official setting, only a bound on the effect of the longer budget;
  with_reasoning = strict, but when the reply has no extractable answer the same extraction is applied to the
             separate reasoning text (cut at "Question:" too). Like for like with the JSON-prompt lenient score,
             which also falls back to the reasoning text.
SE = sqrt(p(1-p)/n) over items. With --json-rescore (a rescore JSON of the JSON-prompt run, key
item_lenient_reasoning: lenient, incl. reasoning) the paired differences official strict minus JSON prompt and
official with_reasoning minus JSON prompt (like for like) are added.

Usage (CPU node, .venv):
  python scripts/mmlu_official_score.py --items mmlu_pro_official_full.jsonl --preds predictions_seed42.jsonl \\
      --out result.json [--json-rescore outputs/coordinator/mmlu_full/rescore/mmlu_full_X.json]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

LETTERS = "ABCDEFGHIJKLMNOP"
OFFICIAL_MAX_NEW_TOKENS = 2048


def extract_answer(text: str) -> tuple[str | None, str]:
    """(letter or None, which rule fired: first, answer_colon, last_letter, none)."""
    m = re.search(r"answer is \(?([A-J])\)?", text)
    if m:
        return m.group(1), "first"
    m = re.search(r".*[aA]nswer:\s*([A-J])", text)
    if m:
        return m.group(1), "answer_colon"
    m = re.search(r"\b[A-J]\b(?!.*\b[A-J]\b)", text, re.DOTALL)
    if m:
        return m.group(0), "last_letter"
    return None, "none"


def cut_at_stop(text: str) -> str:
    """The official generation stops at the string "Question:"."""
    i = text.find("Question:")
    return text if i < 0 else text[:i]


def n_options(prompt: str) -> int:
    """Number of options of the test item: the lettered lines after the last "Options:\\n"."""
    tail = prompt[prompt.rfind("Options:\n") + len("Options:\n"):]
    return len(re.findall(r"^[A-P]\. ", tail, re.M))


def se(p: float, n: int) -> float:
    return math.sqrt(p * (1 - p) / n) if n else float("nan")


def score(items: list[dict], preds: dict[str, dict], json_scores: dict[str, float] | None = None) -> dict:
    rows = []
    for idx, it in enumerate(items):
        prompt = it["prompt"][-1]["content"]
        p = preds.get(it["id"])
        gold = json.loads(it["answer"])["choice"]
        row = {"id": it["id"], "idx": idx, "category": it["meta"]["extra"]["category"], "gold": gold,
               "n_opt": n_options(prompt), "missing": p is None, "api_error": bool(p and p.get("api_error")),
               "finish": p.get("finish_reason") if p else None,
               "tokens": (p.get("usage") or {}).get("completion_tokens") if p else None,
               "pred": None, "rule": "none", "cut": False, "pred_reasoning": None, "rule_reasoning": None,
               "empty_with_reasoning": bool(p and not (p.get("completion") or "").strip() and (p.get("reasoning") or "").strip())}
        if p is not None and not p.get("api_error"):
            text = p.get("completion") or ""
            row["cut"] = "Question:" in text
            row["pred"], row["rule"] = extract_answer(cut_at_stop(text))
            row["pred_reasoning"] = row["pred"]
            if row["pred"] is None and str(p.get("reasoning") or "").strip():
                row["pred_reasoning"], row["rule_reasoning"] = extract_answer(cut_at_stop(str(p["reasoning"])))
        if LETTERS.index(gold) >= row["n_opt"]:
            raise SystemExit(f"{it['id']}: gold {gold} is beyond the {row['n_opt']} parsed options")
        row["strict_ok"] = row["pred"] == gold
        row["ok_reasoning"] = row["pred_reasoning"] == gold
        row["over_cap"] = row["tokens"] is not None and row["tokens"] > OFFICIAL_MAX_NEW_TOKENS
        row["cap_ok"] = row["strict_ok"] and not row["over_cap"]
        rows.append(row)
    # Official random fill, in the official order (categories sorted, dataset order inside a category).
    rng = random.Random(12345)
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    for cat in sorted(by_cat):
        for r in by_cat[cat]:
            if r["pred"] is None:
                r["official_ok"] = rng.randint(0, r["n_opt"] - 1) == LETTERS.index(r["gold"])
            else:
                r["official_ok"] = r["strict_ok"]
    n = len(rows)
    strict = sum(r["strict_ok"] for r in rows) / n
    official = sum(r["official_ok"] for r in rows) / n
    cap = sum(r["cap_ok"] for r in rows) / n
    with_r = sum(r["ok_reasoning"] for r in rows) / n
    toks = [r["tokens"] for r in rows if r["tokens"] is not None]
    res = {
        "items": n, "replies": sum(not r["missing"] for r in rows),
        "api_errors": sum(r["api_error"] for r in rows), "missing": sum(r["missing"] for r in rows),
        "strict": strict, "strict_se": se(strict, n), "official": official, "official_se": se(official, n),
        "cap2048": cap, "cap2048_se": se(cap, n),
        "over_2048": sum(r["over_cap"] for r in rows),
        "over_2048_correct": sum(r["over_cap"] and r["strict_ok"] for r in rows),
        "with_reasoning": with_r, "with_reasoning_se": se(with_r, n),
        "reasoning_fallback_rules": dict(Counter(r["rule_reasoning"] for r in rows if r["rule_reasoning"])),
        "reasoning_fallback_correct": sum(r["ok_reasoning"] and not r["strict_ok"] for r in rows),
        "extraction_failures": sum(r["pred"] is None and not r["missing"] and not r["api_error"] for r in rows),
        "rules": dict(Counter(r["rule"] for r in rows)),
        "truncated": sum(r["finish"] == "length" for r in rows),
        "cut_at_question": sum(r["cut"] for r in rows),
        "empty_with_reasoning": sum(r["empty_with_reasoning"] for r in rows),
        "tokens_mean": statistics.fmean(toks) if toks else None,
        "tokens_median": statistics.median(toks) if toks else None,
        "per_category": {c: {"n": len(v), "strict": sum(r["strict_ok"] for r in v) / len(v)} for c, v in sorted(by_cat.items())},
    }
    if json_scores is not None:
        d = [float(r["strict_ok"]) - float(json_scores[r["id"]]) for r in rows]
        d2 = [float(r["ok_reasoning"]) - float(json_scores[r["id"]]) for r in rows]
        res["json_prompt"] = {"acc": statistics.fmean(json_scores[r["id"]] for r in rows),
                              "diff_strict_vs_json": statistics.fmean(d), "diff_se": statistics.stdev(d) / math.sqrt(n),
                              "diff_with_reasoning_vs_json": statistics.fmean(d2),
                              "diff_with_reasoning_se": statistics.stdev(d2) / math.sqrt(n)}
    return res, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--json-rescore", type=Path, default=None)
    ap.add_argument("--items-out", type=Path, default=None,
                    help="per-item JSONL: pred, rule, strict_ok, official_ok, tokens, cap_ok, ok_reasoning")
    args = ap.parse_args()
    items = [json.loads(ln) for ln in args.items.read_text(encoding="utf-8").split("\n") if ln.strip()]
    preds = {}
    for ln in args.preds.read_text(encoding="utf-8").split("\n"):
        if ln.strip():
            d = json.loads(ln)
            preds[str(d["id"])] = d
    js = None
    if args.json_rescore:
        js = json.loads(args.json_rescore.read_text())["item_lenient_reasoning"]
    res, rows = score(items, preds, js)
    if args.items_out:
        keep = ("id", "category", "gold", "pred", "rule", "strict_ok", "official_ok", "tokens", "over_cap", "cap_ok",
                "pred_reasoning", "rule_reasoning", "ok_reasoning")
        args.items_out.write_text("".join(json.dumps({k: r[k] for k in keep}) + "\n" for r in rows))
    args.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_category"}))


if __name__ == "__main__":
    main()
