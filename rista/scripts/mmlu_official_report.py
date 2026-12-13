"""Report of the official-form MMLU-Pro runs next to the JSON-prompt runs, CPU only.

Reads, per run, the files written by scripts/mmlu_official_score.py in --dir
(<run>.json and <run>.items.jsonl, every key of RUNS that is present: RISTA, Gemma base, v5, RISTA-PoC, MT-v2 and
SFT Stage 1, thinking off and on) and the JSON-prompt rescore files of scripts/mmlu_full_report.py
(item_lenient_reasoning: lenient scores of the JSON-prompt run, which fall back to the reasoning text).
Writes <dir>/tables.md: a settings note; accuracy with 1 SE, including the 2,048-token sensitivity figure (every
reply over 2,048 completion tokens counted wrong) and the figure that also reads the reasoning text; the
official-form minus JSON-form difference (paired over items), both reply only and like for like (official side
also falls back to the reasoning text); reply length; extraction failures; and the base minus RISTA gap under each
prompt (paired over items).

Usage (CPU node, .venv):
  python scripts/mmlu_official_report.py [--dir outputs/coordinator/mmlu_official]
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESCORE = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/coordinator/mmlu_full/rescore")
RUNS = {  # key: (label, mode, rescore file of the JSON-prompt run)
    "rista_off": ("RISTA", "off", "mmlu_full_rista_grpo200_off.json"),
    "base_off": ("Gemma base", "off", "mmlu_full_base_off.json"),
    "rista_on": ("RISTA", "on", "mmlu_full_rista_grpo200_on.json"),
    "base_on": ("Gemma base", "on", "mmlu_full_base_on+retry.json"),
    "v5_off": ("v5", "off", "mmlu_full_v5_off.json"),
    "v5_on": ("v5", "on", "mmlu_full_v5_on+retry.json"),
    "poc_off": ("RISTA-PoC", "off", "mmlu_full_rista_off.json"),
    "poc_on": ("RISTA-PoC", "on", "mmlu_full_rista_on+retry.json"),
    "mt_v2_off": ("MT-v2", "off", "mmlu_full_mt_v2_off.json"),
    "mt_v2_on": ("MT-v2", "on", "mmlu_full_mt_v2_on.json"),
    "s1_off": ("SFT Stage 1", "off", "mmlu_full_s1_off.json"),
    "s1_on": ("SFT Stage 1", "on", "mmlu_full_s1_on.json"),
}
SETTINGS = ("Settings: official TIGER-Lab prompt and answer extraction, but our generation settings: chat template "
            "(one user turn), temperature 1.0 sampling (top_p 0.95, top_k 64, seed 42) and at most 16,384 new tokens. "
            "The official script uses greedy decoding and at most 2,048 new tokens, so these are not official-setting "
            "scores. The column \"cap 2,048\" counts every reply with more than 2,048 completion tokens as wrong, a "
            "sensitivity figure for the shorter official budget (for thinking-on runs the count includes the reasoning "
            "tokens). The JSON-prompt score is lenient and falls back to the reasoning text; the official reply-only "
            "score does not, so the like-for-like comparison is the column that also reads the reasoning text.")


def load(d: Path, key: str):
    f = d / f"{key}.json"
    if not f.exists():
        return None
    items = {}
    for ln in (d / f"{key}.items.jsonl").read_text().split("\n"):
        if ln.strip():
            r = json.loads(ln)
            items[r["id"]] = r
    js = json.loads((RESCORE / RUNS[key][2]).read_text())["item_lenient_reasoning"]
    return json.loads(f.read_text()), items, js


def paired(a: list[float], b: list[float]) -> tuple[float, float]:
    d = [x - y for x, y in zip(a, b, strict=True)]
    return statistics.fmean(d) * 100, statistics.stdev(d) / math.sqrt(len(d)) * 100


def pm(p: float, s: float) -> str:
    return f"{p*100:.2f} ± {s*100:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=REPO / "outputs/coordinator/mmlu_official")
    args = ap.parse_args()
    data = {k: v for k in RUNS if (v := load(args.dir, k)) is not None}
    md = ["| Model | Mode | Prompt | Accuracy % (strict) | Accuracy % (official random fill) | Strict, cap 2,048 % | "
          "Replies over 2,048 tokens (correct) | Incl. reasoning text % | Mean reply tokens | Median | "
          "Extraction failures | Truncated | API errors |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    diffs = ["| Model | Mode | JSON prompt, lenient incl. reasoning % | Official prompt % (strict, reply only) | "
             "Official minus JSON, points | Official incl. reasoning % | Official incl. reasoning minus JSON "
             "(like for like), points |", "|---|---|---|---|---|---|---|"]
    for k, (res, items, js) in data.items():
        label, mode, _ = RUNS[k]
        ids = list(items)
        jacc = [float(js[i]) for i in ids]
        oacc = [float(items[i]["strict_ok"]) for i in ids]
        racc = [float(items[i]["ok_reasoning"]) for i in ids]
        n = len(ids)
        pj = statistics.fmean(jacc)
        md.append(f"| {label} | {mode} | official 5-shot CoT | {pm(res['strict'], res['strict_se'])} | "
                  f"{pm(res['official'], res['official_se'])} | {pm(res['cap2048'], res['cap2048_se'])} | "
                  f"{res['over_2048']} ({res['over_2048_correct']}) | {pm(res['with_reasoning'], res['with_reasoning_se'])} | "
                  f"{res['tokens_mean']:.0f} | {res['tokens_median']:.0f} | "
                  f"{res['extraction_failures']} | {res['truncated']} | {res['api_errors'] + res['missing']} |")
        md.append(f"| {label} | {mode} | JSON prompt, lenient incl. reasoning | {pj*100:.2f} ± {math.sqrt(pj*(1-pj)/n)*100:.2f} "
                  "| | | | | | | | | |")
        dm, ds = paired(oacc, jacc)
        rm, rs = paired(racc, jacc)
        diffs.append(f"| {label} | {mode} | {pj*100:.2f} | {res['strict']*100:.2f} | {dm:+.2f} ± {ds:.2f} | "
                     f"{res['with_reasoning']*100:.2f} | {rm:+.2f} ± {rs:.2f} |")
    gaps = ["| Mode | Prompt | Base % | RISTA % | Base minus RISTA, points |", "|---|---|---|---|---|"]
    for mode in ("off", "on"):
        if f"base_{mode}" in data and f"rista_{mode}" in data:
            (_, bi, bj), (_, ri, rj) = data[f"base_{mode}"], data[f"rista_{mode}"]
            ids = list(bi)
            for name, key in (("JSON, lenient incl. reasoning", None), ("official (strict)", "strict_ok"),
                              ("official, cap 2,048", "cap_ok"), ("official incl. reasoning", "ok_reasoning")):
                if key is None:
                    b, r = [float(bj[i]) for i in ids], [float(rj[i]) for i in ids]
                else:
                    b, r = [float(bi[i][key]) for i in ids], [float(ri[i][key]) for i in ids]
                dm, ds = paired(b, r)
                gaps.append(f"| {mode} | {name} | {statistics.fmean(b)*100:.2f} | {statistics.fmean(r)*100:.2f} | {dm:+.2f} ± {ds:.2f} |")
    rules = ["| Model | Mode | Rule 1 (answer is) | Rule 2 (Answer:) | Rule 3 (last letter) | None | Cut at Question: | "
             "Empty reply, reasoning present | Reasoning fallback: rule 1 / 2 / 3 / none | Correct by fallback |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for k, (res, _, _) in data.items():
        r, f = res["rules"], res["reasoning_fallback_rules"]
        rules.append(f"| {RUNS[k][0]} | {RUNS[k][1]} | {r.get('first', 0)} | {r.get('answer_colon', 0)} | {r.get('last_letter', 0)} | "
                     f"{r.get('none', 0)} | {res['cut_at_question']} | {res['empty_with_reasoning']} | "
                     f"{f.get('first', 0)} / {f.get('answer_colon', 0)} / {f.get('last_letter', 0)} / {f.get('none', 0)} | "
                     f"{res['reasoning_fallback_correct']} |")
    out = [SETTINGS, "", "## Accuracy", "", *md, "", "## Official minus JSON prompt, paired over items", "", *diffs, "",
           "## Base minus RISTA gap under each prompt, paired over items", "", *gaps, "",
           "## Which extraction rule fired (official form)", "", *rules, ""]
    (args.dir / "tables.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
