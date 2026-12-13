"""Stage 5 comparison: token counts of SFT files in the Halo row format, per file and per task.

For each row: tokens of the full render under Halo's Gemma 4 training template (what the
model sees), and tokens of the final assistant turn's reasoning and content (the trained
text; Halo also trains the 4 to 6 header and channel tokens around them, which the bake
check counts exactly). Gemma 4 tokenizer from the local snapshot, run in .venv-vllm on a
compute node. Writes a JSON file with every number and prints a markdown table.

Usage: python scripts/stage5_count_sft_tokens.py --model <snapshot> --template <jinja> \
           --out <json> --file dart=<path> --file v1-tok25=<path> ...
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from transformers import AutoTokenizer

MAX_LEN = 16384


def pct(v: list[int], q: float) -> int:
    return v[min(len(v) - 1, int(q * len(v)))] if v else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--file", action="append", required=True, help="label=path")
    ap.add_argument("--seed", type=int, default=42, help="unused: counting is deterministic")
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    tpl = Path(args.template).read_text(encoding="utf-8")

    result = {"model": args.model, "template": args.template, "files": {}}
    for spec in args.file:
        label, path = spec.split("=", 1)
        rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
        renders = [tok.apply_chat_template(r["messages"], chat_template=tpl, tokenize=False) for r in rows]
        n_all = [len(x) for x in tok(renders, add_special_tokens=False)["input_ids"]]
        reas = [r["messages"][-1]["reasoning"] or "" for r in rows]
        cont = [r["messages"][-1]["content"] or "" for r in rows]
        n_reas = [len(x) for x in tok(reas, add_special_tokens=False)["input_ids"]]
        n_cont = [len(x) for x in tok(cont, add_special_tokens=False)["input_ids"]]
        per = collections.defaultdict(lambda: collections.Counter())
        for r, a, b, d in zip(rows, n_all, n_reas, n_cont, strict=True):
            t = per[r["task"]]
            t["rows"] += 1
            t["tokens"] += a
            t["reasoning"] += b
            t["content"] += d
            t["trained"] += b + d
            t["over_max_len"] += a > MAX_LEN
        tot = collections.Counter()
        for t in per.values():
            tot.update(t)
        s = sorted(n_all)
        sr = sorted(n_reas)
        result["files"][label] = {
            "path": path,
            "total": dict(tot),
            "length_p50_p90_p99_max": [pct(s, .5), pct(s, .9), pct(s, .99), s[-1] if s else 0],
            "reasoning_tokens_p50_p90": [pct(sr, .5), pct(sr, .9)],
            "reasoning_chars_median": sorted(len(x) for x in reas)[len(reas) // 2] if reas else 0,
            "packs_16384_at_least": -(-tot["tokens"] // MAX_LEN),
            "per_task": {k: dict(v) for k, v in sorted(per.items())},
        }
        print(f"\n## {label}: {path}")
        print(f"rows {tot['rows']:,}, tokens {tot['tokens']:,}, trained (reasoning + content) {tot['trained']:,} "
              f"({tot['trained'] / max(1, tot['tokens']):.1%}), reasoning {tot['reasoning']:,}, content {tot['content']:,}, "
              f"rows over {MAX_LEN} {tot['over_max_len']}, length p50/p90/p99/max {result['files'][label]['length_p50_p90_p99_max']}, "
              f"reasoning tokens p50/p90 {result['files'][label]['reasoning_tokens_p50_p90']}, "
              f"reasoning chars median {result['files'][label]['reasoning_chars_median']}")
        print("| Task | Rows | Tokens | Trained | Reasoning | Content |\n|---|---|---|---|---|---|")
        for k, v in sorted(per.items()):
            print(f"| {k} | {v['rows']:,} | {v['tokens']:,} | {v['trained']:,} | {v['reasoning']:,} | {v['content']:,} |")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
