"""Zero-overlap check across the scale-up v2 stages: RLVR v2 items, SFT Stage 2 rows, SFT Stage 1 rows.

For every pair of named files, counts shared item IDs and shared prompt texts (the last user
turn, whitespace collapsed and lower-cased). SFT rows give `id` and `messages`; RLVR items give
`id` and `prompt` (a message list) or `messages`. Rows of general tasks (task starting with
"general") are skipped, since their IDs and prompts come from separate zero-overlap pools.
Exits with status 1 if any pair shares an ID or a prompt, and writes the counts and up to 20
example IDs per pair as JSON.

Usage: python scripts/scaleup_check_stage_overlap.py --file rlvr=<jsonl> --file stage2=<jsonl> \
    --file stage1=<jsonl> [--file stage1_cc=<jsonl>] --out <report.json>
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

WS = re.compile(r"\s+")


def prompt_text(r: dict) -> str | None:
    msgs = r.get("messages") or r.get("prompt") or []
    users = [m.get("content") or "" for m in msgs if m.get("role") == "user"]
    if not users:
        return None
    return WS.sub(" ", users[-1]).strip().lower()


def load(path: Path) -> tuple[dict[str, str], dict[str, str], int]:
    """id -> id and prompt -> id maps of the non-general rows, and the number of rows read."""
    ids: dict[str, str] = {}
    prompts: dict[str, str] = {}
    n = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            if str(r.get("task", "")).startswith("general"):
                continue
            rid = str(r["id"])
            ids[rid] = rid
            p = prompt_text(r)
            if p:
                prompts.setdefault(p, rid)
    return ids, prompts, n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", action="append", required=True, help="name=path, at least two")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    named = dict(f.split("=", 1) for f in args.file)
    if len(named) < 2:
        raise SystemExit("give at least two --file name=path")
    data = {k: load(Path(v)) for k, v in named.items()}
    report: dict = {"files": named, "rows": {k: d[2] for k, d in data.items()},
                    "checked_rows": {k: len(d[0]) for k, d in data.items()}, "pairs": {}}
    bad = False
    for a, b in itertools.combinations(sorted(data), 2):
        id_hits = sorted(set(data[a][0]) & set(data[b][0]))
        pr_hits = sorted(set(data[a][1]) & set(data[b][1]))
        report["pairs"][f"{a}|{b}"] = {
            "shared_ids": len(id_hits),
            "shared_prompts": len(pr_hits),
            "example_ids": id_hits[:20],
            "example_prompt_ids": [[data[a][1][p], data[b][1][p]] for p in pr_hits[:20]],
        }
        bad |= bool(id_hits or pr_hits)
    report["zero_overlap"] = not bad
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: v[kk] for kk in ("shared_ids", "shared_prompts")}
                      for k, v in report["pairs"].items()}))
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
