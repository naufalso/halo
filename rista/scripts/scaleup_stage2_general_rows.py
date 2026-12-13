"""SFT Stage 2 general rows from GPU Job B (Gemma 4 thinking-on replies to the 40k general prompts).

Reads outputs/scaleup/sft_stage2_general/shard_*/raw.jsonl and writes rows in the Stage 4 SFT
row format (id, task, source, sample_idx; messages with role, content and reasoning), which
scripts/stage4_assemble_sft.py and scripts/stage4_token_cap.py read. Kept: finish_reason
"stop", no error, a non-empty reply and non-empty reasoning, and prompt turns with roles
system and user only (multi-turn prompts are dropped, as the
assembler takes single-turn rows). Replies cut at max_tokens ("length") are dropped.

Tasks follow the token cap's three general groups: science is general_stem, math_notool is
general_math, every other domain (chat, safety, instruction_following, conversational_agent,
terminal_agent) is general_chat. The domain stays in `source`.

Usage: python scripts/scaleup_stage2_general_rows.py \
    --raw 'outputs/scaleup/sft_stage2_general/shard_*/raw.jsonl' --out <file.jsonl>
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path

TASK_BY_DOMAIN = {"science": "general_stem", "math_notool": "general_math"}
# The assembler and the Halo bake take single-turn rows: prompt turns are system and user only.
ROLES = {"system", "user"}


def to_row(r: dict) -> tuple[dict | None, str]:
    """The SFT row of one raw record, or None and the reason it is dropped."""
    if r.get("error") or r.get("finish_reason") != "stop":
        return None, f"finish_{r.get('finish_reason') or 'error'}"
    content = (r.get("content") or "").strip()
    reasoning = (r.get("reasoning") or "").strip()
    if not content:
        return None, "empty_reply"
    if not reasoning:
        return None, "empty_reasoning"
    prompt = r.get("messages") or []
    if not prompt or prompt[-1].get("role") != "user":
        return None, "prompt_not_ending_in_user"
    if any(m.get("role") not in ROLES for m in prompt):
        return None, "multi_turn_or_other_role"
    msgs = [{"role": m["role"], "content": m.get("content") or "", "reasoning": None} for m in prompt]
    msgs.append({"role": "assistant", "content": content, "reasoning": reasoning})
    domain = r.get("domain") or "unknown"
    row = {
        "messages": msgs,
        "id": r["id"],
        "task": TASK_BY_DOMAIN.get(domain, "general_chat"),
        "source": f"{r.get('dataset', '')}|{domain}|gemma-4-26B-A4B-it",
        "sample_idx": 0,
    }
    return row, "kept"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="outputs/scaleup/sft_stage2_general/shard_*/raw.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    paths = sorted(glob.glob(args.raw))
    if not paths:
        raise SystemExit(f"no file matches {args.raw}")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; not overwriting")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reasons: collections.Counter = collections.Counter()
    by_domain: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    seen: set[str] = set()
    with open(args.out, "w", encoding="utf-8") as fh:
        for p in paths:
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["id"] in seen:
                        reasons["duplicate_id"] += 1
                        continue
                    seen.add(r["id"])
                    row, why = to_row(r)
                    reasons[why] += 1
                    by_domain[r.get("domain") or "unknown"][why] += 1
                    if row is not None:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "inputs": paths,
        "out": str(args.out),
        "reasons": dict(reasons),
        "by_domain": {d: dict(c) for d, c in sorted(by_domain.items())},
    }
    args.out.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["reasons"]))


if __name__ == "__main__":
    main()
