#!/usr/bin/env python
"""Stage 5 smoke data: small SFT trace files and a raw-text timing corpus.

Reads Stage 4 sampling predictions (rows still being appended are fine: a truncated
last line is skipped), keeps passing replies, joins each to its prompt by item id and
writes rows in the Stage 4 SFT format:

    {"messages": [<prompt turns>, {"role": "assistant", "content": <reply>,
                  "reasoning": <thinking>}],
     "id": ..., "task": ..., "source": "r1", "sample_idx": n}

Outputs (under --out-dir):
    sft_50.jsonl       --n-small rows spread across tasks (render, mask and LoRA smoke)
    sft_1k.jsonl       --n-large rows spread across tasks (throughput timing only)
    rawtext.jsonl      {"text": ...} rows of ATT&CK catalog text (throughput timing only)
    manifest.json      seed, inputs, counts and the git commit

Standard library only. Runs on a CPU Slurm node.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
from collections import defaultdict


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def read_jsonl(path: str):
    """Yield parsed rows; skip a line that does not parse (a row still being written)."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def passing(row: dict, max_chars: int) -> bool:
    return (
        row.get("correct") is True
        and row.get("parse_failed") is False
        and row.get("finish_reason") == "stop"
        and not row.get("api_error")
        and not row.get("scorer_error")
        and isinstance(row.get("completion"), str)
        and row["completion"].strip() != ""
        and isinstance(row.get("reasoning"), str)
        and row["reasoning"].strip() != ""
        and len(row["completion"]) + len(row["reasoning"]) <= max_chars
    )


def spread_across_tasks(by_task: dict[str, list[dict]], n: int, rng: random.Random) -> list[dict]:
    """Round-robin over tasks (sorted), one passing sample per item id, until n rows."""
    pools = {}
    for task in sorted(by_task):
        rows = list(by_task[task])
        rng.shuffle(rows)
        seen, pool = set(), []
        for r in rows:
            if r["id"] not in seen:
                seen.add(r["id"])
                pool.append(r)
        pools[task] = pool
    out = []
    while len(out) < n and any(pools.values()):
        for task in sorted(pools):
            if pools[task] and len(out) < n:
                out.append(pools[task].pop())
    return out


def to_sft_row(pred: dict, prompt: list[dict], source: str) -> dict:
    messages = [{"role": m["role"], "content": m["content"]} for m in prompt]
    messages.append({"role": "assistant", "content": pred["completion"], "reasoning": pred["reasoning"]})
    return {
        "messages": messages,
        "id": pred["id"],
        "task": pred["task"],
        "source": source,
        "sample_idx": int(pred["sample_idx"]),
    }


def attack_texts(attack_json: str, min_chars: int):
    """Name plus description of every ATT&CK STIX object with a long enough description."""
    with open(attack_json, encoding="utf-8") as fh:
        bundle = json.load(fh)
    for obj in bundle.get("objects", []):
        desc = obj.get("description")
        if not isinstance(desc, str) or len(desc) < min_chars:
            continue
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        name = obj.get("name")
        yield f"{name}\n\n{desc}" if name else desc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="Stage 4 sampling run folder (shard_XX.jsonl + shard_XX-*/)")
    ap.add_argument("--attack-json", required=True, help="enterprise-attack.json for the raw-text timing corpus")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-small", type=int, default=50)
    ap.add_argument("--n-large", type=int, default=1000)
    ap.add_argument("--max-trace-chars", type=int, default=40000,
                    help="Skip traces longer than this (reply + reasoning) so no row exceeds max_length 16384")
    ap.add_argument("--raw-max-chars", type=int, default=14_000_000,
                    help="Stop the raw-text corpus at about this many characters (about 3.5M tokens)")
    ap.add_argument("--raw-min-chars", type=int, default=200)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    pred_files = sorted(glob.glob(os.path.join(args.run_dir, "shard_*-*", "predictions_seed*.jsonl*")))
    if not pred_files:
        raise SystemExit(f"no predictions under {args.run_dir}")

    by_task: dict[str, list[dict]] = defaultdict(list)
    n_rows = n_pass = 0
    for path in pred_files:
        for row in read_jsonl(path):
            n_rows += 1
            if passing(row, args.max_trace_chars):
                n_pass += 1
                by_task[row["task"]].append(row)

    large = spread_across_tasks(by_task, args.n_large, rng)
    small = large[: args.n_small] if len(large) >= args.n_small else large
    wanted = {r["id"] for r in large}

    prompts: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(os.path.join(args.run_dir, "shard_[0-9][0-9].jsonl"))):
        for item in read_jsonl(path):
            if item["id"] in wanted:
                prompts[item["id"]] = item["prompt"]
    missing = wanted - prompts.keys()
    if missing:
        raise SystemExit(f"{len(missing)} selected ids have no prompt in the shard files")

    def dump(rows, name):
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(to_sft_row(r, prompts[r["id"]], "r1"), ensure_ascii=False) + "\n")
        return path

    dump(small, "sft_50.jsonl")
    dump(large, "sft_1k.jsonl")

    raw_path = os.path.join(args.out_dir, "rawtext.jsonl")
    raw_docs = raw_chars = 0
    with open(raw_path, "w", encoding="utf-8") as fh:
        for text in attack_texts(args.attack_json, args.raw_min_chars):
            if raw_chars >= args.raw_max_chars:
                break
            fh.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            raw_docs += 1
            raw_chars += len(text)

    def task_counts(rows):
        counts: dict[str, int] = defaultdict(int)
        for r in rows:
            counts[r["task"]] += 1
        return dict(sorted(counts.items()))

    manifest = {
        "git_commit": git_commit(),
        "seed": args.seed,
        "run_dir": os.path.abspath(args.run_dir),
        "prediction_files": pred_files,
        "attack_json": os.path.abspath(args.attack_json),
        "prediction_rows_read": n_rows,
        "passing_rows": n_pass,
        "passing_by_task": {t: len(v) for t, v in sorted(by_task.items())},
        "sft_50": {"rows": len(small), "by_task": task_counts(small)},
        "sft_1k": {"rows": len(large), "by_task": task_counts(large)},
        "rawtext": {"docs": raw_docs, "chars": raw_chars, "note": "timing only, not training data"},
        "filters": {"correct": True, "parse_failed": False, "finish_reason": "stop",
                    "max_trace_chars": args.max_trace_chars},
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(json.dumps({k: manifest[k] for k in ("prediction_rows_read", "passing_rows", "sft_50", "sft_1k", "rawtext")},
                     indent=2))


if __name__ == "__main__":
    main()
