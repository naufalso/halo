"""Stage 4 Task D, step 2: Gemma replies to the streamed general prompts (GPU job client).

Sends each selected prompt to the local vLLM server (thinking on through the server's
default chat template kwargs) and appends one row per reply to generations.jsonl.partial
as it arrives. A rerun skips (id, sample_idx) pairs already in the file, so a timeout
keeps finished work. Requests are shuffled (seeded) across the three sources, and all first replies
(sample_idx 0) go before the second math replies, so a timeout cuts extra math samples
first. Per-call seed is seed * 1000 + sample_idx, as in
cybercti.eval.

--preflight N sends N requests (mixed sources) to a separate file and checks that the
replies stop, carry reasoning and parse; the job stops if they do not.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

from cybercti.eval.runner import (
    _extract_message_content,
    _extract_reasoning,
    _extract_usage,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_general_common import build_messages, check_answer, read_jsonl


def load_jobs(
    prompt_dir: Path, n_math: int, math_format: str, chat_mode: str, seed: int
) -> list[dict[str, Any]]:
    jobs = []
    for split in ("math", "stem", "chat"):
        path = prompt_dir / f"prompts_{split}.jsonl"
        n = n_math if split == "math" else 1
        for row in read_jsonl(path):
            msgs = build_messages(row, math_format=math_format, chat_mode=chat_mode)
            for s in range(n):
                jobs.append({"row": row, "messages": msgs, "sample_idx": s})
    random.Random(seed).shuffle(jobs)
    # Every prompt's first reply is sent before any second math reply, so a cut at a
    # time limit loses extra math samples first, never whole prompts (stable sort).
    jobs.sort(key=lambda j: j["sample_idx"])
    return jobs


def run_one(client: OpenAI, job: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    row = job["row"]
    out: dict[str, Any] = {
        "id": row["id"],
        "task": row["task"],
        "source": row["source"],
        "sample_idx": job["sample_idx"],
        "messages": job["messages"],
        "reference": row.get("reference"),
        "ref_kind": row.get("ref_kind"),
    }
    t = time.time()
    try:
        resp = client.chat.completions.create(
            model=args.model,
            messages=job["messages"],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed * 1000 + job["sample_idx"],
            extra_body={"top_k": args.top_k, "top_p": args.top_p},
        )
        choice = resp.choices[0]
        out.update(
            content=_extract_message_content(resp),
            reasoning=_extract_reasoning(choice.message),
            finish_reason=choice.finish_reason,
            usage=_extract_usage(getattr(resp, "usage", None)),
            error=None,
        )
    except Exception as exc:  # noqa: BLE001
        out.update(content=None, reasoning=None, finish_reason=None, usage=None,
                   error=f"{type(exc).__name__}: {exc}")
    out["latency_s"] = round(time.time() - t, 2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-math", type=int, default=2)
    ap.add_argument("--math-format", choices=["json", "boxed"], default="boxed")
    ap.add_argument("--chat-mode", choices=["first_turn", "to_last_user"], default="first_turn")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--preflight", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs(args.prompt_dir, args.n_math, args.math_format, args.chat_mode, args.seed)
    client = OpenAI(base_url=args.base_url, api_key="local", max_retries=2, timeout=3600)

    if args.preflight:
        # Ten of each source, so every prompt kind and both formats are exercised.
        per: Counter = Counter()
        pick = []
        for j in jobs:
            if per[j["row"]["task"]] < args.preflight // 3 + 1:
                per[j["row"]["task"]] += 1
                pick.append(j)
        with ThreadPoolExecutor(max_workers=len(pick)) as pool:
            rows = list(pool.map(lambda j: run_one(client, j, args), pick))
        (args.out_dir / "preflight.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
        bad = Counter()
        for r in rows:
            if r["error"]:
                bad["error"] += 1
            if r["finish_reason"] != "stop":
                bad["not_stop"] += 1
            if not (r["reasoning"] or "").strip():
                bad["no_reasoning"] += 1
            if not (r["content"] or "").strip():
                bad["no_content"] += 1
            if r["ref_kind"] in ("math", "letter") and r["content"]:
                fmt = args.math_format if r["task"] == "general_math" else "boxed"
                res = check_answer(r["content"], r["reference"], fmt=fmt, ref_kind=r["ref_kind"])
                if res["pred"] is None:
                    bad["no_extracted_answer"] += 1
                bad["correct"] += bool(res["correct"])
        print(f"preflight n={len(rows)} {dict(bad)}", flush=True)
        # Hard failures: server errors, or no reasoning on most replies.
        if bad["error"] or bad["no_reasoning"] > len(rows) // 5:
            print("PREFLIGHT FAILED", flush=True)
            sys.exit(3)
        return

    partial = args.out_dir / "generations.jsonl.partial"
    done = set()
    if partial.exists():
        for line in partial.open(encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("error") is None:
                done.add((r["id"], r["sample_idx"]))
    todo = [j for j in jobs if (j["row"]["id"], j["sample_idx"]) not in done]
    print(f"jobs={len(jobs)} done={len(done)} todo={len(todo)}", flush=True)

    lock = threading.Lock()
    stats: Counter = Counter()
    t0 = time.time()
    with partial.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.concurrency) as pool:
        futs = [pool.submit(run_one, client, j, args) for j in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            with lock:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                fh.flush()
            stats["error" if r["error"] else (r["finish_reason"] or "none")] += 1
            if r["usage"]:
                stats["completion_tokens"] += r["usage"].get("completion_tokens") or 0
            if i % 200 == 0 or i == len(futs):
                el = time.time() - t0
                print(
                    f"[{time.strftime('%T')}] {i}/{len(futs)} {dict(stats)} "
                    f"tok/s={stats['completion_tokens'] / max(el, 1):.0f}",
                    flush=True,
                )
    summary = {"jobs": len(jobs), "previously_done": len(done), "this_run": dict(stats),
               "elapsed_s": round(time.time() - t0, 1), "args": {k: str(v) for k, v in vars(args).items()}}
    (args.out_dir / f"generate_summary_{int(t0)}.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
