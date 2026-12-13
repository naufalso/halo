"""Stage 4 mid-training (branch B): judge client for the rewrites. Paid API: run only
after the coordinator approves the row count and the cost.

For each row of a queue file (``judge_queue.jsonl`` or the calibration queue: source
record plus rewrite) asks a judge model on an OpenAI-compatible endpoint whether every
fact in the rewrite is supported by the source record. Default endpoint: the Mistral
API (DeepSeek V4.1 Flash, ``deepseek-v4-1-flash-1017``); Nebius serves the same model
(``--base-url https://api.studio.nebius.com/v1 --api-key-env NEBIUS_API_KEY --model
deepseek-ai/DeepSeek-V4.1-Flash-1017``). Writes one JSON row per judged rewrite to
``--out``; a rerun skips IDs already judged.

Safety: no call without ``--confirm-paid-api``; ``--dry-run`` prints one request and
the token estimate; ``--max-cost-usd`` stops new calls once the running cost (from the
returned usage and ``--price-in``/``--price-out`` per million tokens) reaches the cap.
The key is read from the environment variable named by ``--api-key-env`` and is never
printed; errors are logged by exception type only.

    python scripts/stage4_midtrain_judge.py --model deepseek-v4-1-flash-1017 \\
        --queue <dir>/judge_queue.jsonl --out <dir>/judged.jsonl --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SYSTEM = (
    "You check study material against its source. You get a source record from a "
    "security catalog or detection repository and a text written from it. Decide "
    "whether every factual statement in the text is supported by the source record. "
    "A statement is supported if the record states it or it follows directly from the "
    "record. General explanations of well-known security concepts are acceptable only "
    "if they do not add specific facts (identifiers, names, dates, versions, numbers, "
    "products, actors, mappings) that the record does not contain. Any wrong or "
    "unsupported specific fact makes the text unsupported."
)
USER_TEMPLATE = (
    "Source record:\n<<<\n{source}\n>>>\n\nText written from it:\n<<<\n{rewrite}\n>>>\n\n"
    "List each unsupported or wrong statement, quoting it briefly, then give the verdict. "
    'Reply with a single JSON object: {{"unsupported": ["..."], "verdict": "supported" or "unsupported"}}'
)
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_verdict(text: str) -> dict[str, Any]:
    m = _JSON_RE.search(text or "")
    if not m:
        return {"parsed": False}
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"parsed": False}
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in ("supported", "unsupported"):
        return {"parsed": False}
    return {"parsed": True, "verdict": verdict, "unsupported": obj.get("unsupported") or []}


def messages(r: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(source=r["source_record"], rewrite=r["rewrite"])},
    ]


def est_tokens(text: str) -> int:
    return int(len(text) / 3.6) + 1  # rough: about 3.6 characters per token for this text


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="judge model ID on the endpoint")
    ap.add_argument("--queue", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--base-url", default="https://api.mistral.ai/v1")
    ap.add_argument("--api-key-env", default="MISTRAL_API_KEY")
    ap.add_argument("--price-in", type=float, default=0.3, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=1.2, help="USD per million output tokens")
    ap.add_argument("--max-cost-usd", type=float, required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="judge only the first N (after shuffling with --seed)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--only-forms", default="", help="comma list; judge only these forms")
    ap.add_argument("--only-kinds", default="", help="comma list; judge only these seed kinds")
    ap.add_argument("--reuse", nargs="*", default=[], type=Path,
                    help="judged files of earlier runs (same model and prompt): their verdicts for queued IDs are copied, not re-requested")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--confirm-paid-api", action="store_true")
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in args.queue.open(encoding="utf-8") if l.strip()]
    if args.only_forms:
        rows = [r for r in rows if r["form"] in set(args.only_forms.split(","))]
    if args.only_kinds:
        rows = [r for r in rows if r["kind"] in set(args.only_kinds.split(","))]
    random.Random(args.seed).shuffle(rows)
    if args.limit:
        rows = rows[: args.limit]
    done: set[str] = set()
    if args.out.exists():
        done = {json.loads(l)["id"] for l in args.out.open(encoding="utf-8") if l.strip()}
    if args.reuse and not args.dry_run:
        want = {r["id"] for r in rows} - done
        args.out.parent.mkdir(parents=True, exist_ok=True)
        n_reused = 0
        with args.out.open("a", encoding="utf-8") as fh:
            for p in args.reuse:
                for l in p.open(encoding="utf-8"):
                    j = json.loads(l)
                    if j["id"] in want and j.get("judge_model") == args.model and j.get("parsed"):
                        j["reused_from"] = str(p)
                        fh.write(json.dumps(j, ensure_ascii=False) + "\n")
                        want.discard(j["id"])
                        done.add(j["id"])
                        n_reused += 1
        print(f"reused {n_reused} verdicts from {len(args.reuse)} earlier files", flush=True)
    todo = [r for r in rows if r["id"] not in done]
    in_est = sum(est_tokens(SYSTEM + USER_TEMPLATE + r["source_record"] + r["rewrite"]) for r in todo)
    print(
        f"{len(todo)} rows to judge with {args.model} at {args.base_url}; "
        f"about {in_est} input tokens (${in_est * args.price_in / 1e6:.2f} before output)",
        flush=True,
    )
    if args.dry_run or not todo:
        if todo:
            print(json.dumps({"model": args.model, "messages": messages(todo[0])}, indent=1, ensure_ascii=False)[:6000])
        return
    if not args.confirm_paid_api:
        sys.exit("Refusing to call a paid API without --confirm-paid-api (needs the coordinator's approval).")
    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit(f"{args.api_key_env} is not set")

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=key, timeout=600, max_retries=3)
    lock = threading.Lock()
    cost = {"usd": 0.0, "in": 0, "out": 0}
    stats: Counter[str] = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def judge(r: dict[str, Any]) -> dict[str, Any] | None:
        with lock:
            if cost["usd"] >= args.max_cost_usd:
                return None
        t = time.time()
        resp = client.chat.completions.create(
            model=args.model, messages=messages(r), temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        msg = resp.choices[0].message
        text = msg.content or ""
        out = {k: r.get(k) for k in ("id", "kind", "form", "expected", "perturbation")}
        out.update({"judge_model": args.model, "raw": text, "finish_reason": resp.choices[0].finish_reason})
        reasoning = getattr(msg, "reasoning_content", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning_content")
        out["has_reasoning"] = bool(reasoning)
        out.update(parse_verdict(text))
        u = resp.usage
        pin = getattr(u, "prompt_tokens", 0) or 0
        pout = getattr(u, "completion_tokens", 0) or 0
        out["usage"] = {"prompt_tokens": pin, "completion_tokens": pout}
        out["seconds"] = round(time.time() - t, 2)
        with lock:
            cost["in"] += pin
            cost["out"] += pout
            cost["usd"] = (cost["in"] * args.price_in + cost["out"] * args.price_out) / 1e6
        return out

    with args.out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.concurrency) as pool:
        futs = [pool.submit(judge, r) for r in todo]
        for fut in as_completed(futs):
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001 - any API failure becomes a recorded error
                stats["errors"] += 1
                print(f"error: {type(exc).__name__}", flush=True)
                continue
            if row is None:
                stats["skipped_cost_cap"] += 1
                continue
            stats[f"verdict_{row.get('verdict', 'unparsed')}"] += 1
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
    summary = {**stats, "input_tokens": cost["in"], "output_tokens": cost["out"], "usd": round(cost["usd"], 4)}
    print(json.dumps(summary), flush=True)
    (args.out.parent / (args.out.stem + "_summary.json")).write_text(json.dumps(summary, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
