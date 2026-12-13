"""Scale-Up SFT Stage 2: generate Gemma 4 thinking-on replies for 40k general prompts.

Reads ``data/raw/scaleup/general/sft_stage2_general_prompts.jsonl``, normalizes
each prompt conversation for Gemma's chat template (single leading system message,
``tool`` turns converted to ``[Tool Output]`` user turns, consecutive same-role
turns merged, strictly user-starting and user-ending), shards deterministically,
and appends replies to ``<out-dir>/raw.jsonl``.
"""

from __future__ import annotations

import argparse
import hashlib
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cybercti.eval.runner import (
    _extract_message_content,
    _extract_reasoning,
    _extract_usage,
)
from cybercti.provenance import git_info, sha256_file

DEFAULT_PROMPTS_PATH = Path("data/raw/scaleup/general/sft_stage2_general_prompts.jsonl")
DEFAULT_MODEL = "google/gemma-4-26B-A4B-it"
STAGE2_DOMAINS: tuple[str, ...] = (
    "instruction_following",
    "chat",
    "science",
    "math_notool",
    "conversational_agent",
    "terminal_agent",
    "safety",
)


def stable_seed(text: str, base_seed: int) -> int:
    """Deterministic per-item sampling seed from item ID and base seed."""
    digest = hashlib.sha256(f"{base_seed}:{text}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def normalize_messages_with_reason(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, str]] | None, str | None]:
    """Normalize arbitrary chat turns into a valid Gemma user-ending conversation."""
    if not isinstance(messages, list) or not messages:
        return None, "empty_messages"

    sys_parts: list[str] = []
    merged: list[dict[str, str]] = []
    for raw in messages:
        if not isinstance(raw, dict):
            return None, "invalid_turn_type"
        role = raw.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return None, f"unsupported_role:{role}"
        content = raw.get("content")
        if content is None:
            content = ""
        elif not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if not content.strip():
            continue
        if role == "system":
            sys_parts.append(content.strip())
            continue
        norm_role = "user" if role == "tool" else str(role)
        norm_content = f"[Tool Output]\n{content}" if role == "tool" else content
        if merged and merged[-1]["role"] == norm_role:
            merged[-1]["content"] = f"{merged[-1]['content']}\n\n{norm_content}"
        else:
            merged.append({"role": norm_role, "content": norm_content})

    if not merged:
        return None, "no_non_system_turns"
    if merged[0]["role"] != "user":
        return None, "starts_with_assistant"
    if merged[-1]["role"] != "user":
        return None, "does_not_end_with_user"

    out: list[dict[str, str]] = []
    if sys_parts:
        out.append({"role": "system", "content": "\n\n".join(sys_parts)})
    out.extend(merged)
    return out, None


def normalize_messages_for_gemma(
    messages: list[dict[str, Any]],
) -> list[dict[str, str]] | None:
    """Return Gemma-compatible messages or None when conversation cannot end on user."""
    normalized, _ = normalize_messages_with_reason(messages)
    return normalized


def iter_stage2_requests(
    prompts_path: Path,
    *,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load, normalize, deterministically shuffle, and prepare Stage-2 requests."""
    requests: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    with prompts_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            norm_msgs, reason = normalize_messages_with_reason(row.get("messages") or [])
            if norm_msgs is None:
                skip_reasons[reason or "unnormalizable"] += 1
                continue
            requests.append(
                {
                    "id": row["id"],
                    "domain": row.get("domain", "unknown"),
                    "source": row.get("source", ""),
                    "generator": row.get("generator", ""),
                    "license": row.get("license", "nvidia-open-model-license"),
                    "dataset": row.get("dataset", ""),
                    "messages": norm_msgs,
                    "seed": stable_seed(str(row["id"]), seed),
                }
            )
    random.Random(seed).shuffle(requests)
    return requests, dict(skip_reasons)


def shard_requests(
    requests: list[dict[str, Any]],
    *,
    shard_index: int,
    num_shards: int,
) -> list[dict[str, Any]]:
    """Select requests belonging to ``shard_index`` out of ``num_shards``."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {num_shards}")
    if not (0 <= shard_index < num_shards):
        raise ValueError(f"shard_index {shard_index} out of range [0, {num_shards})")
    return [r for i, r in enumerate(requests) if i % num_shards == shard_index]


def select_stratified_preflight(
    requests: list[dict[str, Any]],
    count: int,
    domains: tuple[str, ...] = STAGE2_DOMAINS,
) -> list[dict[str, Any]]:
    """Pick up to ``count`` requests spread round-robin across all domains."""
    if count <= 0 or not requests:
        return []
    by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in domains}
    extra: list[dict[str, Any]] = []
    for req in requests:
        d = str(req.get("domain", ""))
        if d in by_dom:
            by_dom[d].append(req)
        else:
            extra.append(req)

    picked: list[dict[str, Any]] = []
    idx = 0
    order = [*domains]
    if extra:
        by_dom["__extra__"] = extra
        order.append("__extra__")
    cursors = dict.fromkeys(order, 0)
    while len(picked) < count:
        progressed = False
        for d in order:
            c = cursors[d]
            if c < len(by_dom[d]):
                picked.append(by_dom[d][c])
                cursors[d] = c + 1
                progressed = True
                if len(picked) >= count:
                    break
        if not progressed:
            break
        idx += 1
    return picked


def _effective_max_tokens(
    messages: list[dict[str, str]],
    requested_max_tokens: int,
    max_model_len: int = 32_768,
) -> int:
    """Keep max_tokens at requested_max_tokens unless prompt chars approach context limit."""
    total_chars = sum(len(m["content"]) for m in messages)
    # Conservative 3 chars/token reserve + 512-token chat-template margin avoids HTTP 400 overflow.
    est_prompt_tokens = total_chars // 3 + 512
    headroom = max_model_len - est_prompt_tokens
    if headroom < requested_max_tokens:
        return max(512, headroom)
    return requested_max_tokens


def run_one_request(
    client: OpenAI,
    req: dict[str, Any],
    *,
    model: str,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
) -> dict[str, Any]:
    """Send one chat completion request to local vLLM and return normalized result row."""
    t0 = time.time()
    out: dict[str, Any] = {
        "id": req["id"],
        "domain": req["domain"],
        "source": req["source"],
        "generator": req["generator"],
        "license": req["license"],
        "dataset": req["dataset"],
        "seed": req["seed"],
        "messages": req["messages"],
    }
    eff_max_tokens = _effective_max_tokens(req["messages"], max_tokens)
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=req["messages"],  # type: ignore[arg-type]
            temperature=temperature,
            top_p=top_p,
            max_tokens=eff_max_tokens,
            seed=req["seed"],
            extra_body={"top_k": top_k},
        )
        choice = resp.choices[0]
        out.update(
            model=model,
            content=_extract_message_content(resp),
            reasoning=_extract_reasoning(choice.message),
            finish_reason=choice.finish_reason,
            usage=_extract_usage(getattr(resp, "usage", None)),
            error=None,
            status_code=200,
        )
    except Exception as exc:  # noqa: BLE001
        status_code = getattr(exc, "status_code", None)
        out.update(
            model=model,
            content=None,
            reasoning=None,
            finish_reason=None,
            usage=None,
            error=f"{type(exc).__name__}: {exc}",
            status_code=status_code,
        )
    out["latency_s"] = round(time.time() - t0, 2)
    return out


def _load_done_ids(raw_path: Path) -> set[str]:
    done: set[str] = set()
    if not raw_path.exists():
        return done
    with raw_path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if obj.get("error") is None and obj.get("id"):
                done.add(str(obj["id"]))
    return done


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--prompts-jsonl", type=Path, default=DEFAULT_PROMPTS_PATH)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--deadline-min", type=float, default=330.0)
    ap.add_argument("--preflight", type=int, default=0)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_requests, skip_reasons = iter_stage2_requests(args.prompts_jsonl, seed=args.seed)
    shard_reqs = shard_requests(
        all_requests, shard_index=args.shard_index, num_shards=args.num_shards
    )
    client = OpenAI(base_url=args.base_url, api_key="local", max_retries=2, timeout=3600)

    if args.preflight > 0:
        pick = select_stratified_preflight(shard_reqs, args.preflight)
        with ThreadPoolExecutor(max_workers=max(1, len(pick))) as pool:
            rows = list(
                pool.map(
                    lambda r: run_one_request(
                        client,
                        r,
                        model=args.model,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        top_k=args.top_k,
                        max_tokens=args.max_tokens,
                    ),
                    pick,
                )
            )
        preflight_path = args.out_dir / "preflight.jsonl"
        preflight_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )
        bad: Counter[str] = Counter()
        for r in rows:
            if r.get("error"):
                bad["error"] += 1
                if r.get("status_code") == 400 or "400" in str(r["error"]):
                    bad["http_400"] += 1
            if not (r.get("reasoning") or "").strip():
                bad["no_reasoning"] += 1
            if not (r.get("content") or "").strip():
                bad["no_content"] += 1
            if r.get("finish_reason") != "stop":
                bad["not_stop"] += 1
        print(
            f"[Preflight] n={len(rows)} domains={dict(Counter(r['domain'] for r in rows))} "
            f"bad={dict(bad)}",
            flush=True,
        )
        if not rows or bad["error"] or bad["http_400"] or bad["no_reasoning"] > len(rows) // 5:
            print("PREFLIGHT FAILED", flush=True)
            sys.exit(3)
        return

    raw_path = args.out_dir / "raw.jsonl"
    done = _load_done_ids(raw_path)
    todo = [r for r in shard_reqs if r["id"] not in done]
    commit, dirty = git_info()
    run_info = {
        "script": "scripts/scaleup_gen_stage2_general.py",
        "script_sha256": sha256_file(Path(__file__)),
        "prompts_jsonl": str(args.prompts_jsonl),
        "prompts_sha256": sha256_file(args.prompts_jsonl),
        "git_commit": commit,
        "git_dirty": dirty,
        "seed": args.seed,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "model": args.model,
        "max_tokens": args.max_tokens,
        "concurrency": args.concurrency,
        "total_valid_requests": len(all_requests),
        "skipped_normalization": skip_reasons,
        "requests_in_shard": len(shard_reqs),
        "already_done": len(done),
        "todo": len(todo),
        "by_domain": dict(Counter(r["domain"] for r in shard_reqs)),
    }
    (args.out_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[Shard {args.shard_index}/{args.num_shards}] total={len(shard_reqs)} "
        f"done={len(done)} todo={len(todo)} skipped_norm={skip_reasons}",
        flush=True,
    )

    t0 = time.time()
    stop_at = t0 + args.deadline_min * 60 if args.deadline_min else None
    lock = threading.Lock()
    stats: Counter[str] = Counter()

    def _submit_one(req: dict[str, Any]) -> dict[str, Any] | None:
        if stop_at and time.time() > stop_at:
            return None
        return run_one_request(
            client,
            req,
            model=args.model,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
        )

    with raw_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.concurrency) as pool:
        futs = [pool.submit(_submit_one, r) for r in todo]
        for idx, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            if row is None:
                stats["skipped_deadline"] += 1
                continue
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            if row["error"]:
                stats["error"] += 1
                if stats["error"] <= 20:
                    print(f"error ({row['id']}): {row['error'][:300]}", flush=True)
            else:
                stats[row["finish_reason"] or "none"] += 1
            if row.get("usage"):
                stats["completion_tokens"] += row["usage"].get("completion_tokens") or 0
            if idx % 200 == 0 or idx == len(futs):
                el = time.time() - t0
                print(
                    f"[{time.strftime('%T')}] {idx}/{len(futs)} {dict(stats)} "
                    f"tok/s={stats['completion_tokens'] / max(el, 1):.0f}",
                    flush=True,
                )

    summary = {
        "requests_in_shard": len(shard_reqs),
        "previously_done": len(done),
        "this_run": dict(stats),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out_dir / f"summary_{int(t0)}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
