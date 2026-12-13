"""Release check for the picked RL checkpoint: prompt renders and a short served eval.

The thinking-on evals served the checkpoint with ``--tokenizer <base snapshot>`` and
``--default-chat-template-kwargs '{"enable_thinking": true}'``, so prompts came from the
base Gemma 4 hub template with thinking switched on by the server. The release ships the
hub template with ``enable_thinking | default(true)`` as ``chat_template.jinja``. This tool
checks that the two give the same prompts and that the served release folder scores like
the eval run.

Subcommands (run with the vLLM venv, which carries transformers; never on the login node):
  subset   pick the first K items per task by the harness rank sha256("<seed>:<task>:<id>")
  render   render every eval prompt as the eval did and with the release defaults
  tokenize ask a running vLLM server (/tokenize) for its prompt ids and compare
  compare  paired score delta of a new prediction file against reference runs

Usage:
  python scripts/release_check.py subset --src RUN/inputs/dev/subset --k 16 --seed 42 --out DIR
  python scripts/release_check.py render --eval-tokenizer BASE --release-dir REL \\
      --ckpt-dir CKPT --runs RUN1 RUN2 --out render.json
  python scripts/release_check.py tokenize --base-url URL --model ckpt --eval-tokenizer BASE \\
      --runs RUN1 RUN2 --out tokenize.json
  python scripts/release_check.py compare --new NEW/predictions_seed42.jsonl \\
      --ref REF/dev/predictions_seed42.jsonl --yardstick REF/dev/predictions_seed43.jsonl --out cmp.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_items(runs: list[Path]) -> list[tuple[str, Path, dict[str, Any]]]:
    """Every item of every inputs/<part>/subset/*.jsonl of the given eval runs."""
    out = []
    for run in runs:
        for path in sorted(run.glob("inputs/*/subset/*.jsonl")):
            part = path.parent.parent.name
            for row in read_jsonl(path):
                out.append((f"{run.name}/{part}", path, row))
    return out


def run_prompt_tokens(runs: list[Path]) -> dict[tuple[str, str], int]:
    """usage.prompt_tokens per (run/part, id) from the seed 42 predictions the server wrote."""
    got: dict[tuple[str, str], int] = {}
    for run in runs:
        for path in sorted(run.glob("*/predictions_seed42.jsonl")):
            key = f"{run.name}/{path.parent.name}"
            for row in read_jsonl(path):
                usage = row.get("usage") or {}
                if usage.get("prompt_tokens") is not None:
                    got[(key, row["id"])] = int(usage["prompt_tokens"])
    return got


def as_parts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The message shape vLLM hands the template when it detects the 'openai' content format."""
    return [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]


def plain(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def first_diff(a: str, b: str) -> dict[str, Any]:
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return {"offset": i, "a": a[max(0, i - 80): i + 80], "b": b[max(0, i - 80): i + 80]}


def cmd_subset(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for path in sorted(args.src.glob("*.jsonl")):
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [json.loads(line) for line in lines]
        rank = [hashlib.sha256(f"{args.seed}:{r['task']}:{r['id']}".encode()).hexdigest() for r in rows]
        keep = set(sorted(range(len(rows)), key=lambda i: rank[i])[: args.k])
        picked = [lines[i] for i in range(len(rows)) if i in keep]
        (args.out / path.name).write_text("\n".join(picked) + "\n", encoding="utf-8")
        total += len(picked)
        print(f"{path.name}: {len(picked)} of {len(rows)}")
    print(f"total {total}")


def cmd_render(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tok_eval = AutoTokenizer.from_pretrained(str(args.eval_tokenizer))
    tok_rel = AutoTokenizer.from_pretrained(str(args.release_dir))
    tok_ckpt = AutoTokenizer.from_pretrained(str(args.ckpt_dir))
    items = run_items(args.runs)
    served = run_prompt_tokens(args.runs)

    def render(tok: Any, msgs: list[dict[str, Any]], **kw: Any) -> str:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)

    def ids(tok: Any, text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"]

    checks = {
        # name: (description, render a, render b)
        "eval_vs_release_parts": "eval (base template, enable_thinking=true, openai parts) vs release default (parts)",
        "eval_vs_release_strings": "eval (base template, enable_thinking=true, string content) vs release default (strings)",
        "off_base_vs_release": "enable_thinking=false: base template vs release template (strings)",
        "off_base_vs_release_parts": "enable_thinking=false: base template vs release template (parts)",
        "eval_vs_rl_template": "eval render vs the checkpoint's RL rollout template, no kwargs (parts)",
        "parts_vs_strings_release": "release default: openai parts vs string content",
    }
    same = dict.fromkeys(checks, 0)
    ids_same = 0
    tok_count_match = 0
    tok_count_checked = 0
    tok_count_mismatch: list[dict[str, Any]] = []
    tok_count_strings_match = 0
    diffs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_source: dict[str, int] = defaultdict(int)
    n_system = 0
    tools_seen = 0
    example: dict[str, Any] = {}
    for key, path, row in items:
        msgs = row["prompt"]
        per_source[key] += 1
        n_system += int(bool(msgs) and msgs[0]["role"] == "system")
        tools_seen += int("tools" in row or any("tool_calls" in m for m in msgs))
        p, s = as_parts(msgs), plain(msgs)
        a_parts = render(tok_eval, p, enable_thinking=True)
        a_str = render(tok_eval, s, enable_thinking=True)
        b_parts = render(tok_rel, p)
        b_str = render(tok_rel, s)
        off_base = render(tok_eval, s, enable_thinking=False)
        off_rel = render(tok_rel, s, enable_thinking=False)
        off_base_p = render(tok_eval, p, enable_thinking=False)
        off_rel_p = render(tok_rel, p, enable_thinking=False)
        rl = render(tok_ckpt, p)
        pairs = {
            "eval_vs_release_parts": (a_parts, b_parts),
            "eval_vs_release_strings": (a_str, b_str),
            "off_base_vs_release": (off_base, off_rel),
            "off_base_vs_release_parts": (off_base_p, off_rel_p),
            "eval_vs_rl_template": (a_parts, rl),
            "parts_vs_strings_release": (b_parts, b_str),
        }
        for name, (x, y) in pairs.items():
            if x == y:
                same[name] += 1
            elif len(diffs[name]) < 3:
                diffs[name].append({"source": key, "id": row["id"], **first_diff(x, y)})
        a_ids = ids(tok_eval, a_parts)
        if a_ids == ids(tok_rel, b_parts):
            ids_same += 1
        got = served.get((key, row["id"]))
        if got is not None:
            tok_count_checked += 1
            if got == len(a_ids):
                tok_count_match += 1
            elif len(tok_count_mismatch) < 5:
                tok_count_mismatch.append({"source": key, "id": row["id"], "served": got, "offline": len(a_ids)})
            tok_count_strings_match += int(got == len(ids(tok_eval, a_str)))
        if not example and msgs and msgs[0]["role"] == "system":
            example = {
                "id": row["id"],
                "eval_render_head": a_parts[:400],
                "eval_render_tail": a_parts[-200:],
                "release_default_tail": b_parts[-200:],
                "release_thinking_off_head": off_rel[:400],
                "release_thinking_off_tail": off_rel[-200:],
            }
    n = len(items)
    result = {
        "items": n,
        "items_per_source": dict(per_source),
        "items_with_system_prompt": n_system,
        "items_with_tools_or_tool_calls": tools_seen,
        "checks": {name: {"what": what, "identical": same[name], "of": n} for name, what in checks.items()},
        "token_ids_identical_eval_vs_release_parts": ids_same,
        "served_prompt_tokens_checked": tok_count_checked,
        "served_prompt_tokens_equal_offline_eval_parts": tok_count_match,
        "served_prompt_tokens_equal_offline_eval_strings": tok_count_strings_match,
        "served_prompt_tokens_mismatch_examples": tok_count_mismatch,
        "diff_examples": dict(diffs),
        "example": example,
        "tokenizers": {
            "eval": str(args.eval_tokenizer),
            "release": str(args.release_dir),
            "rl_checkpoint": str(args.ckpt_dir),
        },
    }
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("diff_examples", "example")}, indent=1))


def post_json(url: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read())


def cmd_tokenize(args: argparse.Namespace) -> None:
    """The served release folder's own prompt ids (no chat_template_kwargs) vs the offline eval render."""
    from transformers import AutoTokenizer

    tok_eval = AutoTokenizer.from_pretrained(str(args.eval_tokenizer))
    items = run_items(args.runs)
    url = args.base_url.rstrip("/").removesuffix("/v1") + "/tokenize"

    def one(entry: tuple[str, Path, dict[str, Any]]) -> tuple[str, str, bool, bool, int]:
        key, _, row = entry
        msgs = plain(row["prompt"])
        served = post_json(url, {"model": args.model, "messages": msgs, "add_generation_prompt": True})["tokens"]
        off = post_json(url, {"model": args.model, "messages": msgs, "add_generation_prompt": True,
                              "chat_template_kwargs": {"enable_thinking": False}})["tokens"]
        a = tok_eval.apply_chat_template(as_parts(row["prompt"]), tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
        a_ids = tok_eval(a, add_special_tokens=False)["input_ids"]
        b_off = tok_eval.apply_chat_template(as_parts(row["prompt"]), tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
        off_ids = tok_eval(b_off, add_special_tokens=False)["input_ids"]
        return key, row["id"], served == a_ids, off == off_ids, len(served)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        res = list(pool.map(one, items))
    bad = [r[:2] for r in res if not r[2]]
    bad_off = [r[:2] for r in res if not r[3]]
    out = {
        "items": len(res),
        "served_default_ids_equal_eval_render": len(res) - len(bad),
        "served_thinking_off_ids_equal_base_thinking_off": len(res) - len(bad_off),
        "mismatch_examples": bad[:10],
        "thinking_off_mismatch_examples": bad_off[:10],
    }
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


def paired(a: dict[str, float], b: dict[str, float]) -> dict[str, Any]:
    ids = sorted(a.keys() & b.keys())
    d = [a[i] - b[i] for i in ids]
    n = len(d)
    mean = sum(d) / n if n else float("nan")
    var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else float("nan")
    se = math.sqrt(var / n) if n > 1 else float("nan")
    return {"n": n, "mean_a": sum(a[i] for i in ids) / n if n else None,
            "mean_b": sum(b[i] for i in ids) / n if n else None, "delta": mean, "two_se": 2 * se}


def cmd_compare(args: argparse.Namespace) -> None:
    new_rows = read_jsonl(args.new)
    ref_rows = {r["id"]: r for r in read_jsonl(args.ref)}
    yard_rows = {r["id"]: r for r in read_jsonl(args.yardstick)} if args.yardstick else {}
    new = {r["id"]: float(r.get("score") or 0.0) for r in new_rows}
    ids = set(new)
    ref = {i: float(ref_rows[i].get("score") or 0.0) for i in ids if i in ref_rows}
    out: dict[str, Any] = {"new": str(args.new), "ref": str(args.ref), "yardstick": str(args.yardstick)}
    out["release_minus_eval_seed42"] = paired(new, ref)
    if yard_rows:
        yard = {i: float(yard_rows[i].get("score") or 0.0) for i in ids if i in yard_rows}
        out["eval_seed43_minus_eval_seed42"] = paired(yard, ref)
    by_task: dict[str, Any] = {}
    for task in sorted({r["task"] for r in new_rows}):
        t_ids = {r["id"] for r in new_rows if r["task"] == task}
        by_task[task] = paired({i: new[i] for i in t_ids}, {i: ref[i] for i in t_ids if i in ref})
    out["by_task"] = by_task
    same_pt = sum(1 for r in new_rows if r["id"] in ref_rows
                  and (r.get("usage") or {}).get("prompt_tokens") is not None
                  and (r.get("usage") or {}).get("prompt_tokens") == (ref_rows[r["id"]].get("usage") or {}).get("prompt_tokens"))
    out["prompt_tokens_equal"] = {"equal": same_pt, "of": len(new_rows)}

    def health(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        return {
            "n": n,
            "reasoning_nonempty": sum(1 for r in rows if (r.get("reasoning") or "").strip()),
            "parse_failed": sum(1 for r in rows if r.get("parse_failed")),
            "api_error": sum(1 for r in rows if r.get("api_error")),
            "finish_length": sum(1 for r in rows if r.get("finish_reason") == "length"),
            "mean_completion_tokens": sum(((r.get("usage") or {}).get("completion_tokens") or 0) for r in rows) / max(n, 1),
        }

    out["health_release"] = health(new_rows)
    out["health_eval_seed42_same_items"] = health([ref_rows[i] for i in sorted(ids) if i in ref_rows])
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "by_task"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset")
    s.add_argument("--src", type=Path, required=True)
    s.add_argument("--k", type=int, required=True)
    s.add_argument("--seed", type=int, default=42)
    s.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("render")
    r.add_argument("--eval-tokenizer", type=Path, required=True)
    r.add_argument("--release-dir", type=Path, required=True)
    r.add_argument("--ckpt-dir", type=Path, required=True)
    r.add_argument("--runs", type=Path, nargs="+", required=True)
    r.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("tokenize")
    t.add_argument("--base-url", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--eval-tokenizer", type=Path, required=True)
    t.add_argument("--runs", type=Path, nargs="+", required=True)
    t.add_argument("--workers", type=int, default=16)
    t.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare")
    c.add_argument("--new", type=Path, required=True)
    c.add_argument("--ref", type=Path, required=True)
    c.add_argument("--yardstick", type=Path, default=None)
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"subset": cmd_subset, "render": cmd_render, "tokenize": cmd_tokenize, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
