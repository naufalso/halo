"""Stage 4 mid-training (branch B), step 2: Gemma rewrites of the seed records.

Builds the request list from ``seeds.jsonl`` and ``configs/stage4_midtrain.yaml``
(deterministic for a given plan seed), keeps the requests of one shard, sends them to
a local vLLM OpenAI-compatible server and appends one JSON row per finished request
to ``<out-dir>/raw.jsonl``. A rerun skips request IDs already in that file.

Pilot mode (``--pilot``) takes ``pilot.seeds_per_form`` seeds spread over the seed
kinds, the same seeds for every form, and can run with thinking on and off.

Run on a GPU node next to a vLLM server (scripts/slurm/stage4_midtrain_generate.sbatch).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_midtrain_lib import git_state, now_utc, sha256_path, write_json

REPO = Path(__file__).resolve().parents[1]


def stable_int(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def load_seeds(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def form_prompt(cfg: dict[str, Any], kind: str, form: str) -> tuple[str, str]:
    """(form name stored in the corpus, prompt text)."""
    if form == "analysis":
        amap = cfg["analysis_form_by_kind"]
        key = amap.get(kind, amap["default"])
        return "analysis", cfg["forms"][key]
    return form, cfg["forms"][form]


def build_requests(cfg: dict[str, Any], seeds: list[dict[str, Any]], *, pilot: bool) -> list[dict[str, Any]]:
    plan = cfg["plan"]
    rng = random.Random(plan["seed"])
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sorted(seeds, key=lambda r: r["seed_id"]):
        by_kind[s["kind"]].append(s)
    reqs: list[dict[str, Any]] = []
    forms = plan["forms"]
    if pilot:
        n = cfg["pilot"]["seeds_per_form"]
        kinds = sorted(by_kind)
        pools = {k: rng.sample(by_kind[k], len(by_kind[k])) for k in kinds}
        chosen: list[dict[str, Any]] = []
        i = 0
        while len(chosen) < n and any(pools.values()):
            k = kinds[i % len(kinds)]
            if pools[k]:
                chosen.append(pools[k].pop())
            i += 1
        for s in chosen:
            for f in forms:
                reqs.append(make_req(cfg, s, f, 0))
        return reqs
    for kind in sorted(by_kind):
        spec = plan["kinds"].get(kind)
        if spec is None:
            continue
        pool = by_kind[kind]
        if spec.get("max_seeds") and len(pool) > spec["max_seeds"]:
            pool = sorted(rng.sample(pool, spec["max_seeds"]), key=lambda r: r["seed_id"])
        kind_forms = spec.get("forms", forms)
        for s in pool:
            if spec.get("one_form_per_seed"):
                f = kind_forms[stable_int(f"{plan['seed']}:{s['seed_id']}") % len(kind_forms)]
                for k in range(spec["samples_per_form"]):
                    reqs.append(make_req(cfg, s, f, k))
            else:
                for f in kind_forms:
                    for k in range(spec["samples_per_form"]):
                        reqs.append(make_req(cfg, s, f, k))
    return reqs


def make_req(cfg: dict[str, Any], seed: dict[str, Any], form: str, k: int) -> dict[str, Any]:
    fname, prompt = form_prompt(cfg, seed["kind"], form)
    rid = f"{seed['seed_id']}|{fname}|{k}"
    return {
        "id": rid,
        "seed_id": seed["seed_id"],
        "kind": seed["kind"],
        "source": seed["source"],
        "source_id": seed["source_id"],
        "form": fname,
        "sample_idx": k,
        "seed": stable_int(f"{cfg['plan']['seed']}:{rid}"),
        "messages": [
            {"role": "system", "content": cfg["system"].strip()},
            {"role": "user", "content": f"{prompt.strip()}\n\nRecord:\n{seed['text']}"},
        ],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=REPO / "configs" / "stage4_midtrain.yaml")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--thinking", choices=["on", "off", "both"], default="off")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="override plan.seed")
    ap.add_argument("--deadline-min", type=float, default=0, help="stop submitting after N minutes (0 = none)")
    ap.add_argument("--exclude-raw", nargs="*", default=[], type=Path,
                    help="raw.jsonl files of earlier runs; their seed_ids are not used again (top-up runs)")
    args = ap.parse_args(argv)
    t0 = time.time()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["plan"]["seed"] = args.seed
    model = cfg["model"]
    seeds = load_seeds(args.seeds)
    if args.exclude_raw:
        used = {json.loads(l)["seed_id"] for p in args.exclude_raw for l in p.open(encoding="utf-8") if l.strip()}
        n0 = len(seeds)
        seeds = [s for s in seeds if s["seed_id"] not in used]
        print(f"excluded {n0 - len(seeds)} seeds used in {len(args.exclude_raw)} earlier raw files", flush=True)
    reqs = build_requests(cfg, seeds, pilot=args.pilot)
    modes = ["off", "on"] if args.thinking == "both" else [args.thinking]
    jobs = []
    for mode in modes:
        for r in reqs:
            j = dict(r)
            j["thinking"] = mode == "on"
            if len(modes) > 1:
                j["id"] = f"{r['id']}|think-{mode}"
            jobs.append(j)
    jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard_index]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "raw.jsonl"
    done: set[str] = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:  # noqa: BLE001, S110 - a truncated last line of the partial file is skipped
                    pass
    todo = [j for j in jobs if j["id"] not in done]
    write_json(
        args.out_dir / "run_info.json",
        {
            "script": "scripts/stage4_midtrain_generate.py",
            "script_sha256": sha256_path(Path(__file__)),
            "config": str(args.config),
            "config_sha256": sha256_path(args.config),
            "seeds_sha256": sha256_path(args.seeds),
            "git": git_state(REPO),
            "args": {k: str(v) for k, v in vars(args).items()},
            "plan_seed": cfg["plan"]["seed"],
            "model": model,
            "requests_in_shard": len(jobs),
            "already_done": len(jobs) - len(todo),
            "by_kind_form": dict(Counter(f"{j['kind']}|{j['form']}" for j in jobs)),
            "started_utc": now_utc(),
        },
    )
    print(f"shard {args.shard_index}/{args.num_shards}: {len(jobs)} requests, {len(todo)} to do", flush=True)

    client = OpenAI(base_url=args.base_url, api_key="local", timeout=3600, max_retries=2)
    lock = threading.Lock()
    stats: Counter[str] = Counter()
    stop_at = t0 + args.deadline_min * 60 if args.deadline_min else None

    def run(job: dict[str, Any]) -> dict[str, Any] | None:
        if stop_at and time.time() > stop_at:
            return None
        extra = {
            "top_k": model["top_k"],
            "seed": job["seed"],
            "chat_template_kwargs": {"enable_thinking": job["thinking"]},
        }
        max_tokens = model["max_tokens_thinking"] if job["thinking"] else model["max_tokens_no_thinking"]
        t = time.time()
        resp = client.chat.completions.create(
            model=model["hf_id"],
            messages=job["messages"],
            temperature=model["temperature"],
            top_p=model["top_p"],
            max_tokens=max_tokens,
            extra_body=extra,
        )
        ch = resp.choices[0]
        msg = ch.message
        reasoning = None
        for field in ("reasoning_content", "reasoning"):
            v = getattr(msg, field, None)
            if v is None and getattr(msg, "model_extra", None):
                v = msg.model_extra.get(field)
            if v:
                reasoning = str(v)
                break
        usage = resp.usage
        row = {k: job[k] for k in ("id", "seed_id", "kind", "source", "source_id", "form", "sample_idx", "seed", "thinking")}
        row.update(
            {
                "model": f"{model['hf_id']}@{model['revision'][:7]}",
                "content": msg.content or "",
                "reasoning": reasoning,
                "finish_reason": ch.finish_reason,
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "seconds": round(time.time() - t, 2),
            }
        )
        return row

    with out_path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.concurrency) as pool:
        futs = [pool.submit(run, j) for j in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001 - keep going; a rerun retries the missing IDs
                stats["errors"] += 1
                if stats["errors"] <= 20:
                    print(f"error: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
                continue
            if row is None:
                stats["skipped_deadline"] += 1
                continue
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
            stats["done"] += 1
            stats["completion_tokens"] += row["completion_tokens"] or 0
            stats[f"finish_{row['finish_reason']}"] += 1
            if n % 500 == 0:
                el = time.time() - t0
                print(f"[{el:.0f}s] {n}/{len(todo)} done, {stats['completion_tokens'] / max(el, 1):.0f} completion tok/s", flush=True)
    el = time.time() - t0
    summary = dict(stats)
    summary.update({"seconds": round(el, 1), "finished_utc": now_utc()})
    write_json(args.out_dir / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
