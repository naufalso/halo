"""Stage 4 teacher pilot: can a stronger API model solve the never-solved SFT-pool items unhinted?

About 200 items from the v2 never-solved list, spread over the hint tasks in hash order, each
sent once to every teacher model with the original prompt (no hint), thinking on. Replies are
scored with the cybercti scorer and the decision 1 pass rule, the same as r1. The raw reasoning
text (``reasoning_content``) is kept. Nothing from this pilot enters the SFT data.

Spend has a hard cap shared by all models: before each call the worst case (max_tokens at the
output price plus the prompt estimate) is held against the cap, so the total cannot pass it.
The API key is read from the environment variable named by --api-key-env and never printed.

    python scripts/stage4_teacher_pilot.py select --out-dir DIR [--n 200] [--seed 42]
    python scripts/stage4_teacher_pilot.py run --out-dir DIR --models M1,M2 --prices 'M1=1.32/3.96,M2=0.3/1.2' \
        --base-url URL --api-key-env NEBIUS_API_KEY --cost-cap 10 [--limit 1] [--extra-body JSON]
    python scripts/stage4_teacher_pilot.py report --out-dir DIR
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_hint_rewrites import (
    git_commit,
    h,
    load_cfg,
    load_s4,
    quantiles,
    read_jsonl,
    rescore,
    write_jsonl,
)

from cybercti.catalogs import CatalogBundle
from cybercti.schema import Item

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "stage4_hints.yaml"


def cmd_select(a: argparse.Namespace, cfg: dict) -> None:
    quotas = json.loads(Path(cfg["quotas"]).read_text())["quota"]
    tasks = sorted(t for t, q in quotas.items() if q > 0)
    by: dict[str, list[dict]] = collections.defaultdict(list)
    for it in read_jsonl(Path(cfg["input"])):
        if it["task"] in tasks:
            by[it["task"]].append(it)
    for t in by:  # noqa: PLC0206 - sorts each list in place
        by[t].sort(key=lambda it: h(a.seed, "teacher_pilot", it["id"]))
    out, i = [], 0
    while len(out) < a.n and any(i < len(v) for v in by.values()):
        for t in tasks:
            if i < len(by[t]) and len(out) < a.n:
                out.append(by[t][i])
        i += 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(a.out_dir / "pilot_items.jsonl", out)
    cnt = collections.Counter(it["task"] for it in out)
    commit, dirty = git_commit()
    (a.out_dir / "select_meta.json").write_text(json.dumps({
        "input": cfg["input"], "quotas": cfg["quotas"], "tasks": tasks, "n": len(out), "per_task": dict(cnt),
        "seed": a.seed, "order": "sha256(seed:teacher_pilot:id) within task, round robin over tasks",
        "git_commit": commit, "git_dirty": dirty}, indent=2))
    print(f"selected {len(out)} items {dict(sorted(cnt.items()))}")


def _prices(spec: str) -> dict[str, tuple[float, float]]:
    out = {}
    for part in spec.split(","):
        m, p = part.rsplit("=", 1)
        pin, pout = p.split("/")
        out[m.strip()] = (float(pin), float(pout))
    return out


def cmd_run(a: argparse.Namespace, cfg: dict) -> None:
    from openai import OpenAI

    items = read_jsonl(a.out_dir / "pilot_items.jsonl")
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    prices = _prices(a.prices)
    missing = [m for m in models if m not in prices]
    if missing:
        raise SystemExit(f"no price for {missing}")
    extra = json.loads(a.extra_body) if a.extra_body else None
    client = OpenAI(base_url=a.base_url, api_key=os.environ[a.api_key_env], max_retries=2, timeout=1800)
    res_path = a.out_dir / "pilot_raw.jsonl"
    done, spent = set(), 0.0
    if res_path.exists():
        for r in read_jsonl(res_path):
            spent += float(r.get("cost_usd") or 0.0)
            if not r.get("api_error"):
                done.add((r["model"], r["id"]))
    for p in sorted(a.out_dir.glob("pilot_raw.probe_*.jsonl")):  # set-aside probes were paid for too
        spent += sum(float(r.get("cost_usd") or 0.0) for r in read_jsonl(p))
    # Interleave models item by item so a stop at the cap leaves paired coverage.
    todo = [(it, m) for it in items for m in models if (m, it["id"]) not in done]
    if a.limit:
        todo = todo[: a.limit]
    meta_path = a.out_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"runs": []}
    commit, dirty = git_commit()
    meta["runs"].append({"started": datetime.datetime.now().isoformat(timespec="seconds"), "models": models,
                         "prices_per_m": prices, "base_url": a.base_url, "temperature": a.temperature,
                         "top_p": a.top_p, "max_tokens": a.max_tokens, "seed": a.seed, "extra_body": extra,
                         "cost_cap_usd": a.cost_cap, "spent_before_usd": spent, "calls_planned": len(todo),
                         "git_commit": commit, "git_dirty": dirty})
    meta_path.write_text(json.dumps(meta, indent=2))

    lock = threading.Lock()
    state = {"spent": spent, "calls": 0, "stopped": False}

    def worst(m: str) -> float:
        pin, pout = prices[m]
        return (a.max_tokens * pout + a.prompt_tokens_est * pin) / 1e6

    def one(it: dict, m: str) -> dict | None:
        w = worst(m)
        with lock:
            if state["spent"] + w > a.cost_cap:
                state["stopped"] = True
                return None
            state["spent"] += w
        out = {"id": it["id"], "task": it["task"], "split": it.get("split"), "model": m, "sample_idx": 0,
               "seed": a.seed}
        cost = 0.0
        try:
            resp = client.chat.completions.create(
                model=m, messages=[{"role": x["role"], "content": x["content"]} for x in it["prompt"]],
                temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=a.seed, extra_body=extra)
            msg = resp.choices[0].message
            mx = getattr(msg, "model_extra", None) or {}
            reasoning = mx.get("reasoning_content") or mx.get("reasoning") or getattr(msg, "reasoning_content", None)
            u = resp.usage
            pt = int(getattr(u, "prompt_tokens", 0) or 0) if u else 0
            ct = int(getattr(u, "completion_tokens", 0) or 0) if u else 0
            det = getattr(u, "completion_tokens_details", None) if u else None
            rt = getattr(det, "reasoning_tokens", None) if det else None
            reported = (getattr(u, "model_extra", None) or {}).get("cost") if u else None
            pin, pout = prices[m]
            cost = float(reported) if reported is not None else (pt * pin + ct * pout) / 1e6
            out.update(completion=msg.content or "", reasoning=reasoning, finish_reason=resp.choices[0].finish_reason,
                       usage={"prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt},
                       cost_usd=cost, cost_source="reported" if reported is not None else "price_table",
                       api_error=None)
        except Exception as exc:  # noqa: BLE001 - one failed call stays a failed row
            out.update(completion=None, reasoning=None, finish_reason=None, usage=None, cost_usd=0.0,
                       api_error=f"{type(exc).__name__}: {exc}"[:500])
        with lock:
            state["spent"] += cost - w
            state["calls"] += 1
            out["spent_total_usd"] = round(state["spent"], 4)
        return out

    with open(res_path, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        for fut in as_completed([pool.submit(one, it, m) for it, m in todo]):
            r = fut.result()
            if r is None:
                continue
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"{r['model']} {r['id']}: {r['usage']} cost {r['cost_usd']:.4f} total {r['spent_total_usd']:.4f}"
                  f"{' ERROR ' + r['api_error'][:160] if r['api_error'] else ''}", flush=True)
    spend = {"spent_usd": round(state["spent"], 4), "cap_usd": a.cost_cap, "calls_this_run": state["calls"],
             "stopped_at_cap": state["stopped"]}
    (a.out_dir / "spend.json").write_text(json.dumps(spend, indent=2))
    print(f"done {spend}")


def cmd_report(a: argparse.Namespace, cfg: dict) -> None:
    s4, sft_cfg = load_s4(cfg)
    cat = CatalogBundle.load_default(cfg["catalog_dir"])
    items = {it["id"]: it for it in read_jsonl(a.out_dir / "pilot_items.jsonl")}
    raw = read_jsonl(a.out_dir / "pilot_raw.jsonl")
    latest: dict[tuple[str, str], dict] = {}
    for r in raw:  # a retried call replaces the failed row
        k = (r["model"], r["id"])
        if k not in latest or latest[k].get("api_error"):
            latest[k] = r
    scored = []
    for (m, iid), r in sorted(latest.items()):
        row = rescore(Item.model_validate(items[iid]), r, cat)
        row["passed"] = bool(s4.passes(row, sft_cfg)) and not (
            s4.has_template_marker(row.get("reasoning") or "") or s4.has_template_marker(row.get("completion") or ""))
        scored.append(row)
    write_jsonl(a.out_dir / "pilot_scored.jsonl", scored)
    models = sorted({r["model"] for r in scored})
    tasks = sorted({it["task"] for it in items.values()})
    L = ["# Stage 4 teacher pilot", "",
         (f"{len(items)} never-solved items from {cfg['input']}, one reply per model, original prompt (no hint), "
         "scored with the cybercti scorer and the decision 1 pass rule. Nothing here enters the SFT data."), "",
         ("| model | task | items | replies | api err | finish stop | parsed | pass | reasoning present | "
         "reasoning chars p50 | reasoning tokens p50 | cost USD |"),
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for t in tasks + ["all"]:
            ss = [r for r in scored if r["model"] == m and (t == "all" or r["task"] == t)]
            n_items = sum(1 for it in items.values() if t == "all" or it["task"] == t)
            if not ss:
                continue
            npass = sum(r["passed"] for r in ss)
            pres = sum(bool((r.get("reasoning") or "").strip()) for r in ss)
            chars = quantiles([len(r.get("reasoning") or "") for r in ss if (r.get("reasoning") or "").strip()])
            rtok = quantiles([int((r.get("usage") or {}).get("reasoning_tokens") or 0) for r in ss
                              if (r.get("usage") or {}).get("reasoning_tokens")])
            cost = sum(float(r.get("cost_usd") or 0) for r in ss)
            L.append(f"| {m} | {t} | {n_items} | {len(ss)} | {sum(bool(r.get('api_error')) for r in ss)} | "
                     f"{sum(r.get('finish_reason') == 'stop' for r in ss)} | "
                     f"{sum(not r.get('parse_failed') and not r.get('api_error') for r in ss)} | "
                     f"{npass} ({100 * npass / len(ss):.0f}%) | {pres} | {chars.get('p50', '-')} | "
                     f"{rtok.get('p50', '-')} | {cost:.3f} |")
    both = collections.defaultdict(set)
    for r in scored:
        if r["passed"]:
            both[r["id"]].add(r["model"])
    L += ["", (f"Items solved by at least one model: {len(both)} of {len(items)}; by all models: "
          f"{sum(len(v) == len(models) for v in both.values())}.")]
    for m in models:
        ss = [r for r in scored if r["model"] == m]
        L.append(f"- {m}: completion tokens {quantiles([int((r.get('usage') or {}).get('completion_tokens') or 0) for r in ss])}")
    spend = json.loads((a.out_dir / "spend.json").read_text()) if (a.out_dir / "spend.json").exists() else {}
    probe = [r for p in sorted(a.out_dir.glob("pilot_raw.probe_*.jsonl")) for r in read_jsonl(p)]
    L += ["", (f"Total spend from the call log: {sum(float(r.get('cost_usd') or 0) for r in raw + probe):.3f} USD "
          f"({len(raw)} calls including failed ones, plus {len(probe)} set-aside probe calls); last run {spend}.")]
    (a.out_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=["select", "run", "report"])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--models", default="")
    p.add_argument("--prices", default="", help="'model=in/out,...' in USD per million tokens")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key-env", default="NEBIUS_API_KEY")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--prompt-tokens-est", type=int, default=4000)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="only the first N calls (probe)")
    p.add_argument("--extra-body", default=None)
    p.add_argument("--cost-cap", type=float, default=None)
    a = p.parse_args(argv)
    cfg = load_cfg(a.config)
    if a.command == "run" and (a.cost_cap is None or not a.base_url or not a.models):
        raise SystemExit("run needs --cost-cap, --base-url and --models")
    {"select": cmd_select, "run": cmd_run, "report": cmd_report}[a.command](a, cfg)


if __name__ == "__main__":
    main()
