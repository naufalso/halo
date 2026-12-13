"""Weak-skill v5 teacher calls (Dec 11): sends a prepared request batch to Baseten or Mistral.

A batch (out_dir/batches/<name>.jsonl) holds one request per line: id, build, model_key,
max_tokens, messages, meta. Every call is logged with its cost in
out_dir/calls/<provider>.<batch>.<time>.jsonl. Before each call the worst case is held against
the provider's cap_usd, which counts this config's call logs plus the provider's ledger_dirs (the
earlier Baseten teacher ledger), so the cap is a ledger total. The ledger conventions are those
of scripts/stage4_teacher.py: no client retries, rejected speculative tokens booked, a reply
without usage keeps its worst case and stops the run, a call that may have been billed (timeout,
5xx) keeps its worst case. A request that already has a reply without an API error is skipped,
so reruns resume. A stop file out_dir/calls/STOP_<provider> ends a run after calls in flight.

    python scripts/v5_teacher_api.py --batch mcq_gen_p --provider baseten [--limit N]
        [--concurrency 32] [--run-budget USD] [--max-rps R] [--max-errors N]
    python scripts/v5_teacher_api.py --spent        # ledger totals per provider
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cybercti.provenance import git_info, sha256_file  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "v5_teacher.yaml"


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip() and line.endswith("\n")]


def load_cfg(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["_path"] = str(path)
    return cfg


def own_logs(cfg: dict, provider: str) -> list[Path]:
    cd = Path(cfg["out_dir"]) / "calls"
    return sorted(cd.glob(f"{provider}.*.jsonl"))


def ledger_files(cfg: dict, provider: str) -> list[Path]:
    dirs = [Path(cfg["out_dir"]) / "calls"] + [Path(d) for d in cfg["providers"][provider].get("ledger_dirs") or []]
    out: list[Path] = []
    for d in dirs:
        for pat in (f"{provider}.jsonl", f"{provider}.*.jsonl", f"probe_{provider}.jsonl", f"adjust_{provider}.jsonl"):
            out += sorted(d.glob(pat))
    return sorted(set(out))


def provider_spent(cfg: dict, provider: str) -> tuple[float, float]:
    """(ledger total, this config's part)."""
    total = own = 0.0
    own_dir = (Path(cfg["out_dir"]) / "calls").resolve()
    for p in ledger_files(cfg, provider):
        s = sum(float(r.get("cost_usd") or 0) for r in read_jsonl(p))
        total += s
        if p.resolve().parent == own_dir:
            own += s
    return total, own


def split_message(msg: Any) -> tuple[str, str | None]:
    """Answer text and reasoning: reasoning_content (Baseten) or thinking chunks (Mistral)."""
    mx = getattr(msg, "model_extra", None) or {}
    reasoning = mx.get("reasoning_content") or mx.get("reasoning") or getattr(msg, "reasoning_content", None)
    content = msg.content
    if isinstance(content, list):
        texts, thinks = [], []
        for ch in content:
            d = ch if isinstance(ch, dict) else (ch.model_dump() if hasattr(ch, "model_dump") else vars(ch))
            if d.get("type") == "thinking":
                th = d.get("thinking")
                if isinstance(th, list):
                    thinks += [x.get("text", "") for x in th if isinstance(x, dict)]
                else:
                    thinks.append(str(th or ""))
            elif d.get("type") == "text":
                texts.append(d.get("text") or "")
        content = "".join(texts)
        reasoning = reasoning or ("".join(thinks) or None)
    return content or "", reasoning


def error_text(exc: Exception) -> str:
    body = getattr(exc, "body", None)
    return f"{type(exc).__name__}: {exc}{' body=' + json.dumps(body)[:400] if body else ''}"[:700]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--batch", default="")
    ap.add_argument("--provider", default="baseten", choices=["baseten", "mistral"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--run-budget", type=float, default=0.0)
    ap.add_argument("--max-rps", type=float, default=0.0)
    ap.add_argument("--max-errors", type=int, default=50)
    ap.add_argument("--spent", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    if a.spent:
        for p in cfg["providers"]:
            tot, own = provider_spent(cfg, p)
            print(json.dumps({"provider": p, "ledger_total_usd": round(tot, 4), "this_config_usd": round(own, 4),
                              "cap_usd": cfg["providers"][p]["cap_usd"]}))
        return

    from openai import OpenAI

    prov = cfg["providers"][a.provider]
    cap = float(prov["cap_usd"])
    gen = cfg["generation"]
    od = Path(cfg["out_dir"])
    reqs = read_jsonl(od / "batches" / f"{a.batch}.jsonl")
    done = set()
    for p in sorted((od / "calls").glob("*.jsonl")):
        if p.name.startswith(("baseten.", "mistral.")):
            done |= {r["id"] for r in read_jsonl(p) if not r.get("api_error")}
    todo = [r for r in reqs if r["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    rps = float(prov.get("max_rps") or 0)
    if a.max_rps:
        rps = min(rps, a.max_rps) if rps else a.max_rps
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    log_path = od / "calls" / f"{a.provider}.{a.batch}.{stamp}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    spent0, own0 = provider_spent(cfg, a.provider)
    commit, dirty = git_info()
    meta = {"log": log_path.name, "batch": a.batch, "provider": a.provider, "requests": len(reqs),
            "calls_planned": len(todo), "cap_usd": cap, "ledger_before_usd": round(spent0, 4),
            "this_config_before_usd": round(own0, 4), "run_budget": a.run_budget, "max_rps": rps,
            "concurrency": a.concurrency, "git_commit": commit, "git_dirty": dirty, "config": cfg["_path"],
            "config_sha256": sha256_file(Path(cfg["_path"])), "time": stamp}
    with open(od / "calls" / "run_meta.jsonl", "a", encoding="utf-8") as fo:
        fo.write(json.dumps(meta) + "\n")
    print(json.dumps(meta), flush=True)
    if not todo:
        print("nothing to do")
        return
    client = OpenAI(base_url=prov["base_url"], api_key=os.environ[prov["key_env"]], max_retries=0, timeout=900)
    lock = threading.Condition()
    st = {"spent": spent0, "calls": 0, "errors": 0, "stopped": False, "in_flight": 0, "why": None}
    run_cap = min(cap, spent0 + a.run_budget) if a.run_budget else cap
    stop_file = od / "calls" / f"STOP_{a.provider}"
    rate_lock, rate = threading.Lock(), {"next": 0.0}

    def one(rq: dict) -> dict | None:
        mcfg = cfg["models"][rq["model_key"]][a.provider]
        pin, pout = mcfg["price"]
        max_tokens = int(rq["max_tokens"])
        chars = sum(len(m["content"]) for m in rq["messages"])
        worst = (max_tokens * pout + max(int(gen["prompt_tokens_est"]), chars // 2) * pin) / 1e6
        with lock:
            while not st["stopped"] and st["spent"] + worst > run_cap and st["in_flight"]:
                lock.wait()
            if st["stopped"] or st["spent"] + worst > run_cap or stop_file.exists():
                if not st["stopped"]:
                    st["why"] = st["why"] or ("stop file" if stop_file.exists() else "cap")
                st["stopped"] = True
                lock.notify_all()
                return None
            st["spent"] += worst
            st["in_flight"] += 1
        if rps:
            with rate_lock:
                start_at = max(time.time(), rate["next"])
                rate["next"] = start_at + 1.0 / rps
            time.sleep(max(0.0, start_at - time.time()))
        body = dict(mcfg.get("extra_body") or {})
        kw: dict[str, Any] = {"temperature": gen["temperature"], "top_p": gen["top_p"]}
        sp = prov.get("seed_param")
        if sp:
            body[sp] = int(cfg["seed"])
        if body:
            kw["extra_body"] = body
        row: dict[str, Any] = {"id": rq["id"], "build": rq.get("build"), "batch": a.batch, "provider": a.provider,
                               "model": mcfg["name"], "model_key": rq["model_key"],
                               "started": datetime.datetime.now().isoformat(timespec="seconds")}
        cost, t0, missing = 0.0, time.time(), False
        try:
            raw = client.chat.completions.with_raw_response.create(
                model=mcfg["name"], messages=rq["messages"], max_tokens=max_tokens, **kw)
            resp = raw.parse()
            msg = resp.choices[0].message
            content, reasoning = split_message(msg)
            u = resp.usage
            pt = int(getattr(u, "prompt_tokens", 0) or 0) if u else 0
            ct = int(getattr(u, "completion_tokens", 0) or 0) if u else 0
            det = getattr(u, "completion_tokens_details", None) if u else None
            rej = int(getattr(det, "rejected_prediction_tokens", 0) or 0) if det else 0
            ct_bill = ct + (rej if prov.get("ledger_rejected_predictions") else 0)
            cost = (pt * pin + ct_bill * pout) / 1e6
            if prov.get("require_usage") and not ct:
                cost, missing = worst, True
            row.update(content=content, reasoning=reasoning, finish_reason=resp.choices[0].finish_reason,
                       usage={"prompt_tokens": pt, "completion_tokens": ct, "rejected_prediction_tokens": rej},
                       cost_usd=cost, usage_missing=missing, api_error=None)
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", None)
            if status == 429 and rps:
                with rate_lock:
                    rate["next"] = max(rate["next"], time.time() + float(prov.get("backoff_429_s") or 0))
            how = "none"
            if not (isinstance(status, int) and status < 500):
                cost, how = worst, "worst_case_unknown"
            row.update(content=None, reasoning=None, finish_reason=None, usage=None, cost_usd=cost,
                       cost_source=how, api_error=error_text(exc), usage_missing=False)
        row["seconds"] = round(time.time() - t0, 1)
        with lock:
            st["spent"] += cost - worst
            st["in_flight"] -= 1
            st["calls"] += 1
            st["errors"] += bool(row.get("api_error"))
            if row.get("usage_missing") and not st["stopped"]:
                st["stopped"], st["why"] = True, "reply without usage"
            if a.max_errors and st["errors"] >= a.max_errors and not st["stopped"]:
                st["stopped"], st["why"] = True, f"{st['errors']} API errors; last {row.get('api_error')}"
            row["ledger_usd"] = round(st["spent"], 4)
            lock.notify_all()
        return row

    # min_concurrency (config): calls are long (thinking on), so the rate cap, not the pool, should bind.
    workers = max(a.concurrency, int(prov.get("min_concurrency") or 0))
    with open(log_path, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(one, rq) for rq in todo]
        for fut in as_completed(futs):
            r = fut.result()
            if r is None:
                continue
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            if st["calls"] % 50 == 0 or r.get("api_error"):
                u = r.get("usage") or {}
                print(f"{st['calls']}/{len(todo)} {r['id']} {r.get('finish_reason')} ct={u.get('completion_tokens')} "
                      f"cost={r['cost_usd']:.4f} ledger={r['ledger_usd']:.3f}"
                      f"{' ERR ' + r['api_error'][:160] if r.get('api_error') else ''}", flush=True)
    end = {"done": {"batch": a.batch, "provider": a.provider, "calls": st["calls"], "api_errors": st["errors"],
                    "ledger_usd": round(st["spent"], 4), "run_usd": round(st["spent"] - spent0, 4),
                    "stopped": st["why"], "ended": datetime.datetime.now().isoformat(timespec="seconds")}}
    with open(od / "calls" / "run_meta.jsonl", "a", encoding="utf-8") as fo:
        fo.write(json.dumps(end) + "\n")
    print(json.dumps(end), flush=True)


if __name__ == "__main__":
    main()
