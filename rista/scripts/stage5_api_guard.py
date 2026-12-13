"""Cost guard and per-call log for hosted-API evaluation runs (stage 5 open-model comparison).

`watch` runs next to the runner, adds up the tokens that the finished rows of a run report
(`usage` in each row of predictions_seed*.jsonl or its .partial file), prices them with the
per-million prices given on the command line, appends one line per tick to api_cost_log.jsonl,
and stops the runner (SIGTERM to processes whose command line contains the run directory)
when this run plus earlier runs of the same provider (ledger) reach the cap minus a margin
for calls still in flight. `final` writes api_calls.tsv (one line per call with its cost) and
appends the run total to the ledger. Prices are USD per million tokens; cost is computed from
tokens, because the providers do not return a cost field.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def rows_of(run: Path):
    for part in sorted(p for p in run.iterdir() if p.is_dir() and (p.name in ("t1", "cti", "general", "dev", "test19", "final"))):
        done = sorted(part.glob("predictions_seed*.jsonl"))
        files = done or sorted(part.glob("predictions_seed*.jsonl.partial"))
        for f in files:
            for line in f.open(encoding="utf-8"):
                line = line.strip()
                if line:
                    try:
                        yield part.name, json.loads(line)
                    except json.JSONDecodeError:
                        pass  # half-written last line of a partial file


def cost_of(row: dict, p_in: float, p_out: float) -> tuple[int, int, float]:
    u = row.get("usage") or {}
    pt = int(u.get("prompt_tokens") or 0)
    ct = int(u.get("completion_tokens") or 0)
    return pt, ct, (pt * p_in + ct * p_out) / 1e6


def totals(run: Path, p_in: float, p_out: float) -> dict:
    n = pt = ct = err = 0
    usd = 0.0
    for _, row in rows_of(run):
        a, b, c = cost_of(row, p_in, p_out)
        n += 1
        pt += a
        ct += b
        usd += c
        err += 1 if row.get("api_error") else 0
    return {"calls": n, "prompt_tokens": pt, "completion_tokens": ct, "api_errors": err, "usd": round(usd, 4)}


def ledger_spent(ledger: Path, provider: str) -> float:
    if not ledger.exists():
        return 0.0
    return sum(json.loads(ln)["usd"] for ln in ledger.read_text().splitlines()
               if ln.strip() and json.loads(ln)["provider"] == provider)


def watch(a: argparse.Namespace) -> None:
    run = Path(a.run)
    prior = ledger_spent(Path(a.ledger), a.provider)
    log = run / "api_cost_log.jsonl"
    stop = run / "STOPPED_BY_COST_GUARD"
    while True:
        t = totals(run, a.price_in, a.price_out)
        t.update(ts=time.strftime("%H:%M:%S"), provider_prior_usd=round(prior, 4),
                 provider_total_usd=round(prior + t["usd"], 4), cap=a.cap, margin=a.margin)
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(t) + "\n")
        over_run = a.run_cap > 0 and t["usd"] >= a.run_cap - a.margin
        if (prior + t["usd"] >= a.cap - a.margin or over_run) and not stop.exists():
            stop.write_text(json.dumps(t))
            subprocess.run(["pkill", "-TERM", "-f", f"cybercti.eval.*{run}"], check=False)
            print(f"cost guard: {prior + t['usd']:.2f} USD reached cap {a.cap} minus margin {a.margin}; runner stopped", flush=True)
        if (run / "ALL_PARTS_DONE").exists():
            return
        time.sleep(a.interval)


def final(a: argparse.Namespace) -> None:
    run = Path(a.run)
    tsv = run / "api_calls.tsv"
    tot = totals(run, a.price_in, a.price_out)
    with tsv.open("w", encoding="utf-8") as fh:
        fh.write("part\ttask\titem\tseed\tprompt_tokens\tcompletion_tokens\treasoning_tokens\tfinish\tapi_error\tcost_usd\n")
        for part, row in rows_of(run):
            pt, ct, usd = cost_of(row, a.price_in, a.price_out)
            rt = (row.get("usage") or {}).get("reasoning_tokens") or 0
            fh.write("\t".join(str(x) for x in (
                part, row.get("task"), row.get("id"), row.get("seed"), pt, ct, rt,
                row.get("finish_reason"), bool(row.get("api_error")), f"{usd:.6f}")) + "\n")
    entry = {"run": run.name, "provider": a.provider, "model": a.model, **tot,
             "prices_per_m": [a.price_in, a.price_out], "ts": time.strftime("%F %T")}
    with Path(a.ledger).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    (run / "api_cost_total.json").write_text(json.dumps(entry, indent=1))
    print(json.dumps(entry))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("watch", "final"):
        p = sub.add_parser(name)
        p.add_argument("--run", required=True)
        p.add_argument("--provider", required=True)
        p.add_argument("--model", default="")
        p.add_argument("--price-in", type=float, required=True)
        p.add_argument("--price-out", type=float, required=True)
        p.add_argument("--ledger", required=True)
        if name == "watch":
            p.add_argument("--cap", type=float, required=True, help="provider cap in USD for this task")
            p.add_argument("--margin", type=float, required=True, help="USD held back for in-flight calls")
            p.add_argument("--interval", type=float, default=20.0)
            p.add_argument("--run-cap", type=float, default=0.0, help="cap for this run alone in USD (0 = none)")
    a = ap.parse_args()
    {"watch": watch, "final": final}[a.cmd](a)


if __name__ == "__main__":
    main()
