"""Cross-node test of the ledger lock (run under srun on two nodes, several tasks per node).

    python -m cybercti.benchlabel.locktest run --dir D --start-at T [--nolock] [--lock-mode fcntl]
    python -m cybercti.benchlabel.locktest check --dir D --expect 300

``run``: every task reserves 0.01 USD and settles it at 0.01 against a shared test ledger
(cap 3.00) until the cap refuses, then takes 40 shared rate slots (spacing 0.05 s). With the lock,
exactly 300 reservations are accepted in all, each rid has one reserve and one settle, no line is
broken, and no two rate slots are closer than the spacing. ``--nolock`` is the negative control:
the same code without the lock should lose updates (more than 300 accepted or broken lines).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import itertools
import json
import os
import socket
import time
from pathlib import Path

from cybercti.benchlabel.ledger import CapRefused, Ledger

CAP, STEP, SPACING, SLOTS = 3.0, 0.01, 0.05, 40


def run(a: argparse.Namespace) -> None:
    d = Path(a.dir)
    tag = f"{socket.gethostname()}.{os.getpid()}"
    led = Ledger(d, "locktest", CAP, {"T": CAP}, lock_mode=a.lock_mode, rpm=60.0 / SPACING)
    if a.nolock:
        led._lock = lambda: contextlib.nullcontext()  # type: ignore[method-assign]
    while time.time() < a.start_at:
        time.sleep(0.01)
    accepted = 0
    t0 = time.time()
    while True:
        try:
            rid = led.reserve("T", STEP, model="test", wait=False)
        except CapRefused:
            break
        accepted += 1
        led.settle(rid, STEP, outcome="ok")
    t1 = time.time()
    rled = Ledger(d, "ratetest", 1e9, {"T": 1e9}, lock_mode=a.lock_mode, rpm=60.0 / SPACING)
    if a.nolock:
        rled._lock = lambda: contextlib.nullcontext()  # type: ignore[method-assign]
    starts = [rled.rate_slot() for _ in range(SLOTS)]
    out = {"tag": tag, "host": socket.gethostname(), "accepted": accepted, "ledger_seconds": round(t1 - t0, 2),
           "starts": starts, "nolock": a.nolock, "lock_mode": a.lock_mode}
    with open(d / f"task_{tag}.json", "x", encoding="utf-8") as fh:
        json.dump(out, fh)


def check(a: argparse.Namespace) -> None:
    d = Path(a.dir)
    tasks = [json.loads(p.read_text()) for p in sorted(d.glob("task_*.json"))]
    hosts = sorted({t["host"] for t in tasks})
    accepted = sum(t["accepted"] for t in tasks)
    reserves, settles, bad = collections.Counter(), collections.Counter(), 0
    for raw in (d / "locktest.jsonl").read_bytes().split(b"\n"):
        if not raw.strip():
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            bad += 1
            continue
        if ev.get("event") == "reserve":
            reserves[ev["rid"]] += 1
        elif ev.get("event") == "settle":
            settles[ev["rid"]] += 1
    starts = sorted(s for t in tasks for s in t["starts"])
    gaps = [b - a_ for a_, b in itertools.pairwise(starts)]
    min_gap = min(gaps) if gaps else None
    led = Ledger(d, "locktest", CAP, {"T": CAP})
    st = led.status()
    res = {
        "dir": str(d), "tasks": len(tasks), "hosts": hosts, "accepted_total": accepted,
        "per_task": {t["tag"]: t["accepted"] for t in tasks},
        "reserve_events": sum(reserves.values()), "settle_events": sum(settles.values()),
        "rids_with_one_reserve_one_settle": sum(1 for r in reserves if reserves[r] == 1 and settles.get(r) == 1),
        "rids_reserved_twice": sum(1 for r in reserves if reserves[r] > 1),
        "bad_lines": bad, "settled_usd": st["settled"], "open": st["open_reservations"],
        "rate_slots": len(starts), "rate_min_gap_s": None if min_gap is None else round(min_gap, 4),
        "rate_gaps_below_spacing": sum(1 for g in gaps if g < SPACING - 0.002),
    }
    ok = (len(hosts) >= 2 and accepted == a.expect and res["reserve_events"] == a.expect
          and res["settle_events"] == a.expect and res["rids_with_one_reserve_one_settle"] == a.expect
          and bad == 0 and res["rate_gaps_below_spacing"] == 0 and abs(st["settled"] - CAP) < 1e-6)
    res["pass"] = ok
    print(json.dumps(res, indent=1))
    with open(d / "check.json", "x", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dir", required=True)
    r.add_argument("--start-at", type=float, required=True)
    r.add_argument("--nolock", action="store_true")
    r.add_argument("--lock-mode", default="fcntl")
    c = sub.add_parser("check")
    c.add_argument("--dir", required=True)
    c.add_argument("--expect", type=int, default=round(CAP / STEP))
    a = ap.parse_args()
    {"run": run, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
