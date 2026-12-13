"""Measured sampling cost per task, and the GPU hours to sample the train items that are left.

Reads finished sampling runs (completion and prompt tokens per reply, per task), takes each run's
GPU hours (from sacct: elapsed time summed over array tasks, server start included), and
estimates the GPU hours for --remaining items at the run's completion-token throughput.

Usage: python scripts/stage4_sampling_cost.py --run r2=<dir>:<gpu_hours> \
    --remaining t04=153381 t05=99398 --replies 4 --out <file.md>
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", required=True, help="name=dir:gpu_hours")
    ap.add_argument("--remaining", nargs="+", default=[], help="task=items")
    ap.add_argument("--replies", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    L = ["# Sampling cost", ""]
    per_task: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])  # replies, completion, prompt
    tput = {}
    for spec in args.run:
        name, rest = spec.split("=", 1)
        d, gh = rest.rsplit(":", 1)
        tot = [0, 0]
        task_run: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0])
        for f in s4.prediction_files(Path(d)):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    u = r.get("usage") or {}
                    c, p = int(u.get("completion_tokens") or 0), int(u.get("prompt_tokens") or 0)
                    x = task_run[r["task"]]
                    x[0] += 1
                    x[1] += c
                    x[2] += p
                    tot[0] += 1
                    tot[1] += c
        tput[name] = tot[1] / float(gh)
        L += [f"## {name}: {tot[0]} replies, {tot[1] / 1e6:.1f}M completion tokens, {float(gh):.2f} GPU hours, "
              f"{tput[name] / 1e6:.1f}M completion tokens per GPU hour", "",
              "| task | replies | mean completion tokens | mean prompt tokens |", "|---|---|---|---|"]
        for t in sorted(task_run):
            n, c, p = task_run[t]
            L.append(f"| {t} | {n} | {c / n:.0f} | {p / n:.0f} |")
            pt = per_task[t]
            pt[0] += n
            pt[1] += c
            pt[2] += p
        L.append("")
    rate = min(tput.values())
    L += [f"## Items left (estimate at {rate / 1e6:.1f}M completion tokens per GPU hour, the slowest run above, "
          f"{args.replies} replies per item)", "", "| task | items | replies | completion tokens | GPU hours |",
          "|---|---|---|---|---|"]
    total_h = 0.0
    for spec in args.remaining:
        t, n = spec.split("=")
        n = int(n)
        reps, c, _ = per_task[t]
        toks = n * args.replies * c / max(1, reps)
        hours = toks / rate
        total_h += hours
        L.append(f"| {t} | {n} | {n * args.replies} | {toks / 1e6:.0f}M | {hours:.1f} |")
    L += ["", f"Total about {total_h:.0f} GPU hours, plus about 4 minutes of server start per array task."]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
