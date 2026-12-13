"""Paired comparison of one eval run against a reference on the tasks both runs share.

stage5_eval_checkpoint.py report refuses a reference whose dev subset differs. The RISTA runs
have 17 dev tasks (no t20, t21), the new dev suite has 19, so a paired comparison with RISTA is
only possible on the common tasks. This script pairs every common task whose item ids and
sampling settings match, and prints the mean over those tasks with the delta and 2 SE the same
way the report does (delta = mean of per-task paired deltas, SE = sqrt(sum of SE^2) / n).

    python scripts/merge_compare.py --run RUN_DIR --ref REF_DIR [--parts dev,general] > out.md

Run it on a compute node (srun --partition=prod), not on the login node. It reads the
predictions of both runs and writes nothing itself.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "stage5_eval_checkpoint", Path(__file__).resolve().parent / "stage5_eval_checkpoint.py"
)
assert _SPEC and _SPEC.loader
ev = importlib.util.module_from_spec(_SPEC)
sys.modules["stage5_eval_checkpoint"] = ev
_SPEC.loader.exec_module(ev)


def compare_part(run: Path, ref: Path, part: str) -> list[str]:
    rs, fs = (json.loads((p / part / "summary.json").read_text()) for p in (run, ref))
    notes = []
    for k in ev.COMPARE_KEYS:
        if rs["config"].get(k) != fs["config"].get(k):
            raise SystemExit(f"{part}: {k} differs: {rs['config'].get(k)} vs {fs['config'].get(k)}")
    if rs["seeds"] != fs["seeds"]:
        raise SystemExit(f"{part}: seeds differ: {rs['seeds']} vs {fs['seeds']}")
    a = ev._task_table(ev._rows(run / part))
    b = ev._task_table(ev._rows(ref / part))
    only_run = sorted(set(a) - set(b))
    only_ref = sorted(set(b) - set(a))
    if only_run or only_ref:
        notes.append(f"Tasks only in the run: {only_run or 'none'}; only in the reference: {only_ref or 'none'}.")
    lines = ["| task | items | run | ref | delta | 2 SE |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    deltas, ses, runs, refs = [], [], [], []
    for task in sorted(set(a) & set(b)):
        if set(a[task]["item_means"]) != set(b[task]["item_means"]):
            notes.append(f"{task} skipped: the item sets differ.")
            continue
        delta, se = ev._paired(a[task], b[task])
        lines.append(f"| {task} | {a[task]['items']} | {a[task]['mean']:.4f} | {b[task]['mean']:.4f} | "
                     f"{delta:+.4f} | {2 * se:.4f} |")
        deltas.append(delta)
        ses.append(se)
        runs.append(a[task]["mean"])
        refs.append(b[task]["mean"])
    n = len(deltas)
    lines.append("")
    lines.append(f"Mean over {n} shared tasks: run {sum(runs) / n:.4f}, ref {sum(refs) / n:.4f}, "
                 f"delta {sum(deltas) / n:+.4f} (2 SE {2 * math.sqrt(sum(s * s for s in ses)) / n:.4f}).")
    return [*lines, *notes]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ref", type=Path, required=True)
    p.add_argument("--parts", default="dev,general")
    args = p.parse_args()
    print(f"# {args.run.name} against {args.ref.name}, shared tasks only\n")
    for part in args.parts.split(","):
        print(f"## {part}\n")
        print("\n".join(compare_part(args.run, args.ref, part)))
        print()


if __name__ == "__main__":
    main()
