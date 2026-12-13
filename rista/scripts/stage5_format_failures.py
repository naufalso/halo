"""Count reply-format failures per task in Stage 5 eval run folders.

The failure seen on the smoke adapter: the model writes its answer inside the thought channel
and never closes it, so vLLM's reasoning parser puts the whole reply in `reasoning` and the
`completion` is empty. This script counts, per task and run:

- rows, parse failures, truncations (finish_reason == length);
- unclosed thought: completion empty or whitespace (whole reply left in the reasoning);
- of those, the ones whose reasoning starts with the answer (JSON or a ```json fence);
- other parse failures (a completion exists but the scorer could not parse it).

Usage (CPU node):
  python scripts/stage5_format_failures.py --runs <run dir> [<run dir> ...] --out <file stem>
Reads <run>/dev/predictions_seed*.jsonl and <run>/general/predictions_seed*.jsonl.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIELDS = ("rows", "parse_failed", "truncated", "unclosed", "unclosed_stop", "unclosed_length",
          "unclosed_json_first", "other_parse_failed")


def _commit() -> str:
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _json_first(text: str) -> bool:
    t = text.lstrip()
    return t.startswith(("{", "[", "```"))


def count_run(run: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(FIELDS, 0))
    for part in ("dev", "general"):
        for f in sorted((run / part).glob("predictions_seed*.jsonl")):
            with f.open() as fh:
                for line in fh:
                    r = json.loads(line)
                    c = out[r["task"]]
                    c["rows"] += 1
                    pf = bool(r.get("parse_failed"))
                    fin = r.get("finish_reason")
                    c["parse_failed"] += pf
                    c["truncated"] += fin == "length"
                    if not (r.get("completion") or "").strip():
                        c["unclosed"] += 1
                        c["unclosed_stop"] += fin == "stop"
                        c["unclosed_length"] += fin == "length"
                        c["unclosed_json_first"] += _json_first(r.get("reasoning") or "")
                    elif pf:
                        c["other_parse_failed"] += 1
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output stem; writes .json and .md")
    ap.add_argument("--seed", type=int, default=42, help="unused (no sampling); recorded only")
    a = ap.parse_args()

    res = {run.name: count_run(run) for run in a.runs}
    meta = {"git_commit": _commit(), "seed": a.seed, "runs": [str(r) for r in a.runs]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix(".json").write_text(json.dumps({"meta": meta, "counts": res}, indent=1))

    names = list(res)
    tasks = sorted({t for v in res.values() for t in v})
    lines = [f"# Reply-format failures per task (git {meta['git_commit'][:7]})", "",
             ("Each cell: unclosed thought (of which answer-first) / all parse failures / truncated,"
              " out of rows. Unclosed thought = empty completion, whole reply left in the reasoning."),
             "", "| task | " + " | ".join(names) + " |", "| --- |" + " ---: |" * len(names)]
    tot = {n: dict.fromkeys(FIELDS, 0) for n in names}
    for t in tasks:
        cells = []
        for n in names:
            c = res[n].get(t)
            if c is None:
                cells.append("")
                continue
            for k in FIELDS:
                tot[n][k] += c[k]
            cells.append(f"{c['unclosed']} ({c['unclosed_json_first']}) / {c['parse_failed']}"
                         f" / {c['truncated']} of {c['rows']}")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines.append("| all | " + " | ".join(
        f"{tot[n]['unclosed']} ({tot[n]['unclosed_json_first']}) / {tot[n]['parse_failed']}"
        f" / {tot[n]['truncated']} of {tot[n]['rows']}" for n in names) + " |")
    lines += ["", "Unclosed by finish reason (stop / length); other parse failures:", ""]
    lines += [f"- {n}: {tot[n]['unclosed_stop']} / {tot[n]['unclosed_length']};"
              f" other {tot[n]['other_parse_failed']}" for n in names]
    a.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
