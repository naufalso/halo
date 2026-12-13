"""Format check for one eval run against base: per task, the mean over all items, the parse
failure rate and the mean over parsed items only; reasoning and answer lengths; MINERVA dev
per task under both scorers. Shows whether a difference from base is mostly format.

Reads saved predictions only (no generation). Writes one markdown file.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path
from typing import Any

EVAL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
PARTS = ("dev", "general", "t1", "cti")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def part_rows(run: Path, part: str) -> dict[str, list[dict[str, Any]]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted((run / part).glob("predictions_seed*.jsonl")):
        for r in read_jsonl(p):
            by[r["task"]].append(r)
    return by


def stats(rs: list[dict[str, Any]]) -> tuple[float, float, float]:
    allm = st.mean(float(r.get("score") or 0) for r in rs)
    ok = [r for r in rs if not r.get("parse_failed")]
    okm = st.mean(float(r.get("score") or 0) for r in ok) if ok else float("nan")
    return 100 * allm, 100 * (1 - len(ok) / len(rs)), 100 * okm


def lengths(by: dict[str, list[dict[str, Any]]]) -> str:
    rs = [r for t in by.values() for r in t]
    rl = [len(r.get("reasoning") or "") for r in rs]
    cl = [len(r.get("completion") or "") for r in rs]
    trunc = sum(1 for r in rs if r.get("finish_reason") == "length")
    empty_ans = sum(1 for r in rs if not (r.get("completion") or "").strip())
    return (f"median reasoning {st.median(rl):.0f} chars, median answer {st.median(cl):.0f} chars, "
            f"truncated {100 * trunc / len(rs):.1f}%, empty answer {100 * empty_ans / len(rs):.1f}%")


def minerva(run: Path) -> dict[str, tuple[int, float, float]]:
    p = run / "minerva/scored/scored.jsonl"
    if not p.exists():
        return {}
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in read_jsonl(p):
        by[r["task"]].append(r)
    out = {}
    for t, rs in sorted(by.items()):
        ours = [float(r["ours"]) for r in rs if r.get("ours") is not None]
        out[t] = (len(rs), 100 * st.mean(float(r["theirs"]) for r in rs),
                  100 * st.mean(ours) if ours else float("nan"))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True)
    ap.add_argument("--dev", required=True, help="run dir name with dev and general parts")
    ap.add_argument("--ext", required=True, help="run dir name with t1, cti and minerva parts")
    ap.add_argument("--base-dev", default="base_rec_cap300")
    ap.add_argument("--base-ext", default="base_ext_cap300")
    ap.add_argument("--eval-root", type=Path, default=EVAL)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    md = [f"# Format check: {a.name}", "",
          (f"Runs: `{a.dev}`, `{a.ext}`; base `{a.base_dev}`, `{a.base_ext}`. Scores in percent, "
           "all seeds pooled. 'parsed' is the mean over replies that parsed; when the run stays "
           "well below base on parsed replies, the gap is not mainly format."), ""]
    for part in PARTS:
        run = a.eval_root / (a.dev if part in ("dev", "general") else a.ext)
        base = a.eval_root / (a.base_dev if part in ("dev", "general") else a.base_ext)
        if not (run / part).exists():
            continue
        r_by, b_by = part_rows(run, part), part_rows(base, part)
        md += [f"## {part}", "", f"- model: {lengths(r_by)}", f"- base: {lengths(b_by)}", "",
               ("| task | n | base all | base parse fail | base parsed | model all | "
                "model parse fail | model parsed | parsed minus base parsed |"),
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for t in sorted(r_by):
            ma, mpf, mok = stats(r_by[t])
            if t in b_by:
                ba, bpf, bok = stats(b_by[t])
                md.append(f"| {t} | {len(r_by[t])} | {ba:.1f} | {bpf:.1f} | {bok:.1f} | {ma:.1f} | "
                          f"{mpf:.1f} | {mok:.1f} | {mok - bok:+.1f} |")
            else:
                md.append(f"| {t} | {len(r_by[t])} | | | | {ma:.1f} | {mpf:.1f} | {mok:.1f} | |")
        md.append("")
    rm, bm = minerva(a.eval_root / a.ext), minerva(a.eval_root / a.base_ext)
    if rm:
        md += ["## MINERVA dev per task, both scorers (all 1,200 items)", "",
               ("| task | n | base theirs | base ours | model theirs | model ours | "
                "theirs minus base | ours minus base |"),
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for t, (n, th, ou) in rm.items():
            _, bth, bou = bm.get(t, (0, float("nan"), float("nan")))
            md.append(f"| {t} | {n} | {bth:.1f} | {bou:.1f} | {th:.1f} | {ou:.1f} | "
                      f"{th - bth:+.1f} | {ou - bou:+.1f} |")
        md += ["", ("A task where 'theirs' moves and 'ours' does not is a scorer effect "
                    "(for example the CWE-mention penalty on cve_to_cwe)."), ""]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
