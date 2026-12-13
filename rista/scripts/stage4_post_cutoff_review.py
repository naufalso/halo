"""Hand-review list of SFT rows with only broad post-cutoff matches (the 20.1 tactic name "Stealth"
as a capitalised word; coordinator decision, Dec 6: reviewed, not dropped). Reads the catalog flags
made with --post-cutoff-content and the final SFT files; a row is listed when its flag (run, id,
sample_idx) has n_broad > 0 and no definite match outside the prompt. Measurement only.

Usage: python scripts/stage4_post_cutoff_review.py --flags r1=<flags> ... --sft v2.2-tok25=<sft_train.jsonl> ...
    --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--flags", nargs="+", required=True, help="run=path ...")
    ap.add_argument("--sft", nargs="+", required=True, help="label=path ...")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    broad: dict[tuple[str, str, int], dict] = {}
    for spec in args.flags:
        run, p = spec.split("=", 1)
        for f in map(json.loads, open(p, encoding="utf-8")):
            if f.get("n_broad") and not f.get("n_post_cutoff"):
                broad[(run, f["id"], int(f["sample_idx"]))] = f
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for spec in args.sft:
        label, p = spec.split("=", 1)
        rows, c = [], collections.Counter()
        for r in map(json.loads, open(p, encoding="utf-8")):
            if r.get("sample_idx") is None:
                continue
            f = broad.get((r.get("source"), r["id"], int(r["sample_idx"])))
            if not f:
                continue
            asst = r["messages"][-1]
            text = (asst.get("reasoning") or "") + "\n" + (asst.get("content") or "")
            snippets = [text[max(0, m.start() - 80):m.end() + 60].replace("\n", " ")
                        for m in re.finditer(r"\bStealth\b", text)][:3]
            rows.append({"id": r["id"], "task": r["task"], "source": r.get("source"),
                         "sample_idx": r["sample_idx"], "snippets": snippets})
            c[r["task"]] += 1
        with open(args.out / f"review_{label}.jsonl", "w", encoding="utf-8") as fo:
            fo.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        summary[label] = {"rows": len(rows), "by_task": dict(sorted(c.items()))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
