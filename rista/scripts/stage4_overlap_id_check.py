"""Record-ID check of the strongest prompt-inclusive overlaps of an assembled SFT mix.

For the rows in decontam_prompt_included_top.jsonl (sorted by shared 13-grams), compares the
CVE and GHSA IDs in the row's prompt with the IDs in the matched test and benchmark files.
Writes overlap_id_check.json next to the assembly report (counts and the row and file names of
any shared ID; no quoted text).

Usage: python scripts/stage4_overlap_id_check.py --sft-dir outputs/stage4/sft_final/v1 [--top 200]
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import re
from pathlib import Path

ID = re.compile(r"\b(CVE-\d{4}-\d{4,7}|GHSA-[\w-]{14})\b", re.IGNORECASE)
AGAINST = [
    "$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks/*.jsonl",
    "$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks/*_test.jsonl",
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft-dir", type=Path, required=True)
    ap.add_argument("--top", type=int, default=200)
    args = ap.parse_args(argv)

    files = {Path(p).name: p for pat in AGAINST for p in glob.glob(pat)}
    cache: dict[str, set[str]] = {}

    def file_ids(name: str) -> set[str]:
        if name not in cache:
            text = Path(files[name]).read_text(encoding="utf-8")
            cache[name] = {m.upper() for m in ID.findall(text)}
        return cache[name]

    top_path = args.sft_dir / "decontam_prompt_included_top.jsonl"
    top = [json.loads(ln) for ln in top_path.read_text(encoding="utf-8").splitlines()]
    top = top[: args.top]
    want = {(t["id"], t["sample_idx"]) for t in top}
    prompts = {}
    with open(args.sft_dir / "sft_train.jsonl", encoding="utf-8") as fh:
        for ln in fh:
            r = json.loads(ln)
            if (r["id"], r["sample_idx"]) in want:
                prompts[(r["id"], r["sample_idx"])] = "\n".join(
                    m["content"] for m in r["messages"] if m["role"] == "user"
                )
    counts: collections.Counter = collections.Counter()
    shared = []
    for t in top:
        key = (t["id"], t["sample_idx"])
        if key not in prompts:
            counts["not_in_output"] += (
                1  # removed later by the decontamination or a cap
            )
            continue
        ids = {m.upper() for m in ID.findall(prompts[key])}
        if not ids:
            counts["no_record_id_in_prompt"] += 1
            continue
        hit = sorted(fn for fn in t["against"] if ids & file_ids(fn))
        if hit:
            counts["shared_record_id"] += 1
            shared.append(
                {
                    "id": t["id"],
                    "task": t["task"],
                    "n_shared": t["n_shared"],
                    "files": hit,
                }
            )
        else:
            counts["different_record_ids"] += 1
    out = {"checked": len(top), **counts, "shared": shared}
    (args.sft_dir / "overlap_id_check.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
