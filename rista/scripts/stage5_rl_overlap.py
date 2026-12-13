"""Stage 5 RL start-checkpoint check (worker L, step 3): does any RL item have a row in an SFT file?

For each SFT file (name=path), counts RL items that occur in it by item id (the row's `id`, and the Stage 3 item id
inside a `uid#rank` row id) and, separately, by the exact text of the item's last user turn (whitespace collapsed),
which catches a row whose id was changed. Prints per file and per task, writes the overlapping ids per file.

Usage: python scripts/stage5_rl_overlap.py --items <items_v1_clean.jsonl> --out <dir> <name>=<sft.jsonl> ...
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.provenance import git_info, sha256_file

WS = re.compile(r"\s+")


def last_user(messages: list[dict]) -> str | None:
    users = [m for m in messages if m.get("role") == "user"]
    if not users:
        return None
    c = users[-1].get("content")
    if isinstance(c, list):
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    return WS.sub(" ", str(c)).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    items = [json.loads(line) for line in open(a.items, encoding="utf-8")]
    by_id = {it["id"]: it for it in items}
    by_text = collections.defaultdict(set)
    for it in items:
        by_text[last_user(it["prompt"])].add(it["id"])
    report = {"items": {"path": str(a.items), "sha256": sha256_file(a.items), "rows": len(items)},
              "git_commit": git_info()[0], "files": {}}
    for spec in a.files:
        name, path = spec.split("=", 1)
        p = Path(path)
        hit_id, hit_text, rows = set(), set(), 0
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            rows += 1
            rid = str(r.get("id") or "")
            for cand in {rid, rid.split("#")[0]}:
                if cand in by_id:
                    hit_id.add(cand)
            msgs = r.get("messages") or []
            t = last_user(msgs) if msgs else None
            if t is not None and t in by_text:
                hit_text |= by_text[t]
        both = hit_id | hit_text
        per_task = collections.Counter(by_id[i]["task"] for i in both)
        report["files"][name] = {"path": str(p), "sha256": sha256_file(p), "rows": rows,
                                 "rl_items_by_id": len(hit_id), "rl_items_by_prompt_text": len(hit_text),
                                 "rl_items_any": len(both), "by_task": dict(sorted(per_task.items()))}
        (a.out / f"overlap_{name}.txt").write_text("".join(f"{i}\n" for i in sorted(both)))
        print(f"{name:28s} rows {rows:6d}  RL items by id {len(hit_id):5d}  by prompt text {len(hit_text):5d}  "
              f"any {len(both):5d}  {dict(sorted(per_task.items()))}")
    (a.out / "overlap_report.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
