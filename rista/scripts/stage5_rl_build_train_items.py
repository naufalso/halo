"""Build trainer-view RL train_items.jsonl from a hardness-gate output JSONL.

Keeps the exact smoke_items.jsonl columns (`id`, `task`, `prompt`, `reward_ref`, `base_n_pass`, `base_n`)
sorted deterministically by seeded SHA-256 hash so tasks mix across batches, and records a `.meta.json`
sidecar with git state, input/output hashes, and per-task counts. Never overwrites an existing output file.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
from pathlib import Path

KEEP_FIELDS = ("id", "task", "prompt", "reward_ref", "base_n_pass", "base_n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict[str, object]:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--", "scripts", "src", "configs"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", type=Path, required=True, help="Gated JSONL from stage5_rl_gate.py select")
    ap.add_argument("--out", type=Path, required=True, help="Output train_items.jsonl path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = []
    with open(args.items, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                raw = json.loads(line)
                rows.append({k: raw.get(k) for k in KEEP_FIELDS})

    rows.sort(key=lambda r: hashlib.sha256(f"{args.seed}:train:{r['id']}".encode()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    per_task = dict(sorted(collections.Counter(r["task"] for r in rows).items()))
    meta = {
        **git_state(),
        "argv": sys.argv,
        "seed": args.seed,
        "source": {"path": str(args.items), "sha256": sha256(args.items), "rows": len(rows)},
        "output": {"path": str(args.out), "sha256": sha256(args.out), "rows": len(rows)},
        "fields": list(KEEP_FIELDS),
        "per_task": per_task,
    }
    meta_path = args.out.with_suffix(".meta.json")
    with open(meta_path, "x", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")

    print(f"wrote {args.out} ({len(rows)} rows, {len(per_task)} tasks) and {meta_path}")
    print("per_task:", per_task)


if __name__ == "__main__":
    main()
