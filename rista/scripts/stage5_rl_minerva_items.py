"""RL items for the MINERVA plain-GRPO arm (`rl_r9_minervagrpo60`): MINERVA's RL train parquet in our trainer view.

Reads MINERVA's `minerva_base_train.parquet` (32,000 rows; local copy, repo commit 6e19415) and writes a fixed-seed
subset in the column layout the Halo online trainer reads for our RL runs: `id`, `task`, `prompt` (MINERVA's own
message list, system and user turns, unchanged), `reward_ref` (JSON with MINERVA's `data_source`, `ground_truth`
and `extra_info`, plus `id` and `task`, read by `cybercti.rl_reward_minerva`). Prompt text and gold answers are
kept as they are. No hardness gate: MINERVA's plain-GRPO recipe (`rlvr/cti-scripts/train_minerva_base_*.sh`)
trains on the full parquet without one.

Sampling: rows are ordered by sha256("<seed>:<id>") and the first `--n` are kept, a uniform fixed-seed sample that
is also the row order (as `scripts/stage5_rl_build_train_items.py` orders ours).

Also writes `--overlap-out`, the same rows in the Halo SFT shape (`messages` with the gold as the assistant turn) that
`scripts/stage5_overlap.py --train` reads, and a `.meta.json` sidecar. MINERVA data has no licence: every output
must be written outside git (the script refuses a path inside this repository). Runs in the main .venv.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "scripts", "src",
                                     "configs"], capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty}


def outside_repo(p: Path) -> Path:
    p = p.resolve()
    if p == REPO or REPO in p.parents:
        raise SystemExit(f"refusing to write MINERVA data inside the repository: {p}")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--overlap-out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=3021)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out, ov = outside_repo(a.out), outside_repo(a.overlap_out)
    for p in (out, ov):
        if p.exists():
            raise SystemExit(f"exists, not overwriting: {p}")

    rows = pq.read_table(a.parquet).to_pylist()
    items = []
    for r in rows:
        ei = dict(r["extra_info"] or {})
        iid = f"minerva_train_{ei['index']}"
        items.append({
            "id": iid,
            "task": ei.get("task") or r["data_source"],
            "prompt": [{"role": m["role"], "content": m["content"]} for m in r["prompt"]],
            "data_source": r["data_source"],
            "ground_truth": r["reward_model"]["ground_truth"],
            "extra_info": ei,
        })
    ids = [it["id"] for it in items]
    assert len(set(ids)) == len(ids), "duplicate extra_info.index"
    items.sort(key=lambda it: hashlib.sha256(f"{a.seed}:{it['id']}".encode()).hexdigest())
    keep = items[: a.n]

    out.parent.mkdir(parents=True, exist_ok=True)
    ov.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fo, open(ov, "w", encoding="utf-8") as fv:
        for it in keep:
            ref = {"id": it["id"], "task": it["task"], "data_source": it["data_source"],
                   "ground_truth": it["ground_truth"], "extra_info": it["extra_info"]}
            fo.write(json.dumps({"id": it["id"], "task": it["task"], "prompt": it["prompt"],
                                 "reward_ref": json.dumps(ref, ensure_ascii=False, sort_keys=True)},
                                ensure_ascii=False) + "\n")
            msgs = [m for m in it["prompt"]] + [{"role": "assistant", "content": str(it["ground_truth"])}]
            fv.write(json.dumps({"id": it["id"], "task": it["task"], "messages": msgs}, ensure_ascii=False) + "\n")

    by_src = collections.Counter(it["data_source"] for it in keep)
    by_task = collections.Counter(it["task"] for it in keep)
    full_src = collections.Counter(it["data_source"] for it in items)
    meta = {
        **git_state(), "seed": a.seed, "n": a.n,
        "source": {"path": str(a.parquet), "sha256": sha256(a.parquet), "rows": len(rows)},
        "output": {"path": str(out), "sha256": sha256(out), "rows": len(keep)},
        "overlap_view": {"path": str(ov), "sha256": sha256(ov)},
        "sampling": "first n rows by sha256('<seed>:<id>'); no hardness gate",
        "by_data_source": dict(by_src.most_common()), "by_task": dict(by_task.most_common()),
        "full_by_data_source": dict(full_src.most_common()),
        "splits": dict(collections.Counter(str(it["extra_info"].get("split")) for it in keep)),
    }
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
