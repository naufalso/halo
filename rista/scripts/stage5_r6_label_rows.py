"""Stage 5 comparison, R6: R4's thinking-off label rows as mid-training rows in the v1-chat corpus schema.

Reads R4's training file (`label_arm_t14_precut/sft_train_anscap5.jsonl`), keeps the rows with `reasoning_effort:
"off"` (7,324 t14 gold rows and 1,689 catalog_mitigations rows), and writes them with exactly the columns of a
v1-chat corpus row, so Halo concatenates the five files without dropping a column:
messages (role and content only; the `reasoning: null` keys render nothing and are dropped), reasoning_effort "off",
id, source ("r4_label:" + the original source), source_id (the original id), form (the original task), title (""),
phrasing (the original sample_idx). Messages are otherwise unchanged (the t14 rows keep their Stage 3 system prompt),
so each row renders exactly as R4 trained it. Writes the file and a SHA256SUMS over it and the four corpus shards.
Stdlib only; runs on a compute node.

Usage: python scripts/stage5_r6_label_rows.py --r4 <jsonl> --corpus <v1-chat dir> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--r4", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    shards = sorted(a.corpus.glob("corpus-*.jsonl"))
    ref = json.loads(open(shards[0], encoding="utf-8").readline())
    ref_keys = sorted(ref)
    ref_msg_keys = {tuple(sorted(m)) for m in ref["messages"]}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / "r4_label_rows_midtrain.jsonl"
    n = collections.Counter()
    with open(a.r4, encoding="utf-8") as f, open(out, "w", encoding="utf-8") as g:
        for line in f:
            r = json.loads(line)
            if r.get("reasoning_effort") != "off":
                continue
            assert all(not (m.get("reasoning") or "").strip() for m in r["messages"]), r["id"]
            row = {"messages": [{"role": m["role"], "content": m["content"]} for m in r["messages"]],
                   "reasoning_effort": "off", "id": r["id"], "source": "r4_label:" + r["source"],
                   "source_id": r["id"], "form": r["task"], "title": "", "phrasing": int(r["sample_idx"])}
            assert sorted(row) == ref_keys, (sorted(row), ref_keys)
            assert {tuple(sorted(m)) for m in row["messages"]} <= ref_msg_keys | {("content", "role")}
            g.write(json.dumps(row, ensure_ascii=False) + "\n")
            n[r["task"]] += 1
    print(f"wrote {out}: {sum(n.values())} rows {dict(n)}; columns {ref_keys}")
    sums = a.out_dir / "SHA256SUMS"
    with open(sums, "w") as s:
        for p in [*shards, out]:
            s.write(f"{sha256(p)}  {p.name}\n")
    print(open(sums).read())


if __name__ == "__main__":
    main()
