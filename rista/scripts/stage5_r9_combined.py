"""Stage 5 comparison, R9 and R8: v2-tok25 plus R4's thinking-off label rows in one SFT file.

Takes every row of `v2-tok25` (thinking on, no `reasoning_effort` key) and the rows of R4's file
(`label_arm_t14_precut/sft_train_anscap5.jsonl`) that carry `reasoning_effort: "off"` (7,324 t14 gold rows and
1,689 catalog_mitigations rows; R4's v1-tok25 part has no such key and is left out). Both kinds of row are copied
byte for byte, line for line. Order: the hash shuffle of the label-arm builder
(`scripts/stage4_label_arm.py`: sha256 of "<seed>:shuffle:<source>:<id>:<sample_idx>", seed 42), so the two modes are
interleaved as in R4's file. Asserts that no row id is an RL candidate (`rl/v1/rl_candidates.jsonl`; `rl/v2` is the
same file) and that the label rows hold no v1-tok25 row. Writes the file, its sha256, and a JSON report with the row
counts by part, source and task. Stdlib only; runs on a compute node.

Usage: python scripts/stage5_r9_combined.py --v2 <jsonl> --r4 <jsonl> --rl <jsonl> --v1 <jsonl> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v2", type=Path, required=True, help="v2-tok25 sft_train.jsonl")
    ap.add_argument("--r4", type=Path, required=True, help="R4's sft_train_anscap5.jsonl")
    ap.add_argument("--rl", type=Path, required=True, help="RL candidate list")
    ap.add_argument("--v1", type=Path, required=True, help="v1-tok25 sft_train.jsonl (R4's thinking-on part)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    rows = []  # (key, line, row, part)
    for line in open(a.v2, encoding="utf-8"):
        r = json.loads(line)
        assert "reasoning_effort" not in r, r["id"]
        rows.append((line, r, "v2-tok25"))
    for line in open(a.r4, encoding="utf-8"):
        r = json.loads(line)
        if r.get("reasoning_effort") == "off":
            assert all(not (m.get("reasoning") or "").strip() for m in r["messages"]), r["id"]
            rows.append((line, r, "label"))
    v1_lines = set(open(a.v1, encoding="utf-8").read().splitlines())
    label_lines = [ln for ln, _, p in rows if p == "label"]
    assert not any(ln.rstrip("\n") in v1_lines for ln in label_lines), "a label row is a v1-tok25 row"
    assert len(label_lines) == 9013, len(label_lines)

    rl_ids = {json.loads(x)["id"] for x in open(a.rl, encoding="utf-8") if x.strip()}
    ids = collections.Counter(r["id"] for _, r, _ in rows)
    rl_hit = sorted(set(ids) & rl_ids)
    assert not rl_hit, rl_hit[:5]

    key = lambda t: hashlib.sha256(  # noqa: E731
        f"{a.seed}:shuffle:{t[1]['source']}:{t[1]['id']}:{t[1]['sample_idx']}".encode()).hexdigest()
    keys = [key(t) for t in rows]
    assert len(set(keys)) == len(keys), "shuffle keys collide"
    rows = [t for _, t in sorted(zip(keys, rows), key=lambda kt: kt[0])]

    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / "sft_train.jsonl"
    with open(out, "w", encoding="utf-8") as g:
        for line, _, _ in rows:
            g.write(line if line.endswith("\n") else line + "\n")
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (a.out_dir / "SHA256SUMS").write_text(f"{h}  sft_train.jsonl\n")

    by = lambda f: dict(sorted(collections.Counter(f(r, p) for _, r, p in rows).items()))  # noqa: E731
    rep = {"out": str(out), "sha256": h, "rows": len(rows), "seed": a.seed,
           "inputs": {k: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                      for k, p in [("v2", a.v2), ("r4", a.r4), ("rl", a.rl), ("v1", a.v1)]},
           "rows_by_part": by(lambda r, p: p),
           "rows_by_part_and_mode": by(lambda r, p: f"{p}/{r.get('reasoning_effort') or 'on'}"),
           "rows_by_part_and_source": by(lambda r, p: f"{p}/{r['source']}"),
           "rows_by_part_and_task": by(lambda r, p: f"{p}/{r['task']}"),
           "rl_candidates": len(rl_ids), "rl_candidate_ids_with_a_row": len(rl_hit),
           "distinct_row_ids": len(ids), "first_rows_modes": [r.get("reasoning_effort") or "on" for _, r, _ in rows[:12]]}
    (a.out_dir / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
