"""Stage 4 Task D: math checker acceptance on the dataset's own DeepSeek replies (CPU, network).

Re-reads the same first batches of the same row groups the stream job read (from
stream_report.json, at the pinned revision), keeps the rows whose uuid is in
prompts_math.jsonl, and scores the boxed answer of each DeepSeek reply (reasoning on)
against expected_answer twice: with score_math_exact alone (before) and after the
typography cleanup in stage4_general_common.math_surface_pre (after). Writes
checker_validation.json with both counts and examples that still fail.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_general_common import (
    DATASETS,
    _math_item,
    compare_math,
    last_boxed,
    read_jsonl,
)

from cybercti.scoring.benchmarks import score_math_exact


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-rows", type=int, default=400)
    args = ap.parse_args()

    report = json.loads((args.prompt_dir / "stream_report.json").read_text())
    repo = DATASETS["v1"]["repo"]
    rev = report["revisions"][repo]
    wanted = {r["source_uuid"]: r for r in read_jsonl(args.prompt_dir / "prompts_math.jsonl")}
    fs = HfFileSystem()
    seen: set[str] = set()
    before = after = n = 0
    still_fail, fixed = [], []
    for g in report["math"]["row_groups_read"]:
        url = f"hf://datasets/{repo}@{rev}/{g['file']}"
        pf = pq.ParquetFile(fs.open(url, "rb", block_size=4 << 20), pre_buffer=False)
        batch = next(pf.iter_batches(batch_size=args.batch_rows, row_groups=[g["row_group"]],
                                     columns=["uuid", "reasoning", "messages"]))
        for rec in batch.to_pylist():
            u = rec["uuid"]
            if u not in wanted or u in seen or rec["reasoning"] != "on":
                continue
            seen.add(u)
            reply = [m for m in rec["messages"] if m["role"] == "assistant"][-1]["content"]
            pred = last_boxed(reply.split("</think>")[-1])
            ref = wanted[u]["reference"]
            n += 1
            if pred is None:
                still_fail.append({"reference": ref, "pred": None})
                continue
            ok_before = score_math_exact(_math_item(ref), {"answer": pred})[2]
            ok_after, det = compare_math(pred, ref)
            before += bool(ok_before)
            after += bool(ok_after)
            if not ok_after:
                still_fail.append({"reference": ref, "pred": pred,
                                   "pred_norm": det.get("pred"), "gold_norm": det.get("gold")})
            elif not ok_before:
                fixed.append({"reference": ref, "pred": pred})
        print(f"{g['file']} n={n} before={before} after={after}", flush=True)
    rng = random.Random(args.seed)
    out = {
        "revision": rev,
        "checked": n,
        "accepted_before": before,
        "accepted_after": after,
        "no_boxed": sum(1 for e in still_fail if e["pred"] is None),
        "fixed_examples": rng.sample(fixed, min(10, len(fixed))),
        "still_failing_examples": rng.sample(still_fail, min(10, len(still_fail))),
    }
    (args.prompt_dir / "checker_validation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
