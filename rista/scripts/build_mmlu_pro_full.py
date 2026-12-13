"""Build the full MMLU-Pro test split (12,032 items) as eval Items, for the generative full-split eval.

Items use exactly the format and prompt of the frozen 500-item subset
(data/processed/benchmarks/mmlu_pro.jsonl): the same builder helper (mmlu_pro_item in
scripts/build_general_safety_benchmarks.py), the same pinned revision (MMLU_PRO_REVISION, read from
the local Hub cache parquet, no network), task "mmlu_pro", written with save_items. The 500 subset
items keep their ids (mmlu_pro_0000 to mmlu_pro_0499) and are byte-identical to their frozen lines
(checked here); every other item gets the id mmlu_pro_q<question_id>. Rows are in dataset order.

The file is about 25 MB, so it stays out of git under outputs/coordinator/mmlu_full/. Its sha256,
row count and sources are written to the committed manifest configs/eval/mmlu_pro_full.manifest.json,
which scripts/stage5_eval_checkpoint.py checks before it scores the file (PARTS=mmlu_full).
The build is deterministic; --seed is the builder seed recorded in meta.extra (42, as the subset).

Usage (CPU node, .venv, PYTHONPATH=src):
  python scripts/build_mmlu_pro_full.py [--out FILE] [--manifest FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")
BUILDER = REPO / "scripts/build_general_safety_benchmarks.py"
SUBSET = MAIN_REPO / "data/processed/benchmarks/mmlu_pro.jsonl"
HUB_CACHE = MAIN_REPO / ".cache/huggingface/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots"
DEFAULT_OUT = MAIN_REPO / "outputs/coordinator/mmlu_full/mmlu_pro_full.jsonl"
DEFAULT_MANIFEST = REPO / "configs/eval/mmlu_pro_full.manifest.json"
FULL_SIZE = 12032


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_builder():
    spec = importlib.util.spec_from_file_location("gsb_builder", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def full_ids(qids: list[str], frozen_ids: dict[str, str]) -> list[str]:
    """Item id per question: the frozen subset id when the question is in the subset, else mmlu_pro_q<qid>."""
    ids = [frozen_ids.get(q, f"mmlu_pro_q{q}") for q in qids]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids")
    return ids


def check_subset_lines(full_lines: list[str], frozen_lines: list[str]) -> None:
    """Every frozen line appears verbatim (as a whole line) in the full file."""
    have = set(full_lines)
    missing = [json.loads(ln)["id"] for ln in frozen_lines if ln not in have]
    if missing:
        raise ValueError(f"{len(missing)} frozen subset lines are not verbatim in the full file: {missing[:5]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import pandas as pd

    from cybercti.provenance import git_info
    from cybercti.schema import save_items

    builder = load_builder()
    rev = builder.MMLU_PRO_REVISION
    parquet = HUB_CACHE / rev / "data/test-00000-of-00001.parquet"
    rows = pd.read_parquet(parquet).to_dict("records")
    if len(rows) != FULL_SIZE:
        raise SystemExit(f"expected {FULL_SIZE} rows, got {len(rows)}")
    frozen_lines = [ln for ln in SUBSET.read_text(encoding="utf-8").splitlines() if ln.strip()]
    frozen_ids = {str(json.loads(ln)["meta"]["source_id"]): json.loads(ln)["id"] for ln in frozen_lines}
    ids = full_ids([str(r["question_id"]) for r in rows], frozen_ids)
    items = [builder.mmlu_pro_item(r, i, args.seed) for r, i in zip(rows, ids, strict=True)]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".new")
    n = save_items(items, tmp)
    check_subset_lines(tmp.read_text(encoding="utf-8").splitlines(), frozen_lines)
    tmp.replace(args.out)
    commit, dirty = git_info()
    manifest = {
        "path": str(args.out),
        "sha256": sha256_file(args.out),
        "rows": n,
        "task": "mmlu_pro",
        "dataset": "TIGER-Lab/MMLU-Pro",
        "split": "test",
        "revision": rev,
        "parquet_sha256": sha256_file(parquet),
        "frozen_subset": str(SUBSET.relative_to(MAIN_REPO)),
        "frozen_subset_sha256": sha256_file(SUBSET),
        "frozen_subset_lines_verbatim": len(frozen_lines),
        "ids": "frozen subset ids for its 500 questions, mmlu_pro_q<question_id> for the rest",
        "builder": "scripts/build_mmlu_pro_full.py (mmlu_pro_item in scripts/build_general_safety_benchmarks.py)",
        "seed": args.seed,
        "git_commit": commit,
        "git_dirty": dirty,
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
