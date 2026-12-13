#!/usr/bin/env python3
"""Export all 6 RISys-Lab/RISTA-Datasets Parquet configs to Halo JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SFT_CONFIGS = ("mt", "sft1", "sft1_cc_by_sa", "sft2", "sft2_cc_by_sa")


def export_datasets(out_dir: Path, dataset_id: str) -> None:
    """Download public Parquet configs from Hugging Face and write Halo JSONL files."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)

    for cfg in SFT_CONFIGS:
        ds = load_dataset(dataset_id, cfg, split="train")
        dest = out_dir / f"{cfg}.jsonl"
        with dest.open("w", encoding="utf-8") as f:
            for r in ds:
                msgs = [{k: v for k, v in m.items() if v is not None} for m in r["messages"]]
                row: dict = {"id": r["id"], "messages": msgs}
                if cfg in ("mt", "sft1", "sft1_cc_by_sa"):
                    row["reasoning_effort"] = "off"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {dest} ({len(ds)} rows)")

    rl_ds = load_dataset(dataset_id, "rl", split="train")
    rl_dest = out_dir / "rl.jsonl"
    with rl_dest.open("w", encoding="utf-8") as f:
        for r in rl_ds:
            rw = json.loads(r["reward"])
            if "kind" in rw:
                ref = {"id": r["id"], "task": r["task"], **rw}
            else:
                ref = {
                    "id": r["id"],
                    "task": r["task"],
                    "split": "train",
                    "prompt": r["prompt"],
                    "answer": rw["answer"],
                    "meta": {
                        "source": r["source"],
                        "source_id": rw.get("source_id") or r["id"],
                        "date": rw.get("date"),
                        "license": r["license"],
                        "generator_version": "rista-release",
                        "train_ok": True,
                        "extra": rw.get("context") or {},
                    },
                }
            row = {
                "id": r["id"],
                "task": r["task"],
                "prompt": r["prompt"],
                "reward_ref": json.dumps(ref, ensure_ascii=False),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {rl_dest} ({len(rl_ds)} rows)")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export RISys-Lab/RISTA-Datasets Parquet configs to Halo JSONL files."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/rista_data"),
        help="Output directory for exported JSONL files (default: /tmp/rista_data).",
    )
    parser.add_argument(
        "--dataset-id",
        default="RISys-Lab/RISTA-Datasets",
        help="Hugging Face dataset repo ID (default: RISys-Lab/RISTA-Datasets).",
    )
    args = parser.parse_args()
    export_datasets(args.out_dir, args.dataset_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
