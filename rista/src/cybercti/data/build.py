"""Build task datasets from the per-task generators.

Each task ``tNN`` lives in ``cybercti.tasks.tNN`` and exposes:

* ``GENERATOR_VERSION: str``
* ``generate(ctx: GenContext) -> list[Item]``: items for every split the task allows,
  deterministic given ``ctx`` (same ctx, same items in the same order).

Usage (run on a compute node, never on the login node)::

    python -m cybercti.data.build --tasks t12,t13 [--cutoff 2025-07-01] [--seed 42]
        [--out-dir DIR] [--max-per-split N] [--allow-dirty]

Writes ``<out-dir>/<task>_<split>.jsonl`` and ``<out-dir>/build_report.json`` with the
counts, date ranges, cutoff, seed and git commit. Every item is checked with
``validate_item``. Freezing into ``data/manifests/datasets.yaml`` is a separate,
deliberate step done by the Stage 3 integrator.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from cybercti.data.config import REPO_ROOT, GenContext, load_data_config
from cybercti.provenance import require_clean_code, sha256_file
from cybercti.schema import Item, save_items
from cybercti.tasks.registry import get_default_registry, validate_item


def load_generator(task_id: str) -> Any:
    module = importlib.import_module(f"cybercti.tasks.{task_id}")
    if not hasattr(module, "generate") or not hasattr(module, "GENERATOR_VERSION"):
        raise AttributeError(
            f"cybercti.tasks.{task_id} must define generate() and GENERATOR_VERSION"
        )
    return module


def check_items(task_id: str, items: list[Item], ctx: GenContext) -> None:
    """Shared invariants every generator must keep."""
    seen: set[str] = set()
    for item in items:
        if item.task != task_id:
            raise ValueError(
                f"{task_id} generator produced an item for {item.task!r}: {item.id}"
            )
        if item.id in seen:
            raise ValueError(f"duplicate item id {item.id!r}")
        seen.add(item.id)
        validate_item(item)
        if item.split == "test" and item.meta.train_ok is not False:
            raise ValueError(f"test item {item.id!r} must set meta.train_ok=False")
        dated = item.meta.date is not None
        if dated and item.split == "test" and not ctx.is_post_cutoff(item.meta.date):
            raise ValueError(
                f"test item {item.id!r} dated {item.meta.date} is before the cutoff"
            )
        if dated and item.split != "test" and ctx.is_post_cutoff(item.meta.date):
            raise ValueError(
                f"{item.split} item {item.id!r} dated {item.meta.date} is on or after the cutoff"
            )


def summarize(items: list[Item]) -> dict[str, Any]:
    by_split: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        by_split[item.split].append(item)
    out: dict[str, Any] = {}
    for split, rows in sorted(by_split.items()):
        dates = sorted(i.meta.date for i in rows if i.meta.date)
        out[split] = {
            "rows": len(rows),
            "undated": sum(1 for i in rows if not i.meta.date),
            "date_min": dates[0] if dates else None,
            "date_max": dates[-1] if dates else None,
            "sources": dict(Counter(i.meta.source for i in rows)),
        }
    return out


def build(
    task_ids: list[str],
    ctx: GenContext,
    out_dir: Path,
    *,
    max_per_split: int | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for task_id in task_ids:
        module = load_generator(task_id)
        items = list(module.generate(ctx))
        check_items(task_id, items, ctx)
        by_split: dict[str, list[Item]] = defaultdict(list)
        for item in items:
            by_split[item.split].append(item)
        files = {}
        for split, rows in sorted(by_split.items()):
            if max_per_split is not None:
                rows = rows[:max_per_split]
            path = out_dir / f"{task_id}_{split}.jsonl"
            save_items(rows, path)
            files[split] = {
                "path": str(path),
                "rows": len(rows),
                "sha256": sha256_file(path),
            }
        report[task_id] = {
            "generator_version": module.GENERATOR_VERSION,
            "summary": summarize(items),
            "files": files,
        }
        print(
            f"{task_id}: "
            + ", ".join(f"{s}={len(r)}" for s, r in sorted(by_split.items()))
        )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--tasks", required=True, help="comma-separated task IDs, or 'all'"
    )
    parser.add_argument(
        "--cutoff", default=None, help="override configs/data.yaml cutoff_date"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="sampling seed (splits stay fixed)"
    )
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--max-per-split", type=int, default=None, help="for smoke tests only"
    )
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args(argv)

    commit, dirty = require_clean_code(allow_dirty=args.allow_dirty)
    cfg = load_data_config()
    ctx = GenContext.from_config(
        cfg, cutoff_date=args.cutoff, seed=args.seed, raw_dir=args.raw_dir
    )
    registry = get_default_registry()
    task_ids = registry.task_ids() if args.tasks == "all" else args.tasks.split(",")
    for tid in task_ids:
        registry.get(tid)
    out_dir = args.out_dir or (REPO_ROOT / cfg.out_dir)
    report = build(task_ids, ctx, out_dir, max_per_split=args.max_per_split)
    meta = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_commit": commit,
        "git_dirty": dirty,
        "cutoff_date": ctx.cutoff_date,
        "seed": ctx.seed,
        "split_seed": ctx.split_seed,
        "raw_dir": str(ctx.raw_dir),
        "max_per_split": args.max_per_split,
    }
    report_path = out_dir / "build_report.json"
    existing = (
        json.loads(report_path.read_text()) if report_path.exists() else {"tasks": {}}
    )
    existing["tasks"].update({tid: {**meta, **r} for tid, r in report.items()})
    report_path.write_text(
        json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"report: {report_path}")


if __name__ == "__main__":
    main()
