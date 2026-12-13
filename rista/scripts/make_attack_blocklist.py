"""Make configs/attack_procedure_blocklist.json from a dedup run.

The t12 to t14 items each hold one ATT&CK procedure sentence, keyed by its earliest
relationship ID. Every t12 to t14 train or dev item that dedup or a later step
(``stage3_core_overlap.py``) removed marks a sentence that matched a benchmark or
test item; ``train_exact`` rows (one train item equal to another) do not and are
skipped. This script expands those keys to every relationship that carries the same
sentence and writes the sorted list, which the t15 and t18 generators skip in train
and dev (see ``cybercti.tasks._attack_items.procedure_blocklist``).

Usage (on a compute node):
    python scripts/make_attack_blocklist.py --removed <dedup dir>/removed_ids.jsonl --cutoff <date>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from cybercti.data.config import GenContext, load_data_config
from cybercti.provenance import git_info, sha256_file
from cybercti.tasks._attack_items import PROCEDURE_BLOCKLIST_PATH, procedure_records

_ITEM_RE = re.compile(r"^t1[234]_(?:train|dev)_(relationship--[0-9a-f-]+)$")


def removed_procedure_keys(removed: Path) -> set[str]:
    """Procedure keys of t12 to t14 train/dev items removed for a benchmark or test match.

    ``train_exact`` rows (a train item equal to another train item) are skipped: the
    sentence was not matched against a benchmark or test item.
    """
    keys: set[str] = set()
    with removed.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["reason"].startswith("train_exact"):
                continue
            match = _ITEM_RE.match(row["id"])
            if match:
                keys.add(match.group(1))
    return keys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--removed", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=PROCEDURE_BLOCKLIST_PATH)
    parser.add_argument(
        "--cutoff",
        default=None,
        help="Cutoff of the dedup run (default: configs/data.yaml)",
    )
    args = parser.parse_args()

    keys = removed_procedure_keys(args.removed)

    ctx = GenContext.from_config(load_data_config(), cutoff_date=args.cutoff)
    attack = ctx.catalogs.attack
    if attack is None:
        raise SystemExit(f"ATT&CK catalog missing under {ctx.catalog_dir}")
    by_key = {rec.key: rec for rec in procedure_records(attack)}
    missing = sorted(k for k in keys if k not in by_key)
    if missing:
        raise SystemExit(
            f"{len(missing)} removed keys are not procedure records, e.g. {missing[:3]}"
        )
    rel_ids = sorted({rid for k in keys for rid in by_key[k].rel_ids})

    commit, dirty = git_info()
    out = {
        "description": (
            "ATT&CK relationship IDs whose procedure sentence matched a benchmark or test "
            "item in dedup (t12 to t14 train/dev removals). t15 and t18 skip them in "
            "train and dev."
        ),
        "removed_ids_sha256": sha256_file(args.removed),
        "git_commit": commit,
        "git_dirty": dirty,
        "cutoff_date": ctx.cutoff_date,
        "sentences": len(keys),
        "relationship_ids": rel_ids,
    }
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"{len(keys)} sentences, {len(rel_ids)} relationship IDs -> {args.out}")


if __name__ == "__main__":
    main()
