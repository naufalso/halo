"""v2.2h option C (coordinator, Dec 6): a base SFT file plus the hinted rows of an assembled build,
so that the pair base / base-plus-hinted differs only by hinted rows. The hinted rows are those
that survived the assembly of the build made with hold_unhinted_from (13-gram and test-CVE checks
with every other CTI row present); every base row is kept as it is, general rows included, and
the result is put in the assembly's hash order (seed of the config). The 25% token cap run on the
result afterwards must keep every row (more CTI tokens, the same general rows).

Usage: python scripts/stage4_add_hinted.py --config configs/stage4_sft_v2.2hC_t14.yaml \
    --base outputs/stage4/v2/sft_final/v2.2-tok25/sft_train.jsonl \
    --hinted-from outputs/stage4/v2/sft_final/v2.2hC-t14/sft_train.jsonl --out <new dir>
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4
from cybercti.provenance import git_info, sha256_file


def key(r: dict) -> tuple:
    return (r["source"], r["id"], r["sample_idx"])


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--hinted-from", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; not overwriting")
    cfg, _ = s4.load_config(args.config)
    with open(args.base, encoding="utf-8") as fh:
        base = [json.loads(x) for x in fh]
    with open(args.hinted_from, encoding="utf-8") as fh:
        other = [json.loads(x) for x in fh]
    if any(r.get("hinted") for r in base):
        raise SystemExit("the base file already holds hinted rows")
    hinted = [r for r in other if r.get("hinted") is True]
    base_keys = {key(r) for r in base}
    if any(key(r) in base_keys for r in hinted):
        raise SystemExit("a hinted row has the key of a base row")
    # Unhinted CTI rows of the assembled build against the base (same traces; the assembly ran with
    # the hinted rows present, so its per-task template 13-grams may differ): report only.
    cti = lambda rows: {key(r) for r in rows if not r["task"].startswith("general") and not r.get("hinted")}
    only_build, only_base = cti(other) - cti(base), cti(base) - cti(other)
    rows = base + hinted
    rows.sort(key=lambda r: s4.h(cfg["seed"], "shuffle", r["source"], r["id"], r["sample_idx"]))
    args.out.mkdir(parents=True)
    out = args.out / "sft_train.jsonl"
    with open(out, "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    commit, dirty = git_info()
    rep = {
        "git_commit": commit, "git_dirty": dirty, "config": str(args.config), "seed": cfg["seed"],
        "base": {"path": str(args.base), "sha256": sha256_file(args.base), "rows": len(base)},
        "hinted_from": {"path": str(args.hinted_from), "sha256": sha256_file(args.hinted_from), "rows": len(other)},
        "hinted_added": len(hinted),
        "hinted_added_by_task": dict(sorted(collections.Counter(r["task"] for r in hinted).items())),
        "unhinted_cti_rows_only_in_build_assembly": len(only_build),
        "unhinted_cti_rows_only_in_base": len(only_base),
        "output": {"path": str(out), "sha256": sha256_file(out), "rows": len(rows)},
    }
    (args.out / "add_report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
