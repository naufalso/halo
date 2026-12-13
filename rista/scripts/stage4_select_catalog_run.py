"""Shards for the t14 mitigation-catalog sampling run (Stage 4 SFT v2, worker V).

Gemma names mitigation IDs wrongly in about 95% of its passing t14 replies, and the catalog
filter drops those replies. This run asks the same t14 items again with one reference block
added to the system prompt: every active ATT&CK Enterprise mitigation created before the
cutoff, as "ID: official name". The block is the same for every item, so it carries no gold
answer. Item ids stay unchanged; only the prompt differs, and the item records
meta.extra.prompt_variant. The SFT builder puts the original prompt (without the block) in the
SFT row and drops replies that refer to the block.

Items: every t14 train item that is not a Stage 5 RL candidate (the t14 SFT pool once r3 is
sampled). Order: items with no passing reply in the prior runs (r1, r2) first, then items no
prior run sampled, then the rest; hash order inside each group. Shards take items round-robin,
so each shard starts with the never-solved items.

  --pilot N        write one shard of N items in hash order over the whole pool
  --exclude-run D  leave out the items of an earlier selection (the pilot)

Writes <out>/shard_XX.jsonl, <out>/block.txt and <out>/selection.json (block sha256, counts,
gold IDs missing from the block, git commit).

Usage: python scripts/stage4_select_catalog_run.py --out <dir> [--config configs/stage4_sampling_t14cat.yaml]
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.catalogs.attack import AttackCatalog
from cybercti.data import stage4 as s4
from cybercti.provenance import code_fingerprint, git_info, sha256_file

MID_RE = re.compile(r"^M\d{4}$")
PROMPT_VARIANT = "mitigation_catalog"


def mitigation_block(stix_path: Path, cutoff: str, header: str) -> tuple[str, list[dict], dict]:
    """The reference block: active Enterprise mitigations created before the cutoff, by ID."""
    bundle = json.loads(stix_path.read_text(encoding="utf-8"))
    rows, skipped = [], collections.Counter()
    for o in bundle.get("objects", []):
        if o.get("type") != "course-of-action":
            continue
        mid = next(
            (
                str(r["external_id"]).upper()
                for r in o.get("external_references") or []
                if r.get("source_name") == "mitre-attack" and r.get("external_id")
            ),
            None,
        )
        if not mid or not MID_RE.match(mid):
            skipped["no_mitigation_id"] += 1
            continue
        if o.get("revoked") or o.get("x_mitre_deprecated"):
            skipped["revoked_or_deprecated"] += 1
            continue
        if str(o.get("created", ""))[:10] >= cutoff:
            skipped["created_after_cutoff"] += 1
            rows.append({"id": mid, "name": o["name"], "created": o.get("created"), "in_block": False})
            continue
        rows.append({"id": mid, "name": o["name"], "created": o.get("created"), "in_block": True})
    rows.sort(key=lambda r: r["id"])
    lines = [header] + [f"{r['id']}: {r['name']}" for r in rows if r["in_block"]]
    return "\n".join(lines), rows, dict(skipped)


def with_block(item: dict, block: str, block_sha: str) -> dict:
    out = json.loads(json.dumps(item))
    sys_turns = [m for m in out["prompt"] if m["role"] == "system"]
    if len(sys_turns) != 1:
        raise SystemExit(f"{item['id']}: expected one system turn")
    sys_turns[0]["content"] = sys_turns[0]["content"] + "\n\n" + block
    extra = out.setdefault("meta", {}).setdefault("extra", {})
    extra["prompt_variant"] = PROMPT_VARIANT
    extra["prompt_variant_sha256"] = block_sha
    return out


def prior_passes(run_dirs: list[str], task: str, cfg: dict) -> dict[str, int]:
    """Passing replies per item over the prior runs (decision 1 pass rule)."""
    out: dict[str, int] = {}
    for d in run_dirs:
        for f in s4.prediction_files(Path(d)):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if f'"task": "{task}"' not in line and f'"task":"{task}"' not in line:
                        continue
                    r = json.loads(line)
                    if r["task"] != task:
                        continue
                    out[r["id"]] = out.get(r["id"], 0) + int(s4.passes(r, cfg))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/stage4_sampling_t14cat.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--exclude-run", type=Path, action="append", default=[])
    ap.add_argument("--shards", type=int, default=None, help="override the config's shard count")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    task = cfg["task"]
    commit, dirty = git_info()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Refusing to overwrite a non-empty {args.out}")

    # Frozen train file, checked against the manifest.
    path = Path(cfg["data_dir"]) / "tasks" / f"{task}_train.clean.jsonl"
    manifest = yaml.safe_load(Path(cfg["manifest"]).read_text(encoding="utf-8")) or {}
    want = {
        str(e["local_path"]): str(e["sha256"])
        for e in manifest.get("datasets", []) or []
        if isinstance(e, dict) and e.get("local_path") and e.get("sha256")
    }.get(f"data/processed/stage3/{cfg['cutoff']}/tasks/{path.name}")
    sha = sha256_file(path)
    if sha != want:
        raise SystemExit(f"sha256 mismatch for {path}: {sha} != manifest {want}")
    items = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    rl_ids: set[str] = set()
    with open(cfg["rl_candidates"], encoding="utf-8") as fh:
        rl_ids = {json.loads(ln)["id"] for ln in fh if ln.strip()}
    excluded_runs: dict[str, int] = {}
    skip: set[str] = set()
    for d in args.exclude_run:
        ids: set[str] = set()
        for f in sorted(glob.glob(f"{d}/shard_??.jsonl")):
            with open(f, encoding="utf-8") as fh:
                ids |= {json.loads(ln)["id"] for ln in fh if ln.strip()}
        excluded_runs[str(d)] = len(ids)
        skip |= ids
    pool = [it for it in items if it["id"] not in rl_ids]
    n_pool = len(pool)
    pool = [it for it in pool if it["id"] not in skip]

    # The block, and every gold ID of the task checked against it.
    stix = Path(cfg["attack_stix"])
    block, mit_rows, skipped = mitigation_block(stix, cfg["cutoff"], cfg["block_header"])
    if cfg.get("block_footer"):  # an instruction after the list, the same for every item
        block = block + "\n\n" + cfg["block_footer"].strip()
    block_sha = hashlib.sha256(block.encode()).hexdigest()
    in_block = {r["id"] for r in mit_rows if r["in_block"]}
    active = set(AttackCatalog.from_stix_file(stix).mitigations)
    gold_ids = collections.Counter(
        m for it in items for m in json.loads(it["answer"]).get("mitigations", [])
    )
    missing_gold = {m: c for m, c in gold_ids.items() if m not in in_block}
    if active - {r["id"] for r in mit_rows}:
        raise SystemExit(f"catalog mitigations missing from the STIX scan: {sorted(active - {r['id'] for r in mit_rows})}")

    # Order: never solved in prior runs, then not sampled, then solved.
    passes = prior_passes(cfg["prior_runs"], task, cfg)
    seed = cfg["seed"]

    def group(it: dict) -> int:
        if it["id"] not in passes:
            return 1
        return 0 if passes[it["id"]] == 0 else 2

    groups = collections.Counter(group(it) for it in pool)
    if args.pilot:
        chosen = sorted(pool, key=lambda it: s4.h(seed, "pilot", it["id"]))[: args.pilot]
        n_shards = 1
    else:
        chosen = sorted(pool, key=lambda it: (group(it), s4.h(seed, "order", it["id"])))
        n_shards = int(args.shards or cfg["shards"])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "block.txt").write_text(block + "\n", encoding="utf-8")
    counts = []
    for s in range(n_shards):
        part = chosen[s::n_shards]
        with open(args.out / f"shard_{s:02d}.jsonl", "w", encoding="utf-8") as fo:
            for it in part:
                fo.write(json.dumps(with_block(it, block, block_sha), ensure_ascii=False) + "\n")
        counts.append(len(part))

    summary = {
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "settings": cfg,
        "pilot": args.pilot,
        "git_commit": commit,
        "git_dirty": dirty,
        "git_code_fingerprint": code_fingerprint(),
        "train_file": {"path": str(path), "sha256": sha, "items": len(items)},
        "rl_candidates": {"path": cfg["rl_candidates"], "sha256": sha256_file(Path(cfg["rl_candidates"])),
                          "task_items_excluded": sum(1 for it in items if it["id"] in rl_ids)},
        "excluded_runs": excluded_runs,
        "pool_items": n_pool,
        "pool_items_after_exclusions": len(pool),
        "order_groups": {"never_solved_prior": groups[0], "not_sampled_prior": groups[1],
                         "solved_prior": groups[2]},
        "attack_stix": {"path": str(stix), "sha256": sha256_file(stix)},
        "prompt_variant": PROMPT_VARIANT,
        "block_sha256": block_sha,
        "block_mitigations": len(in_block),
        "mitigations_left_out": [r for r in mit_rows if not r["in_block"]],
        "skipped_objects": skipped,
        "gold_ids_in_task": len(gold_ids),
        "gold_ids_missing_from_block": missing_gold,
        "total_selected": len(chosen),
        "shards": counts,
    }
    (args.out / "selection.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("pool_items", "pool_items_after_exclusions", "order_groups",
                                              "block_mitigations", "gold_ids_missing_from_block",
                                              "total_selected", "shards")}, indent=1))


if __name__ == "__main__":
    main()
