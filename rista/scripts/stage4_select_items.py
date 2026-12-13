"""Select frozen train items for Stage 4 sampling and split them into shards.

Reads configs/stage4_sampling.yaml, checks every input file's sha256 against
data/manifests/datasets.yaml, applies the per-task budget and the D10 caps, and writes
<out>/shard_XX.jsonl plus <out>/selection.json (counts, caps, hashes, git commit).

Usage: python scripts/stage4_select_items.py --out outputs/stage4/sampling/<run> [--config ...]
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.provenance import code_fingerprint, git_info, sha256_file


def _manifest_hashes(path: Path) -> dict[str, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        str(e["local_path"]): str(e["sha256"])
        for e in raw.get("datasets", []) or []
        if isinstance(e, dict) and e.get("local_path") and e.get("sha256")
    }


def _group_keys(task: str, row: dict) -> list[str]:
    keys = [f"answer:{row['answer']}"]
    if task == "t06":
        src = ((row.get("meta") or {}).get("extra") or {}).get(
            "gold_source"
        ) or "unknown"
        keys.append(f"assigner:{src}")
    return keys


def select_task(
    task: str, rows: list[dict], cfg: dict, rng: random.Random
) -> tuple[list[dict], dict]:
    budget = int(cfg.get("budgets", {}).get(task, cfg["default_budget"]))
    if len(rows) <= budget:
        return list(rows), {
            "available": len(rows),
            "budget": budget,
            "selected": len(rows),
            "capped": False,
        }
    caps = {"answer": max(1, int(cfg["max_answer_share"] * budget))}
    if task == "t06":
        caps["assigner"] = max(1, int(cfg["t06_max_assigner_share"] * budget))
    order = list(range(len(rows)))
    rng.shuffle(order)
    counts: collections.Counter[str] = collections.Counter()
    chosen: list[dict] = []
    for i in order:
        keys = _group_keys(task, rows[i])
        if any(counts[k] >= caps[k.split(":", 1)[0]] for k in keys):
            continue
        chosen.append(rows[i])
        counts.update(keys)
        if len(chosen) == budget:
            break
    top = collections.Counter()
    for r in chosen:
        for k in _group_keys(task, r):
            top[k] += 1
    info = {
        "available": len(rows),
        "budget": budget,
        "selected": len(chosen),
        "capped": True,
        "caps": caps,
        "top_groups": top.most_common(5),
    }
    return chosen, info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/stage4_sampling.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    data_dir = Path(cfg["data_dir"])
    expected = _manifest_hashes(Path(cfg["manifest"]))
    # Manifest path of the task files; manifest_rel_dir names another folder (the CC-BY-SA
    # task files under cc_by_sa/tasks).
    rel_dir = cfg.get("manifest_rel_dir") or "data/processed/stage3/" + cfg["cutoff"] + "/tasks"

    commit, dirty = git_info()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"Refusing to overwrite a non-empty {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    # Items already used elsewhere (an earlier sampling run, RL candidates) are left out.
    excluded: set[str] = set()
    excluded_files = {}
    # glob.glob takes absolute patterns too (outputs may live in another worktree).
    for pat in cfg.get("exclude_ids_from") or []:
        hits = sorted(glob.glob(pat))
        if not hits:
            raise SystemExit(f"exclude_ids_from pattern matches no file: {pat}")
        for f in map(Path, hits):
            with open(f, encoding="utf-8") as fh:
                ids = {json.loads(ln)["id"] for ln in fh if ln.strip()}
            excluded |= ids
            excluded_files[str(f)] = {"sha256": sha256_file(f), "ids": len(ids)}
    # Optionally only items listed in these files (the RL candidates, for the full-coverage run).
    included: set[str] | None = None
    for pat in cfg.get("include_ids_from") or []:
        hits = sorted(glob.glob(pat))
        if not hits:
            raise SystemExit(f"include_ids_from pattern matches no file: {pat}")
        for f in hits:
            with open(f, encoding="utf-8") as fh:
                ids = {json.loads(ln)["id"] for ln in fh if ln.strip()}
            included = ids if included is None else included | ids
            excluded_files[f"include:{f}"] = {"sha256": sha256_file(Path(f)), "ids": len(ids)}
    selected: list[tuple[str, str]] = []  # (task, raw line)
    report: dict[str, dict] = {}
    for task in cfg["tasks"]:
        path = data_dir / "tasks" / f"{task}_train.clean.jsonl"
        sha = sha256_file(path)
        want = expected.get(f"{rel_dir}/{path.name}")
        if want is None:
            raise SystemExit(f"{path.name} is not in {cfg['manifest']}")
        if sha != want:
            raise SystemExit(f"sha256 mismatch for {path}: {sha} != manifest {want}")
        # Newline split only: str.splitlines() also splits on U+2028 inside JSON strings.
        with open(path, encoding="utf-8") as fh:
            lines = [ln.rstrip("\n") for ln in fh if ln.strip()]
        rows = [json.loads(ln) for ln in lines]
        n_all = len(rows)
        keep = [
            i
            for i, r in enumerate(rows)
            if r["id"] not in excluded and (included is None or r["id"] in included)
        ]
        rows, lines = [rows[i] for i in keep], [lines[i] for i in keep]
        by_id = {r["id"]: ln for r, ln in zip(rows, lines, strict=True)}
        rng = random.Random(f"{cfg['seed']}:{task}")
        chosen, info = select_task(task, rows, cfg, rng)
        info["sha256"] = sha
        info["excluded"] = n_all - len(rows)
        report[task] = info
        selected.extend((task, by_id[r["id"]]) for r in chosen)
        print(
            f"{task}: {info['selected']}/{info['available']} (budget {info['budget']})"
        )

    random.Random(cfg["seed"]).shuffle(selected)
    n = int(cfg["shards"])
    shard_counts = []
    for s in range(n):
        part = [ln for _, ln in selected[s::n]]
        (args.out / f"shard_{s:02d}.jsonl").write_text(
            "\n".join(part) + "\n", encoding="utf-8"
        )
        shard_counts.append(len(part))

    summary = {
        "config": str(args.config),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "settings": cfg,
        "git_commit": commit,
        "git_dirty": dirty,
        "git_code_fingerprint": code_fingerprint(),
        "excluded_from": excluded_files,
        "total_selected": len(selected),
        "shards": shard_counts,
        "tasks": report,
    }
    (args.out / "selection.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"total {len(selected)} items in {n} shards: {shard_counts}; commit {commit[:7]} dirty={dirty}"
    )


if __name__ == "__main__":
    main()
