"""Stage 5 RL candidate prompts from the Stage 4 split (work item F).

Split tasks (configs/stage4_sft.yaml `split_tasks`) contribute their r1 RL pool: the half of the
sampled items that never gets SFT traces, with r1 pass counts. SFT-only tasks contribute train
items that r1 did not sample, in hash order, under the D10 caps (gold-answer share, t06 assigner
share). The train files are checked against the sha256 that the r1 selection recorded.
Stage 5 resamples every candidate with the first SFT checkpoint and keeps mixed groups.

Writes under --out: rl_candidates.jsonl (full items plus an `r1` field, null for unsampled
items) and rl_report.json.

Usage: python scripts/stage4_rl_prompts.py --sft-dir outputs/stage4/sft/v1 --out outputs/stage4/rl/v1
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4
from cybercti.provenance import code_fingerprint, git_info, sha256_file


def capped_draw(task: str, rows: list[dict], cfg: dict) -> list[dict]:
    """Hash-ordered draw; the caps are re-applied at the final size when fewer items fit."""
    ordered = sorted(rows, key=lambda r: s4.h(cfg["seed"], "rl", r["id"]))
    size = min(int(cfg["rl_unsampled_per_task"]), len(ordered))
    while True:
        acap = max(1, math.floor(float(cfg["rl_answer_share"]) * size))
        gcap = max(1, math.floor(float(cfg["rl_t06_assigner_share"]) * size))
        seen_a: collections.Counter = collections.Counter()
        seen_g: collections.Counter = collections.Counter()
        out = []
        for r in ordered:
            if len(out) >= size:
                break
            g = ((r.get("meta") or {}).get("extra") or {}).get("gold_source")
            if seen_a[r["answer"]] >= acap or (task == "t06" and seen_g[g] >= gcap):
                continue
            seen_a[r["answer"]] += 1
            seen_g[g] += 1
            out.append(r)
        if len(out) == size:
            return out
        size = len(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/stage4_sft.yaml"))
    ap.add_argument(
        "--sft-dir",
        type=Path,
        required=True,
        help="output folder of stage4_build_sft.py",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["seed"] = args.seed
    run_dir = Path(cfg["run_dir"])
    selection = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))
    data_dir = Path(selection["settings"]["data_dir"])
    commit, dirty = git_info()

    stats = {}
    with open(args.sft_dir / "r1_item_stats.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            stats[r["id"]] = r
    sampled = set(stats)

    items: dict[str, dict] = {}
    for f in sorted(run_dir.glob("shard_??.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                it = json.loads(line)
                items[it["id"]] = it

    args.out.mkdir(parents=True, exist_ok=True)
    report: dict[str, dict] = {}
    n_out = 0
    with open(args.out / "rl_candidates.jsonl", "w", encoding="utf-8") as fo:
        for task in sorted({r["task"] for r in stats.values()}):
            if task in cfg["split_tasks"]:
                ids = sorted(
                    i
                    for i, r in stats.items()
                    if r["task"] == task and r["pool"] == "rl"
                )
                hist = collections.Counter(stats[i]["n_pass"] for i in ids)
                for i in ids:
                    st = stats[i]
                    row = dict(items[i])
                    row["r1"] = {
                        "n_pass": st["n_pass"],
                        "n": st["n"],
                        "mixed": st["mixed"],
                        "mean_score": round(sum(st["scores"]) / len(st["scores"]), 4),
                    }
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_out += len(ids)
                report[task] = {
                    "source": "r1_rl_pool",
                    "candidates": len(ids),
                    "r1_mixed": sum(stats[i]["mixed"] for i in ids),
                    "r1_pass_histogram": {k: hist[k] for k in range(9)},
                }
            elif task in cfg["sft_only_tasks"]:
                path = data_dir / "tasks" / f"{task}_train.clean.jsonl"
                sha = sha256_file(path)
                want = selection["tasks"][task]["sha256"]
                if sha != want:
                    raise SystemExit(
                        f"sha256 mismatch for {path}: {sha} != selection {want}"
                    )
                with open(path, encoding="utf-8") as fh:
                    rows = [json.loads(ln) for ln in fh if ln.strip()]
                rest = [r for r in rows if r["id"] not in sampled]
                chosen = capped_draw(task, rest, cfg)
                for r in chosen:
                    row = dict(r)
                    row["r1"] = None
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_out += len(chosen)
                top = collections.Counter(r["answer"] for r in chosen).most_common(1)
                report[task] = {
                    "source": "unsampled_train",
                    "train_items": len(rows),
                    "unsampled": len(rest),
                    "candidates": len(chosen),
                    "top_answer_share": round(top[0][1] / max(1, len(chosen)), 4)
                    if top
                    else None,
                    "train_sha256": sha,
                }
                if task == "t06":
                    g = collections.Counter(
                        ((r.get("meta") or {}).get("extra") or {}).get("gold_source")
                        for r in chosen
                    )
                    report[task]["top_assigner_share"] = round(
                        g.most_common(1)[0][1] / max(1, len(chosen)), 4
                    )
            else:
                raise SystemExit(
                    f"task {task} is in neither split_tasks nor sft_only_tasks"
                )

    # No RL candidate may also be an SFT trace item.
    sft_ids = set()
    with open(args.sft_dir / "cti_traces.jsonl", encoding="utf-8") as fh:
        for line in fh:
            sft_ids.add(json.loads(line)["id"])
    with open(args.out / "rl_candidates.jsonl", encoding="utf-8") as fh:
        overlap = sum(1 for line in fh if json.loads(line)["id"] in sft_ids)
    if overlap:
        raise SystemExit(f"{overlap} RL candidates also have SFT traces")

    summary = {
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "settings": cfg,
        "git_commit": commit,
        "git_dirty": dirty,
        "git_code_fingerprint": code_fingerprint(),
        "sft_dir": str(args.sft_dir),
        "item_stats_sha256": sha256_file(args.sft_dir / "r1_item_stats.jsonl"),
        "candidates": n_out,
        "sft_overlap": overlap,
        "tasks": report,
    }
    (args.out / "rl_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"candidates {n_out}; sft overlap {overlap}; commit {commit[:7]} dirty={dirty}"
    )
    for t, r in report.items():
        print(t, r)


if __name__ == "__main__":
    main()
