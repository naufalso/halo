"""Stage 5 RL hardness gate (worker L, step 6): re-sample the RL items on the start checkpoint and keep the mixed ones.

Two subcommands, both CPU only (run with srun or sbatch on prod, never on the login node):

  shards  Split an RL item list (scripts/stage5_rl_items.py output) into N shard files of eval items (the
          `reward_ref` column is the item's schema fields), tasks spread evenly over shards. The shards do not
          depend on the checkpoint, so they are written once per item list.
            python scripts/stage5_rl_gate.py shards --items <items.jsonl> --out <dir> [--n-shards 8]

  select  Read the re-sampling predictions (scripts/slurm/stage5_rl_resample.sbatch, `python -m cybercti.eval`
          rows), compute per item the decision 1 pass count and the score mean and spread over its replies, and
          keep the items whose pass rate is strictly between 0 and 1 (the spec's rule). Items that never pass but
          whose scores differ inside the group are counted apart (`--keep-spread` keeps them too: the reward is the
          graded score, so such groups still carry a gradient). Then the SFT builder's caps (`--no-caps` skips them)
          with its own functions and configs/stage4_sft.yaml: gold answer, t06 assigner and task shares. Writes the
          gated list (the item list's columns plus `start_n_pass`, `start_n`, `start_score_mean`,
          `start_score_std`) and a report with per-task counts and the start checkpoint's format and ID
          baselines (parse failures, truncation, empty answers, IDs and wrong IDs per reply) for the stop rules.
            python scripts/stage5_rl_gate.py select --items <items.jsonl> --run <resample dir> --out <gated.jsonl>

Never overwrites an output file.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

from cybercti.data import stage4 as s4
from cybercti.data.stage4 import passes

# Decision 1, as src/cybercti/rl_reward.py (t20_min_f1 added for RLVR v2: passes() raises on t20 without it).
PASS_CFG = {"set_min_recall": 0.5, "t18_min_precision": 0.9, "t20_min_f1": 0.8}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_state() -> dict:
    root = Path(__file__).resolve().parent.parent
    try:
        commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "scripts", "src"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    return {"git_commit": commit, "git_dirty": dirty}


def order_key(seed: int, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()


def read_items(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def cmd_shards(a: argparse.Namespace) -> None:
    items = read_items(a.items)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    by_task = collections.defaultdict(list)
    for r in items:
        by_task[r["task"]].append(r)
    shards: list[list[dict]] = [[] for _ in range(a.n_shards)]
    k = 0
    for t in sorted(by_task):
        for r in sorted(by_task[t], key=lambda r: order_key(a.seed, r["id"])):
            shards[k % a.n_shards].append(json.loads(r["reward_ref"]))
            k += 1
    counts = {}
    for i, rows in enumerate(shards):
        path = out / f"shard_{i:02d}.jsonl"
        with open(path, "x", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[path.name] = dict(sorted(collections.Counter(r["task"] for r in rows).items()))
    manifest = {
        **git_state(), "argv": sys.argv,
        "items": {"path": str(a.items), "sha256": sha256(a.items), "rows": len(items)},
        "n_shards": a.n_shards, "seed": a.seed,
        "per_task": {t: len(v) for t, v in sorted(by_task.items())}, "per_shard": counts,
    }
    with open(out / "manifest.json", "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    print(f"{len(items)} items in {a.n_shards} shards under {out}: "
          f"{[sum(c.values()) for c in counts.values()]}")


def read_predictions(run: Path) -> tuple[list[dict], list[str], int]:
    """Replies by (item, sample index), once each. A shard that timed out and was rerun has two folders; a finished
    file wins over a .partial, and within each kind the later job wins (as Stage 4's load_run)."""
    files = []
    for shard_dir in sorted(glob.glob(str(run / "shard_*-*"))):
        for name, rank in (("predictions_seed42.jsonl.partial", 0), ("predictions_seed42.jsonl", 1)):
            path = Path(shard_dir) / name
            if path.exists():
                files.append((rank, shard_dir, path))
    files.sort(key=lambda x: (x[0], x[1]))
    by_key: dict[tuple[str, int], dict] = {}
    n_read = 0
    for _, _, path in files:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    by_key[(r["id"], int(r["sample_idx"]))] = r
                    n_read += 1
    return list(by_key.values()), [str(p) for _, _, p in files], n_read - len(by_key)


def cmd_select(a: argparse.Namespace) -> None:
    items = read_items(a.items)
    by_id = {r["id"]: r for r in items}
    run = Path(a.run)
    rows, files, n_dup = read_predictions(run)
    if not rows:
        sys.exit(f"no predictions under {run}")
    per_item = collections.defaultdict(list)
    for r in rows:
        if r["id"] in by_id:
            per_item[r["id"]].append(r)
    n_expected = a.n_samples

    stats = {}
    for iid, rs in per_item.items():
        scores = [float(r["score"]) for r in rs]
        stats[iid] = {
            "n": len(rs), "n_pass": sum(1 for r in rs if passes(r, PASS_CFG)),
            "score_mean": statistics.fmean(scores), "score_std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
        }

    keep_ids, per_task = [], {}
    tasks = sorted({r["task"] for r in items})
    for t in tasks:
        ids = [r["id"] for r in items if r["task"] == t]
        sampled = [i for i in ids if i in stats]
        complete = [i for i in sampled if stats[i]["n"] >= n_expected]
        all_pass = [i for i in complete if stats[i]["n_pass"] == stats[i]["n"]]
        all_fail = [i for i in complete if stats[i]["n_pass"] == 0]
        mixed = [i for i in complete if 0 < stats[i]["n_pass"] < stats[i]["n"]]
        spread = [i for i in all_fail if stats[i]["score_std"] > 0]
        flat_pass_spread = [i for i in all_pass if stats[i]["score_std"] > 0]
        kept = mixed + (spread if a.keep_spread else [])
        keep_ids += kept
        trs = [r for r in rows if r["task"] == t and r["id"] in by_id]
        sets = [r for r in trs if isinstance((r.get("details") or {}).get("pred"), list)]
        per_task[t] = {
            "items": len(ids), "sampled": len(sampled), "complete": len(complete), "all_pass": len(all_pass),
            "all_fail": len(all_fail), "mixed": len(mixed), "all_fail_score_spread": len(spread),
            "all_pass_score_spread": len(flat_pass_spread), "kept_before_caps": len(kept),
            "replies": len(trs),
            "pass_rate": statistics.fmean(passes(r, PASS_CFG) for r in trs) if trs else None,
            "score_mean": statistics.fmean(float(r["score"]) for r in trs) if trs else None,
            "parse_fail_rate": statistics.fmean(bool(r["parse_failed"]) for r in trs) if trs else None,
            "truncated_rate": statistics.fmean(r.get("finish_reason") == "length" for r in trs) if trs else None,
            "empty_answer_rate": statistics.fmean(not (r.get("completion") or "").strip() for r in trs)
            if trs else None,
            "api_errors": sum(r.get("api_error") is not None for r in trs),
            "scorer_errors": sum(r.get("scorer_error") is not None for r in trs),
        }
        if sets:
            n_pred = [len(r["details"]["pred"]) for r in sets]
            wrong = [len(r["details"]["pred"]) * (1 - float(r["details"]["precision"])) for r in sets
                     if r["details"].get("precision") is not None]
            per_task[t]["ids_per_reply"] = statistics.fmean(n_pred)
            per_task[t]["wrong_ids_per_reply"] = statistics.fmean(wrong) if wrong else None
            per_task[t]["wrong_ids_total"] = round(sum(wrong), 1) if wrong else None

    # Caps: the SFT builder's own functions and settings (configs/stage4_sft.yaml, approved Dec 5): gold-answer
    # share 5% on the budgeted tasks and 25% on the rest, t06 assigner 25%, task share 20% by water-filling.
    # Each kept item is one "trace" of rank 0 in seeded hash order.
    traces = collections.defaultdict(list)
    for i in keep_ids:
        ref = json.loads(by_id[i]["reward_ref"])
        traces[ref["task"]].append({
            "id": i, "task": ref["task"], "rank": 0, "hash": s4.h(a.seed, "rlgate", i), "gold": ref["answer"],
            "assigner": ((ref.get("meta") or {}).get("extra") or {}).get("gold_source"),
        })
    task_limit = None
    if a.no_caps:
        capped = {t: list(v) for t, v in traces.items()}
        final_by_task = capped
    else:
        cfg = yaml.safe_load(Path(a.caps_config).read_text(encoding="utf-8"))
        capped = {t: s4.fill(t, v, len(v), cfg) for t, v in traces.items()}
        final_by_task, task_limit = s4.apply_task_cap(capped, cfg)
    final = {x["id"] for v in final_by_task.values() for x in v}
    for t in tasks:
        before = len(traces.get(t, []))
        after_answer = len(capped.get(t, []))
        per_task[t]["dropped_answer_cap"] = before - after_answer
        per_task[t]["dropped_task_cap"] = after_answer - len(final_by_task.get(t, []))
        per_task[t]["kept"] = len(final_by_task.get(t, []))

    out = Path(a.out)
    with open(out, "x", encoding="utf-8") as fh:
        for r in items:
            if r["id"] in final:
                s = stats[r["id"]]
                fh.write(json.dumps({**r, "start_n_pass": s["n_pass"], "start_n": s["n"],
                                     "start_score_mean": round(s["score_mean"], 6),
                                     "start_score_std": round(s["score_std"], 6)}, ensure_ascii=False) + "\n")
    report = {
        **git_state(), "argv": sys.argv,
        "items": {"path": str(a.items), "sha256": sha256(a.items), "rows": len(items)},
        "run": str(run), "prediction_files": files, "duplicate_replies_dropped": n_dup,
        "n_samples_expected": n_expected,
        "rule": "keep items with 0 < passes < n (decision 1 pass rule over the re-sampled replies)"
                + ("; also all-fail items with score spread" if a.keep_spread else ""),
        "caps": None if a.no_caps else {"config": str(a.caps_config), "sha256": sha256(Path(a.caps_config)),
                                        "task_limit": task_limit},
        "seed": a.seed,
        "output": {"path": str(out), "sha256": sha256(out), "rows": len(final)},
        "per_task": per_task,
        "total": {k: sum(v[k] for v in per_task.values()) for k in
                  ("items", "sampled", "complete", "all_pass", "all_fail", "mixed", "all_fail_score_spread",
                   "kept_before_caps", "dropped_answer_cap", "dropped_task_cap", "kept")},
    }
    rep = out.with_suffix(".report.json")
    with open(rep, "x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")
    hdr = ("task", "items", "complete", "all_pass", "all_fail", "mixed", "fail_spread", "kept", "pass", "parse_f",
           "trunc", "empty", "ids/rep", "wrong/rep")
    print(" ".join(f"{h:>9s}" for h in hdr))
    for t in tasks + ["total"]:
        d = per_task.get(t, report["total"])
        vals = [t, d["items"], d["complete"], d["all_pass"], d["all_fail"], d["mixed"], d["all_fail_score_spread"],
                d["kept"]]
        rates = [d.get(k) for k in ("pass_rate", "parse_fail_rate", "truncated_rate", "empty_answer_rate",
                                    "ids_per_reply", "wrong_ids_per_reply")]
        print(" ".join(f"{v:>9}" for v in vals) + " " +
              " ".join(f"{v:9.3f}" if isinstance(v, float) else f"{'':>9s}" for v in rates))
    print(f"wrote {out} ({len(final)} items) and {rep}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shards")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n-shards", type=int, default=8)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_shards)
    c = sub.add_parser("select")
    c.add_argument("--items", type=Path, required=True)
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--n-samples", type=int, default=8, help="replies an item needs to count as complete")
    c.add_argument("--keep-spread", action="store_true", help="also keep all-fail items whose scores differ")
    c.add_argument("--caps-config", type=Path, default=Path(__file__).resolve().parent.parent / "configs/stage4_sft.yaml",
                   help="the SFT cap settings (answer_share_budgeted, answer_share_whole, t06_assigner_share, "
                        "task_share, sft_only_tasks)")
    c.add_argument("--no-caps", action="store_true", help="keep every gated item (small test lists)")
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(func=cmd_select)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
