"""Stage 5 RL item list v1-clean: the frozen v1 RL candidates minus post-cutoff labels (worker L, step 2).

Reads the frozen candidates (never written to), drops:
  a/b  items in worker V's post-cutoff exclusion list (outputs/stage4/v2/postcutoff/exclusions.jsonl), except
       records marked `exempt` (the post-cutoff technique ID is stated in the item's own prompt), as the v2 SFT
       builder does;
  c    items whose gold answer names a post-cutoff tactic (TA0112 "Defense Impairment", created 2026-04-14);
  extra  items listed in any --drop-ids file (one JSON object per line with an `id`, or a TSV whose first column
       is the id), each under its own reason label.
Counts per task are reported before and after, per rule; an item dropped by several rules counts once in the
total and once under every rule that hits it.

Writes under --out:
  items_v1_clean.jsonl         the trainer view: id, task, prompt (message list) and reward_ref (the item's
                               schema fields as JSON, read by src/cybercti/rl_reward.py)
  items_v1_clean.dropped.jsonl one line per dropped item with its reasons
  items_v1_clean.report.json   counts, input sha256s, git commit, arguments
Base-model pass statistics (r1 for the split tasks, rlfull for the others) are counted per task for the plan.

Usage: python scripts/stage5_rl_items.py --out <dir> [--name items_v1_clean] [--postcutoff <exclusions.jsonl>]
       [--drop-ids <reason>=<path> ...]
The output file names above use the --name stem (items_v1_clean by default).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.provenance import git_info, sha256_file
from cybercti.rl_reward import make_reward_ref

S4 = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4")
CANDIDATES = S4 / "rl/v1-frozen/rl_candidates.jsonl"
POSTCUTOFF = S4 / "v2/postcutoff/exclusions.jsonl"
RLFULL = S4 / "v2/sampling/rlfull"
POST_CUTOFF_TACTICS = ("TA0112",)


def read_ids(path: Path) -> set[str]:
    ids = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                ids.add(json.loads(line)["id"])
            else:
                ids.add(line.split("\t")[0])
    return ids


def rlfull_stats() -> dict[str, list[float]]:
    """Per item id: the list of pass flags (0/1) of the base model's rlfull replies (4 per item)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from cybercti.data.stage4 import passes

    cfg = {"set_min_recall": 0.5, "t18_min_precision": 0.9}
    out: dict[str, list[float]] = collections.defaultdict(list)
    for f in sorted(glob.glob(str(RLFULL / "shard_*-*/predictions_seed42.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                out[r["id"]].append(1.0 if passes(r, cfg) else 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--drop-ids", action="append", default=[], help="<reason>=<path>, repeatable")
    ap.add_argument("--postcutoff", type=Path, default=POSTCUTOFF, help="worker V's exclusion list (rules a and b)")
    ap.add_argument("--name", default="items_v1_clean", help="output file stem")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    target = a.out / f"{a.name}.jsonl"
    if target.exists():
        raise SystemExit(f"{target} exists; refusing to overwrite")

    post = {}
    exempt = set()
    with open(a.postcutoff, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("exempt"):
                exempt.add(r["id"])
            else:
                post[r["id"]] = f"rule_{r['rule']}:{r['reason']}"
    extra = {}
    for spec in a.drop_ids:
        reason, path = spec.split("=", 1)
        extra[reason] = (Path(path), read_ids(Path(path)))

    base = rlfull_stats()
    before = collections.Counter()
    after = collections.Counter()
    by_rule: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    exempt_kept = collections.Counter()
    mixed = {"before": collections.Counter(), "after": collections.Counter()}
    base_known = collections.Counter()
    kept_ids = []
    with open(CANDIDATES, encoding="utf-8") as fh, open(target, "x", encoding="utf-8") as out, \
            open(a.out / f"{a.name}.dropped.jsonl", "x", encoding="utf-8") as dropped:
        for line in fh:
            it = json.loads(line)
            task, iid = it["task"], it["id"]
            before[task] += 1
            reasons = []
            if iid in post:
                reasons.append(post[iid])
            if iid in exempt:
                exempt_kept[task] += 1
            gold = it["answer"]
            for tac in POST_CUTOFF_TACTICS:
                if tac in gold:
                    reasons.append(f"rule_c:gold_names_{tac}")
            for reason, (_, ids) in extra.items():
                if iid in ids:
                    reasons.append(reason)
            # Base pass flags: r1 (8 replies) for the r1 pool, rlfull (4 replies) for unsampled train items.
            r1 = it.get("r1")
            if r1:
                n_pass, n = r1["n_pass"], r1["n"]
            elif iid in base:
                n_pass, n = int(sum(base[iid])), len(base[iid])
            else:
                n_pass, n = None, None
            is_mixed = n is not None and 0 < n_pass < n
            mixed["before"][task] += is_mixed
            if reasons:
                for r in reasons:
                    by_rule[r.split(":")[0] if r.startswith("rule_") else r][task] += 1
                dropped.write(json.dumps({"id": iid, "task": task, "reasons": reasons}) + "\n")
                continue
            after[task] += 1
            mixed["after"][task] += is_mixed
            base_known[task] += n is not None
            kept_ids.append(iid)
            out.write(json.dumps({"id": iid, "task": task, "prompt": it["prompt"],
                                  "reward_ref": make_reward_ref(it),
                                  "base_n_pass": n_pass, "base_n": n}, ensure_ascii=False) + "\n")

    commit, dirty = git_info()
    tasks = sorted(before)
    report = {
        "git_commit": commit, "git_dirty": dirty, "argv": sys.argv,
        "inputs": {"candidates": {"path": str(CANDIDATES), "sha256": sha256_file(CANDIDATES)},
                   "postcutoff": {"path": str(a.postcutoff), "sha256": sha256_file(a.postcutoff)},
                   **{k: {"path": str(p), "sha256": sha256_file(p), "ids": len(ids)} for k, (p, ids) in extra.items()}},
        "output": {"path": str(target), "sha256": sha256_file(target), "rows": len(kept_ids)},
        "post_cutoff_tactics": list(POST_CUTOFF_TACTICS),
        "total": {"before": sum(before.values()), "after": sum(after.values())},
        "per_task": {t: {"before": before[t], "after": after[t], "dropped": before[t] - after[t],
                         **{f"hit_{r}": by_rule[r][t] for r in sorted(by_rule)},
                         "exempt_kept": exempt_kept[t],
                         "base_mixed_before": mixed["before"][t], "base_mixed_after": mixed["after"][t],
                         "base_stats_known_after": base_known[t]} for t in tasks},
        "per_rule_total": {r: sum(c.values()) for r, c in sorted(by_rule.items())},
    }
    (a.out / f"{a.name}.report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"{'task':5s} {'before':>7s} {'after':>7s} " + " ".join(f"{r:>22s}" for r in sorted(by_rule))
          + f" {'mixed_before':>12s} {'mixed_after':>11s} {'stats_known':>11s}")
    for t in tasks:
        print(f"{t:5s} {before[t]:7d} {after[t]:7d} " + " ".join(f"{by_rule[r][t]:22d}" for r in sorted(by_rule))
              + f" {mixed['before'][t]:12d} {mixed['after'][t]:11d} {base_known[t]:11d}")
    print(f"total {sum(before.values()):7d} {sum(after.values()):7d}")
    print("output sha256", report["output"]["sha256"])


if __name__ == "__main__":
    main()
