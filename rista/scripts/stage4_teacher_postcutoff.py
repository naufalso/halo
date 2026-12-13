"""How many solved teacher1 items worker V's post-cutoff ATT&CK rule removes (worker W).

Reads the exported run (teacher1/shard_*-*/predictions_seed42.jsonl) and V's
outputs/stage4/v2/postcutoff/exclusions.jsonl. Rule a removes the whole item unless the record
is exempt; rule b removes only replies whose answer names a mitigation outside the record's
allowed list. An item counts as lost when it is solved and every solved reply is removed.
Prints per-task counts as JSON. A count for the report only; V's builder applies the rule.

    python scripts/stage4_teacher_postcutoff.py [--config configs/stage4_teacher.yaml]
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXCL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/v2/postcutoff/exclusions.jsonl")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip() and line.endswith("\n")]


def mitigations(row: dict) -> set[str]:
    """Mitigation ids in the parsed answer (details.pred; details also holds the gold list)."""
    return {str(x) for x in ((row.get("details") or {}).get("pred") or [])}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "stage4_teacher.yaml")
    p.add_argument("--exclusions", type=Path, default=EXCL)
    p.add_argument("--run-dir", type=Path, default=None, help="another copy of the run (default: the config run)")
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    run = a.run_dir or Path(cfg["out_dir"]) / cfg["run_name"]
    excl = {r["id"]: r for r in read_jsonl(a.exclusions)}
    solved: dict[str, list[dict]] = {}
    hit = Counter()  # passing replies hit, as in the builder's passing_replies_hit
    for f in sorted(run.glob("shard_*-*/predictions_seed42.jsonl")):
        for r in read_jsonl(f):
            e = excl.get(r["id"])
            if r.get("passed") and e and e["rule"] == "a" and not e.get("exempt"):
                hit["post_cutoff_item"] += 1
            elif r.get("passed") and e and e["rule"] == "b" and mitigations(r) - set(e["allowed"]):
                hit["post_cutoff_mitigation"] += 1
            if r.get("solved"):
                solved.setdefault(r["id"], []).append(r)
    lost, rule_a, rule_b, b_replies, b_seen, b_kept = Counter(), Counter(), Counter(), 0, 0, 0
    for i, rows in solved.items():
        e = excl.get(i)
        if not e:
            continue
        if e["rule"] == "a" and not e.get("exempt"):
            rule_a[rows[0]["task"]] += 1
            lost[rows[0]["task"]] += 1
        elif e["rule"] == "b":
            b_seen += 1
            bad = [r for r in rows if mitigations(r) - set(e["allowed"])]
            b_kept += len(rows) - len(bad)
            b_replies += len(bad)
            if len(bad) == len(rows):
                rule_b[rows[0]["task"]] += 1
                lost[rows[0]["task"]] += 1
    print(json.dumps({"run": str(run), "passing_replies_hit": dict(hit), "solved_items": len(solved), "lost_items": sum(lost.values()), "lost_by_task": dict(lost),
                      "rule_a_items": dict(rule_a), "rule_b_items": dict(rule_b),
                      "rule_b_solved_items_checked": b_seen, "rule_b_solved_replies_removed": b_replies,
                      "rule_b_solved_replies_kept": b_kept}, indent=1))


if __name__ == "__main__":
    main()
