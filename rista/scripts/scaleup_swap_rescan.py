"""Held-out CVE rescan of SFT rows (v4 swap, Dec 10), with the rules of scripts/scaleup_rl_v3.py (Rules).

The same check as outputs/scaleup/stage2_heldout_check/check4.py, which built v3c: CVE ids are read
from every message's content and reasoning; a row is dropped if a held-out CVE (deny list, or named
in a CTI test item or a benchmark) is in a user turn, or if a CVE named in a CTI test item or a
benchmark is anywhere in the row. Rules is imported from the main checkout (as check4.py does), so
the held-out sets are the ones v3c was built with. Writes one record per flagged row (drop true or
false) and prints the counts.

    python scripts/scaleup_swap_rescan.py --rows candidates.jsonl --out rescan_candidates.jsonl \
        [--only-source-api baseten] [--expect-no-drop]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
sys.path[:0] = [str(MAIN / "src"), str(MAIN / "scripts")]

import scaleup_rl_v3 as rl3  # noqa: E402


def txt(v: object) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else json.dumps(v)


def flag_row(r: dict, rules: object) -> dict | None:
    """The check4.py record of a row that names a held-out CVE, with drop = the v3c drop rule."""
    where: dict[str, set[str]] = collections.defaultdict(set)
    for m in r["messages"]:
        for field in ("content", "reasoning"):
            for c in rules.cve_re.findall(txt(m.get(field))):
                where[c.upper()].add(f"{m['role']}.{field}")
    hit = {c for c in where if c in rules.held_out}
    if not hit:
        return None
    test = hit & rules.named_test
    in_user = any(w.startswith("user.") for c in hit for w in where[c])
    return {"id": r["id"], "task": r["task"], "sample_idx": r.get("sample_idx"), "source": r.get("source"),
            "cves": sorted(hit), "category": "held_out_test_or_benchmark" if test else "held_out_deny_only",
            "in_user_prompt": in_user, "found_in": sorted({w for c in hit for w in where[c]}),
            "drop": bool(in_user or test)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only-source-api", default=None, help="scan only rows with this source_api")
    p.add_argument("--expect-no-drop", action="store_true", help="exit 1 if any scanned row would be dropped")
    a = p.parse_args(argv)
    ns = argparse.Namespace(tasks_dir=rl3.TASKS_DIR, benchmarks_dir=rl3.BENCH_DIR, postcutoff=rl3.POSTCUTOFF,
                            pre_bundle=rl3.PRE_BUNDLE)
    rules = rl3.Rules(ns)
    n, flags = 0, []
    with open(a.rows, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if a.only_source_api and r.get("source_api") != a.only_source_api:
                continue
            n += 1
            f = flag_row(r, rules)
            if f:
                flags.append(f)
    with open(a.out, "x", encoding="utf-8") as fo:
        for f in flags:
            fo.write(json.dumps(f) + "\n")
    drops = [f for f in flags if f["drop"]]
    rep = {"rows": str(a.rows), "scanned": n, "flagged": len(flags), "drop": len(drops),
           "drop_in_user_prompt": sum(f["in_user_prompt"] for f in drops),
           "drop_test_or_benchmark": sum(f["category"] == "held_out_test_or_benchmark" for f in drops),
           "kept_deny_only_outside_prompt": len(flags) - len(drops), "rule_counts": rules.counts,
           "rules_module": rl3.__file__}
    print(json.dumps(rep, indent=1))
    if a.expect_no_drop and drops:
        raise SystemExit(f"{len(drops)} scanned rows would be dropped")


if __name__ == "__main__":
    main()
