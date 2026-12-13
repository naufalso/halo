"""Slices of the one-shot Stage 3 test split: which t13 and t14 test items need post-cutoff facts.

`lists` re-derives the slice lists from the test files with the Stage 4 audit's own functions
(stage4_tactic_audit.t13_status, stage4_postcutoff_labels' t14 rules; both loaded from this
scripts/ directory). The t13 statuses must reproduce the audit's 2,128 same,
113 differs and 197 technique-not-in-17.1; the t14 candidate rules are all counted and the one
that gives the coordinator's 178 of 1,745 is the only one used. Writes id lists, no model output.

Usage (CPU node): python scripts/stage5_test_slices.py lists --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

S4 = Path(__file__).resolve().parent
MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
TASKS = MAIN / "data/processed/stage3/2025-07-01/tasks"
PRE17 = MAIN / "data/raw/catalogs/attack/enterprise-attack-17.1.json"


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, S4 / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def cmd_lists(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    ta = _load("tactic_audit", "stage4_tactic_audit.py")
    la = _load("label_arm", "stage4_label_arm.py")
    r17 = ta.release(PRE17)
    args.out.mkdir(parents=True, exist_ok=True)

    # t13: every test item, status against 17.1.
    status = collections.Counter()
    unchanged = []
    for ln in (TASKS / "t13_test.jsonl").read_text(encoding="utf-8").splitlines():
        it = json.loads(ln)
        st = ta.t13_status(it, r17, set())
        status[st["status"]] += 1
        if st["status"] == "same":
            unchanged.append(it["id"])
    print("t13_test status:", dict(status), "n =", sum(status.values()))
    ok13 = (status["same"], status["differs"], status["technique_not_in_17.1"]) == (2128, 113, 197)
    print("t13 matches the audit (2128 / 113 / 197):", ok13)
    (args.out / "t13_test_unchanged_ids.txt").write_text("\n".join(unchanged) + "\n")

    # t14: candidate rules for the 178 post-cutoff items.
    objs = json.loads(la.STIX.read_text(encoding="utf-8"))["objects"]
    created_now = {}
    for o in objs:
        if o.get("type") == "attack-pattern" and la.mitre_id(o):
            created_now[la.mitre_id(o)] = la.day(o.get("created"))
    pre_ids = {la.mitre_id(o) for o in json.loads(PRE17.read_text(encoding="utf-8"))["objects"]
               if o.get("type") == "attack-pattern" and la.mitre_id(o)}
    cutoff = "2025-07-01"
    tables = {
        "dates": la.mitigation_table(la.STIX, cutoff)[0],
        "pre17": la.mitigation_table(PRE17, "9999-12-31")[0],
    }
    created17 = {t: ("0000-00-00" if t in pre_ids else "9999-12-31") for t in created_now}
    cands: dict[str, list[str]] = {k: [] for k in (
        "dates_a", "dates_a+b", "pre17_a", "pre17_a+b", "tech_created_after_cutoff",
        "tech_not_in_17.1")}
    items = [json.loads(ln) for ln in (TASKS / "t14_test.jsonl").read_text(encoding="utf-8").splitlines()]
    for it in items:
        tech = it["meta"]["extra"]["technique"]
        gold = set(json.loads(it["answer"])["mitigations"])
        for tag, table, created in (("dates", tables["dates"], created_now), ("pre17", tables["pre17"], created17)):
            a = created.get(tech, "9999") >= cutoff or not table.get(tech)
            b = bool(table.get(tech)) and bool(gold - table[tech])
            if a:
                cands[f"{tag}_a"].append(it["id"])
            if a or b:
                cands[f"{tag}_a+b"].append(it["id"])
        if created_now.get(tech, "9999") >= cutoff:
            cands["tech_created_after_cutoff"].append(it["id"])
        if tech not in pre_ids:
            cands["tech_not_in_17.1"].append(it["id"])
    print("t14_test items:", len(items))
    for k, v in cands.items():
        print(f"  {k}: {len(v)}")
        (args.out / f"t14_test_post_{k}.txt").write_text("\n".join(v) + "\n")
    hit = [k for k, v in cands.items() if len(v) == 178]
    print("candidates giving exactly 178:", hit)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lists")
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    {"lists": cmd_lists}[args.cmd](args)


if __name__ == "__main__":
    main()
