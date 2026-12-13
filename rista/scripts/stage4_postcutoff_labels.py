"""Train items whose gold uses ATT&CK facts from after the cutoff: the exclusion list of the SFT
builder's post_cutoff_exclusions switch (coordinator decision, Dec 6: keep the time-based split
consistent; drop only, never edit).

Rule a (every task): the gold names a technique created on or after the cutoff (technique IDs
found in the answer, case-insensitive so Sigma tags such as attack.t1003 count), or, for t14,
the item's technique was created after the cutoff or has no pre-cutoff mitigation list. Every
reply of such an item is dropped.
Rule b (t14): the item's technique is older than the cutoff but its gold holds mitigations linked
by a relation created after the cutoff. The record lists the technique's pre-cutoff list as
"allowed"; a reply whose predicted set names anything outside it is dropped. A reply inside the
list (e.g. {M1031} on a T1105 item, gold {M1031, M1037}) is kept.
The pre-cutoff table is the mid-training seed rule (scripts/stage4_label_arm.py mitigation_table).
Exemption (coordinator, Dec 6): a rule-a item whose post-cutoff technique IDs all appear verbatim
(case-insensitive) in its own prompt is kept and marked "exempt" (e.g. t19 Sigma prompts that
ask for the tag attack.t1685); the builder counts these but drops nothing for them.

--pre-bundle <17.1 json> (SFT v2.2): a technique counts as post-cutoff when its ID is absent from
the last pre-cutoff release, and that release's mitigates relations are the pre-cutoff table (in
place of creation dates read from the current bundle); rule b fires when the gold holds a mitigation
outside that table (gold mitigations the table lacks), and mitigations of the table that the gold no
longer holds are only counted. --t13-tactics adds rule a for every t13 item whose gold differs from
the pre-bundle's tactics of its technique (scripts/stage4_tactic_audit.py t13_status; no exemption:
t13 prompts carry no tactic).
Writes <out>/exclusions.jsonl (one record per item) and <out>/report.json.
Usage: python scripts/stage4_postcutoff_labels.py --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cybercti.provenance import git_info, sha256_file

_spec = importlib.util.spec_from_file_location("label_arm", ROOT / "scripts" / "stage4_label_arm.py")
la = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(la)

TID = re.compile(r"(?<![A-Za-z0-9])t\d{4}(?:\.\d{3})?(?![0-9])", re.IGNORECASE)
TASKS = ["t01", "t02", "t03", "t04", "t05", "t06", "t07", "t08", "t09", "t12", "t13", "t14", "t15",
         "t16", "t17", "t18", "t19"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoff", default="2025-07-01")
    ap.add_argument("--pre-bundle", type=Path, default=None,
                    help="last pre-cutoff ATT&CK release (17.1): a technique is post-cutoff when its ID is "
                         "absent from this bundle, and the pre-cutoff mitigation table is this bundle's "
                         "(in place of creation dates read from the current bundle)")
    ap.add_argument("--t13-tactics", action="store_true",
                    help="with --pre-bundle: rule a for t13 items whose gold tactics differ from the "
                         "pre-bundle's tactics of the item's technique, or whose technique is not active "
                         "there (scripts/stage4_tactic_audit.py t13_status; no prompt exemption)")
    args = ap.parse_args(argv)
    if args.t13_tactics and not args.pre_bundle:
        raise SystemExit("--t13-tactics needs --pre-bundle")
    objs = json.loads(la.STIX.read_text(encoding="utf-8"))["objects"]
    created = {}
    for o in objs:
        if o.get("type") == "attack-pattern":
            t = la.mitre_id(o)
            if t:
                created[t] = la.day(o.get("created"))
    if args.pre_bundle:
        # Membership in the pre-cutoff release decides: IDs absent from it count as created after
        # the cutoff (date "9999"); its mitigates relations, whatever their dates, are the table.
        pre, _, _, _, tstats = la.mitigation_table(args.pre_bundle, "9999-12-31")
        pre_ids = {la.mitre_id(o) for o in json.loads(args.pre_bundle.read_text(encoding="utf-8"))["objects"]
                   if o.get("type") == "attack-pattern" and la.mitre_id(o)}
        created = {t: ("0000-00-00" if t in pre_ids else "9999-12-31") for t in created}
    else:
        pre, _, _, _, tstats = la.mitigation_table(la.STIX, args.cutoff)
    r17 = None
    if args.t13_tactics:
        _ta_spec = importlib.util.spec_from_file_location("tactic_audit", ROOT / "scripts" / "stage4_tactic_audit.py")
        ta = importlib.util.module_from_spec(_ta_spec)
        _ta_spec.loader.exec_module(ta)
        r17 = ta.release(args.pre_bundle)
    recs, counts, unknown = [], collections.defaultdict(collections.Counter), collections.defaultdict(collections.Counter)
    files = {}
    for task in TASKS:
        path = la.DATA / f"{task}_train.clean.jsonl"
        files[task] = {"path": str(path), "sha256": sha256_file(path)}
        with open(path, encoding="utf-8") as fh:
            for ln in fh:
                it = json.loads(ln)
                counts[task]["items"] += 1
                ans = it["answer"] if isinstance(it["answer"], str) else json.dumps(it["answer"])
                ids = {m.upper() for m in TID.findall(ans)}
                for x in ids - set(created):
                    unknown[task][x] += 1
                late = sorted(x for x in ids if x in created and created[x] >= args.cutoff)
                rec = None
                if task == "t14":
                    tech = it["meta"]["extra"]["technique"]
                    gold = set(json.loads(it["answer"])["mitigations"])
                    if created.get(tech, "9999") >= args.cutoff:
                        rec = {"rule": "a", "reason": "t14_technique_created_after_cutoff", "techniques": [tech]}
                    elif not pre.get(tech):
                        rec = {"rule": "a", "reason": "t14_no_pre_cutoff_list", "techniques": [tech]}
                    elif gold - pre[tech]:
                        rec = {"rule": "b", "reason": "t14_post_cutoff_mitigation", "technique": tech,
                               "allowed": sorted(pre[tech]), "post_cutoff": sorted(gold - pre[tech])}
                    if pre.get(tech) and pre[tech] - gold:
                        # A mitigation of the pre-cutoff list that the gold no longer holds: counted,
                        # not dropped (replies chosen against the gold leave it out).
                        counts[task]["t14_pre_cutoff_mitigation_removed_since"] += 1
                if task == "t13" and r17 is not None:
                    st = ta.t13_status(it, r17, set())
                    if st["status"] != "same":
                        rec = {"rule": "a", "reason": "t13_gold_differs_from_pre_bundle", "status": st["status"],
                               "technique": st["technique"], "gold": st["gold"], "pre_bundle_tactics": st["pre"]}
                if rec is None and late:
                    rec = {"rule": "a", "reason": "gold_technique_created_after_cutoff", "techniques": late}
                if rec and rec["rule"] == "a" and "techniques" in rec:
                    # Exemption (coordinator, Dec 6): the rule targets recall of post-cutoff facts;
                    # an ID the item's own prompt states verbatim is copied, not recalled.
                    prompt = "\n".join(m.get("content") or "" for m in it["prompt"])
                    in_prompt = {m.upper() for m in TID.findall(prompt)}
                    if set(rec["techniques"]) <= in_prompt:
                        rec["exempt"] = "post_cutoff_id_in_prompt"
                if rec:
                    counts[task][f"rule_{rec['rule']}" + ("_exempt" if rec.get("exempt") else "")] += 1
                    recs.append({"id": it["id"], "task": task, **rec})
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "exclusions.jsonl"
    with open(out, "w", encoding="utf-8") as fo:
        for r in recs:
            fo.write(json.dumps(r) + "\n")
    commit, dirty = git_info()
    report = {
        "git_commit": commit, "git_dirty": dirty, "cutoff": args.cutoff,
        "stix": {"path": str(la.STIX), "sha256": sha256_file(la.STIX)},
        "pre_bundle": ({"path": str(args.pre_bundle), "sha256": sha256_file(args.pre_bundle)}
                       if args.pre_bundle else None),
        "t13_tactics": args.t13_tactics,
        "mitigation_table": {"source": str(args.pre_bundle or la.STIX), **tstats},
        "train_files": files,
        "per_task": {t: dict(c) for t, c in counts.items()},
        "technique_ids_not_in_bundle": {t: dict(c) for t, c in unknown.items() if c},
        "output": {"path": str(out), "sha256": sha256_file(out), "records": len(recs)},
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"per_task": report["per_task"], "not_in_bundle": report["technique_ids_not_in_bundle"],
                      "output": report["output"]}, indent=1))


if __name__ == "__main__":
    main()
