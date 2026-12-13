"""Compare two post-cutoff exclusion lists (scripts/stage4_postcutoff_labels.py) and name the cause
of every record that differs; optionally run the Stage 5 RL candidates through the new list and
scan their golds for post-cutoff tactic content (measurement only).

Causes come from the two ways of deciding "pre-cutoff": creation dates read from the current
bundle (20.1) against membership in the last pre-cutoff release (17.1):
  technique first released after 17.1 although created before the cutoff,
  mitigates relation dated before the cutoff in 20.1 but absent from 17.1,
  mitigates relation present in 17.1 but dated after the cutoff in 20.1 (re-created),
  mitigates relation present in 17.1 but gone from 20.1,
  t13 gold differs from the 17.1 tactic links (the new t13 rule).
A record whose difference fits none of these is reported as "unexplained".

Usage: python scripts/stage4_postcutoff_compare.py --old v2/postcutoff/exclusions.jsonl \
    --new v2/postcutoff_v2.2/exclusions.jsonl --pre-bundle <17.1 json> --out <dir> \
    [--rl rl/v1/rl_candidates.jsonl]
"""

from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cybercti.provenance import git_info, sha256_file  # noqa: E402


def load_module(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


la = load_module("label_arm", "stage4_label_arm.py")
ta = load_module("tactic_audit", "stage4_tactic_audit.py")


def load(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8")) if r}


def key(r: dict | None) -> tuple:
    if r is None:
        return ("none",)
    return (r["rule"], r["reason"], tuple(r.get("techniques") or []), tuple(r.get("allowed") or []),
            bool(r.get("exempt")))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--old", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--pre-bundle", type=Path, required=True)
    ap.add_argument("--cutoff", default="2025-07-01")
    ap.add_argument("--rl", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    old, new = load(args.old), load(args.new)
    # Both pre-cutoff tables and the technique dates.
    pre20, all20, *_ = la.mitigation_table(la.STIX, args.cutoff)
    pre17, *_ = la.mitigation_table(args.pre_bundle, "9999-12-31")
    created20 = {}
    for o in json.loads(la.STIX.read_text(encoding="utf-8"))["objects"]:
        if o.get("type") == "attack-pattern" and la.mitre_id(o):
            created20[la.mitre_id(o)] = la.day(o.get("created"))
    ids17 = {la.mitre_id(o) for o in json.loads(args.pre_bundle.read_text(encoding="utf-8"))["objects"]
             if o.get("type") == "attack-pattern" and la.mitre_id(o)}

    def tech_cause(t: str) -> str:
        if t not in ids17 and created20.get(t, "9999") < args.cutoff:
            return "technique first released after 17.1 although created before the cutoff"
        return "unexplained technique"

    def table_causes(t: str) -> list[str]:
        a, b = pre20.get(t, set()), pre17.get(t, set())
        out = []
        for m in sorted(a - b):
            out.append("mitigates relation dated before the cutoff in 20.1 but absent from 17.1")
        for m in sorted(b - a):
            out.append("mitigates relation in 17.1 dated after the cutoff in 20.1 (re-created)"
                       if m in all20.get(t, set()) else "mitigates relation in 17.1 gone from 20.1")
        return out

    def causes(i: str, o: dict | None, n: dict | None) -> list[str]:
        if any(r and r["reason"] == "t13_gold_differs_from_pre_bundle" for r in (o, n)):
            return ["t13 gold differs from the 17.1 tactic links (new t13 rule)"]
        r = n or o
        techs = set((o or {}).get("techniques") or []) ^ set((n or {}).get("techniques") or [])
        out = [tech_cause(t) for t in sorted(techs)]
        if r["task"] == "t14":
            # The item's own technique: a rule-b record names it, a rule-a record lists it.
            tech = r.get("technique") or (r.get("techniques") or [None])[0]
            out += table_causes(tech) if tech else []
        return out or ["unexplained"]

    per_task = collections.defaultdict(collections.Counter)
    cause_count = collections.defaultdict(collections.Counter)
    diffs = []
    for i in sorted(set(old) | set(new)):
        o, n = old.get(i), new.get(i)
        task = (n or o)["task"]
        if o:
            per_task[task][f"old rule {o['rule']}" + (" exempt" if o.get("exempt") else "")] += 1
        if n:
            per_task[task][f"new rule {n['rule']}" + (" exempt" if n.get("exempt") else "")] += 1
        if key(o) == key(n):
            continue
        kind = "added" if o is None else "removed" if n is None else "changed"
        per_task[task][kind] += 1
        cs = causes(i, o, n)
        for c in sorted(set(cs)):
            cause_count[task][f"{kind}: {c}"] += 1
        diffs.append({"id": i, "task": task, "kind": kind, "old": o, "new": n, "causes": sorted(set(cs))})
    unexplained = sum(1 for x in diffs if any(c.startswith("unexplained") for c in x["causes"]))

    rl_rep = None
    if args.rl:
        r17, r20 = ta.release(args.pre_bundle), ta.release(ta.B20)
        d = ta.diff(r17, r17, r20)
        pats = {k: v for k, v in ta.mention_patterns(d, r17, r20).items() if v[0] == "definite"}
        rl_rep = collections.defaultdict(collections.Counter)
        rl_drop = []
        for c in map(json.loads, open(args.rl, encoding="utf-8")):
            t = c["task"]
            rl_rep[t]["candidates"] += 1
            for name, lst in (("v2.1 list", old), ("v2.2 list", new)):
                r = lst.get(c["id"])
                if r:
                    rl_rep[t][f"{name}: rule {r['rule']}" + (" exempt" if r.get("exempt") else "")] += 1
            r = new.get(c["id"])
            if r and not r.get("exempt"):
                rl_drop.append({"id": c["id"], "task": t, "rule": r["rule"], "reason": r["reason"]})
            ans = c["answer"] if isinstance(c["answer"], str) else json.dumps(c["answer"])
            hits = {pn for pn, (_, p) in pats.items() if p.search(ans)}
            prompt = "\n".join(m.get("content") or "" for m in c["prompt"])
            if hits:
                rl_rep[t]["gold names definite post-cutoff content"] += 1
                if any(pats[h][1].search(prompt) for h in hits):
                    rl_rep[t]["  of which the prompt states it"] += 1
        args.out.mkdir(parents=True, exist_ok=True)
        with open(args.out / "rl_candidates_hit.jsonl", "w", encoding="utf-8") as fo:
            fo.writelines(json.dumps(x) + "\n" for x in rl_drop)
        rl_rep = {t: dict(c) for t, c in sorted(rl_rep.items(), key=lambda kv: int(kv[0][1:]))}

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "differences.jsonl", "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(x) + "\n" for x in diffs)
    commit, dirty = git_info()
    rep = {"git_commit": commit, "git_dirty": dirty,
           "old": {"path": str(args.old), "sha256": sha256_file(args.old), "records": len(old)},
           "new": {"path": str(args.new), "sha256": sha256_file(args.new), "records": len(new)},
           "pre_bundle": {"path": str(args.pre_bundle), "sha256": sha256_file(args.pre_bundle)},
           "per_task": {t: dict(c) for t, c in sorted(per_task.items(), key=lambda kv: int(kv[0][1:]))},
           "causes": {t: dict(c) for t, c in sorted(cause_count.items(), key=lambda kv: int(kv[0][1:]))},
           "differences": len(diffs), "unexplained": unexplained, "rl_candidates": rl_rep}
    (args.out / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("per_task", "causes", "differences", "unexplained", "rl_candidates")}, indent=1))


if __name__ == "__main__":
    main()
