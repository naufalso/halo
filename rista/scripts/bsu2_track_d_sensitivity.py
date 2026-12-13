"""What the behavioural check can detect: drop one value or one AND-ed field from the gold
rule and see whether the matched events change. Also compare the leaf conditions of the two
rules of each accepted item. Run through Slurm only; never overwrites."""
import copy
import json
import sys
from collections import Counter

import yaml

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
import bsu2_track_d_behavioural as b


def selections(det):
    for name, sel in det.items():
        if name != "condition":
            yield name, (sel if isinstance(sel, list) else [sel])


def mutants(det):
    """(kind, detection) with one OR-list value, one OR-ed map or one AND-ed field removed."""
    for name, maps in selections(det):
        for i, m in enumerate(maps):
            def variant(new_map, name=name, i=i, maps=maps):
                d = copy.deepcopy(det)
                ms = copy.deepcopy(maps)
                if new_map is None:
                    del ms[i]
                else:
                    ms[i] = new_map
                d[name] = ms
                return d
            if len(maps) > 1:
                yield "or_value", variant(None)
            for key, value in m.items():
                if len(m) > 1:
                    yield "and_field", variant({k: v for k, v in m.items() if k != key})
                if isinstance(value, list) and len(value) > 1 and "all" not in key.split("|"):
                    for j in range(len(value)):
                        yield "or_value", variant({**m, key: value[:j] + value[j + 1:]})


def leaves(det):
    out = set()
    for _, maps in selections(det):
        for m in maps:
            for key, value in m.items():
                for v in value if isinstance(value, list) else [value]:
                    out.add((key, str(v).lower()))
    return out


def main():
    ctx = b.GenContext.from_config()
    rows = b.items_and_drafts()
    events = b.rebuild_events(ctx, rows)
    results = {r["item_id"]: r for r in b.read_jsonl(b.OUT / "compare_1" / "results.jsonl")}
    out = []
    for item_id, r in rows.items():
        res = results[item_id]
        rule = yaml.safe_load(json.loads(r["item"]["answer"])["rule"])
        det = rule["detection"]
        evs = list({b.t19._event_key(e): e for part in events[item_id] for e in part}.values())

        def hits(d, evs=evs):
            match = b.t19.compile_rule(yaml.safe_dump({"detection": d}, sort_keys=False))
            return [match(e) for e in evs]

        base = hits(det)
        total, unseen = Counter(), Counter()
        for kind, d in mutants(det):
            total[kind] += 1
            unseen[kind] += hits(d) == base
        same_leaves = None
        if res["outcome"] == "accept":
            new = yaml.safe_load(res["new_rule"])["detection"]
            same_leaves = leaves(new) == leaves(det)
        out.append({"item_id": item_id, "outcome": res["outcome"], "events": len(evs), "matched": sum(base),
                    "mutants": dict(total), "undetected": dict(unseen), "same_leaf_conditions": same_leaves})
    acc = [x for x in out if x["outcome"] == "accept"]
    summary = {"accepted": len(acc)}
    for kind in ("or_value", "and_field"):
        n = sum(x["mutants"].get(kind, 0) for x in acc)
        u = sum(x["undetected"].get(kind, 0) for x in acc)
        summary[kind] = {"mutants": n, "undetected": u, "share_undetected": round(u / n, 4)}
    summary["items_with_an_undetected_mutant"] = sum(bool(sum(x["undetected"].values())) for x in acc)
    summary["items_with_all_mutants_undetected"] = sum(
        bool(x["mutants"]) and x["undetected"] == x["mutants"] for x in acc)
    summary["same_leaf_conditions"] = sum(x["same_leaf_conditions"] for x in acc)
    summary["attack_matched_median"] = sorted(x["matched"] for x in acc)[len(acc) // 2]
    with open(b.OUT / "compare_1" / "sensitivity.json", "x", encoding="utf-8") as fh:
        json.dump({"summary": summary, "items": out}, fh, indent=1)
    print(json.dumps(summary, indent=1))


main()
