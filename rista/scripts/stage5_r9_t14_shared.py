"""Stage 5, R9 file: t14 items that have both a thinking-on v2-tok25 row and a thinking-off gold label row, and whether
the two replies give the same mitigation set. Stdlib only; compute node.
Usage: python scripts/stage5_r9_t14_shared.py <r9 sft_train.jsonl>"""
import collections
import json
import re
import sys

on, off = collections.defaultdict(list), {}
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if r["task"] != "t14":
        continue
    ms = frozenset(re.findall(r"\bM1\d{3}\b", r["messages"][-1]["content"]))
    if r.get("reasoning_effort") == "off":
        off[r["id"]] = ms
    else:
        on[r["id"]].append(ms)
shared = set(on) & set(off)
same = sum(all(m == off[i] for m in on[i]) for i in shared)
print(f"t14 items: on rows {sum(map(len, on.values()))} over {len(on)} items; gold label rows {len(off)} items; "
      f"items in both {len(shared)} ({sum(len(on[i]) for i in shared)} on rows); all on replies equal the gold set {same}, "
      f"at least one differs {len(shared) - same}")
