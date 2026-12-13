"""Stage 5 check of a frozen Stage 4 SFT file (run inside the Halo image, on a compute node).

1. Every row renders byte-identical under Halo's gemma4-reasoning-effort.jinja and the thinking-off copy
   (configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja), so either template gives the same training data.
2. With --baked (a prepare_dataset.py output for the file): rows kept, sequence and trained-token totals and
   percentiles, the 16,384-token packing estimate, and the decoded masked and trained spans of row 0.
"""
import argparse
import glob
import json
import os

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--old", required=True)
ap.add_argument("--new", required=True)
ap.add_argument("--sft", required=True)
ap.add_argument("--baked")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
old, new = open(a.old).read(), open(a.new).read()

n = same = 0
keys = set()
for line in open(a.sft, encoding="utf-8"):
    r = json.loads(line)
    n += 1
    for m in r["messages"]:
        keys.add(tuple(sorted(m)))
    same += tok.apply_chat_template(r["messages"], chat_template=old, tokenize=False) == \
        tok.apply_chat_template(r["messages"], chat_template=new, tokenize=False)
print(f"{a.sft}: rows {n}, identical under old and new template {same}/{n}, message keys {sorted(keys)}")

if a.baked:
    from datasets import concatenate_datasets, load_from_disk
    shards = sorted(glob.glob(os.path.join(a.baked, "train", "shard_*"))) or [os.path.join(a.baked, "train")]
    ds = concatenate_datasets([load_from_disk(s) for s in shards])
    L = sorted(len(x) for x in ds["input_ids"])
    T = [sum(l != -100 for l in x) for x in ds["labels"]]
    pct = lambda v, q: v[min(len(v) - 1, int(q * len(v)))]
    print(f"baked rows {len(ds)}; tokens {sum(L):,}, trained {sum(T):,} ({sum(T) / sum(L):.1%}); "
          f"length p50 {pct(L, .5)} p90 {pct(L, .9)} p99 {pct(L, .99)} max {L[-1]}; "
          f"rows with no trained token {sum(t == 0 for t in T)}; 16,384-token packs at least {-(-sum(L) // 16384)}")
    r = ds[0]
    ids, lab = r["input_ids"], r["labels"]
    first = next(i for i, l in enumerate(lab) if l != -100)
    print("row 0 masked end:", repr(tok.decode(ids[max(0, first - 40):first])))
    print("row 0 trained start:", repr(tok.decode(ids[first:first + 30])))
    print("row 0 trained end:", repr(tok.decode([t for t, l in zip(ids, lab) if l != -100][-10:])))
