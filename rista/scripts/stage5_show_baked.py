"""Show baked SFT rows (Halo prepare_dataset output) as decoded text with the loss mask: trained spans are wrapped in
<<TRAIN ... >>. Long spans and masked runs are cut in the middle. Also counts BOS tokens. Runs inside the Halo image."""
import argparse, glob, os
from datasets import concatenate_datasets, load_from_disk
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--baked", required=True)
ap.add_argument("--rows", type=int, nargs="+", required=True)
ap.add_argument("--cut", type=int, default=260)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
shards = sorted(glob.glob(os.path.join(a.baked, "train", "shard_*"))) or [os.path.join(a.baked, "train")]
ds = concatenate_datasets([load_from_disk(s) for s in shards])
print(f"== {a.baked}: {len(ds)} rows, columns {ds.column_names}, bos id {tok.bos_token_id}")
def cut(s):
    return s if len(s) <= 2 * a.cut else s[:a.cut] + f" [...{len(s) - 2 * a.cut} chars...] " + s[-a.cut:]
for i in a.rows:
    ids, lab = ds[i]["input_ids"], ds[i]["labels"]
    n_bos = sum(t == tok.bos_token_id for t in ids)
    runs, cur, flag = [], [], None
    for t, l in zip(ids, lab):
        f = l != -100
        if f != flag and cur:
            runs.append((flag, cur)); cur = []
        flag = f; cur.append(t)
    runs.append((flag, cur))
    nt = sum(len(r) for f, r in runs if f)
    print(f"\n--- row {i}: {len(ids)} tokens, {nt} trained, {n_bos} BOS, {sum(1 for f, _ in runs if f)} trained spans; first ids {ids[:4]}")
    for f, r in runs:
        txt = cut(tok.decode(r))
        print(("<<TRAIN " if f else "[masked ") + repr(txt) + (" >>" if f else "]"))
    # label alignment: every trained label equals its input id
    print("labels equal input ids on trained tokens:", all(l == t for t, l in zip(ids, lab) if l != -100))
