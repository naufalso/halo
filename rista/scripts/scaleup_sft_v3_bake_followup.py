"""Bake check follow-up (run inside the Halo image on a compute node).
1. Stage 1 packed bake: every trained span (not only the first) opens with the empty thought channel ids and ends at
   <turn|>; decode one short multi-turn doc.
2. Stage 1 sources: rows over 16,384 tokens under the thinking-off template, by task and source, with token totals
   and reply tokens (only rows over --min-chars characters are tokenized).
3. Stage 2 AnnoCTR unpacked bake: docs whose trained span does not open with the exact thought opener ids.
Usage: python scaleup_sft_v3_bake_followup.py --model M --s1-packed P --s1-files F1 F2 --s1-template T
       --s2-anno-baked A
"""
import argparse
import collections
import json

import numpy as np
from datasets import load_from_disk
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--s1-packed", required=True)
ap.add_argument("--s1-files", nargs=2, required=True)
ap.add_argument("--s1-template", required=True)
ap.add_argument("--s2-anno-baked", required=True)
ap.add_argument("--min-chars", type=int, default=30000)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
OFF = enc("<|turn>model\n<|channel>thought\n<channel|>")
ON = enc("<|turn>model\n<|channel>thought\n")
END = enc("<turn|>")[0]

# 1
ds = load_from_disk(a.s1_packed + "/train").with_format("numpy")
c = collections.Counter()
shown = False
for i in range(len(ds)):
    r = ds[i]
    ids, lab, sl = r["input_ids"], r["labels"], r["seq_lengths"]
    s = 0
    for L in sl.tolist():
        d, m = ids[s:s + L], lab[s:s + L] != -100
        s += L
        starts = np.nonzero(m & ~np.concatenate([[False], m[:-1]]))[0]
        ends = np.nonzero(m & ~np.concatenate([m[1:], [False]]))[0]
        for st, en in zip(starts, ends):
            c["spans"] += 1
            c["span opens with empty thought channel"] += d[st:st + len(OFF)].tolist() == OFF
            c["span ends at <turn|>"] += int(d[en]) == END
        if len(starts) >= 3 and L < 700 and not shown:
            print("short multi-turn doc, row", i, "spans", len(starts))
            for st, en in zip(starts, ends):
                print("   masked before:", repr(tok.decode(d[max(0, st - 25):st].tolist())))
                print("   trained:", repr(tok.decode(d[st:en + 1].tolist())))
            shown = True
print("stage1 all spans:", dict(c))

# 2
tmpl = open(a.s1_template, encoding="utf-8").read()
over = collections.Counter()
over_tok = collections.Counter()
over_reply = collections.Counter()
checked = 0
for path in a.s1_files:
    for line in open(path, encoding="utf-8"):
        if len(line) < a.min_chars:
            continue
        r = json.loads(line)
        checked += 1
        text = tok.apply_chat_template(r["messages"], chat_template=tmpl, tokenize=False,
                                       reasoning_effort=r.get("reasoning_effort"))
        n = len(enc(text))
        if n > 16384:
            key = f"{path.rsplit('/', 1)[-1]}|{r.get('task')}|{r.get('source')}"
            over[key] += 1
            over_tok[key] += n
            over_reply[key] += sum(len(enc(m.get("content") or "")) for m in r["messages"] if m["role"] == "assistant")
print(f"stage1 rows tokenized (over {a.min_chars} chars): {checked}; over 16,384 tokens: {sum(over.values())}, "
      f"tokens {sum(over_tok.values()):,}, reply tokens {sum(over_reply.values()):,}")
for k, v in over.most_common():
    print(f"   {k}: rows {v}, tokens {over_tok[k]:,}, reply tokens {over_reply[k]:,}")

# 3
an = load_from_disk(a.s2_anno_baked + "/train").with_format("numpy")
odd = 0
for i in range(len(an)):
    r = an[i]
    m = r["labels"] != -100
    j = int(np.argmax(m))
    odd += r["input_ids"][j:j + len(ON)].tolist() != ON
print("stage2 AnnoCTR docs whose span start is not the exact thought opener ids:", odd, "of", len(an))
