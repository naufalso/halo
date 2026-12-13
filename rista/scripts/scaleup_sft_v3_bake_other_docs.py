"""Bake check follow-up: list docs of a packed prepare_dataset.py bake whose trained span does not open with
<|turn>model\n<|channel>thought\n, with their first trained tokens. Run inside the Halo image on a compute node.
Usage: python scaleup_sft_v3_bake_other_docs.py <model> <baked_packed> [n_show]"""
import collections
import sys

import numpy as np
from datasets import load_from_disk
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
ds = load_from_disk(sys.argv[2] + "/train").with_format("numpy")
n_show = int(sys.argv[3]) if len(sys.argv) > 3 else 5
ON = tok.encode("<|turn>model\n<|channel>thought\n", add_special_tokens=False)
CLOSE = tok.encode("<channel|>", add_special_tokens=False)[0]
heads = collections.Counter()
shown = 0
for i in range(len(ds)):
    r = ds[i]
    ids, lab, sl = r["input_ids"], r["labels"], r["seq_lengths"]
    s = 0
    for L in sl.tolist():
        d, dl = ids[s:s + L], lab[s:s + L]
        s += L
        m = dl != -100
        j = int(np.argmax(m))
        if d[j:j + len(ON)].tolist() == ON:
            continue
        heads[repr(tok.convert_ids_to_tokens(d[j:j + 7].tolist()))] += 1
        if shown < n_show:
            hit = np.nonzero(d[j:] == CLOSE)[0]
            print(f"row {i}: trained tokens {int(m.sum())}; tokens from span start to <channel|> "
                  f"{int(hit[0]) if len(hit) else -1}")
            print("   masked tail:", repr(tok.decode(d[max(0, j - 15):j].tolist())))
            print("   trained start:", repr(tok.decode(d[j:j + 60].tolist())))
            shown += 1
print("first trained tokens of these docs:", dict(heads))

# Docs whose last trained token is not <turn|>
END = tok.encode("<turn|>", add_special_tokens=False)[0]
n_end = 0
for i in range(len(ds)):
    r = ds[i]
    ids, lab, sl = r["input_ids"], r["labels"], r["seq_lengths"]
    s = 0
    for L in sl.tolist():
        d, dl = ids[s:s + L], lab[s:s + L]
        s += L
        m = dl != -100
        last = int(len(m) - 1 - np.argmax(m[::-1]))
        if int(d[last]) == END:
            continue
        n_end += 1
        if n_end <= n_show:
            print(f"row {i}: doc tokens {L}, last trained index {last}, trained tokens {int(m.sum())}")
            print("   trained end:", repr(tok.decode(d[max(0, last - 40):last + 1].tolist())))
            print("   after it (masked):", repr(tok.decode(d[last + 1:last + 40].tolist())))
print("docs whose trained span does not end with <turn|>:", n_end)
