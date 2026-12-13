"""Stage 5 comparison: does the eval prompt match what training saw? (run inside the Halo image on a compute node)

Full checkpoints are served with the base snapshot's tokenizer and chat template, and the eval worker selects the
mode with `enable_thinking` (true by default; false for THINKING=off). For each training row this renders the eval
prompt (the row without its last assistant turn, base template, add_generation_prompt, enable_thinking = the row's
mode) and checks that it is an exact prefix of the row as rendered for training (training template and, if set, the
row's reasoning_effort). A mismatch means the model is asked in a form it was not trained on. Prints counts by mode
and the first mismatch of each mode with the point where the texts part. Exit status 1 on any mismatch.

Usage: python scripts/stage5_check_eval_prompts.py --model <base snapshot> --train-template <jinja> --sft <jsonl>
           [--field reasoning_effort] [--limit N]
"""
import argparse
import collections
import json
import sys

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--train-template", required=True)
ap.add_argument("--sft", required=True)
ap.add_argument("--field", default=None, help="reasoning_effort_field of the training config, if any")
ap.add_argument("--limit", type=int, default=0, help="rows to check; 0 = all")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
train_t = open(a.train_template).read()
counts = collections.Counter()
first_bad = {}
for n, line in enumerate(open(a.sft, encoding="utf-8")):
    if a.limit and n >= a.limit:
        break
    r = json.loads(line)
    level = r.get(a.field) if a.field else None
    off = level == "off"
    mode = "off" if off else "on"
    kw = {"reasoning_effort": level} if level is not None else {}
    train_text = tok.apply_chat_template(r["messages"], chat_template=train_t, tokenize=False, **kw)
    msgs = r["messages"]
    last = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    prompt = tok.apply_chat_template(msgs[:last], tokenize=False, add_generation_prompt=True, enable_thinking=not off)
    ok = train_text.startswith(prompt)
    counts[(mode, ok)] += 1
    if not ok and mode not in first_bad:
        k = next((i for i, (x, y) in enumerate(zip(prompt, train_text)) if x != y), min(len(prompt), len(train_text)))
        first_bad[mode] = {"row": n, "id": r.get("id"), "parts_at": k, "eval_prompt": prompt[max(0, k - 120):k + 120],
                           "train_text": train_text[max(0, k - 120):k + 120]}
print(f"{a.sft}: " + ", ".join(f"{m} rows {'prefix ok' if ok else 'MISMATCH'} {c}" for (m, ok), c in sorted(counts.items())))
for m, d in first_bad.items():
    print(f"first {m} mismatch: row {d['row']} id {d['id']} at char {d['parts_at']}")
    print("  eval prompt:", repr(d["eval_prompt"]))
    print("  train text: ", repr(d["train_text"]))
bad = sum(c for (m, ok), c in counts.items() if not ok)
print("EVAL PROMPT CHECK", "PASS" if not bad else f"FAIL ({bad} rows)")
sys.exit(1 if bad else 0)
