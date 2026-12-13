"""Stage 5 comparison, R4: check a Halo SFT file that mixes thinking-on rows and thinking-off rows (run inside the Halo
image on a compute node, like stage5_check_sft_v1.py).

Rows with `reasoning_effort: off` are thinking off; the rest are thinking on. Under the thinking-off template copy
with `reasoning_effort_field: reasoning_effort`:
1. Source rows: every thinking-on row renders byte-identical to Halo's original template (so those rows train as in
   R2); every thinking-off row carries no reasoning, has no `<|think|>` line and no effort line, and its model turn
   reads `<|turn>model\n<|channel>thought\n<channel|>` then the reply.
2. Baked rows (a prepare_dataset.py output made with that template and field): rows of each mode by the trained
   span's start and by the `<|think|>` line in the masked part (the two must agree), counts against the source, and
   the decoded masked end, trained start and trained end of the first row of each mode.
Exit status 1 on any failed check.
"""
import argparse
import collections
import glob
import json
import os
import sys

from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--old", required=True, help="Halo's original gemma4-reasoning-effort.jinja")
ap.add_argument("--new", required=True, help="the thinking-off template copy")
ap.add_argument("--sft", required=True)
ap.add_argument("--baked")
ap.add_argument("--field", default="reasoning_effort")
ap.add_argument("--check-source", action="append", default=[], help="source substring; up to 300 rows each")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
old, new = open(a.old).read(), open(a.new).read()
OFF_TURN = "<|turn>model\n<|channel>thought\n<channel|>"
ON_TURN = "<|turn>model\n<|channel>thought\n"
fails = []

modes = collections.Counter()
by_task = collections.Counter()
bad = collections.Counter()
for n, line in enumerate(open(a.sft, encoding="utf-8")):
    r = json.loads(line)
    level = r.get(a.field)
    off = level == "off"
    modes["off" if off else f"on ({level})" if level else "on (no level)"] += 1
    by_task[(r.get("task"), "off" if off else "on")] += 1
    kw = {"reasoning_effort": level} if level is not None else {}
    text_new = tok.apply_chat_template(r["messages"], chat_template=new, tokenize=False, **kw)
    if not off:
        text_old = tok.apply_chat_template(r["messages"], chat_template=old, tokenize=False, **kw)
        bad["on row differs from the original template"] += text_new != text_old
        continue
    asst = [m for m in r["messages"] if m["role"] == "assistant"]
    bad["off row carries reasoning"] += any((m.get("reasoning") or m.get("reasoning_content") or "").strip() for m in asst)
    bad["off row has <|think|>"] += "<|think|>" in text_new
    bad["off row has an effort line"] += "Reasoning effort:" in text_new
    reply = (asst[-1].get("content") or "") if asst else ""
    bad["off row model turn is not the empty thought channel then the reply"] += (OFF_TURN + reply) not in text_new
print(f"{a.sft}: rows {n + 1}; modes {dict(modes)}")
print("rows by task and mode:", {f"{t}/{m}": c for (t, m), c in sorted(by_task.items(), key=str)})
for k, v in bad.items():
    print(f"  {k}: {v}")
    if v:
        fails.append(k)

if a.baked:
    from datasets import concatenate_datasets, load_from_disk
    shards = sorted(glob.glob(os.path.join(a.baked, "train", "shard_*"))) or [os.path.join(a.baked, "train")]
    ds = concatenate_datasets([load_from_disk(s) for s in shards])

    seen = collections.Counter()
    first = {}
    for i, (ids, lab) in enumerate(zip(ds["input_ids"], ds["labels"])):
        j = next((k for k, l in enumerate(lab) if l != -100), None)
        if j is None:
            seen["no trained token"] += 1
            continue
        start = tok.decode(ids[j:j + 8])
        mode = "off" if start.startswith(OFF_TURN) else "on" if start.startswith(ON_TURN) else "other"
        think = "<|think|>" in tok.decode(ids[:min(j, 48)])
        seen[(mode, "think line" if think else "no think line")] += 1
        if mode not in first:
            tr = [t for t, l in zip(ids, lab) if l != -100]
            first[mode] = (i, repr(tok.decode(ids[max(0, j - 30):j])), repr(tok.decode(ids[j:j + 40])), repr(tok.decode(tr[-12:])))
    print(f"baked rows {len(ds)}; by trained start and think line: { {str(k): v for k, v in seen.items()} }")
    L = [len(x) for x in ds["input_ids"]]
    T = [sum(l != -100 for l in x) for x in ds["labels"]]
    print(f"baked tokens {sum(L):,}, trained {sum(T):,} ({sum(T) / max(1, sum(L)):.1%}); 16,384-token packs at least "
          f"{-(-sum(L) // 16384)}; steps at 4 packs per step at least {-(-sum(L) // (16384 * 4))}")
    # Per-source check (--check-source): the baked row at the same index trains the thought channel, then that row's
    # own reasoning, then its reply, and its masked part ends with that row's prompt (which also shows the order held).
    if a.check_source:
        if len(ds) != n + 1:
            fails.append(f"baked rows {len(ds)} != source rows {n + 1}, so the per-source check cannot align rows")
        else:
            src_rows = [json.loads(x) for x in open(a.sft, encoding="utf-8")]
            for want in a.check_source:
                idx = [i for i, r in enumerate(src_rows) if want in str(r.get("source"))][:300]
                res = collections.Counter()
                shown = False
                for i in idx:
                    r, ids, lab = src_rows[i], ds[i]["input_ids"], ds[i]["labels"]
                    j = next(k for k, l in enumerate(lab) if l != -100)
                    trained = tok.decode([t for t, l in zip(ids, lab) if l != -100])
                    masked = tok.decode(ids[max(0, j - 200):j])
                    asst = [m for m in r["messages"] if m["role"] == "assistant"][-1]
                    user = [m for m in r["messages"] if m["role"] == "user"][-1]
                    reasoning = (asst.get("reasoning") or "").strip()
                    content = (asst.get("content") or "").strip()
                    ok_r = bool(reasoning) and trained.startswith(ON_TURN) and reasoning[:60] in trained[:len(ON_TURN) + 200]
                    b = trained.find("<channel|>")
                    ok_c = b >= 0 and content[:40] in trained[b:]  # the reasoning may quote the answer, so look after <channel|>
                    ok_p = user["content"].strip()[-60:] in masked
                    res["reasoning first in the thought channel"] += ok_r
                    res["reply after <channel|>"] += ok_c
                    res["prompt matches"] += ok_p
                    if not shown:
                        b = trained.find("<channel|>")
                        print(f"source {want!r} row {i}: trained start {trained[:160]!r}")
                        print(f"  around <channel|>: {trained[max(0, b - 80):b + 80]!r}")
                        shown = True
                print(f"source {want!r}: rows checked {len(idx)}; " + ", ".join(f"{k} {v}" for k, v in res.items()))
                if not idx or any(v != len(idx) for v in res.values()):
                    fails.append(f"source {want} check")
    on_src = sum(v for k, v in modes.items() if k != "off")
    on_b = seen[("on", "think line")] + seen[("on", "no think line")]
    off_b = seen[("off", "think line")] + seen[("off", "no think line")]
    print(f"source on {on_src} off {modes['off']}; baked on {on_b} off {off_b} (dropped on {on_src - on_b}, off {modes['off'] - off_b})")
    for cond, msg in [(seen[("off", "think line")] == 0, "a baked off row has a <|think|> line"),
                      (seen[("on", "no think line")] == 0, "a baked on row lacks the <|think|> line"),
                      (seen[("other", "think line")] + seen[("other", "no think line")] == 0, "a baked row's trained span starts elsewhere"),
                      (seen["no trained token"] == 0, "a baked row trains no token"),
                      ((on_src == 0 or "on" in first) and (modes["off"] == 0 or "off" in first), "no baked row of a mode the source has")]:
        if not cond:
            fails.append(msg)
    for mode, (i, masked, start, end) in first.items():
        print(f"{mode} row (baked index {i}) masked end: {masked}")
        print(f"{mode} row trained start: {start}")
        print(f"{mode} row trained end: {end}")
print("MIXED MODE CHECK", "FAIL: " + "; ".join(fails) if fails else "PASS")
sys.exit(1 if fails else 0)
