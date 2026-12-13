"""Stage 5 check of configs/train/templates/gemma4-reasoning-effort-thinkoff.jinja (run inside the Halo image).

1. SFT trace rows (with reasoning, no reasoning_effort) render byte-identical under Halo's original template and
   the copy, so the Sunday SFT render is unchanged.
2. Title-only chat rows built from Stage 4 rows, with reasoning_effort "off", render under the copy exactly as the
   hub template's thinking-off generation prompt followed by the reply and "<turn|>\n" (the format the model
   wrote them in, reply loss 2.57 in job 1853593).
3. Writes those rows to --rows-out for a Halo bake; after the bake, --baked decodes the trained span of row 0.
"""
import argparse
import glob
import json
import os

from transformers import AutoTokenizer

TITLE_ONLY = {"lesson": "Write a short lesson about {t}.", "paraphrase": "Describe {t}.",
              "qa": "Write question and answer pairs about {t}.", "analysis": "Write an analysis of {t}."}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--old", required=True)
ap.add_argument("--new", required=True)
ap.add_argument("--sft", required=True)
ap.add_argument("--s4ctx", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--rows-out")
ap.add_argument("--baked")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
old, new = open(a.old).read(), open(a.new).read()

if a.baked:
    from datasets import load_from_disk
    shards = sorted(glob.glob(os.path.join(a.baked, "train", "shard_*"))) or [os.path.join(a.baked, "train")]
    r = load_from_disk(shards[0])[0]
    ids, lab = r["input_ids"], r["labels"]
    first = next(i for i, l in enumerate(lab) if l != -100)
    print("masked:", repr(tok.decode(ids[:first])))
    print("trained start:", repr(tok.decode(ids[first:first + 30])))
    print("trained end:", repr(tok.decode([t for t, l in zip(ids, lab) if l != -100][-10:])))
    raise SystemExit(0)

same = 0
rows = [json.loads(l) for l, _ in zip(open(a.sft, encoding="utf-8"), range(20))]
for r in rows:
    same += tok.apply_chat_template(r["messages"], chat_template=old, tokenize=False) == \
        tok.apply_chat_template(r["messages"], chat_template=new, tokenize=False)
print(f"1. SFT rows identical under old and new template: {same}/{len(rows)}")

titles = {json.loads(l)["id"]: json.loads(l).get("title") or "" for l in open(a.sample, encoding="utf-8")}
ok, out = 0, []
ctx = [json.loads(l) for l in open(a.s4ctx, encoding="utf-8")]
for r in ctx:
    msgs = [{"role": "user", "content": TITLE_ONLY[r["form"]].format(t=titles.get(r["id"], ""))},
            {"role": "assistant", "content": r["messages"][2]["content"]}]
    got = tok.apply_chat_template(msgs, chat_template=new, tokenize=False, reasoning_effort="off")
    want = tok.apply_chat_template(msgs[:1], tokenize=False, add_generation_prompt=True, enable_thinking=False) \
        + msgs[1]["content"] + "<turn|>\n"
    ok += got == want
    if got != want and ok == 0:
        print("first mismatch:\n got:", repr(got[:300]), "\nwant:", repr(want[:300]))
    out.append({"id": r["id"], "messages": msgs, "reasoning_effort": "off"})
print(f"2. thinking-off rows equal to the hub generation format: {ok}/{len(ctx)}")
print("   example:", repr(tok.apply_chat_template(out[0]["messages"], chat_template=new, tokenize=False, reasoning_effort="off")[:200]))
if a.rows_out:
    with open(a.rows_out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
