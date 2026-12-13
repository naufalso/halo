"""Stage 5 diagnostic: tokenize chat rows for scripts/stage5_vllm_loss.py with labels on the reply only.

Each input row has messages [system?, user, assistant]. The prompt is rendered with the model's own
(hub) chat template, enable_thinking False, add_generation_prompt True; the reply tokens are the
assistant text followed by "<turn|>", so the result matches what vLLM saw when Stage 4 generated it.
Writes three variants per row: gen_context (the original request with the source record), title_only
(user asks only for the form about the title, no record), and plain (the reply text alone, no template).
Run on a compute node.
"""
import argparse
import json

from transformers import AutoTokenizer

TITLE_ONLY = {
    "lesson": "Write a short lesson about {t}.",
    "paraphrase": "Describe {t}.",
    "qa": "Write question and answer pairs about {t}.",
    "analysis": "Write an analysis of {t}.",
}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rows", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
titles = {json.loads(l)["id"]: json.loads(l).get("title") or "" for l in open(a.sample, encoding="utf-8")}
end = tok("<turn|>", add_special_tokens=False)["input_ids"]
n = 0
with open(a.out, "w") as f:
    for line in open(a.rows, encoding="utf-8"):
        r = json.loads(line)
        sysm, user, reply = r["messages"]
        reply_ids = tok(reply["content"], add_special_tokens=False)["input_ids"] + end
        variants = {
            "gen_context": [sysm, user],
            "title_only": [{"role": "user", "content": TITLE_ONLY[r["form"]].format(t=titles.get(r["id"], ""))}],
        }
        for name, msgs in variants.items():
            ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            p = tok(ptxt, add_special_tokens=False)["input_ids"]
            ids = list(p) + reply_ids
            if len(ids) > 8190:
                continue
            f.write(json.dumps({"group": f"{name}_{r['form']}", "name": r["id"], "ids": ids,
                                "labels": [-100] * len(p) + reply_ids}) + "\n")
            if n == 0:
                print(name, repr(tok.decode(p)[-300:]))
        f.write(json.dumps({"group": f"plain_{r['form']}", "name": r["id"], "ids": reply_ids[:-1]}) + "\n")
        n += 1
print("rows", n)
