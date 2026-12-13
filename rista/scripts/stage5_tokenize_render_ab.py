"""Stage 5 diagnostic: reply loss of Stage 4 rows under three renderings of a title-only chat turn.

  hub_off       hub template, enable_thinking False: '<|turn>model\n<|channel>thought\n<channel|>' + reply
  no_channel    same prompt without the empty thought channel: '<|turn>model\n' + reply
                (what Halo's gemma4-reasoning-effort.jinja renders for a turn without reasoning, thinking off)
  think_no_chan system turn '<|think|>' (thinking on, Halo's default) and no channel before the reply
Output rows feed scripts/stage5_vllm_loss.py. Run on a compute node.
"""
import argparse
import json

from transformers import AutoTokenizer

TITLE_ONLY = {"lesson": "Write a short lesson about {t}.", "paraphrase": "Describe {t}.",
              "qa": "Write question and answer pairs about {t}.", "analysis": "Write an analysis of {t}."}
EMPTY = "<|channel>thought\n<channel|>"

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--rows", required=True)
ap.add_argument("--sample", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
titles = {json.loads(l)["id"]: json.loads(l).get("title") or "" for l in open(a.sample, encoding="utf-8")}
end = tok("<turn|>", add_special_tokens=False)["input_ids"]
with open(a.out, "w") as f:
    for i, line in enumerate(open(a.rows, encoding="utf-8")):
        r = json.loads(line)
        reply = r["messages"][2]["content"]
        msgs = [{"role": "user", "content": TITLE_ONLY[r["form"]].format(t=titles.get(r["id"], ""))}]
        off = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert off.endswith(EMPTY), off[-80:]
        no_chan = off[: -len(EMPTY)]
        assert no_chan.startswith("<bos><|turn>user\n"), no_chan[:40]
        think = "<bos><|turn>system\n<|think|>\n<turn|>\n" + no_chan[len("<bos>"):]
        reply_ids = tok(reply, add_special_tokens=False)["input_ids"] + end
        for name, ptxt in (("hub_off", off), ("no_channel", no_chan), ("think_no_chan", think)):
            p = tok(ptxt, add_special_tokens=False)["input_ids"]
            f.write(json.dumps({"group": name, "name": r["id"], "ids": p + reply_ids,
                                "labels": [-100] * len(p) + reply_ids}) + "\n")
            if i == 0:
                print(name, repr(ptxt))
