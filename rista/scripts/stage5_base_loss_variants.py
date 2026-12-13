"""Base-model loss on RedSage rows under three framings: A as trained (think line, no thought channel), B think line plus
an empty thought channel after each `<|turn>model\\n`, C no think line plus the empty channel (Halo/Gemma thinking off).
Reports mean loss on the reply tokens (after the opening marker and optional empty channel, through `<turn|>`)."""
import argparse, glob, os, torch
from datasets import concatenate_datasets, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--baked", required=True)
ap.add_argument("--rows", type=int, nargs="+", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
shards = sorted(glob.glob(os.path.join(a.baked, "train", "shard_*"))) or [os.path.join(a.baked, "train")]
ds = concatenate_datasets([load_from_disk(s) for s in shards])
OPEN, EMPTY, THINK = "<|turn>model\n", "<|channel>thought\n<channel|>", "<|think|>\n"
variants = {"A as trained": lambda s: s, "B think line + empty channel": lambda s: s.replace(OPEN, OPEN + EMPTY),
            "C no think line + empty channel": lambda s: s.replace(OPEN, OPEN + EMPTY).replace(THINK, "")}
t_open = tok.convert_tokens_to_ids("<|turn>"); t_end = tok.convert_tokens_to_ids("<turn|>")
model_id = tok.encode("model", add_special_tokens=False)[0]
res = {k: [0, 0.0, 0, 0.0] for k in variants}
for i in a.rows:
    text = tok.decode(ds[i]["input_ids"][:6000])
    for name, f in variants.items():
        ids = tok(f(text), add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            lg = model(x).logits[0].float()
        ce = torch.nn.functional.cross_entropy(lg[:-1], x[0, 1:], reduction="none").cpu().tolist()
        t = 0
        while t < len(ids):
            if ids[t] == t_open and t + 1 < len(ids) and ids[t + 1] == model_id:
                s = t + 3  # after `<|turn>model\n`
                if f("%s" % OPEN) != OPEN and ids[s] == tok.convert_tokens_to_ids("<|channel>"):
                    s = next(k for k in range(s, len(ids)) if ids[k] == tok.convert_tokens_to_ids("<channel|>")) + 1
                e = next((k for k in range(s, len(ids)) if ids[k] == t_end), len(ids) - 1)
                body = ce[s - 1:e]  # losses of tokens s..e
                head = ce[t:s - 1 + 0] if s - 1 > t else []  # tokens t+1..s-1 (model, newline, channel tokens)
                res[name][0] += len(body); res[name][1] += sum(body); res[name][2] += len(head); res[name][3] += sum(head)
                t = e
            t += 1
for name, (n, s, hn, hs) in res.items():
    print(f"{name}: reply tokens {n} mean loss {s/max(1,n):.3f} | turn-opening tokens after `<|turn>` {hn} mean {hs/max(1,hn):.3f}", flush=True)
