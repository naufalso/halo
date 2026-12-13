"""Base-model loss on baked SFT rows, split into marker tokens (first 3 of a trained span), the turn-end token and the body.
Single GPU, bf16, no packing. Usage: python scripts/stage5_base_loss_probe.py --model <snap> --baked <dir> --rows 0 1 2 ..."""
import argparse, glob, os, torch
from datasets import concatenate_datasets, load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--baked", action="append", required=True, help="label=dir")
ap.add_argument("--rows", type=int, nargs="+", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
for spec in a.baked:
    label, d = spec.split("=", 1)
    shards = sorted(glob.glob(os.path.join(d, "train", "shard_*"))) or [os.path.join(d, "train")]
    ds = concatenate_datasets([load_from_disk(s) for s in shards])
    tot = {"marker": [0, 0.0], "end": [0, 0.0], "body": [0, 0.0]}
    for i in a.rows:
        ids, lab = ds[i]["input_ids"][:6000], ds[i]["labels"][:6000]
        x = torch.tensor([ids], device="cuda")
        with torch.no_grad():
            lg = model(x).logits[0].float()
        ce = torch.nn.functional.cross_entropy(lg[:-1], x[0, 1:], reduction="none").cpu().tolist()
        loss = {"marker": [], "end": [], "body": []}
        pos_in_span = 0
        for t in range(1, len(ids)):
            if lab[t] == -100:
                pos_in_span = 0
                continue
            kind = "marker" if pos_in_span < 3 else ("end" if ids[t] == tok.convert_tokens_to_ids("<turn|>") else "body")
            loss[kind].append(ce[t - 1]); pos_in_span += 1
        allv = sum(loss.values(), [])
        print(f"{label} row {i}: tokens {len(ids)} trained {len(allv)} mean {sum(allv)/max(1,len(allv)):.3f} | " +
              " ".join(f"{k} n={len(v)} mean={sum(v)/max(1,len(v)):.3f}" for k, v in loss.items()), flush=True)
        for k, v in loss.items():
            tot[k][0] += len(v); tot[k][1] += sum(v)
    n = sum(v[0] for v in tot.values()); s = sum(v[1] for v in tot.values())
    print(f"{label} ALL rows {len(a.rows)}: trained {n} mean {s/max(1,n):.3f} | " + " ".join(f"{k} n={v[0]} mean={v[1]/max(1,v[0]):.3f}" for k, v in tot.items()), flush=True)
