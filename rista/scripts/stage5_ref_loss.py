"""Stage 5 diagnostic: reference next-token loss of Gemma 4 26B-A4B outside Halo's training path.

Loads the local snapshot with plain transformers (bf16, eager attention, no Halo patches) and
scores token sequences one at a time:
  * the 64 ATT&CK documents exactly as Halo baked them (baked_text_unpacked), with and without a
    leading <bos>, to compare with Halo's step losses (match by token count);
  * a few well-known plain-English passages as a calibration probe;
  * the sft_50 bake (Gemma's own traces), all positions and trained positions only;
  * optional extra JSONL files with a "text" field (for example Stage 4 rewritten rows).
Writes a per-sequence table and a per-token dump (token, loss, top-1 guess) for a few documents.

Run inside the Halo image on a GPU node (see scripts/slurm/stage5_diag2.sbatch). Never on the login node.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import torch
import torch.nn.functional as F
from datasets import load_from_disk
from transformers import AutoConfig, AutoTokenizer
import transformers

PLAIN = [
    "We hold these truths to be self-evident, that all men are created equal, that they are endowed by "
    "their Creator with certain unalienable Rights, that among these are Life, Liberty and the pursuit of "
    "Happiness. That to secure these rights, Governments are instituted among Men, deriving their just "
    "powers from the consent of the governed.",
    "Phishing is a type of social engineering attack in which an attacker sends a fraudulent message "
    "designed to trick a person into revealing sensitive information or installing malicious software. "
    "Attackers often impersonate trusted organizations such as banks, shipping companies, or the victim's "
    "own employer, and they may include links to fake login pages that capture usernames and passwords.",
    "Python is a high-level, general-purpose programming language. Its design philosophy emphasizes code "
    "readability with the use of significant indentation. Python is dynamically typed and garbage-collected. "
    "It supports multiple programming paradigms, including structured, object-oriented and functional programming.",
]


def load_rows(path: str):
    shards = sorted(glob.glob(os.path.join(path, "train", "shard_*"))) or [os.path.join(path, "train")]
    rows = []
    for s in shards:
        rows.extend(load_from_disk(s))
    return rows


@torch.no_grad()
def score(model, ids: list[int], labels: list[int] | None = None, dump: int = 0, tok=None):
    x = torch.tensor([ids], device="cuda")
    logits = model(input_ids=x).logits[0, :-1].float()
    tgt = x[0, 1:]
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(1, tgt[:, None])[:, 0]
    ent = -(logp.exp() * logp).sum(-1)
    top1 = logits.argmax(-1)
    keep = torch.ones_like(nll, dtype=torch.bool)
    if labels is not None:
        keep = torch.tensor(labels[1:], device="cuda") != -100
    n = int(keep.sum())
    out = {
        "n": n,
        "loss": float(nll[keep].mean()) if n else float("nan"),
        "entropy": float(ent[keep].mean()) if n else float("nan"),
        "acc": float((top1 == tgt)[keep].float().mean()) if n else float("nan"),
        "loss_first32": float(nll[:32].mean()),
        "loss_after32": float(nll[32:].mean()) if len(nll) > 32 else float("nan"),
    }
    lines = []
    if dump:
        for i in range(min(dump, len(nll))):
            lines.append(f"{i + 1:5d} {tok.decode([int(tgt[i])])!r:>24} loss={float(nll[i]):6.2f} "
                         f"ent={float(ent[i]):5.2f} top1={tok.decode([int(top1[i])])!r}")
    return out, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text_bake", required=True)
    ap.add_argument("--sft_bake", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="name=path.jsonl with a text field")
    ap.add_argument("--extra_rows", type=int, default=32)
    ap.add_argument("--attn", default="eager")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    cfg = AutoConfig.from_pretrained(args.model)
    cls = getattr(transformers, cfg.architectures[0])
    model = cls.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation=args.attn, device_map="cuda")
    model.eval()
    bos = tok.bos_token_id
    print(f"class={cls.__name__} attn={args.attn} bos={bos} transformers={transformers.__version__}", flush=True)

    table, dumps = [], []

    def add(group, name, res):
        table.append({"group": group, "name": name, **res})
        print(f"{group:16s} {name:28s} n={res['n']:6d} loss={res['loss']:.3f} ent={res['entropy']:.3f} "
              f"acc={res['acc']:.3f} first32={res['loss_first32']:.2f} after32={res['loss_after32']:.2f}", flush=True)

    for i, p in enumerate(PLAIN):
        ids = tok(p, add_special_tokens=False)["input_ids"]
        add("plain", f"passage{i}", score(model, ids)[0])
        add("plain+bos", f"passage{i}", score(model, [bos] + ids)[0])

    rows = load_rows(args.text_bake)
    for i, r in enumerate(rows[:16]):
        ids = list(r["input_ids"])
        if False:  # keep <eos>: Halo scores it too
            ids = ids[:-1]
        res, lines = score(model, ids, dump=400 if i < 3 else 0, tok=tok)
        add("attck", f"doc{i} len={len(r['input_ids'])}", res)
        if lines:
            dumps.append(f"== attck doc{i} (no <bos>)\n" + "\n".join(lines))
        res, lines = score(model, [bos] + ids, dump=120 if i < 3 else 0, tok=tok)
        add("attck+bos", f"doc{i} len={len(r['input_ids'])}", res)
        if lines:
            dumps.append(f"== attck doc{i} (<bos> first)\n" + "\n".join(lines))

    for i, r in enumerate(load_rows(args.sft_bake)[:4]):
        ids, labels = list(r["input_ids"]), list(r["labels"])
        add("sft_trained", f"row{i} len={len(ids)}", score(model, ids, labels)[0])
        add("sft_all", f"row{i} len={len(ids)}", score(model, ids)[0])

    for spec in args.extra:
        name, path = spec.split("=", 1)
        with open(path, encoding="utf-8") as f:
            for i, line in zip(range(args.extra_rows), f):
                text = json.loads(line).get("text")
                if not text:
                    continue
                ids = tok(text, add_special_tokens=False)["input_ids"][:8192]
                res, lines = score(model, ids, dump=150 if i < 2 else 0, tok=tok)
                add(name, f"row{i} len={len(ids)}", res)
                if lines:
                    dumps.append(f"== {name} row{i}\n" + "\n".join(lines))

    with open(os.path.join(args.out, "ref_loss_table.jsonl"), "w") as f:
        for t in table:
            f.write(json.dumps(t) + "\n")
    with open(os.path.join(args.out, "ref_loss_tokens.txt"), "w") as f:
        f.write("\n\n".join(dumps) + "\n")
    print("groups (token-weighted mean loss / entropy / accuracy):")
    for g in dict.fromkeys(t["group"] for t in table):
        ts = [t for t in table if t["group"] == g and t["n"] and not math.isnan(t["loss"])]
        n = sum(t["n"] for t in ts)
        print(f"  {g:16s} n={n:7d} loss={sum(t['loss'] * t['n'] for t in ts) / n:.3f} "
              f"ent={sum(t['entropy'] * t['n'] for t in ts) / n:.3f} acc={sum(t['acc'] * t['n'] for t in ts) / n:.3f}")


if __name__ == "__main__":
    main()
