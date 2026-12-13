"""Stage 5 diagnostic: next-token loss of Gemma 4 26B-A4B under vLLM (an implementation independent of
the Halo image's transformers), on token IDs dumped from the same inputs the transformers reference used.

Input: a JSONL of {"group", "name", "ids", "labels" (optional)} written by the dump step of
scripts/slurm/stage5_diag3.sbatch. Token IDs go in as prompt_token_ids, so vLLM adds no <bos>.
Prints per-sequence and per-group loss (mean negative log-probability of each token given its prefix),
split into prompt and reply for rows with labels, and writes per-token values for comparison.
Run with .venv-vllm on a GPU node, never on the login node.
"""
from __future__ import annotations

import argparse
import json

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(line) for line in open(args.inputs, encoding="utf-8")]
    llm = LLM(model=args.model, max_model_len=8192, gpu_memory_utilization=0.85, enforce_eager=True,
              language_model_only=True, seed=0)
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=1)
    outs = llm.generate([TokensPrompt(prompt_token_ids=r["ids"]) for r in rows], sp)

    groups: dict[str, list[float]] = {}
    with open(args.out, "w", encoding="utf-8") as f:
        for r, o in zip(rows, outs):
            nll = []
            for pos, d in enumerate(o.prompt_logprobs):
                if pos == 0 or d is None:
                    continue
                nll.append(-d[r["ids"][pos]].logprob)
            res = {"group": r["group"], "name": r["name"], "n": len(nll), "loss": sum(nll) / len(nll),
                   "first10": [round(x, 2) for x in nll[:10]]}
            if r.get("labels"):
                lab = r["labels"][1:]
                tr = [x for x, l in zip(nll, lab) if l != -100]
                pr = [x for x, l in zip(nll, lab) if l == -100]
                res["reply_loss"] = sum(tr) / max(len(tr), 1)
                res["prompt_loss"] = sum(pr) / max(len(pr), 1)
                groups.setdefault(r["group"] + "_reply", []).extend(tr)
                groups.setdefault(r["group"] + "_prompt", []).extend(pr)
            groups.setdefault(r["group"], []).extend(nll)
            f.write(json.dumps({**res, "nll": [round(x, 3) for x in nll]}) + "\n")
            extra = f" prompt={res['prompt_loss']:.3f} reply={res['reply_loss']:.3f}" if "reply_loss" in res else ""
            print(f"{r['group']:14s} {r['name']:24s} n={res['n']:6d} loss={res['loss']:.3f}{extra} first10={res['first10']}", flush=True)
    print("groups (token-weighted mean loss):")
    for g, v in groups.items():
        print(f"  {g:20s} n={len(v):7d} loss={sum(v) / len(v):.3f}")


if __name__ == "__main__":
    main()
