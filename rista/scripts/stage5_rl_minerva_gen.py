"""Generation smoke for the MINERVA arm: R9 replies to the first N items of the arm's list (offline vLLM, .venv-vllm).

Renders each item's messages with the base snapshot's chat template and thinking on (the render the RL trainer uses,
checked equal to Halo's `gemma4-reasoning-effort.jinja` in recipes.md), samples with the RL rollout settings
(temperature 1.0, no top-p, top-k or min-p cut, completion cap 8,192) and writes one line per reply: id, sample,
token_ids, text. Scoring is `stage5_rl_minerva_smoke.py gen` in the Halo image. Output stays outside git.
"""

from __future__ import annotations

import argparse
import json

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-items", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.items, encoding="utf-8")][: a.n_items]
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=True)
               for r in rows]
    llm = LLM(model=a.model, tokenizer=a.tokenizer, max_model_len=16384, gpu_memory_utilization=0.88, seed=a.seed,
              language_model_only=True)  # as the eval and gate serve it (--language-model-only)
    sp = SamplingParams(n=a.n_samples, temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, max_tokens=a.max_tokens,
                        skip_special_tokens=False, seed=a.seed)
    outs = llm.generate(prompts, sp)
    with open(a.out, "w", encoding="utf-8") as fh:
        for r, o in zip(rows, outs, strict=True):
            for k, c in enumerate(o.outputs):
                fh.write(json.dumps({"id": r["id"], "sample": k, "token_ids": list(c.token_ids), "text": c.text,
                                     "finish_reason": c.finish_reason}, ensure_ascii=False) + "\n")
    print("wrote", a.out, len(rows) * a.n_samples, "replies")


if __name__ == "__main__":
    main()
