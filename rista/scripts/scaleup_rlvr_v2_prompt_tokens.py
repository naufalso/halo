"""Prompt token counts for the RLVR v2 candidates, as Halo's online GRPO measures them for `max_prompt_length`.

Each candidate's message list (from `scaleup_build_rlvr_v2.py --dump-candidates`) is rendered with the chat template
the Stage 5 RL config forces (Halo's `gemma4-reasoning-effort.jinja`) and the generation prompt, then tokenized
with the Gemma 4 tokenizer without adding specials (the rendered text carries its own BOS). Run in the vLLM venv
(it has transformers): HF_HOME=$PROJECT_DIR/hf_home HF_HUB_OFFLINE=1.

Usage: python scripts/scaleup_rlvr_v2_prompt_tokens.py --candidates <jsonl> --out <jsonl> [--tokenizer <dir>]
       [--template <jinja>]
Writes one {id, n_tokens} line per candidate (refuses to overwrite) and prints the count above 4,096.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TOKENIZER = ("$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/"
             "4d7ae4984b7db7de8f8457170b3f1a419ee76d52")
TEMPLATE = "$PROJECT_DIR/workspace/halo-competition/halo-private/jinja-templates/gemma4/gemma4-reasoning-effort.jinja"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    ap.add_argument("--template", type=Path, default=Path(TEMPLATE))
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    template = a.template.read_text(encoding="utf-8")
    n_over = n = 0
    with open(a.candidates, encoding="utf-8") as fh, open(a.out, "x", encoding="utf-8") as out:
        for line in fh:
            r = json.loads(line)
            text = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                           chat_template=template)
            k = len(tok(text, add_special_tokens=False)["input_ids"])
            out.write(json.dumps({"id": r["id"], "n_tokens": k}) + "\n")
            n += 1
            n_over += k > 4096
    print(f"{n} prompts, {n_over} over 4096 tokens")


if __name__ == "__main__":
    main()
