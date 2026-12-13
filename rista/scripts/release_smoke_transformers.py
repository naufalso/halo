"""Smoke test of the model card's transformers snippet on a staged release folder (1 GPU).

Loads the folder with AutoProcessor and AutoModelForMultimodalLM as the card shows, renders one CTI
prompt with text-part content and the template's default (thinking on), generates with the
folder's generation_config, and parses the reply with processor.parse_response. Also records that
the default render carries <|think|> and that enable_thinking=False gives the plain turn.

Usage (GPU node, vLLM venv):
  python scripts/release_smoke_transformers.py --model-dir STAGE --out smoke.json --max-new-tokens 4096 --seed 0
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor, set_seed


def text(s: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": s}]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    set_seed(args.seed)
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(str(args.model_dir))
    device_map_used = "auto"
    try:
        model = AutoModelForMultimodalLM.from_pretrained(str(args.model_dir), dtype="auto", device_map="auto")
    except Exception as exc:  # noqa: BLE001  (no accelerate in this venv: load on CPU, then move to the GPU)
        device_map_used = f"none, then .to('cuda') (device_map='auto' failed: {type(exc).__name__}: {exc})"
        model = AutoModelForMultimodalLM.from_pretrained(str(args.model_dir), dtype="auto").to("cuda")
    load_s = time.time() - t0
    messages = [
        {"role": "system", "content": text("You are a cyber threat intelligence analyst.")},
        {"role": "user", "content": text("Which MITRE ATT&CK technique best matches this procedure: "
                                         "the actor used rundll32.exe to execute a malicious DLL export?")},
    ]
    rendered_default = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    rendered_off = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True
    ).to(model.device)
    input_len = inputs["input_ids"].shape[-1]
    t1 = time.time()
    outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens)
    gen_s = time.time() - t1
    response = processor.decode(outputs[0][input_len:], skip_special_tokens=False)
    parsed = processor.parse_response(response, prefix=inputs["input_ids"])
    result = {
        "model_dir": str(args.model_dir),
        "dtype": str(next(model.parameters()).dtype),
        "device_map": device_map_used,
        "generation_config": model.generation_config.to_dict(),
        "load_seconds": round(load_s),
        "generate_seconds": round(gen_s),
        "new_tokens": int(outputs.shape[-1] - input_len),
        "default_render_has_think": "<|think|>" in rendered_default,
        "off_render_has_think": "<|think|>" in rendered_off,
        "rendered_default": rendered_default,
        "rendered_off_tail": rendered_off[-120:],
        "parsed": parsed,
        "raw_tail": response[-1500:],
        "torch": torch.__version__,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("rendered_default", "raw_tail")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
