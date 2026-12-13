"""Gemma token counts of the teacher replies (worker W), for the training-length check.

For every reply slot in the teacher call logs (the row scripts/stage4_teacher.py keeps), counts
Gemma tokens of the prompt turns' content, the reasoning and the reply, without a chat template
(the template adds a few tokens per turn; the margin below 16,384 covers it). Writes
<out_dir>/tokens/gemma_tokens.jsonl with id, sample_idx, prompt, reasoning, completion, total and
the provider's completion_tokens, then prints the Gemma to DeepSeek ratio.

Needs transformers (the .venv-vllm environment); the tokenizer comes from the local HF cache.

    HF_HUB_OFFLINE=1 python scripts/stage4_teacher_tokens.py [--config configs/stage4_teacher.yaml] [--pilot]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        # A line without its newline is still being written by a running job: skip it.
        return [json.loads(line) for line in fh if line.strip() and line.endswith("\n")]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "stage4_teacher.yaml")
    p.add_argument("--pilot", action="store_true", help="count the teacher pilot's replies instead")
    p.add_argument("--export", action="store_true",
                   help="count the exported rows of <out_dir>/<run_name> (hinted run: original prompt, rewritten reasoning)")
    p.add_argument("--pilot-dir", type=Path,
                   default=Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/teacher_pilot"))
    a = p.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    from transformers import AutoTokenizer

    tk = cfg["gemma_tokenizer"]
    tok = AutoTokenizer.from_pretrained(tk["model"], revision=tk["revision"])
    od = Path(cfg["out_dir"])
    if a.pilot:
        rows = read_jsonl(a.pilot_dir / "pilot_scored.jsonl")
        items = {it["id"]: it for it in read_jsonl(a.pilot_dir / "pilot_items.jsonl")}
        out_path = od / "measure" / "pilot_gemma_tokens.jsonl"
    elif a.export:
        rd = od / cfg["run_name"]
        rows, items = [], {}
        for f in sorted(rd.glob("shard_*-*/predictions_seed42.jsonl")):
            rows += read_jsonl(f)
        for f in sorted(rd.glob("shard_??.jsonl")):
            items.update({it["id"]: it for it in read_jsonl(f)})
        out_path = od / "tokens" / "gemma_tokens.jsonl"
    else:
        rows = []
        for f in sorted((od / "calls").glob("*.jsonl")):
            if f.name != "run_meta.jsonl" and not f.name.startswith(("probe_", "adjust_")):
                rows += read_jsonl(f)
        items = {}
        for f in sorted((od / "batches").glob("*.jsonl")):
            items.update({it["id"]: it for it in read_jsonl(f)})
        out_path = od / "tokens" / "gemma_tokens.jsonl"
    n = lambda s: len(tok.encode(s or "", add_special_tokens=False))  # noqa: E731
    prompt_n = {i: sum(n(m["content"]) for m in it["prompt"]) for i, it in items.items()}
    out, seen = [], set()
    for r in rows:
        if r.get("api_error") or r.get("completion") is None:
            continue
        k = (r["id"], int(r.get("sample_idx") or 0), r.get("model"))
        if k in seen:
            continue
        seen.add(k)
        pr, rs, cp = prompt_n[r["id"]], n(r.get("reasoning")), n(r.get("completion"))
        out.append({"id": r["id"], "sample_idx": int(r.get("sample_idx") or 0), "model": r.get("model"),
                    "task": r["task"], "passed": bool(r.get("passed")), "prompt": pr, "reasoning": rs,
                    "completion": cp, "total": pr + rs + cp,
                    "provider_completion_tokens": int((r.get("usage") or {}).get("completion_tokens") or 0)})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fo:
        for r in out:
            fo.write(json.dumps(r) + "\n")
    g = sum(r["reasoning"] + r["completion"] for r in out)
    d = sum(r["provider_completion_tokens"] for r in out)
    tot = sorted(r["total"] for r in out)
    print(f"{len(out)} replies; Gemma/provider completion tokens {g}/{d} = {g / max(1, d):.3f}; "
          f"total p50 {tot[len(tot) // 2] if tot else '-'} max {tot[-1] if tot else '-'}; "
          f"over {cfg['max_gemma_tokens']}: {sum(t > cfg['max_gemma_tokens'] for t in tot)}; "
          f"over 16384: {sum(t > 16384 for t in tot)}")


if __name__ == "__main__":
    main()
