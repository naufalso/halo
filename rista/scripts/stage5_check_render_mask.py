#!/usr/bin/env python
"""Stage 5 render and loss-mask check, run inside the Halo image on a CPU node.

1. Prompt match: the generation prompt that Halo's gemma4-reasoning-effort.jinja renders for
   each row (enable_thinking on, no reasoning_effort) must equal the hub template's render,
   which is what the Stage 4 vLLM server used (--default-chat-template-kwargs enable_thinking).
2. Loss mask: decode the labels that Halo's prepare_dataset.py baked (its own render and its
   own completion-span masking) for one row, and check that the trained span holds the
   thought channel, the reply and the turn terminator, and none of the prompt.

Writes a plain-text report to --out and exits non-zero if a check fails.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys

from datasets import load_from_disk
from transformers import AutoTokenizer

IGNORE = -100


def spans(labels: list[int]) -> list[tuple[int, int, bool]]:
    """Runs of (start, end, trained)."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or (labels[i] != IGNORE) != (labels[start] != IGNORE):
            out.append((start, i, labels[start] != IGNORE))
            start = i
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local Gemma 4 snapshot folder")
    ap.add_argument("--template", required=True, help="gemma4-reasoning-effort.jinja")
    ap.add_argument("--sft-file", required=True)
    ap.add_argument("--baked-dir", required=True, help="prepare_dataset.py output for --sft-file")
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lines: list[str] = []
    ok = True

    def log(s: str = "") -> None:
        lines.append(s)
        print(s)

    tok = AutoTokenizer.from_pretrained(args.model)
    hub_template = tok.chat_template
    with open(args.template, encoding="utf-8") as fh:
        halo_template = fh.read()

    rows = [json.loads(line) for line in open(args.sft_file, encoding="utf-8") if line.strip()]

    # 1. Prompt match against the hub template with thinking on.
    mismatches = 0
    for r in rows:
        prompt = r["messages"][:-1]
        hub = tok.apply_chat_template(prompt, chat_template=hub_template, tokenize=False,
                                      add_generation_prompt=True, enable_thinking=True)
        halo = tok.apply_chat_template(prompt, chat_template=halo_template, tokenize=False,
                                       add_generation_prompt=True)
        if hub != halo:
            mismatches += 1
            if mismatches == 1:
                log("FIRST PROMPT MISMATCH (hub vs halo):")
                log(repr(hub))
                log(repr(halo))
    log(f"prompt match: {len(rows) - mismatches}/{len(rows)} rows render the same generation prompt "
        f"under the hub template (enable_thinking=True) and the Halo template")
    ok &= mismatches == 0

    # 2. Full render of one row with the Halo template.
    row = rows[args.row]
    full = tok.apply_chat_template(row["messages"], chat_template=halo_template, tokenize=False)
    log("")
    log(f"=== Halo render of row {args.row} ({row['id']}, task {row['task']}) ===")
    log(full)

    # 3. Baked labels from Halo's own pipeline.
    # Sharded bakes hold train/shard_NNNN folders; an unsharded bake holds train/ itself.
    shard = sorted(glob.glob(f"{args.baked_dir}/train/shard_*")) or sorted(glob.glob(f"{args.baked_dir}/train"))
    if not shard:
        log(f"no baked train shard under {args.baked_dir}")
        ok = False
    else:
        ds = load_from_disk(shard[0])
        log("")
        log(f"baked columns: {ds.column_names}; rows in first shard: {len(ds)}")
        # Find the baked row whose decoded text matches our row's reasoning.
        target = None
        for i in range(len(ds)):
            text = tok.decode(ds[i]["input_ids"])
            if row["messages"][-1]["reasoning"][:200] in text:
                target = i
                break
        if target is None:
            log("could not find the chosen row among the baked rows; checking baked row 0 instead")
            target = 0
            row = None
        ids, labels = ds[target]["input_ids"], ds[target]["labels"]
        log(f"baked row {target}: {len(ids)} tokens, {sum(l != IGNORE for l in labels)} trained")
        log("")
        log("=== spans (MASKED / TRAINED) ===")
        trained_text = ""
        for s, e, trained in spans(labels):
            piece = tok.decode(ids[s:e])
            log(f"[{'TRAINED' if trained else 'MASKED '} {s}:{e}] {piece!r}")
            if trained:
                trained_text += piece
        log("")
        checks = {
            # Halo's completion span starts at the assistant header itself (observed 2026-12-05 on the
            # hopper-1.3.0 image), so the model also learns to open its own turn.
            "trained span is the model turn opening the thought channel": trained_text.lstrip().startswith(
                "<|turn>model\n<|channel>thought"
            ),
            "trained span holds the closing <channel|>": "<channel|>" in trained_text,
            "trained span ends with <turn|>": trained_text.rstrip().endswith("<turn|>"),
            "no system or user text trained": "<|turn>user" not in trained_text and "<|turn>system" not in trained_text,
        }
        if row is not None:
            reasoning = row["messages"][-1]["reasoning"].strip()
            reply = row["messages"][-1]["content"].strip()
            checks["full reasoning text is trained"] = reasoning in trained_text
            checks["reply text is trained"] = reply in trained_text
            checks["user prompt text is not trained"] = row["messages"][-2]["content"].strip()[:200] not in trained_text
        for name, passed in checks.items():
            log(f"{'PASS' if passed else 'FAIL'}: {name}")
            ok &= passed

    log("")
    log("RESULT: " + ("all checks passed" if ok else "a check failed"))
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
