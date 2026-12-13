"""Stage 5 comparison: RedSage-Conv to Halo SFT rows, token-matched to v2-tok25 (baseline arm only).

RedSage-Conv (RISys-Lab, multi-turn user/assistant dialogues, no reasoning column) is read from the
parquet files under --input-dir. Rows are checked, converted to the Stage 4 SFT row schema
({"messages": [{"role", "content", "reasoning"}], "id", "task", "source", "sample_idx"}), put in a
seeded random order, and taken in that order until the trained tokens reach --target.

Trained tokens are counted as scripts/stage5_count_sft_tokens.py counts them for v2-tok25: Gemma 4
tokenizer, reasoning plus reply of every assistant turn (reasoning is empty here). Halo trains all
assistant turns (train_on_last_assistant_only defaults to false), so multi-turn rows are kept whole.
Rows whose render under Halo's template exceeds --max-len tokens are dropped and counted (Halo would
drop them too). Rows that break the checks (roles, empty turn, Gemma template marker) are dropped and
counted. The text is not changed. Runs in .venv-vllm on a compute node.

Usage: python scripts/stage5_redsage_to_halo.py --input-dir <raw> --model <snapshot> --template <jinja> \
           --target 24928418 --seed 42 --output <jsonl> --report <json>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

MARKERS = ("<|channel>", "<channel|>", "<|turn>", "<turn|>", "<|think|>")
COLUMNS = ["id", "type", "title", "conv_turns", "conv_tokens", "conversations"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        repo = Path(__file__).resolve().parents[1]
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def check(conv: list[dict]) -> str | None:
    """Return the reason a conversation is not usable, or None."""
    if not conv:
        return "empty"
    i = 0
    if conv[0]["role"] == "system":
        i = 1
    rest = conv[i:]
    if not rest or len(rest) % 2:
        return "not_user_assistant_pairs"
    for k, m in enumerate(rest):
        if m["role"] != ("user" if k % 2 == 0 else "assistant"):
            return "role_order"
    for m in conv:
        if not (m["content"] or "").strip():
            return "empty_turn"
        if any(x in m["content"] for x in MARKERS):
            return "template_marker"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--target", type=int, required=True, help="trained tokens to reach (v2-tok25's figure)")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reasoning-effort", default=None, help="set this field on every row and render with it (use off with the thinking-off template)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tpl = Path(args.template).read_text(encoding="utf-8")

    # Pass 1: load, check, keep conversations in memory (seed_data is not read).
    rows: list[dict] = []
    c: collections.Counter = collections.Counter()
    dropped: collections.Counter = collections.Counter()
    ids: collections.Counter = collections.Counter()
    for cfg_dir in sorted(p for p in args.input_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
        for f in sorted(cfg_dir.glob("*.parquet")):
            pf = pq.ParquetFile(f)
            for batch in pf.iter_batches(batch_size=2000, columns=COLUMNS):
                for r in batch.to_pylist():
                    c["rows_in"] += 1
                    c[f"in:{cfg_dir.name}"] += 1
                    ids[r["id"]] += 1
                    conv = r["conversations"] or []
                    why = check(conv)
                    if why:
                        dropped[f"{why}:{cfg_dir.name}"] += 1
                        continue
                    rows.append({"id": r["id"], "cfg": cfg_dir.name, "type": r["type"], "conv": conv})
    c["rows_valid"] = len(rows)
    c["id_repeated"] = sum(1 for v in ids.values() if v > 1)
    turn_hist = collections.Counter(sum(1 for m in r["conv"] if m["role"] == "assistant") for r in rows)
    sys_rows = sum(1 for r in rows if r["conv"][0]["role"] == "system")

    # Pass 2: seeded order; take rows until the target is reached.
    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    kept: list[dict] = []
    trained = 0
    over_len = 0
    asst_turns = 0
    by_cfg: collections.Counter = collections.Counter()
    by_cfg_tok: collections.Counter = collections.Counter()
    pos = 0
    B = 256
    while trained < args.target and pos < len(order):
        chunk = [rows[i] for i in order[pos:pos + B]]
        pos += B
        msgs = [[{"role": m["role"], "content": m["content"], "reasoning": None} for m in r["conv"]] for r in chunk]
        kw = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {}
        renders = [tok.apply_chat_template(m, chat_template=tpl, tokenize=False, **kw) for m in msgs]
        n_all = [len(x) for x in tok(renders, add_special_tokens=False)["input_ids"]]
        for r, m, na in zip(chunk, msgs, n_all, strict=True):
            if trained >= args.target:
                break
            if na > args.max_len:
                over_len += 1
                continue
            texts = [x["content"] for x in m if x["role"] == "assistant"]
            n_t = sum(len(x) for x in tok(texts, add_special_tokens=False)["input_ids"])
            trained += n_t
            asst_turns += len(texts)
            by_cfg[r["cfg"]] += 1
            by_cfg_tok[r["cfg"]] += n_t
            kept.append({"messages": m, "id": r["id"], "task": r["cfg"], "source": f"RedSage-Conv:{r['type']}",
                         "sample_idx": 0, "_tok": na, **({"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else {})})
    render_tokens = sum(r["_tok"] for r in kept)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for r in kept:
            r = {k: v for k, v in r.items() if k != "_tok"}
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(args.output)

    report = {
        "input_dir": str(args.input_dir), "model": args.model, "template": args.template,
        "output": str(args.output), "output_sha256": sha256_file(args.output), "git_commit": git_commit(),
        "seed": args.seed, "target_trained_tokens": args.target,
        "rows_out": len(kept), "trained_tokens": trained, "trained_vs_target": trained / args.target - 1,
        "render_tokens": render_tokens, "assistant_turns": asst_turns,
        "rows_by_config": dict(by_cfg), "trained_tokens_by_config": dict(by_cfg_tok),
        "rows_scanned_in_order": min(pos, len(order)), "dropped_over_max_len_in_scan": over_len,
        "counts": {k: v for k, v in sorted(c.items()) if v},
        "dropped_checks": dict(sorted(dropped.items())),
        "assistant_turns_per_row_all_valid": dict(sorted(turn_hist.items())),
        "rows_with_system_valid": sys_rows,
        "assistant_turns_per_row_kept": dict(sorted(collections.Counter(
            sum(1 for x in r["messages"] if x["role"] == "assistant") for r in kept).items())),
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("rows_by") and k != "trained_tokens_by_config"},
                     indent=1))


if __name__ == "__main__":
    main()
