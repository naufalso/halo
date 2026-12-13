"""Token-capped variant of an assembled SFT file: general rows at most a share of trained tokens.

The assembler caps general rows by row count. General math replies are long (median about
9,500 tokens), so the frozen v1 has general rows at 62% of trained tokens. This script keeps
every CTI row, all general chat and stem rows, then general math rows in seeded hash order
while general trained tokens stay at or below --share of all trained tokens. If chat and stem
alone exceed the cap, chat rows are cut in hash order too (checked stem rows are kept).
Trained tokens are the assistant turn's content plus reasoning, Gemma tokenizer, no template.
Needs transformers (run with the vLLM venv).

Usage: python scripts/stage4_token_cap.py --sft outputs/stage4/sft_final/v1/sft_train.jsonl \
    --share 0.25 --out outputs/stage4/sft_final/v1-tok25
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.provenance import git_info, sha256_file

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sft", type=Path, required=True)
    ap.add_argument("--share", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)

    def ntok(text: str | None) -> int:
        return len(tok(text or "", add_special_tokens=False).input_ids)

    # File iteration splits on newlines only; str.splitlines() would also split on U+2028 and
    # similar characters, which JSON written with ensure_ascii=False keeps raw inside strings.
    with open(args.sft, encoding="utf-8") as fh:
        rows = [json.loads(ln) for ln in fh if ln.strip()]
    trained = []
    for r in rows:
        a = r["messages"][-1]
        trained.append(ntok(a["content"]) + ntok(a["reasoning"]))

    def key(i: int) -> str:
        r = rows[i]
        return hashlib.sha256(
            f"{args.seed}:tokcap:{r['id']}:{r['sample_idx']}".encode()
        ).hexdigest()

    cti = [i for i, r in enumerate(rows) if not r["task"].startswith("general")]
    stem = [i for i, r in enumerate(rows) if r["task"] == "general_stem"]
    chat = sorted(
        (i for i, r in enumerate(rows) if r["task"] == "general_chat"), key=key
    )
    math_ = sorted(
        (i for i, r in enumerate(rows) if r["task"] == "general_math"), key=key
    )
    cti_tok = sum(trained[i] for i in cti)
    # general <= share * (cti + general)  <=>  general <= share / (1 - share) * cti
    budget = args.share / (1 - args.share) * cti_tok
    keep, used = set(cti), 0
    for group in (stem, chat, math_):
        for i in group:
            if used + trained[i] <= budget:
                keep.add(i)
                used += trained[i]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "sft_train.jsonl"
    by_task_rows, by_task_tok = collections.Counter(), collections.Counter()
    by_src_rows: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    by_src_tok: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with open(out, "w", encoding="utf-8") as fh:
        for i, r in enumerate(rows):  # original order
            if i in keep:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                by_task_rows[r["task"]] += 1
                by_task_tok[r["task"]] += trained[i]
                by_src_rows[r["task"]][str(r.get("source"))] += 1
                by_src_tok[r["task"]][str(r.get("source"))] += trained[i]
    total = cti_tok + used
    commit, dirty = git_info()
    report = {
        "input": {
            "path": str(args.sft),
            "sha256": sha256_file(args.sft),
            "rows": len(rows),
        },
        "output": {"path": str(out), "sha256": sha256_file(out), "rows": len(keep)},
        "share": args.share,
        "seed": args.seed,
        "tokenizer": f"{MODEL}@{REVISION}",
        "trained_tokens": {
            "cti": cti_tok,
            "general": used,
            "total": total,
            "general_share": round(used / total, 4),
        },
        "rows_by_task": dict(sorted(by_task_rows.items())),
        "trained_tokens_by_task": dict(sorted(by_task_tok.items())),
        "rows_by_task_source": {t: dict(sorted(c.items())) for t, c in sorted(by_src_rows.items())},
        "trained_tokens_by_task_source": {t: dict(sorted(c.items())) for t, c in sorted(by_src_tok.items())},
        "git_commit": commit,
        "git_dirty": dirty,
    }
    (args.out / "token_cap_report.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in ("output", "trained_tokens")}))
    print({t: n for t, n in by_task_rows.items() if t.startswith("general")})


if __name__ == "__main__":
    main()
