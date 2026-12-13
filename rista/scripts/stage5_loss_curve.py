"""Extract the per-step training log of a Halo SFT run into a TSV (step, epoch, loss, grad_norm,
learning_rate, entropy, mean_token_accuracy, trained tokens seen). Stdlib only.

Usage: python scripts/stage5_loss_curve.py <train.log> <out.tsv>
"""

from __future__ import annotations

import ast
import re
import sys

COLS = ("epoch", "loss", "grad_norm", "learning_rate", "entropy", "mean_token_accuracy",
        "num_unmasked_output_tokens_seen")


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src, encoding="utf-8", errors="replace").read()
    rows = []
    for m in re.finditer(r"\{'loss': [^{}]*\}", text):
        try:
            d = ast.literal_eval(m.group(0))
        except (ValueError, SyntaxError):
            continue
        if "grad_norm" in d:
            rows.append(d)
    with open(dst, "w", encoding="utf-8") as out:
        out.write("step\t" + "\t".join(COLS) + "\n")
        for i, d in enumerate(rows, 1):
            out.write(f"{i}\t" + "\t".join(str(d.get(c, "")) for c in COLS) + "\n")
    if rows:
        f = lambda k, sl: sum(float(d["loss"]) for d in rows[sl]) / len(rows[sl])
        print(f"{len(rows)} logged steps; mean loss first 10 {f('loss', slice(0, 10)):.4f}, "
              f"last 10 {f('loss', slice(-10, None)):.4f}, final {rows[-1]['loss']}")
    else:
        print("no logged steps found")


if __name__ == "__main__":
    main()
