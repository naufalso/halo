"""Table of the standard-prompt MATH-500 runs next to the JSON-prompt runs, CPU only.

Reads <dir>/<model>_<off|on>.json written by scripts/math500_std_score.py. The JSON-prompt column is the lenient
(reply + reasoning) MATH-500 score of the existing 3-seed final runs (item scores averaged over the seeds, see
scripts/slurm/math500_std_finish.sh for the files); the standard-prompt runs have one seed (42). The paired
difference is per item, standard prompt score (0 or 1) minus the JSON-prompt mean score, SE = sd(d)/sqrt(n).
The JSON-prompt score falls back to the reasoning text and the standard strict score reads the reply only, so the
last column repeats the difference with the standard side also reading the reasoning text (like for like).
Usage: python scripts/math500_std_report.py --dir outputs/coordinator/math500_std
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = [("base", "Gemma base"), ("mt_v2", "MT-v2"), ("s1", "SFT Stage 1"), ("v5", "v5 (MT-v2 + SFT-v5)"),
          ("poc", "RISTA-PoC (MT-v1 + SFT-v2)"), ("rista", "RISTA (RL v5 GRPO step 200)")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, default=REPO / "outputs/coordinator/math500_std")
    args = ap.parse_args()
    md = ["| Model | Mode | Standard prompt % | JSON prompt, lenient incl. reasoning % (3-seed) | Standard minus JSON, points | "
          "Mean reply tokens | Median | Extraction failures | Truncated | Standard % incl. reasoning text | "
          "Standard incl. reasoning minus JSON (like for like), points |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, label in MODELS:
        for m in ("off", "on"):
            f = args.dir / f"{k}_{m}.json"
            if not f.exists():
                md.append(f"| {label} | {m} | pending | | | | | | | | |")
                continue
            r = json.loads(f.read_text())
            j = r["json_prompt"]
            md.append(f"| {label} | {m} | {r['strict']*100:.1f} ± {r['strict_se']*100:.1f} | {j['acc']*100:.1f} | "
                      f"{j['diff']*100:+.1f} ± {j['diff_se']*100:.1f} | {r['tokens_mean']:.0f} | {r['tokens_median']:.0f} | "
                      f"{r['extraction_failures']} | {r['truncated']} | {r['with_reasoning']*100:.1f} | "
                      f"{j['diff_with_reasoning']*100:+.1f} ± {j['diff_with_reasoning_se']*100:.1f} |")
    (args.dir / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
