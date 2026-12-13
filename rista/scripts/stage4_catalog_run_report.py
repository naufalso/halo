"""Report on a t14 mitigation-catalog run against the original-prompt runs (measurement only).

For the items of the catalog run: pass rates per reply and per item with the block and without
it (the original-prompt runs on the same items), the catalog-name check (flags files) on passing
replies, and the hits of each block-reference pattern of the SFT config on passing replies of
both prompts (the original-prompt hits estimate how often a pattern fires without any block).
Writes <out>/report.md and <out>/samples.md (kept and dropped passing replies to read, with the
matched text in context).

Usage: python scripts/stage4_catalog_run_report.py --config configs/stage4_sft_v2.yaml \
    --run t14cat_pilot --base-runs r1 r2 r3 --out <dir> [--samples 30]
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4
from cybercti.provenance import git_info


def load(spec: dict, ids: set[str] | None) -> dict[str, dict[int, dict]]:
    _, rows, _ = s4.load_run(Path(spec["dir"]))
    return {i: v for i, v in rows.items() if ids is None or i in ids}


def snippet(text: str, pat: str, width: int = 160) -> str:
    m = re.search(pat, text, flags=re.IGNORECASE)
    if not m:
        return ""
    a, b = max(0, m.start() - width), min(len(text), m.end() + width)
    return text[a:b].replace("\n", " ")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--base-runs", nargs="+", required=True)
    ap.add_argument("--flags", type=Path, default=None, help="flags file of the catalog run (optional)")
    ap.add_argument("--base-flags", nargs="*", default=[], help="flags files of the base runs (optional)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    specs = {r["name"]: r for r in s4.run_specs(cfg)}
    pats = list(cfg["block_reference_patterns"])
    var = load(specs[args.run], None)
    ids = set(var)
    base: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for name in args.base_runs:
        for i, v in load(specs[name], ids).items():
            for s, r in v.items():
                base[i][(name, s)] = r
    both = sorted(i for i in ids if base.get(i))

    wrong_v = s4.load_catalog_flags(args.flags)[0] if args.flags else set()
    wrong_b: set[tuple[str, int]] = set()
    for f in args.base_flags:
        wrong_b |= s4.load_catalog_flags(f)[0]

    def rates(groups: list[list[dict]]) -> dict:
        n = sum(len(g) for g in groups)
        p = sum(1 for g in groups for r in g if s4.passes(r, cfg))
        sc = [[float(r.get("score") or 0.0) for r in g] for g in groups if g]
        return {"items": len(groups), "replies": n, "passing": p, "reply_rate": round(p / max(1, n), 4),
                "items_any_pass": sum(1 for g in groups if any(s4.passes(r, cfg) for r in g)),
                "mean_score_reply": round(sum(map(sum, sc)) / max(1, n), 4),
                "mean_score_item": round(sum(sum(s) / len(s) for s in sc) / max(1, len(sc)), 4),
                "mean_best_score_item": round(sum(max(s) for s in sc) / max(1, len(sc)), 4)}

    L = [f"# t14 catalog run `{args.run}` against original-prompt runs {args.base_runs}", "",
         f"git {git_info()[0][:7]}; config {args.config}; pass rule as decision 1 (precision 1.0, recall >= 0.5). "
         "Score = the t14 scorer's partial credit (soft F1). Like for like: original replies with "
         "sample_idx 0 to 3 only (r1 items have 8).", ""]
    with_b = rates([list(var[i].values()) for i in both])
    without_b = rates([list(base[i].values()) for i in both])
    without4 = rates([[r for (_, s), r in base[i].items() if s < 4] for i in both])
    L += ["## Pass rates and scores on the same items", "",
          "| prompt | items | replies | passing | pass per reply | items with a pass | mean score per reply | "
          "mean of item mean score | mean of item best score |", "|---|---|---|---|---|---|---|---|---|"]
    for label, x in (("with the block", with_b), ("original, all replies", without_b),
                     ("original, 4 replies per item", without4)):
        L.append(f"| {label} | {x['items']} | {x['replies']} | {x['passing']} | {x['reply_rate']} | "
                 f"{x['items_any_pass']} | {x['mean_score_reply']} | {x['mean_score_item']} | "
                 f"{x['mean_best_score_item']} |")
    L.append("")
    if len(both) < len(ids):
        L.append(f"{len(ids) - len(both)} items of the catalog run have no original-prompt reply yet (left out above).")
        L.append("")

    # Pattern hits on passing replies.
    pv = [(i, s, r) for i in sorted(var) for s, r in sorted(var[i].items()) if s4.passes(r, cfg)]
    pb = [(i, k, r) for i in both for k, r in sorted(base[i].items()) if s4.passes(r, cfg)]
    text = lambda r: (r.get("reasoning") or "") + "\n" + (r.get("completion") or "")
    hv = {p: sum(1 for *_, r in pv if re.search(p, text(r), flags=re.IGNORECASE)) for p in pats}
    hb = {p: sum(1 for *_, r in pb if re.search(p, text(r), flags=re.IGNORECASE)) for p in pats}
    drop_v = [(i, s, r) for i, s, r in pv if s4.block_references(text(r), pats)]
    drop_b = [(i, k, r) for i, k, r in pb if s4.block_references(text(r), pats)]
    L += ["## Block-reference patterns on passing replies", "",
          f"Passing replies: {len(pv)} with the block, {len(pb)} original. Any pattern: {len(drop_v)} "
          f"({100 * len(drop_v) / max(1, len(pv)):.1f}%) with the block, {len(drop_b)} "
          f"({100 * len(drop_b) / max(1, len(pb)):.1f}%) original.", "",
          "| pattern | with the block | original |", "|---|---|---|"]
    L += [f"| `{p}` | {hv[p]} | {hb[p]} |" for p in pats]
    L.append("")

    # Catalog-name check and what survives.
    if args.flags:
        flagged_v = [(i, s) for i, s, _ in pv if (i, s) in wrong_v]
        kept = [(i, s, r) for i, s, r in pv if (i, s) not in wrong_v and not s4.block_references(text(r), pats)]
        L += ["## Catalog-name check (passing replies)", "",
              f"With the block: {len(flagged_v)} of {len(pv)} flagged "
              f"({100 * len(flagged_v) / max(1, len(pv)):.1f}%). Kept after both filters: {len(kept)} replies on "
              f"{len({i for i, _, _ in kept})} items.", ""]
        if args.base_flags:
            fb = sum(1 for i, k, _ in pb if (i, k[1]) in wrong_b)
            L.append(f"Original prompt: {fb} of {len(pb)} flagged ({100 * fb / max(1, len(pb)):.1f}%).")
            L.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))

    # Samples to read: dropped (with the matched text) and kept.
    S = [f"# Samples from `{args.run}`", ""]
    order = lambda x: s4.h(args.seed, "sample", x[0], x[1])
    S += ["## Dropped by a block-reference pattern", ""]
    for i, s, r in sorted(drop_v, key=order)[: args.samples]:
        hits = s4.block_references(text(r), pats)
        S += [f"### {i} #{s}", f"patterns: {hits}", "", "> " + snippet(text(r), hits[0]), ""]
    S += ["## Dropped in original-prompt replies (false-positive check)", ""]
    for i, k, r in sorted(drop_b, key=lambda x: s4.h(args.seed, "sample", x[0], *x[1]))[: args.samples]:
        hits = s4.block_references(text(r), pats)
        S += [f"### {i} {k}", f"patterns: {hits}", "", "> " + snippet(text(r), hits[0]), ""]
    S += ["## Kept (passing, no pattern)", ""]
    keep_v = [(i, s, r) for i, s, r in pv if not s4.block_references(text(r), pats)]
    for i, s, r in sorted(keep_v, key=order)[: args.samples]:
        S += [f"### {i} #{s} flagged={(i, s) in wrong_v}", "", "Reasoning:", "", "```", (r.get("reasoning") or "")[:3000], "```",
              "", "Reply: `" + (r.get("completion") or "").strip()[:300] + "`", ""]
    (args.out / "samples.md").write_text("\n".join(S) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
