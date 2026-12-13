"""Stage 5 comparison: compare a saved full checkpoint with the base model, tensor by tensor.

A short run (the 5-step smoke) changes each tensor by a small relative amount; a save that puts
tensors or experts in the wrong place shows a relative difference near 1 or above. For every tensor
the script prints nothing unless asked; it reports the largest relative Frobenius differences, every
tensor over --flag, and for 3D expert tensors the largest per-expert relative difference (and, when an
expert is flagged, the base expert it is closest to). Missing or extra names and shape mismatches
are errors. Runs in .venv-vllm (torch, safetensors) on a compute node; reads both models fully.

Usage: python scripts/stage5_ckpt_diff.py --base <snapshot dir> --ckpt <checkpoint dir> [--out <json>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def index(d: Path) -> dict[str, str]:
    return json.load(open(d / "model.safetensors.index.json"))["weight_map"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--flag", type=float, default=0.05, help="relative difference to flag")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(4)
    bi, ci = index(args.base), index(args.ckpt)
    missing, extra = sorted(set(bi) - set(ci)), sorted(set(ci) - set(bi))
    rows, flagged, errors = [], [], []
    by_file: dict[str, list[str]] = {}
    for name in sorted(set(bi) & set(ci)):
        by_file.setdefault(ci[name], []).append(name)
    handles: dict[str, object] = {}

    def base_tensor(name: str) -> torch.Tensor:
        f = bi[name]
        if f not in handles:
            handles[f] = safe_open(args.base / f, framework="pt")
        return handles[f].get_tensor(name)

    for cf, names in sorted(by_file.items()):
        with safe_open(args.ckpt / cf, framework="pt") as h:
            for name in names:
                c = h.get_tensor(name).float()
                b = base_tensor(name).float()
                if c.shape != b.shape:
                    errors.append(f"{name}: shape {tuple(c.shape)} vs base {tuple(b.shape)}")
                    continue
                rel = ((c - b).norm() / b.norm().clamp_min(1e-12)).item()
                row = {"name": name, "dtype_ckpt": str(h.get_slice(name).get_dtype()), "rel": rel,
                       "identical": bool(torch.equal(c, b))}
                if c.dim() == 3 and "experts" in name:
                    per = ((c - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-12))
                    row["expert_rel_max"] = per.max().item()
                    bad = (per > args.flag).nonzero().flatten().tolist()
                    if bad:
                        bf = b.flatten(1)
                        near = {}
                        for e in bad[:8]:
                            d = (bf - c[e].flatten()).norm(dim=1) / bf.norm(dim=1).clamp_min(1e-12)
                            near[e] = (int(d.argmin()), round(d.min().item(), 4))
                        row["flagged_experts"] = {"count": len(bad), "closest_base_expert": near}
                if rel > args.flag or row.get("flagged_experts"):
                    flagged.append(row)
                rows.append(row)
                del c, b
    rows.sort(key=lambda r: -r["rel"])
    n_ident = sum(r["identical"] for r in rows)
    print(f"tensors compared {len(rows)}, missing in ckpt {len(missing)}, extra in ckpt {len(extra)}, "
          f"shape errors {len(errors)}, bit-identical to base {n_ident}, flagged (> {args.flag}) {len(flagged)}")
    print("largest relative differences:")
    for r in rows[:12]:
        print(f"  {r['rel']:.3e}  expert_max={r.get('expert_rel_max', float('nan')):.3e}  {r['dtype_ckpt']}  {r['name']}")
    ex = [r for r in rows if "expert_rel_max" in r]
    if ex:
        print(f"expert tensors {len(ex)}: max per-expert relative difference {max(r['expert_rel_max'] for r in ex):.3e}, "
              f"median tensor relative difference {sorted(r['rel'] for r in ex)[len(ex) // 2]:.3e}")
    for e in errors + [f"missing {m}" for m in missing[:5]] + [f"extra {m}" for m in extra[:5]]:
        print("ERROR", e)
    for r in flagged[:10]:
        print("FLAG", json.dumps(r))
    verdict = "PASS" if not (missing or extra or errors or flagged) else "FAIL"
    print(f"CKPT DIFF {verdict}")
    if args.out:
        json.dump({"base": str(args.base), "ckpt": str(args.ckpt), "flag": args.flag, "verdict": verdict,
                   "missing": missing, "extra": extra, "errors": errors, "flagged": flagged,
                   "identical": n_ident, "rows": rows}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
