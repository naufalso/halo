"""Report of the generative full MMLU-Pro eval (PARTS=mmlu_full), thinking on and off, CPU only.

Runs come from the list files configs/eval/mmlu_full_*.txt (RUN_NAME KIND CKPT PARTS SEEDS
THINKING). A run name is mmlu_full_<model>_<on|off>; runs without predictions yet are listed as
missing. Each finished run is re-scored with scripts/stage5_lenient_rescore.py's rescore_part and
reasoning=True (the --reasoning level: replies the strict scorer could not parse are tried with the
reply fallback, then on the separate reasoning text), so the output format does not hide answers.
The per-run rescore JSON is cached in <out>/rescore/<run>[+retry].json (delete it to redo).
Retry runs (mmlu_full_<model>_<mode>_retry, e.g. configs/eval/mmlu_full_retry.txt) re-run items that
hit the client timeout or were not reached; a retry row replaces the main row only where the main
row is missing or an API error, and the merged rows go to <out>/merged/. A run is reported only when
the merged rows cover all 12,032 items.

Statistics, all over items (seed 42 only, one reply per item):
  accuracy with 1 SE = sqrt(p(1-p)/n);
  difference vs Gemma base in the same mode, paired over items, SE = sd(d)/sqrt(n);
  thinking-on minus thinking-off gap per model, paired over items, same SE;
  truncated = finish_reason "length"; parse fail = strict parse failures; still failed after the
  lenient levels = parse_fail_lenient_reasoning.
Per-category accuracy (lenient) for the full set, and the 500-subset accuracy for comparison with
the earlier evals.

Usage (CPU node, .venv, PYTHONPATH=src):
  python scripts/mmlu_full_report.py [--out-dir outputs/coordinator/mmlu_full]
Adding a model (e.g. the chosen RL checkpoint): scripts/slurm/mmlu_full_add.sh NAME CKPT, then rerun this.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")
EVAL_ROOT = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
LABELS = {"base": "Gemma base", "mt_v2": "MT-v2", "s1": "SFT Stage 1", "v5": "MT-v2 + SFT-v5 (v5)",
          "rista": "RISTA-PoC (MT-v1 + SFT-v2)"}
ORDER = ["base", "mt_v2", "s1", "rista", "v5"]
PART = "mmlu_full"


def parse_lists(paths: list[Path]) -> tuple[dict[tuple[str, str], str], dict[tuple[str, str], str]]:
    """(model, mode) -> run name, from list lines named mmlu_full_<model>_<on|off>; and the same for
    retry runs, named mmlu_full_<model>_<on|off>_retry."""
    runs: dict[tuple[str, str], str] = {}
    retries: dict[tuple[str, str], str] = {}
    for p in paths:
        for ln in p.read_text().splitlines():
            f = ln.split()
            if not f or f[0].startswith("#"):
                continue
            name, mode = f[0], f[5]
            stem = name.removeprefix("mmlu_full_")
            target = retries if stem.endswith("_retry") else runs
            stem = stem.removesuffix("_retry")
            model = stem.rsplit("_", 1)[0] if stem.endswith(("_on", "_off")) else stem
            if (model, mode) in target and target[(model, mode)] != name:
                raise SystemExit(f"two runs for {model} {mode}: {target[(model, mode)]}, {name}")
            target[(model, mode)] = name
    return runs, retries


def merged_rows(main: Path, retry: Path | None) -> tuple[list[dict], int]:
    """Rows of the main run (finished file, else .partial); a retry row replaces a main row only where the
    main row is missing or an API error. Returns the rows and the number replaced."""
    if not main.exists():
        main = main.with_name(main.name + ".partial")
    rows = {}
    if main.exists():
        for x in main.open(encoding="utf-8"):
            if x.strip():
                d = json.loads(x)
                rows[str(d["id"])] = d
    n = 0
    if retry is not None and retry.exists():
        for x in retry.open(encoding="utf-8"):
            if x.strip():
                d = json.loads(x)
                k = str(d["id"])
                if k not in rows or rows[k].get("api_error"):
                    rows[k] = d
                    n += 1
    return list(rows.values()), n


def acc_se(v: dict[str, float]) -> tuple[float, float, int]:
    n = len(v)
    p = sum(v.values()) / n
    return p, math.sqrt(p * (1 - p) / n), n


def paired(a: dict[str, float], b: dict[str, float]) -> tuple[float, float, int]:
    """Mean and SE of b - a over the shared items."""
    keys = sorted(set(a) & set(b))
    d = [b[k] - a[k] for k in keys]
    if len(d) < 2:
        return float("nan"), float("nan"), len(d)
    return sum(d) / len(d), statistics.stdev(d) / math.sqrt(len(d)), len(d)


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=MAIN_REPO / "outputs/coordinator/mmlu_full")
    ap.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    ap.add_argument("--lists", nargs="*", type=Path, default=sorted((REPO / "configs/eval").glob("mmlu_full_*.txt")))
    a = ap.parse_args()

    import yaml

    spec = importlib.util.spec_from_file_location("lenient", REPO / "scripts/stage5_lenient_rescore.py")
    LR = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(LR)
    keys = LR.reply_keys(yaml.safe_load((REPO / "configs/tasks.yaml").read_text()), benchmarks=True)
    cat = LR.CatalogBundle.load_default(str(MAIN_REPO / "data/raw/catalogs"))

    items_file = Path(json.loads((REPO / "configs/eval/mmlu_pro_full.manifest.json").read_text())["path"])
    meta = {}
    for ln in items_file.open(encoding="utf-8"):
        d = json.loads(ln)
        meta[d["id"]] = (d["meta"]["extra"]["category"], not d["id"].startswith("mmlu_pro_q"))

    runs, retries = parse_lists(a.lists)
    (a.out_dir / "rescore").mkdir(parents=True, exist_ok=True)
    (a.out_dir / "merged").mkdir(parents=True, exist_ok=True)
    res: dict[tuple[str, str], dict] = {}
    missing = []
    for (model, mode), name in sorted(runs.items()):
        pred = a.eval_root / name / PART / "predictions_seed42.jsonl"
        rname = retries.get((model, mode))
        rpred = a.eval_root / rname / PART / "predictions_seed42.jsonl" if rname else None
        tag = name + ("+retry" if rpred is not None and rpred.exists() else "")
        cache = a.out_dir / "rescore" / f"{tag}.json"
        if cache.exists():
            res[(model, mode)] = json.loads(cache.read_text())
            continue
        rows, n_retry = merged_rows(pred, rpred)
        if len(rows) != len(meta):
            missing.append(f"{name} ({len(rows)} of {len(meta)} items)")
            continue
        merged = a.out_dir / "merged" / f"{tag}.jsonl"
        merged.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
        items = LR.item_map(a.eval_root / name / "inputs")
        r = LR.rescore_part(merged, items, cat, keys, reasoning=True)["mmlu_pro"]
        r["truncated"] = sum(x.get("finish_reason") == "length" for x in rows)
        r["api_errors"] = sum(bool(x.get("api_error")) for x in rows)
        r["retried"] = n_retry
        r["completion_tokens_mean"] = sum((x.get("usage") or {}).get("completion_tokens") or 0
                                          for x in rows) / len(rows)
        cache.write_text(json.dumps(r))
        res[(model, mode)] = r

    models = [m for m in ORDER if any((m, md) in res for md in ("on", "off"))]
    models += sorted({m for m, _ in res} - set(models))
    L = ["# MMLU-Pro full test split, generative eval, thinking on and off", "",
         "Every item of the MMLU-Pro test split at the pinned revision (12,032; "
         "scripts/build_mmlu_pro_full.py, the frozen 500 subset is inside it verbatim), the eval's "
         "prompt, serving and scorer (stage5_eval_checkpoint.sbatch PARTS=mmlu_full), recommended "
         "sampling, max 16,384 tokens, seed 42. Strict = the eval scorer. Lenient = "
         "stage5_lenient_rescore.py --reasoning (reply fallback, then the reasoning text). "
         "± is 1 SE over items; differences are paired over items. Thinking-on items that hit the 600 s "
         "client timeout, or that a run did not reach in its time limit, were run again with a 7,200 s "
         "timeout (configs/eval/mmlu_full_retry.txt) and those rows replace the failed ones.", ""]
    if missing:
        L += [f"Missing (not finished): {', '.join(missing)}.", ""]
    L += ["| Model | Mode | Items | Strict % | Lenient % | Strict diff vs base | Lenient diff vs base | "
          "Parse fail (strict) | Still failed (lenient) | Truncated | API errors left (retried) | Mean tokens | "
          "500 subset lenient % |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for mode in ("on", "off"):
            r = res.get((m, mode))
            if r is None:
                continue
            s, ls_ = r["item_strict"], r["item_lenient_reasoning"]
            ps, ses, n = acc_se(s)
            pl, sel, _ = acc_se(ls_)
            b = res.get(("base", mode))
            if b is None or m == "base":
                ds = dl = ""
            else:
                d1, e1, _ = paired(b["item_strict"], s)
                d2, e2, _ = paired(b["item_lenient_reasoning"], ls_)
                ds, dl = f"{100 * d1:+.2f} ± {100 * e1:.2f}", f"{100 * d2:+.2f} ± {100 * e2:.2f}"
            sub = {k: v for k, v in ls_.items() if meta.get(k, ("", False))[1]}
            psub = f"{pct(sum(sub.values()) / len(sub))} ({len(sub)})" if sub else "n/a"
            L.append(f"| {LABELS.get(m, m)} | {mode} | {n} | {pct(ps)} ± {pct(ses)} | {pct(pl)} ± {pct(sel)} | "
                     f"{ds} | {dl} | {round(r['parse_fail'] * r['rows'])} | "
                     f"{round(r['parse_fail_lenient_reasoning'] * r['rows'])} | {r['truncated']} | "
                     f"{r['api_errors']} ({r.get('retried', 0)}) | "
                     f"{r['completion_tokens_mean']:.0f} | {psub} |")
    L += ["", "Thinking on minus thinking off, per model (paired over items, points ± 1 SE):", "",
          "| Model | Strict gap | Lenient gap | Items |", "|---|---|---|---|"]
    for m in models:
        on, off = res.get((m, "on")), res.get((m, "off"))
        if on is None or off is None:
            continue
        d1, e1, n = paired(off["item_strict"], on["item_strict"])
        d2, e2, _ = paired(off["item_lenient_reasoning"], on["item_lenient_reasoning"])
        L.append(f"| {LABELS.get(m, m)} | {100 * d1:+.2f} ± {100 * e1:.2f} | {100 * d2:+.2f} ± {100 * e2:.2f} | {n} |")
    cols = [(m, mode) for m in models for mode in ("on", "off") if (m, mode) in res]
    if cols:
        L += ["", "Per-category lenient accuracy, full set (%):", "",
              "| Category | n | " + " | ".join(f"{LABELS.get(m, m)} {mode}" for m, mode in cols) + " |",
              "|---|---|" + "---|" * len(cols)]
        by_cat: dict[str, list[str]] = defaultdict(list)
        for k, (c, _) in meta.items():
            by_cat[c].append(k)
        for c in sorted(by_cat):
            cells = []
            for col in cols:
                v = [res[col]["item_lenient_reasoning"][k] for k in by_cat[c] if k in res[col]["item_lenient_reasoning"]]
                cells.append(f"{100 * sum(v) / len(v):.1f}" if v else "n/a")
            L.append(f"| {c} | {len(by_cat[c])} | " + " | ".join(cells) + " |")
    L += ["", "Runs: " + ", ".join(f"{runs[k]} ({a.eval_root / runs[k]})" for k in sorted(res)) + "."]
    md = "\n".join(L) + "\n"
    (a.out_dir / "mmlu_full.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
