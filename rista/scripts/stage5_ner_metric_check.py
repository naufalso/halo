"""NER metric check: our APTNER, AnnoCTR and AZERG columns against MINERVA's stated metrics.

MINERVA (Section 5.2; review notes S4 outputs/stage4/analysis/minerva_review.md, section 7.1)
states APTNER micro-F1 and, for AnnoCTR and AZERG, averages over subtasks, with test sizes
1,505, 1,230 and 1,333; its repo has no scoring code for these sets. This script records our
item units and sizes, and recomputes from saved replies (seed 42, cap-300 selection items):
  * APTNER micro F1 under our rule (per-item sets of lowercased text and type, pooled) and two
    stricter variants (case-sensitive; mentions counted with multiplicity);
  * AnnoCTR micro F1 per annotation layer of the source (ne, nc, te, ce, ci tag fields) and
    their unweighted mean, as a stand-in for a subtask average (not MINERVA's definition,
    which the paper does not give).
Writes ner_metric_check.json; the prose verdict lives in ner_metric_check.md.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
RAW = Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/benchmarks")
BENCH = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks")
EVAL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
COMPARE = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare")
LAYERS = ("ne_tags", "nc_tags", "te_tags", "ce_tags", "ci_tags")
_WS = re.compile(r"\s+")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def norm(text: str, lower: bool = True) -> str:
    t = _WS.sub(" ", str(text).strip())
    return t.lower() if lower else t


def pred_entities(row: dict[str, Any]) -> list[dict[str, str]] | None:
    sys.path.insert(0, str(REPO / "src"))
    from cybercti.scoring.parsing import parse_json_reply

    if row.get("parse_failed"):
        return None
    payload, _err = parse_json_reply(row.get("completion") or "")
    ents = (payload or {}).get("entities")
    return [e for e in ents if isinstance(e, dict) and "text" in e and "type" in e] if isinstance(ents, list) else None


def f1(tp: float, p: float, g: float) -> float | None:
    return 2 * tp / (p + g) if p + g else None


def layer_types() -> dict[str, set[str]]:
    rows = read_jsonl(RAW / "annoctr_test.json")
    out: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        for layer in LAYERS:
            for t in r.get(layer, []):
                if "-" in str(t):
                    out[layer].add(str(t).split("-", 1)[1].upper())
    return dict(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", type=Path, default=COMPARE / "models.json")
    ap.add_argument("--out", type=Path, default=COMPARE / "ner_metric_check.json")
    a = ap.parse_args(argv)
    gold = {b: {it["id"]: json.loads(it["answer"])["entities"] for it in read_jsonl(BENCH / f"{b}.jsonl")}
            for b in ("aptner_ner", "annoctr_ner", "azerg_ner")}
    lt = layer_types()
    overlap_types = {t: [k for k, v in lt.items() if t in v] for v in lt.values() for t in v}
    res: dict[str, Any] = {"units": {b: {"items": len(g), "gold_entities": sum(len(x) for x in g.values()),
                                         "items_without_entities": sum(1 for x in g.values() if not x)}
                                     for b, g in gold.items()},
                           "annoctr_layer_types": {k: sorted(v) for k, v in lt.items()},
                           "annoctr_types_in_several_layers": {t: ls for t, ls in overlap_types.items() if len(ls) > 1},
                           "rows": {}}
    for c in json.loads(a.models.read_text()):
        run = EVAL / c["ext"]
        f = run / "t1/predictions_seed42.jsonl"
        if not (run / "job.json").exists() or not f.exists():
            continue
        rows = [r for r in read_jsonl(f) if r["task"] in ("aptner_ner", "annoctr_ner")]
        apt = {"ours": [0.0, 0, 0], "case": [0.0, 0, 0], "multi": [0.0, 0, 0]}
        lay = {k: [0.0, 0, 0] for k in lt}
        unparsed = Counter()
        for r in rows:
            g = gold[r["task"]][r["id"]]
            p = pred_entities(r)
            if p is None:
                unparsed[r["task"]] += 1
                p = []
            if r["task"] == "aptner_ner":
                for key, lower, multi in (("ours", True, False), ("case", False, False), ("multi", True, True)):
                    def bag(es, lower=lower, multi=multi):
                        items = [(norm(e["text"], lower), str(e["type"]).strip().upper()) for e in es]
                        return Counter(items) if multi else Counter(set(items))
                    pb, gb = bag(p), bag(g)
                    apt[key][0] += sum((pb & gb).values())
                    apt[key][1] += sum(pb.values())
                    apt[key][2] += sum(gb.values())
            else:
                for layer, types in lt.items():
                    ps = {(norm(e["text"]), str(e["type"]).strip().upper()) for e in p
                          if str(e["type"]).strip().upper() in types}
                    gs = {(norm(e["text"]), str(e["type"]).strip().upper()) for e in g
                          if str(e["type"]).strip().upper() in types}
                    lay[layer][0] += len(ps & gs)
                    lay[layer][1] += len(ps)
                    lay[layer][2] += len(gs)
        layer_f1 = {k: f1(*v) for k, v in lay.items()}
        vals = [v for v in layer_f1.values() if v is not None]
        res["rows"][c["dev"]] = {
            "name": c["name"],
            "aptner_micro_f1": {k: f1(*v) for k, v in apt.items()},
            "annoctr_layer_f1": layer_f1,
            "annoctr_layer_gold": {k: v[2] for k, v in lay.items()},
            "annoctr_layer_mean": sum(vals) / len(vals) if vals else None,
            "unparsed": dict(unparsed),
        }
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("units", "annoctr_layer_types", "annoctr_types_in_several_layers")}, indent=1))
    for k, v in res["rows"].items():
        ap_ = {x: round(100 * y, 1) for x, y in v["aptner_micro_f1"].items() if y is not None}
        la = {x[:2]: round(100 * y, 1) for x, y in v["annoctr_layer_f1"].items() if y is not None}
        print(k, "APTNER", ap_, "AnnoCTR layers", la, "mean",
              round(100 * v["annoctr_layer_mean"], 1) if v["annoctr_layer_mean"] else None, v["unparsed"])


if __name__ == "__main__":
    main()
