"""Split mitigation-task errors (AthenaBench RMS, Stage 3 t14) into classes, from saved replies.

Per item: gold IDs G, predicted IDs P (from the scorer's details), reply text = reasoning +
answer. Classes, counted per gold ID missed and per wrong predicted ID:

  a_wrong_id   the reply names a mitigation (catalog name) next to an ID, the name belongs to
               a gold ID, but the written ID is a different one (right idea, wrong label)
  a_named_only a missed gold mitigation is named by its catalog name somewhere in the reply
               but its ID is not in the answer (named, then dropped)
  b_wrong      a predicted ID that is not gold and not explained by a_wrong_id
  c_missed     a gold ID that is neither predicted nor named (recall loss)
  d_format     the reply did not parse, was truncated, or lists IDs absent from the catalog

Also reported: how often G equals the catalog's mitigation list for the item's technique, and
how often P lies inside that list (the model picked mitigations of the right technique).
Name matching is whole-word, case-insensitive; one-word names (for example "Audit") can match
ordinary words, so a_named_only is an upper bound.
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
CATALOG_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs")
PAIR_RES = (
    re.compile(r"\b(M\d{4})\b\s*[:(\-–—]\s*\**([A-Z][A-Za-z0-9 ,/&'\-]{2,80}?)\**\s*[)\n,;.]"),
    re.compile(r"\**([A-Z][A-Za-z0-9 ,/&'\-]{2,80}?)\**\s*\(\s*(M\d{4})\s*\)"),
)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def classify(row: dict[str, Any], item: dict[str, Any], attack: Any,
             name_to_id: dict[str, str]) -> dict[str, Any]:
    gold = set(json.loads(item["answer"])["mitigations"])
    det = row.get("details") or {}
    text = f"{row.get('reasoning') or ''}\n{row.get('completion') or ''}"
    out: dict[str, Any] = {"id": row["id"], "gold": sorted(gold), "classes": Counter()}
    tech = (item["meta"].get("extra") or {}).get("technique")
    exact, parent = attack.mitigations_for_technique(tech) if tech else (frozenset(), frozenset())
    catalog_set = set(exact) | set(parent)
    out["gold_is_catalog_list"] = bool(catalog_set) and gold == set(exact)
    if row.get("parse_failed") or row.get("finish_reason") == "length" or "pred" not in det:
        out["classes"]["d_format"] += 1
        out["pred"] = None
        return out
    pred = set(det["pred"])
    out["pred"] = sorted(pred)
    out["pred_in_technique_list"] = bool(pred) and pred <= catalog_set
    invalid = {p for p in pred if p not in attack.mitigations}
    if invalid:
        out["classes"]["d_format"] += len(invalid)
    pairs = []
    for rx in PAIR_RES:
        for m in rx.finditer(text):
            mid, name = (m.group(1), m.group(2)) if rx is PAIR_RES[0] else (m.group(2), m.group(1))
            nid = name_to_id.get(norm(name))
            if nid:
                pairs.append((mid, nid))
    mislabeled = {(mid, nid) for mid, nid in pairs if mid != nid}
    explained_wrong = set()
    for g in sorted(gold - pred):
        hits = [mid for mid, nid in mislabeled if nid == g and mid in pred]
        if hits:
            out["classes"]["a_wrong_id"] += 1
            explained_wrong.update(hits)
            out.setdefault("a_examples", []).append(f"{g} written as {hits[0]}")
        elif re.search(rf"\b{re.escape(attack.mitigations[g].name)}\b", text, re.IGNORECASE):
            out["classes"]["a_named_only"] += 1
            out.setdefault("named_only", []).append(f"{g} {attack.mitigations[g].name}")
        else:
            out["classes"]["c_missed"] += 1
    for p in sorted(pred - gold - invalid - explained_wrong):
        out["classes"]["b_wrong"] += 1
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--subset", type=Path, required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=42, help="sampling seed of the replies to read")
    ap.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO / "src"))
    from cybercti.catalogs import CatalogBundle

    attack = CatalogBundle.load_default(a.catalog_dir).attack
    name_to_id = {norm(m.name): mid for mid, m in attack.mitigations.items()}
    items = {it["id"]: it for it in read_jsonl(a.subset)}
    rows = [r for r in read_jsonl(a.preds) if r["task"] == a.task and int(r["seed"]) == a.seed]
    res = [classify(r, items[r["id"]], attack, name_to_id) for r in rows]
    totals: Counter = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in res:
        totals.update(r["classes"])
        for c in r["classes"]:
            if len(examples[c]) < 5:
                examples[c].append({k: r.get(k) for k in ("id", "gold", "pred", "a_examples",
                                                          "named_only")})
    n = len(res)
    pred_rows = [r for r in res if r.get("pred") is not None]
    summary = {
        "task": a.task, "seed": a.seed, "items": n, "classes": dict(totals),
        "gold_ids": sum(len(r["gold"]) for r in res),
        "pred_ids": sum(len(r["pred"] or []) for r in res),
        "mean_gold_ids": sum(len(r["gold"]) for r in res) / n,
        "mean_pred_ids": sum(len(r["pred"] or []) for r in pred_rows) / max(1, len(pred_rows)),
        "gold_is_catalog_list": sum(1 for r in res if r["gold_is_catalog_list"]),
        "pred_inside_technique_list": sum(1 for r in pred_rows if r.get("pred_in_technique_list")),
        "items_with_class": {c: sum(1 for r in res if r["classes"].get(c)) for c in totals},
        "examples": examples, "preds": str(a.preds),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(summary, indent=1, default=list) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=1))
    for c, ex in examples.items():
        print(f"--- {c}")
        for e in ex:
            print(json.dumps(e))


if __name__ == "__main__":
    main()
