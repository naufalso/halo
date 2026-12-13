"""How often a mitigation item's gold set is the ATT&CK catalog's mitigation list for its technique.

Backs the RMS diagnosis (the task is "name the technique, then recall its full catalog list").
For AthenaBench RMS and Stage 3 dev t14, on the full files and on the cap-300 subsets the eval
used, each item's gold set G is compared with E, the catalog's mitigations of the item's
technique (relationship 'mitigates' in enterprise-attack.json), and P, the extra mitigations of
the parent technique for a sub-technique. Classes: G == E; G == E | P; G a strict subset of E;
G a strict superset of E; partial overlap; disjoint; technique without catalog mitigations.
Writes gold_catalog_match.md and .json with the catalog file's sha256 and ATT&CK version.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CATALOG_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs")
DATA = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed")
EVAL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval")
SETS = (
    ("AthenaBench RMS, full file", DATA / "benchmarks/athenabench_rms.jsonl"),
    ("AthenaBench RMS, cap 300 (seed 42)", EVAL / "base_ext_cap300/inputs/t1/subset/athenabench_rms.jsonl"),
    ("Stage 3 dev t14, full file", DATA / "stage3/2025-07-01/tasks/t14_dev.clean.jsonl"),
    ("Stage 3 dev t14, cap 300 (seed 42)", EVAL / "base_rec_cap300/inputs/dev/subset/t14_dev.clean.jsonl"),
)
CLASSES = ("equal", "equal_with_parent", "strict_subset", "strict_superset", "partial", "disjoint",
           "no_catalog_list", "no_technique")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def classify(gold: set[str], exact: set[str], parent: set[str]) -> str:
    if not exact and not parent:
        return "no_catalog_list"
    if gold == exact:
        return "equal"
    if parent and gold == exact | parent:
        return "equal_with_parent"
    if gold < exact:
        return "strict_subset"
    if gold > exact:
        return "strict_superset"
    return "partial" if gold & exact else "disjoint"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--catalog-dir", type=Path, default=CATALOG_DIR)
    ap.add_argument("--out", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare"))
    a = ap.parse_args(argv)
    sys.path.insert(0, str(REPO / "src"))
    from cybercti.catalogs import CatalogBundle

    attack = CatalogBundle.load_default(a.catalog_dir).attack
    cat_file = a.catalog_dir / "attack/enterprise-attack.json"
    raw = json.loads(cat_file.read_text())
    coll = next((o for o in raw.get("objects", []) if o.get("type") == "x-mitre-collection"), {})
    sha = hashlib.sha256(cat_file.read_bytes()).hexdigest()
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True, check=False).stdout.strip()
    res: dict[str, Any] = {"catalog_file": str(cat_file), "catalog_sha256": sha,
                           "attack_version": coll.get("x_mitre_version"), "git": git, "sets": {}}
    for title, path in SETS:
        counts: Counter = Counter()
        examples: dict[str, list[dict[str, Any]]] = {}
        for it in read_jsonl(path):
            gold = set(json.loads(it["answer"])["mitigations"])
            tech = ((it.get("meta") or {}).get("extra") or {}).get("technique")
            if not tech:
                c = "no_technique"
            else:
                ex, par = attack.mitigations_for_technique(tech)
                c = classify(gold, set(ex), set(par))
            counts[c] += 1
            if c != "equal" and len(examples.setdefault(c, [])) < 3:
                examples[c].append({"id": it["id"], "technique": tech, "gold": sorted(gold),
                                    "catalog": sorted(attack.mitigations_for_technique(tech)[0]) if tech else []})
        n = sum(counts.values())
        res["sets"][title] = {"file": str(path), "items": n, "counts": {k: counts.get(k, 0) for k in CLASSES},
                              "examples": examples}
    md = ["# Gold mitigation sets against the ATT&CK catalog", "",
          (f"Catalog: {cat_file} (ATT&CK Enterprise {res['attack_version']}, sha256 {sha}). "
           f"Script: scripts/stage5_gold_catalog_match.py at git {git}. For each item, the gold set "
           "is compared with the catalog's mitigations of the item's technique ('mitigates' "
           "relationships); 'equal with parent' adds the parent technique's mitigations for a "
           "sub-technique. Examples of the other classes are in the .json file."), "",
          "| set | items | " + " | ".join(c.replace("_", " ") for c in CLASSES) + " | equal, % |",
          "| --- | ---: |" + " ---: |" * (len(CLASSES) + 1)]
    for title, s in res["sets"].items():
        c = s["counts"]
        md.append(f"| {title} | {s['items']} | " + " | ".join(str(c[k]) for k in CLASSES)
                  + f" | {100 * c['equal'] / s['items']:.1f} |")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "gold_catalog_match.md").write_text("\n".join(md) + "\n")
    (a.out / "gold_catalog_match.json").write_text(json.dumps(res, indent=1) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
