"""Training blocklists for the next training data build (benchmark scale-up, Phase 2 task G).

    python scripts/benchmark_scaleup_blocklist.py technique-rows --out-dir BLOCKLIST_DIR
    python scripts/benchmark_scaleup_blocklist.py items --items BUILD/*.jsonl --build TAG

``technique-rows`` writes ``post_cutoff_technique_rows.jsonl`` (one row per training row that
carries an ATT&CK technique or tactic ID created on or after 2025-07-01, or CVE-2023-44354) and a
summary with counts per set. ``items`` appends the item IDs, subject keys and text hashes of new
test items to ``benchmark_v2_items.jsonl`` (by item ID and prompt hash; existing rows are never
changed) and writes a run record. Training sets are only read. Run only through Slurm.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cybercti.benchgate import blocklist as bl
from cybercti.benchgate import subject as subj

GATE_ROOT = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/gate")
BLOCKLIST_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/blocklist")
ATTACK = "$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs/attack/enterprise-attack.json"
ROLES = ("training", "web_seed")


def cmd_technique_rows(args) -> None:
    from cybercti.benchgate.text import post_cutoff_technique_ids

    idx = Path(args.gate_root) / "subject_index"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "post_cutoff_technique_rows.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; give a new --out-dir")
    sets = json.loads((idx / "training_sets.json").read_text(encoding="utf-8"))
    specs = [{"name": s["name"], "paths": s["paths"]} for s in sets
             if s["role"] in ROLES or s["name"] == "frozen_train_dev"]
    created = post_cutoff_technique_ids(ATTACK)
    phase1 = json.loads((idx / "context.json").read_text(encoding="utf-8"))["post_technique_ids"]
    t0 = time.time()
    counts = bl.technique_rows(specs, created, phase1, out, args.cpus)
    phase1_counts = {}
    for s in specs:
        raw = json.loads((idx / "raw" / f"{s['name']}.json").read_text(encoding="utf-8"))
        phase1_counts[s["name"]] = {k: raw["flags"].get(k, {}).get("rows", 0)
                                    for k in ("post_cutoff_technique_or_tactic_id", "post_cutoff_cve")}
    summary = {
        "written": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1),
        "attack": ATTACK, "cutoff": "2025-07-01",
        "ids_created_on_or_after_cutoff": created,
        "ids_phase1_definition": phase1,
        "ids_created_after_cutoff_not_in_phase1_list": sorted(set(created) - set(phase1)),
        "ids_in_phase1_list_not_created_after_cutoff": sorted(set(phase1) - set(created)),
        "per_set": counts, "phase1_flag_rows_per_set": phase1_counts,
        "scan": "every string value of a row, JSON inside strings included (Phase 1 row_text)",
        "sets_not_scanned": [s["name"] for s in sets if s["name"] not in {x["name"] for x in specs}],
    }
    (out_dir / "post_cutoff_technique_rows.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({s: {k: v for k, v in c.items() if not k.startswith("id:")} for s, c in counts.items()},
                     indent=1))


def cmd_items(args) -> None:
    from cybercti.benchgate.text import TextGate
    from cybercti.data.dedup import (
        extract_filtered_ngrams_and_shingles,
        extract_user_text,
        tokenize_for_ngrams,
        tokens_to_hashes,
    )
    from cybercti.schema import Item

    tg = TextGate(Path(args.gate_root) / "index")

    def ngram_fn(item):
        tpl = tg.templates(item.task)
        wh = tokens_to_hashes(tokenize_for_ngrams(extract_user_text(item)))
        h1, _h2, _sh = extract_filtered_ngrams_and_shingles(
            wh, ngram=13, shingle_size=5, template_ngrams=tpl["ng"], template_shingles=tpl["sh"])
        return sorted(set(h1.tolist()))

    items, skipped = [], 0
    for p in args.items:
        for line in open(p, encoding="utf-8"):  # noqa: SIM115
            if not line.strip():
                continue
            it = Item.model_validate_json(line)
            extra = it.meta.extra or {}
            if it.split != "test" or extra.get("subset") == "frozen_v1" or not it.id.startswith("v2p-"):
                skipped += 1  # frozen items copied by the assembler are already test-only
                continue
            items.append(it)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = bl.update_item_blocklist(items, out_dir / "benchmark_v2_items.jsonl", args.build, ngram_fn)
    runs = out_dir / "benchmark_v2_items_runs"
    runs.mkdir(exist_ok=True)
    rec = {"build": args.build, "written": time.strftime("%Y-%m-%d %H:%M:%S"),
           "inputs": [{"path": str(Path(p).resolve()), "sha256": subj.sha256_path(p)} for p in args.items],
           "new_items_read": len(items), "rows_skipped_not_new": skipped, **res}
    (runs / f"{args.build}_{time.strftime('%Y%m%dT%H%M%S')}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("technique-rows")
    p.add_argument("--gate-root", default=str(GATE_ROOT))
    p.add_argument("--out-dir", default=str(BLOCKLIST_DIR))
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--seed", type=int, default=42, help="recorded only; the scan is deterministic")
    p = sub.add_parser("items")
    p.add_argument("--items", nargs="+", required=True, help="assembler output (provisional benchmark Items)")
    p.add_argument("--build", required=True, help="build tag, e.g. v2-provisional-20261211a")
    p.add_argument("--gate-root", default=str(GATE_ROOT))
    p.add_argument("--out-dir", default=str(BLOCKLIST_DIR))
    p.add_argument("--seed", type=int, default=42, help="recorded only")
    args = ap.parse_args(argv)
    {"technique-rows": cmd_technique_rows, "items": cmd_items}[args.cmd](args)


if __name__ == "__main__":
    main()
