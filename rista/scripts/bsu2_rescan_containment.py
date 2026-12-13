"""Rescan of the 13-gram containment of the new v2 items against every row of the training files.

The gate's text index keeps, for a training file, only the first row of each 13-gram, so the
containment it reports for the best row is a lower bound (PR #11 review, finding 1). This script
recomputes the true best-single-row containment: every row of every counted file is read again
and all of its 13-grams are compared with the item's.

Rules, as the gate (``cybercti.benchgate.text``):
- the item side: the gate's own query (``TextGate._query``): prompt 13-grams without the task's
  templates, and 13-grams of a substantive answer without the task's answer templates;
- the training side: every text segment of a row (``segments``, at most 255), and the per-file
  template rule (a 13-gram in more than 1% of the file's rows, at least 3) applied to the 13-grams
  the items hold, which equals the index's template set restricted to those 13-grams;
- containment = shared 13-grams in one row / the item's 13-grams of that kind; a row whose id
  equals the item's id is skipped;
- counted roles: training, web_seed, frozen_train_dev and benchmark (as ``_counted_any_13gram``).

Files: every counted file of the gate index, plus further training files given with ``--extra``
(``NAME=PATH``; RL v5 train items, SFT Stage 2 v4, v5, v5.1 and v5.1 + NER). Positive control:
``--controls N`` rows of a frozen train file are queried under a new id and must reach at least 0.9 there (file templates can remove a few 13-grams).

Read only; writes one new folder. Run through Slurm (CPU), for example
    srun -p prod -A "$SLURM_ACCOUNT" -c 32 --mem 64G -t 60 python scripts/bsu2_rescan_containment.py --out DIR
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cybercti.benchgate import text as tx
from cybercti.benchgate.subject import iter_range
from cybercti.schema import Item

# Dec 12 re-freeze; its prompts and answers equal those of the Dec 11 freeze in data/processed/benchmark_v2.
V2 = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmark_v2_20261212")
GATE_INDEX = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/gate/index")
SC = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup")
EXTRA = {
    "rl_v5_train": SC / "rl_v5/train/train_items.jsonl",
    "sft_stage2_v4": SC / "sft_stage2/final/cti_traces_v4-tok25/sft_train.jsonl",
    "sft_stage2_v5": SC / "sft_stage2/final/cti_traces_v5/sft_train.jsonl",
    "sft_stage2_cc_by_sa_v5": SC / "sft_stage2/final/cti_traces_v5/sft_stage2_cc_by_sa_v5.jsonl",
    "sft_stage2_v51": SC / "sft_stage2/final/cti_traces_v51/sft_train.jsonl",
    "sft_stage2_v51_cc_by_sa": SC / "sft_stage2/final/cti_traces_v51/sft_stage2_cc_by_sa_v5.jsonl",
    "sft_stage2_v51nt": SC / "sft_stage2/final/cti_traces_v51nt/sft_train.jsonl",
    "sft_stage2_v51nt_cc_by_sa": SC / "sft_stage2/final/cti_traces_v51nt/sft_stage2_cc_by_sa_v5.jsonl",
}
COUNTED_ROLES = ("training", "web_seed", "frozen_train_dev", "benchmark")
CHUNK = 64 << 20
REPORT_MIN = 0.05

_U: np.ndarray = np.empty(0, np.uint64)


def _init(u: np.ndarray) -> None:
    global _U
    _U = u


def _present(grams: np.ndarray) -> np.ndarray:
    if not len(_U) or not len(grams):
        return grams[:0]
    pos = np.searchsorted(_U, grams)
    pos[pos >= len(_U)] = 0
    return grams[_U[pos] == grams]


def _scan(job):
    """Rows of one byte range: (rows counted, [(byte offset, row id, shared 13-grams)])."""
    path, start, end = job
    n, hits = 0, []
    for offset, line in iter_range(path, start, end, with_offset=True):
        n += 1
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = {"text": line.decode("utf-8", "replace")}
        parts = []
        for seg in tx.segments(row)[:255]:
            if seg:
                parts.append(tx.compute_ngram_hashes(tx.tokens_to_hashes(tx.tokenize_for_ngrams(seg)), tx.NGRAM)[0])
        if not parts:
            continue
        shared = _present(np.unique(np.concatenate(parts)))
        if len(shared):
            hits.append((offset, tx.row_id(row, -1) if isinstance(row, dict) else f"byte:{offset}", shared))
    return path, n, hits


def jobs_for(path: str) -> list[tuple[str, int, int]]:
    size = os.path.getsize(path)
    return [(path, s, min(size, s + CHUNK)) for s in range(0, max(size, 1), CHUNK)]


def load_items(controls: int) -> tuple[list[Item], dict[str, dict]]:
    items, info = [], {}
    for f in sorted((V2 / "tasks").glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if '"v2p-' not in line[:40]:
                continue
            it = Item.model_validate_json(line)
            items.append(it)
            info[it.id] = {"task": it.task, "kind": "new_v2",
                           "gate_minor": it.meta.extra.get("text_overlap_minor") or []}
    if controls:
        src = Path(tx.FROZEN_TASKS) / "t12_train.clean.jsonl"
        if not src.exists():
            src = Path(tx.FROZEN_TASKS) / "t12_train.jsonl"
        with open(src, encoding="utf-8") as fh:
            for k, line in enumerate(fh):
                if k >= controls:
                    break
                d = json.loads(line)
                d["id"] = f"control-{d['id']}"
                it = Item.model_validate(d)
                items.append(it)
                info[it.id] = {"task": it.task, "kind": "control", "control_source": str(src), "gate_minor": []}
    return items, info


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpus", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    ap.add_argument("--controls", type=int, default=3)
    ap.add_argument("--only-sets", help="comma-separated set names (for a quick run)")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    t0 = time.time()
    gate = tx.TextGate(GATE_INDEX)
    items, info = load_items(args.controls)
    queries = {it.id: gate._query(it) for it in items}

    files = [{"set": f["group"], "role": f["role"], "path": f["path"], "source": "gate_index"}
             for f in gate.files if f["role"] in COUNTED_ROLES]
    for name, p in EXTRA.items():
        if p.exists():
            files.append({"set": name, "role": "training", "path": str(p), "source": "extra"})
    if args.only_sets:
        keep = set(args.only_sets.split(","))
        files = [f for f in files if f["set"] in keep]
    missing = [f["path"] for f in files if not os.path.exists(f["path"])]
    stale = gate.stale_files()

    # Every query 13-gram, and which (item, kind) holds it.
    owners: dict[int, list[tuple[str, str]]] = defaultdict(list)
    denom = {}
    for i, q in queries.items():
        for kind, arr in (("ngram", q["ng"]), ("answer_ngram", q["ans_ng"])):
            denom[(i, kind)] = max(1, len(arr))
            for g in arr.tolist():
                owners[g].append((i, kind))
    u = np.array(sorted(owners), dtype=np.uint64)

    present = [f for f in files if os.path.exists(f["path"])]
    by_path = {f["path"]: f for f in present}
    n_rows: Counter = Counter()
    hits: dict[str, list] = defaultdict(list)
    with Pool(args.cpus, initializer=_init, initargs=(u,)) as pool:
        for path, n, h in pool.imap_unordered(_scan, [j for f in present for j in jobs_for(f["path"])]):
            n_rows[path] += n
            hits[path].extend(h)

    best: dict[str, dict] = {}
    per_file: list[dict] = []
    for path, f in by_path.items():
        rows = hits.get(path, [])
        thr = tx._df_threshold(n_rows[path])
        df = Counter(g for _, _, s in rows for g in s.tolist())
        templates = {g for g, c in df.items() if thr is not None and c >= thr}
        tops: dict[tuple[str, str], tuple[int, int, str]] = {}
        rows_over: Counter = Counter()
        for offset, rid, shared in rows:
            cnt: Counter = Counter()
            for g in shared.tolist():
                if g in templates:
                    continue
                for o in owners[g]:
                    cnt[o] += 1
            for (i, kind), c in cnt.items():
                if rid == i:
                    continue
                if c / denom[(i, kind)] >= tx.NGRAM_MIN_CONTAINMENT:
                    rows_over[(i, kind)] += 1
                if (i, kind) not in tops or c > tops[(i, kind)][0]:
                    tops[(i, kind)] = (c, offset, rid)
        for (i, kind), (c, offset, rid) in tops.items():
            ratio = c / denom[(i, kind)]
            rec = {"item_id": i, "kind": kind, "set": f["set"], "role": f["role"], "file": path,
                   "containment": round(ratio, 4), "shared": c, "denom": denom[(i, kind)],
                   "best_row_id": rid, "best_row_byte_offset": offset,
                   "rows_at_or_over_floor": rows_over[(i, kind)], "source": f["source"]}
            if ratio >= REPORT_MIN or rows_over[(i, kind)]:
                per_file.append(rec)
            b = best.get(i)
            if b is None or ratio > b["containment"]:
                best[i] = rec

    results = []
    for it in items:
        b = best.get(it.id)
        gm = info[it.id]["gate_minor"]
        results.append({
            "item_id": it.id, "task": info[it.id]["task"], "kind": info[it.id]["kind"],
            "gate_minor_hits": len(gm),
            "gate_max_first_row_containment": max((m["containment"] or 0) for m in gm) if gm else None,
            "best_containment": b["containment"] if b else 0.0,
            "best": b, "at_or_over_floor": bool(b and b["containment"] >= tx.NGRAM_MIN_CONTAINMENT),
            "files_over_report_min": [r for r in per_file if r["item_id"] == it.id],
        })
    new = [r for r in results if r["kind"] == "new_v2"]
    minor = [r for r in new if r["gate_minor_hits"]]
    over = [r for r in new if r["at_or_over_floor"]]
    controls = [r for r in results if r["kind"] == "control"]
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False).stdout.strip())
    summary = {
        "git_commit": git, "git_dirty": dirty, "seconds": round(time.time() - t0, 1),
        "v2_folder": str(V2), "gate_index": str(GATE_INDEX), "gate_index_stale_files": stale,
        "files_scanned": len(present), "files_missing": missing,
        "rows_scanned": sum(n_rows.values()),
        "sets": sorted({f["set"] for f in present}), "extra_sets": {k: str(v) for k, v in EXTRA.items()},
        "floor": tx.NGRAM_MIN_CONTAINMENT, "new_items": len(new), "items_with_gate_minor": len(minor),
        "new_items_at_or_over_floor": [{"item_id": r["item_id"], "task": r["task"], "set": r["best"]["set"],
                                        "file": r["best"]["file"], "kind": r["best"]["kind"],
                                        "containment": r["best_containment"]} for r in over],
        "max_containment_new_items": max((r["best_containment"] for r in new), default=0.0),
        "max_containment_gate_minor_items": max((r["best_containment"] for r in minor), default=0.0),
        "true_above_gate_value": sum(1 for r in minor if r["best_containment"]
                                     > (r["gate_max_first_row_containment"] or 0) + 1e-9),
        "controls": [{"item_id": r["item_id"], "best_containment": r["best_containment"],
                      "set": (r["best"] or {}).get("set")} for r in controls],
        "controls_pass": all(r["best_containment"] >= 0.9 for r in controls),
    }
    args.out.mkdir(parents=True)
    with open(args.out / "results.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    with open(args.out / "summary.json", "x", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    (args.out / "NOT_TRAINING_DATA.txt").write_text("Leakage check of benchmark test items. Never training data.\n")
    print(json.dumps({k: summary[k] for k in ("seconds", "files_scanned", "rows_scanned", "new_items",
                                              "items_with_gate_minor", "new_items_at_or_over_floor",
                                              "max_containment_new_items", "max_containment_gate_minor_items",
                                              "true_above_gate_value", "controls", "controls_pass",
                                              "files_missing", "gate_index_stale_files")}, indent=1))


if __name__ == "__main__":
    main()
