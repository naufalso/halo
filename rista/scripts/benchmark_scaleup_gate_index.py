"""Build the gate's indexes (benchmark scale-up, Phase 2 task G). Run only through Slurm.

    python scripts/benchmark_scaleup_gate_index.py subject   --gate-root G [--sets A B | --changed]
    python scripts/benchmark_scaleup_gate_index.py sentences --gate-root G [--sets A B]
    python scripts/benchmark_scaleup_gate_index.py record    --gate-root G --out G/sets_phase2.json
    python scripts/benchmark_scaleup_gate_index.py text      --gate-root G

``subject`` writes ``G/subject_index/keys`` and ``raw`` for the sets of ``G/subject_index/sets.json``
(``--changed``: only sets whose files differ from their last index). ``sentences`` writes
``G/subject_index/sentences/<set>.npy`` and ``_pre_cutoff.npy``. ``record`` writes one record per set
with path, rows, bytes, sha256 per file and index times. ``text`` builds ``G/index/`` (exact,
13-gram, MinHash and blocklist pass) for the text check.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cybercti.benchgate import subject as subj

GATE_ROOT = "$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/gate"
RAW_DIR = "$PROJECT_DIR/workspace/CyberCTI/data/raw"


def cmd_subject(args) -> None:
    idx = Path(args.gate_root) / "subject_index"
    spec = idx / "sets.json"
    specs = subj.ready_specs(json.loads(spec.read_text(encoding="utf-8"))["sets"])
    sets = args.sets
    if args.changed:
        sets = subj.changed_sets(idx, specs)
        print("changed or new sets:", sets, flush=True)
    subj.index_sets(idx, spec, sets, args.cpus)


def cmd_sentences(args) -> None:
    from cybercti.benchgate.sentences import build_pre_cutoff_keys, build_sentence_index

    idx = Path(args.gate_root) / "subject_index"
    specs = subj.ready_specs(json.loads((idx / "sets.json").read_text(encoding="utf-8"))["sets"])
    rec = build_sentence_index(idx, specs, args.cpus, args.sets)
    if not args.sets or "_pre_cutoff" in args.sets or not (idx / "sentences" / "_pre_cutoff.npy").is_file():
        rec["_pre_cutoff"] = {"keys": build_pre_cutoff_keys(idx, RAW_DIR),
                              "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    path = idx / "sentences" / f"record_{time.strftime('%Y%m%dT%H%M%S')}.json"
    path.write_text(json.dumps(rec, indent=1), encoding="utf-8")


def _file_record(p: str) -> dict:
    st = os.stat(p)
    return {"path": p, "realpath": os.path.realpath(p), "bytes": st.st_size,
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "rows": subj.count_rows(p), "sha256": subj.sha256_path(p)}


def cmd_record(args) -> None:
    root = Path(args.gate_root)
    idx = root / "subject_index"
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    spec = json.loads((idx / "sets.json").read_text(encoding="utf-8"))
    ready = subj.ready_specs(spec["sets"])
    pending = [{"name": s["name"], "role": s["role"], "paths": s["paths"], "ready_when": s.get("ready_when"),
                "used_by": s.get("used_by", ""), "note": s.get("note", "")} for s in spec["sets"] if s not in ready]
    files = sorted({p for s in ready for p in subj.expand(s["paths"])})
    with Pool(args.cpus) as pool:
        recs = dict(zip(files, pool.map(_file_record, files)))
    sent_dir = idx / "sentences"
    sent_rec = {}
    for p in sorted(sent_dir.glob("record_*.json")):
        sent_rec.update(json.loads(p.read_text(encoding="utf-8")))
    sets = []
    for s in ready:
        raw_path = idx / "raw" / f"{s['name']}.json"
        raw = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.is_file() else {}
        fs = [recs[p] for p in subj.expand(s["paths"])]
        sets.append({
            "name": s["name"], "role": s["role"], "phase": s.get("phase", "phase1"),
            "rows": sum(f["rows"] for f in fs), "bytes": sum(f["bytes"] for f in fs),
            "files": fs, "used_by": s.get("used_by", ""), "note": s.get("note", ""),
            "subject_indexed_at": raw.get("indexed_at", "Phase 1 job 1893697 (Dec 10, before 12:13); copied"),
            "subject_index_rows": raw.get("rows"),
            "sentence_index": sent_rec.get(s["name"]),
        })
    rec = {"written": time.strftime("%Y-%m-%d %H:%M:%S"), "gate_root": str(root),
           "roles": spec.get("roles", {}), "not_indexed": spec.get("not_indexed", []),
           "pending": pending, "sets": sets}
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(sets)} sets, {len(files)} files -> {out}")


def cmd_cooccur(args) -> None:
    counts = subj.build_cooccur(Path(args.gate_root) / "subject_index", args.cpus)
    print(json.dumps(counts, indent=1))


def cmd_text(args) -> None:
    from cybercti.benchgate.text import build_text_index

    build_text_index(Path(args.gate_root), args.cpus, args.sets, args.templates_only)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("subject", "sentences", "record", "text", "cooccur"):
        p = sub.add_parser(name)
        p.add_argument("--gate-root", default=GATE_ROOT)
        p.add_argument("--cpus", type=int, default=8)
        p.add_argument("--seed", type=int, default=42, help="recorded only; indexing is deterministic")
        p.add_argument("--sets", nargs="*")
        if name == "text":
            p.add_argument("--templates-only", action="store_true", help="write only the task templates")
        if name == "subject":
            p.add_argument("--changed", action="store_true")
        if name == "record":
            p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    {"subject": cmd_subject, "sentences": cmd_sentences, "record": cmd_record, "text": cmd_text,
     "cooccur": cmd_cooccur}[args.cmd](args)


if __name__ == "__main__":
    main()
