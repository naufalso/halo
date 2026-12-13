"""Decontamination gate for new benchmark test items (benchmark scale-up, Phase 2 task G).

Subject-only mode on keys-only candidate rows (Phase 1 candidate format):

    python scripts/benchmark_scaleup_gate.py --candidates C.jsonl [C2.jsonl ...] --track A \
        --rule strict --out NEW_DIR

Full gate on built items (Stage 3 Item format, keys read from ``meta.extra.subject``):

    python scripts/benchmark_scaleup_gate.py --items I.jsonl --track B --rule content --out NEW_DIR

Writes ``NEW_DIR/gate_result.jsonl`` (item_id, pass, reasons) and ``NEW_DIR/summary.json``.
A row fails closed: a malformed row, an item without ``meta.extra.subject`` or a row with no key
under the rule fails with a reason. The run refuses to start when an indexed training file changed
since it was indexed (``--allow-stale`` records the stale files and goes on). ``--out`` must not
exist. Run only through Slurm (``prod``); see ``outputs/benchmark_scaleup/phase2/gate/README.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cybercti.benchgate import subject as subj
from cybercti.benchgate.sentences import SentenceLookup

GATE_ROOT = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/benchmark_scaleup/phase2/gate")
GATE_VERSION = "gate-v2"  # v2: per-file task templates, bare post-cutoff C/S ID rule
G_ID = re.compile(r"(?<![A-Za-z0-9])(G\d{4})(?![A-Za-z0-9])")


def git_commit() -> dict:
    def run(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=False).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--", "src", "scripts"))}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def load_candidates(paths: list[str]) -> list[dict]:
    rows = []
    for p in paths:
        with open(p, "rb") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                where = f"{p}:{i}"
                row = {"id": f"{p}:{i}", "error": None, "keys": set()}
                try:
                    c = json.loads(line)
                    row.update(id=str(c.get("candidate_id") or row["id"]), track=c.get("track"),
                               task=c.get("task"), source=c.get("source"),
                               in_frozen_split=c.get("in_frozen_split", "none"))
                    missing = [k for k in ("track", "task", "source", "candidate_id", "subject") if k not in c]
                    if missing:
                        raise ValueError(f"{where}: missing {missing}")
                    row["keys"] = subj.subject_keys(c["subject"], where)
                    content = c.get("content_keys") or {}
                    row["content"] = content
                    row["answer_groups"] = {x.upper() for x in c["subject"].get("attack_id") or []
                                            if str(x).upper().startswith("G")}
                    row["sentence_keys"] = {str(k) for k in content.get("sentence_sha1") or []}
                except (ValueError, TypeError, AttributeError) as exc:
                    row["error"] = f"malformed_row: {exc}"[:300]
                rows.append(row)
    return rows


def load_items(paths: list[str], rule: str) -> tuple[list[dict], list]:
    from cybercti.schema import Item

    rows, items = [], []
    for p in paths:
        with open(p, "rb") as f:
            for i, line in enumerate(f, 1):
                if not line.strip():
                    continue
                where = f"{p}:{i}"
                row = {"id": where, "error": None, "keys": set()}
                item = None
                try:
                    item = Item.model_validate_json(line)
                    row.update(id=item.id, task=item.task, source=item.meta.source)
                    extra = item.meta.extra or {}
                    s = extra.get("subject")
                    if not isinstance(s, dict):
                        raise ValueError("no meta.extra.subject")  # noqa: TRY004
                    row["keys"] = subj.subject_keys(s, where)
                    content = extra.get("content_keys") or {}
                    row["content"] = content
                    groups = {x.upper() for x in s.get("attack_id") or [] if str(x).upper().startswith("G")}
                    groups |= set(G_ID.findall(item.answer))
                    row["answer_groups"] = groups
                    # Only the item's own source sentences (Track B content_keys). Sentences of the
                    # masked prompt are not used: its scaffold sentences are in every SFT set, and
                    # verbatim prompt text is the text check's job.
                    row["sentence_keys"] = {str(k) for k in content.get("sentence_sha1") or []}
                except Exception as exc:  # noqa: BLE001 - every bad row fails closed with its reason
                    row["error"] = f"malformed_item: {type(exc).__name__}: {exc}"[:300]
                rows.append(row)
                items.append(item)
    return rows, items


def _minor_summary(results: list[dict]) -> dict:
    """Counts under the Stage 3 any-13-gram rule and the most frequent 13-grams under the floor."""
    if not any("pass_any_13gram_rule" in r for r in results):
        return {}
    keys: Counter = Counter()
    sets: Counter = Counter()
    by_task: dict[str, Counter] = {}
    for r in results:
        minor = r.get("text_overlap_minor") or []
        t = by_task.setdefault(str(r.get("task")), Counter())
        t["pass_any_13gram_rule"] += bool(r.get("pass_any_13gram_rule"))
        t["pass_with_minor_overlap"] += bool(r["pass"] and minor)
        for k in {k for m in minor for k in m["shared_13gram_hashes"]}:
            keys[k] += 1
        for s in {m["set"] for m in minor}:
            sets[s] += 1
    return {
        "pass_any_13gram_rule": sum(bool(r.get("pass_any_13gram_rule")) for r in results),
        "pass_with_text_overlap_minor": sum(bool(r["pass"] and r.get("text_overlap_minor")) for r in results),
        "rows_with_text_overlap_minor": sum(bool(r.get("text_overlap_minor")) for r in results),
        "by_task_rules": {k: dict(v) for k, v in sorted(by_task.items())},
        "text_overlap_minor_sets": dict(sets.most_common()),
        "text_overlap_minor_top_13grams": [{"hash": k, "items": n} for k, n in keys.most_common(30)],
    }


def summarize(results: list[dict]) -> dict:
    by_task: dict[str, Counter] = {}
    first_reason: Counter = Counter()
    any_reason: Counter = Counter()
    by_check: Counter = Counter()
    for r in results:
        t = by_task.setdefault(str(r.get("task")), Counter())
        t["rows"] += 1
        t["pass"] += r["pass"]
        if r["pass"]:
            continue
        counted = [x for x in r["reasons"] if x.get("counted", True)]
        labels = sorted({subj.reason_label(x) for x in counted})
        if labels:
            first_reason[labels[0]] += 1
        for lab in labels:
            any_reason[lab] += 1
        for chk in sorted({x["check"] for x in counted}):
            by_check[chk] += 1
    return {
        "rows": len(results), "pass": sum(r["pass"] for r in results),
        "fail": sum(not r["pass"] for r in results),
        "by_task": {k: dict(v) for k, v in sorted(by_task.items())},
        "failed_rows_by_check": dict(by_check.most_common()),
        "failed_rows_by_reason_any": dict(any_reason.most_common()),
        "failed_rows_by_first_reason": dict(first_reason.most_common()),
        **_minor_summary(results),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--candidates", nargs="+", help="keys-only rows in the Phase 1 candidate format (subject only)")
    src.add_argument("--items", nargs="+", help="Stage 3 Item rows with meta.extra.subject (full gate)")
    ap.add_argument("--track", required=True, choices=["A", "B", "C", "D", "E", "X"])
    ap.add_argument("--rule", required=True, choices=["strict", "content"])
    ap.add_argument("--out", required=True, help="new folder; must not exist")
    ap.add_argument("--gate-root", default=str(GATE_ROOT))
    ap.add_argument("--subject-only", action="store_true", help="with --items: skip the text check")
    ap.add_argument("--allow-stale", action="store_true", help="run although an indexed file changed (recorded)")
    ap.add_argument("--scan-cache", help="read-only scan_cache.json of an earlier run with the same index")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42, help="recorded only; the gate is deterministic")
    args = ap.parse_args(argv)

    out = Path(args.out).resolve()
    if out.exists():
        raise SystemExit(f"--out {out} exists; give a new folder")
    root = Path(args.gate_root)
    index = subj.Index(root / "subject_index")
    stale = index.stale_files()
    if stale and not args.allow_stale:
        raise SystemExit("indexed files changed since indexing (re-index or pass --allow-stale):\n" + "\n".join(stale))
    text_gate = None
    if not args.candidates and not args.subject_only:
        from cybercti.benchgate.text import TextGate

        text_gate = TextGate(root / "index")
        text_stale = text_gate.stale_files()
        if text_stale and not args.allow_stale:
            raise SystemExit("text index: files changed since indexing (re-index or pass --allow-stale):\n"
                             + "\n".join(text_stale))
        stale = stale + ["text index: " + s for s in text_stale]
    out.mkdir(parents=True)
    t0 = time.time()

    mode = "subject" if args.candidates else ("items_subject_only" if args.subject_only else "full")
    inputs = args.candidates or args.items
    if args.candidates:
        rows, items = load_candidates(inputs), []
    else:
        rows, items = load_items(inputs, args.rule)
    for r in rows:
        r.setdefault("track", args.track)

    sentence_lookup = SentenceLookup(index.dir, list(index.paths))
    results, stats = subj.run_join(rows, index, args.rule, args.cpus, out,
                                   Path(args.scan_cache) if args.scan_cache else None, sentence_lookup)
    t_subject = time.time() - t0

    text_stats = None
    if mode == "full":
        t1 = time.time()
        tg = text_gate
        text_res = tg.check_items(items, args.cpus)
        for r, tr in zip(results, text_res):
            if tr is None:
                continue
            r["reasons"].extend(tr["reasons"])
            r["text"] = tr["summary"]
            r["text_overlap_minor"] = tr["text_overlap_minor"]  # the item writer copies this into meta.extra
            subject_pass = r["pass"]
            if any(x.get("counted", True) for x in tr["reasons"]):
                r["pass"] = False
            r["pass_any_13gram_rule"] = subject_pass and not tr["summary"]["fails_any_13gram_rule"]
        text_stats = {"seconds": round(time.time() - t1, 1), **tg.describe()}

    with open(out / "gate_result.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            r["gate_version"] = GATE_VERSION
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    seconds = time.time() - t0
    summary = {
        "gate_version": GATE_VERSION, "mode": mode, "track": args.track, "rule": args.rule,
        "inputs": [{"path": str(Path(p).resolve()), "sha256": sha256_file(p)} for p in inputs],
        "git": git_commit(), "seed": args.seed, "cpus": args.cpus,
        "subject_index": str(index.dir), "counted_sets": index.counted, "external_sets": index.external,
        "stale_files": stale, "pending_sets": index.pending, "sentence_index_missing": sentence_lookup.missing,
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "seconds": round(seconds, 1), "subject_seconds": round(t_subject, 1),
        "seconds_per_1000_rows": round(seconds / max(1, len(results)) * 1000, 1),
        "subject_stats": stats, "text_stats": text_stats,
        **summarize(results),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("mode", "rows", "pass", "fail", "seconds", "failed_rows_by_check")},
                     indent=1))


if __name__ == "__main__":
    main()
