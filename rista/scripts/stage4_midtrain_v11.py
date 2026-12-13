"""Mid-training corpus v1.1: v1 without the rows that carry post-cutoff ATT&CK tactic content
(coordinator decision, Dec 6, after the tactic audit; no regeneration).

Rows are classified as in scripts/stage4_tactic_audit.py (17.1 against 20.1): "definite" (new
tactic ID or name, the 20.1 tactic name paired with its ID, a 20.1-only technique name paired with
its ID, joined or tag spellings), "broad" (the 20.1 tactic name as a capitalised word), and
"link" (an ATT&CK seed about a technique whose tactic links changed). Dropped: every affected row
of source mitre_attack_enterprise_stix and the definite rows of every source. Other
affected rows go to a hand-review list and stay. The text is checked together with the row's
title, since the chat form (scripts/stage4_midtrain_chat.py) builds its request from the title;
the report also gives the counts on the text alone (the audit's numbers).

The chat form is v1-chat without the same row ids (its rows keep the corpus row id).
Writes <out>/corpus-*.jsonl, <out>/SHA256SUMS, <out>/dropped.jsonl, <out>/review.jsonl,
<out>/report.json, and <out-chat>/corpus-*.jsonl with its SHA256SUMS. Never writes over an
existing folder. --count-only prints the counts and writes nothing.

Usage: python scripts/stage4_midtrain_v11.py --corpus-dir outputs/stage4/midtrain/corpus/final \
    --chat-dir outputs/stage4/midtrain/corpus/v1-chat --out outputs/stage4/midtrain/corpus/v1.1 \
    --out-chat outputs/stage4/midtrain/corpus/v1.1-chat [--count-only]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cybercti.provenance import git_info, sha256_file  # noqa: E402

_spec = importlib.util.spec_from_file_location("tactic_audit", ROOT / "scripts" / "stage4_tactic_audit.py")
ta = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ta)

DROP_ALL = "mitre_attack_enterprise_stix"


def classify_row(row: dict, pats: dict, changed: set[str], with_title: bool) -> str | None:
    text = row.get("text") or ""
    if with_title:
        text = (row.get("title") or "") + "\n" + text
    _, classes = ta.classify(text, pats)
    if "definite" in classes:
        return "definite"
    if "broad" in classes:
        return "broad"
    if row.get("source") == DROP_ALL and (row.get("source_id") or "").split("#")[0] in changed:
        return "link"
    return None


def decision(row: dict, reason: str | None) -> str | None:
    if reason is None:
        return None
    # Definite hits go from every source (review B3); broad hits of other sources stay for review.
    if row.get("source") == DROP_ALL or reason == "definite":
        return "drop"
    return "review"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--chat-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--out-chat", type=Path, required=True)
    ap.add_argument("--count-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.count_only:
        for d in (args.out, args.out_chat):
            if d.exists():
                raise SystemExit(f"{d} exists; not overwriting")
    r17, r18, r20 = ta.release(ta.B17), ta.release(ta.B18), ta.release(ta.B20)
    d = ta.diff(r17, r18, r20)
    pats = ta.mention_patterns(d, r17, r20)
    changed = {x["technique"] for x in d["link_added"] + d["link_removed"]}
    shards = sorted(args.corpus_dir.glob("corpus-*.jsonl"))
    counts: dict = collections.defaultdict(collections.Counter)
    drop_ids: set[str] = set()
    dropped, review = [], []
    for p in shards:
        for line in open(p, encoding="utf-8"):
            row = json.loads(line)
            r_text = classify_row(row, pats, changed, with_title=False)
            r_full = classify_row(row, pats, changed, with_title=True)
            d_text, d_full = decision(row, r_text), decision(row, r_full)
            c = counts[p.name]
            c["rows"] += 1
            if d_text:
                c[f"text only: {d_text}"] += 1
                c[f"text only: {d_text} | {row.get('source')} | {r_text}"] += 1
            if d_full:
                c[f"text and title: {d_full}"] += 1
                c[f"text and title: {d_full} | {row.get('source')} | {r_full}"] += 1
            if d_full and d_full != d_text:
                c[f"added by the title: {d_full} | {row.get('source')} | {r_full}"] += 1
            rec = {"id": row["id"], "shard": p.name, "source": row.get("source"), "form": row.get("form"),
                   "title": row.get("title"), "reason": r_full, "reason_text_only": r_text}
            if d_full == "drop":
                drop_ids.add(row["id"])
                dropped.append(rec)
            elif d_full == "review":
                hits, _ = ta.classify((row.get("title") or "") + "\n" + (row.get("text") or ""), pats)
                review.append({**rec, "patterns": sorted(h for h in hits if pats[h][0] != "info")})
    totals = collections.Counter()
    for c in counts.values():
        for k, v in c.items():
            if k in ("rows", "text only: drop", "text only: review", "text and title: drop", "text and title: review"):
                totals[k] += v
    print(json.dumps({"totals": dict(totals), "per_shard": {k: dict(v) for k, v in counts.items()}}, indent=1))
    if args.count_only:
        return

    def write_filtered(src_dir: Path, out_dir: Path) -> dict:
        out_dir.mkdir(parents=True)
        info = {}
        for p in sorted(src_dir.glob("corpus-*.jsonl")):
            kept = removed = 0
            with open(p, encoding="utf-8") as fh, open(out_dir / p.name, "w", encoding="utf-8") as fo:
                for line in fh:
                    if json.loads(line)["id"] in drop_ids:
                        removed += 1
                        continue
                    fo.write(line)
                    kept += 1
            info[p.name] = {"source_sha256": sha256_file(p), "rows_in": kept + removed, "kept": kept,
                            "dropped": removed}
        sums = [f"{sha256_file(q)}  {q.name}" for q in sorted(out_dir.glob("corpus-*.jsonl"))]
        (out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
        return info

    info = write_filtered(args.corpus_dir, args.out)
    info_chat = write_filtered(args.chat_dir, args.out_chat)
    for name, rows in (("dropped.jsonl", dropped), ("review.jsonl", review)):
        with open(args.out / name, "w", encoding="utf-8") as fo:
            fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    commit, dirty = git_info()
    report = {
        "git_commit": commit, "git_dirty": dirty,
        "releases": {r["version"]: {"path": r["path"], "sha256": r["sha256"]} for r in (r17, r18, r20)},
        "rule": {"drop": f"every affected row of {DROP_ALL}; definite rows of every source",
                 "review": "other affected rows (kept)", "checked": "title and text"},
        "totals": dict(totals), "per_shard": {k: dict(v) for k, v in counts.items()},
        "corpus": {"in": str(args.corpus_dir), "out": str(args.out), "shards": info},
        "chat": {"in": str(args.chat_dir), "out": str(args.out_chat), "shards": info_chat},
        "dropped_ids_sha256": hashlib.sha256("\n".join(sorted(drop_ids)).encode()).hexdigest(),
        "review_rows": len(review),
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (args.out_chat / "report.json").write_text(json.dumps({**report, "note": "chat form; dropped.jsonl and review.jsonl are in the corpus folder"}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
