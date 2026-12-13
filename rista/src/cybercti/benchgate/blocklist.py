"""Training blocklists (user decision 8 and brief protocol 7). Nothing here edits a training set.

1. ``technique_rows``: every row of an indexed training set (and the frozen train/dev splits) that
   carries an ATT&CK technique or tactic ID whose object was created on or after 2025-07-01 in
   ATT&CK 20.1, or the NVD-rejected CVE-2023-44354. Rows are scanned as in the Phase 1 inventory
   (every string value, JSON inside strings included). Each row records both ID definitions:
   ``created`` (created on or after the cutoff, the task's definition) and ``phase1`` (also absent
   from ATT&CK 17.1, Phase 1's ``post_technique_ids``).
2. ``benchmark_items``: the item IDs, subject keys and text hashes of every new test item, appended
   by item ID to one file that the next training data build reads to exclude them.

Run only through Slurm.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from cybercti.benchgate.subject import (
    TECH_RE,
    chunk_ranges,
    expand,
    iter_range,
    row_text,
)

CVE_44354_RE = re.compile(r"(?<![A-Za-z0-9])CVE[ _-]{0,3}2023[ _-]{1,3}44354(?![0-9])", re.IGNORECASE)
G: dict = {}


def _init(created: dict, phase1: list) -> None:
    G["created"] = set(created)
    G["phase1"] = set(phase1)


def _scan(job):
    setname, path, start, end = job
    out, rows = [], 0
    for offset, line in iter_range(path, start, end, with_offset=True):
        rows += 1
        row = json.loads(line)
        text = row_text(row)
        tech = set(TECH_RE.findall(text))
        created = sorted(tech & G["created"])
        cve = bool(CVE_44354_RE.search(text))
        if created or cve:
            rid = ""
            if isinstance(row, dict):
                rid = str(row.get("id") or row.get("seed_id") or row.get("key") or "")
            out.append({"set": setname, "path": path, "byte_offset": offset, "row_id": rid,
                        "post_cutoff_ids": created, "post_cutoff_ids_phase1_def": sorted(tech & G["phase1"]),
                        "cve_2023_44354": cve})
    return setname, path, start, rows, out


def technique_rows(specs: list[dict], created: dict, phase1: list, out_path: Path, cpus: int) -> dict:
    """Write one JSON row per flagged training row and return counts per set."""
    jobs = [(s["name"], p, a, b) for s in specs for p, a, b in chunk_ranges(expand(s["paths"]))]
    results = []
    with Pool(cpus, initializer=_init, initargs=(created, phase1)) as pool:
        results = list(pool.imap_unordered(_scan, jobs))
    # Line numbers from byte offsets, per file (one sequential pass per flagged file).
    flagged: dict[str, list[dict]] = {}
    for _s, path, _st, _n, rows in results:
        flagged.setdefault(path, []).extend(rows)
    for path, rows in flagged.items():
        want = sorted({r["byte_offset"] for r in rows})
        line_of = {}
        with open(path, "rb") as f:
            pos, n, i = 0, 0, 0
            for line in f:
                n += 1  # noqa: SIM113
                while i < len(want) and want[i] == pos:
                    line_of[want[i]] = n
                    i += 1
                pos += len(line)
                if i >= len(want):
                    break
        for r in rows:
            r["line"] = line_of[r["byte_offset"]]
    counts: dict[str, Counter] = {}
    total_rows: Counter = Counter()
    with open(out_path, "x", encoding="utf-8") as fh:
        for setname, path, start, n, rows in sorted(results, key=lambda r: (r[0], r[1], r[2])):
            total_rows[setname] += n
            c = counts.setdefault(setname, Counter())
            for r in sorted(rows, key=lambda r: r["byte_offset"]):
                c["rows_flagged"] += 1
                c["rows_post_cutoff_id"] += bool(r["post_cutoff_ids"])
                c["rows_post_cutoff_id_phase1_def"] += bool(r["post_cutoff_ids_phase1_def"])
                c["rows_cve_2023_44354"] += r["cve_2023_44354"]
                for i in r["post_cutoff_ids"]:
                    c["id:" + i] += 1
                fh.write(json.dumps(r) + "\n")
    return {s: {"rows_scanned": total_rows[s], **dict(c)} for s, c in counts.items()} | {
        s: {"rows_scanned": total_rows[s]} for s in total_rows if s not in counts}


# ---------------------------------------------------------------------------
# Benchmark v2 item blocklist


def item_record(item, build: str, ngram_fn) -> dict:
    """Keys and hashes of one new test item. ``ngram_fn(item)`` gives the prompt 13-gram hashes."""
    from cybercti.data.dedup import (
        extract_substantive_answer,
        extract_user_text,
        normalize_exact,
    )

    extra = item.meta.extra or {}
    user = extract_user_text(item)
    sub = extract_substantive_answer(item, min_chars=80, min_words=10)

    def h(text: str) -> str:
        return hashlib.blake2b(normalize_exact(text).encode("utf-8"), digest_size=16).hexdigest()

    return {
        "item_id": item.id, "task": item.task, "split": item.split,
        "benchmark_version": extra.get("benchmark_version"), "subset": extra.get("subset"),
        "subject": extra.get("subject"), "content_keys": extra.get("content_keys"),
        "source_id": item.meta.source_id,
        "prompt_exact_blake2b16": h(user), "answer_exact_blake2b16": h(sub) if sub else None,
        "answer_raw_sha256": hashlib.sha256(item.answer.encode("utf-8")).hexdigest(),
        "prompt_13gram_hashes": [f"{int(x):016x}" for x in ngram_fn(item)],
        "hash_note": "exact: blake2b-128 of cybercti.data.dedup.normalize_exact; 13-gram: first 64 bits of the "
                     "Stage 3 fingerprint (dedup.compute_ngram_hashes) after the task's template 13-grams are removed",
        "build": build, "added": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def update_item_blocklist(items: list, blocklist: Path, build: str, ngram_fn) -> dict:
    """Append records of items not yet in ``blocklist`` (by item ID and prompt hash). Never rewrites."""
    seen: set[tuple[str, str]] = set()
    if blocklist.is_file():
        for line in open(blocklist, encoding="utf-8"):  # noqa: SIM115
            r = json.loads(line)
            seen.add((r["item_id"], r["prompt_exact_blake2b16"]))
    added = Counter()
    skipped = 0
    with open(blocklist, "a", encoding="utf-8") as fh:
        for it in items:
            rec = item_record(it, build, ngram_fn)
            key = (rec["item_id"], rec["prompt_exact_blake2b16"])
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            added[rec["task"]] += 1
    return {"added": sum(added.values()), "added_by_task": dict(added), "already_present": skipped,
            "total_after": len(seen)}
