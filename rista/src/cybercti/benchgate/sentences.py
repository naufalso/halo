"""Sentence keys for the content-level subject rule (Track B Phase 1 content scan, indexed).

The functions ``norm_sentence``, ``sentence_hash``, ``pieces`` and ``strings`` are copied unchanged
from ``outputs/benchmark_scaleup/audit/track_B/scripts/scan_training_v2.py`` so that the keys equal
Track B's ``content_keys.sentence_sha1``: a sentence is a piece of a line split after ``.!?``, at
least 40 characters, lower-cased with non-alphanumerics replaced by spaces, of 8 or more words; its
key is the first 16 hex digits of its sha1. Track B scanned every training row per run; here each
set's keys are stored once as a sorted uint64 array (``<index>/sentences/<set>.npy``).

Sentences that also occur in pre-cutoff ATT&CK relationships or pre-cutoff CISA advisories are
reused boilerplate and are ignored (``_pre_cutoff.npy``), as in Track B.

Run only through Slurm.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cybercti.benchgate.subject import chunk_ranges, expand, iter_range

CUT = "2025-07-01"
ENUM_RE = re.compile(r"^\s*(?:s?\d{1,3}[.:)]\s+)")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
NORM_RE = re.compile(r"[^a-z0-9 ]")
WS_RE = re.compile(r"\s+")
MIN_WORDS = 8


def norm_sentence(t: str) -> str:
    return WS_RE.sub(" ", NORM_RE.sub(" ", t.lower())).strip()


def sentence_hash(t: str) -> str:
    return hashlib.sha1(t.encode()).hexdigest()[:16]


def pieces(text: str):
    for line in text.split("\n"):
        line = ENUM_RE.sub("", line)
        for p in SENT_RE.split(line):
            if len(p) < 40:
                continue
            k = norm_sentence(p)
            if k.count(" ") + 1 >= MIN_WORDS:
                yield k


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)


def text_keys(text: str) -> set[str]:
    return {sentence_hash(k) for k in pieces(text)}


def row_keys(obj) -> set[str]:
    return text_keys("\n".join(strings(obj)))


def _chunk_keys(job):
    path, start, end = job
    out: set[int] = set()
    rows = 0
    for line in iter_range(path, start, end):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows += 1
        out.update(int(k, 16) for k in row_keys(obj))
    arr = np.fromiter(out, dtype=np.uint64, count=len(out))
    return path, rows, arr


def build_sentence_index(index_dir: Path, specs: list[dict], cpus: int, sets: list[str] | None = None) -> dict:
    """Write <index_dir>/sentences/<set>.npy (sorted unique uint64 keys) for each set."""
    out_dir = index_dir / "sentences"
    out_dir.mkdir(parents=True, exist_ok=True)
    record = {}
    with Pool(cpus) as pool:
        for spec in specs:
            if spec["role"] == "reference" or (sets is not None and spec["name"] not in sets):
                continue
            t0 = time.time()
            paths = expand(spec["paths"])
            parts = []
            rows = 0
            for _path, n, arr in pool.imap_unordered(_chunk_keys, chunk_ranges(paths)):
                rows += n
                parts.append(arr)
            keys = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64)
            np.save(out_dir / f"{spec['name']}.npy", keys)
            record[spec["name"]] = {"rows": rows, "keys": len(keys), "seconds": round(time.time() - t0, 1),
                                    "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            print(f"sentences {spec['name']}: {rows} rows, {len(keys)} keys, {record[spec['name']]['seconds']}s",
                  flush=True)
    return record


def build_pre_cutoff_keys(index_dir: Path, raw_dir: str) -> int:
    """Sentence keys of pre-cutoff ATT&CK relationships and pre-cutoff CISA advisory bodies."""
    from cybercti.data.config import GenContext, load_data_config
    from cybercti.tasks._attack_items import clean_text

    ctx = GenContext.from_config(load_data_config(), cutoff_date=CUT, seed=42, raw_dir=raw_dir)
    pre = set()
    for rel in ctx.catalogs.attack.procedure_rels:
        if rel.created < CUT:
            pre.update(text_keys(clean_text(rel.description)))
    cisa_dir = Path(raw_dir) / "sources" / "cisa_advisories"
    for a in (json.loads(x) for x in open(cisa_dir / "advisories.jsonl", encoding="utf-8")):  # noqa: SIM115
        if a.get("release_date") and a["release_date"] < CUT:
            md = (cisa_dir / a["markdown_file"]).read_text(encoding="utf-8")
            start = md.find("\n# ")
            pre.update(text_keys(md[start:] if start >= 0 else md))
    arr = np.unique(np.fromiter((int(k, 16) for k in pre), dtype=np.uint64, count=len(pre)))
    np.save(index_dir / "sentences" / "_pre_cutoff.npy", arr)
    return len(arr)


class SentenceLookup:
    """Look up 16-hex sentence keys in every indexed set (memory-mapped)."""

    def __init__(self, index_dir: Path, set_names: list[str]) -> None:
        d = index_dir / "sentences"
        self.missing = [n for n in set_names if not (d / f"{n}.npy").is_file()]
        self.arrays = {n: np.load(d / f"{n}.npy", mmap_mode="r") for n in set_names if n not in self.missing}
        pre = d / "_pre_cutoff.npy"
        self.pre = np.load(pre) if pre.is_file() else None

    def __call__(self, keys: set[str]) -> dict:
        if not keys:
            return {}
        if self.missing or self.pre is None:
            return {"_error": "sentence_index_missing:" + ",".join(self.missing or ["_pre_cutoff"])}
        q = np.unique(np.array([int(k, 16) for k in keys], dtype=np.uint64))
        if len(self.pre):
            pos = np.searchsorted(self.pre, q)
            pos[pos >= len(self.pre)] = 0
            q = q[self.pre[pos] != q]
        out = {}
        for name, arr in self.arrays.items():
            if not len(arr) or not len(q):
                continue
            pos = np.searchsorted(arr, q)
            pos[pos >= len(arr)] = 0
            hit = q[np.asarray(arr[pos]) == q]
            if len(hit):
                out[name] = {f"{int(v):016x}" for v in hit}
        return out
