"""Shared helpers for the Stage 4 mid-training corpus (branch B).

Used by ``stage4_midtrain_seeds.py``, ``stage4_midtrain_generate.py`` and
``stage4_midtrain_filter.py``. Run only through Slurm, never on the login node.

* ID extraction for the ID check (ATT&CK, CWE, CAPEC, CVE IDs).
* A 13-gram index over benchmark and CTI test items (user prompt and answer text),
  with per-file template removal at 1% document frequency as in
  ``cybercti.data.dedup`` (same tokeniser and hashes). The bridge rule of
  ``dedup.py`` is not applied, which makes this check slightly stricter.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from cybercti.data.dedup import (
    _template_df_threshold,
    compute_ngram_hashes,
    tokenize_for_ngrams,
    tokens_to_hashes,
)

NGRAM = 13
TEMPLATE_MAX_DOC_FREQ = 0.01

# ID patterns. Technique IDs keep their sub-technique suffix.
ID_PATTERNS: dict[str, re.Pattern[str]] = {
    "tactic": re.compile(r"(?<![A-Za-z0-9])TA\d{4}(?![0-9])"),
    "technique": re.compile(r"(?<![A-Za-z0-9])T\d{4}(?:\.\d{3})?(?![0-9])"),
    "mitigation": re.compile(r"(?<![A-Za-z0-9])M\d{4}(?![0-9])"),
    "group": re.compile(r"(?<![A-Za-z0-9])G\d{4}(?![0-9])"),
    "software": re.compile(r"(?<![A-Za-z0-9])S\d{4}(?![0-9])"),
    "campaign": re.compile(r"(?<![A-Za-z0-9])C\d{4}(?![0-9])"),
    "cwe": re.compile(r"(?<![A-Za-z0-9])CWE[-‐‑ ]?\d+(?![0-9])", re.IGNORECASE),
    "capec": re.compile(r"(?<![A-Za-z0-9])CAPEC[-‐‑ ]?\d+(?![0-9])", re.IGNORECASE),
    "cve": re.compile(r"(?<![A-Za-z0-9])CVE[-‐‑]\d{4}[-‐‑]\d{4,7}(?![0-9])", re.IGNORECASE),
}
CVE_RE = ID_PATTERNS["cve"]
_DASHES = re.compile(r"[‐‑ ]")


def norm_id(kind: str, raw: str) -> str:
    raw = _DASHES.sub("-", raw.strip()).upper()
    if kind in ("cwe", "capec"):
        prefix, num = re.match(r"([A-Z]+)-?(\d+)", raw).groups()  # type: ignore[union-attr]
        return f"{prefix}-{int(num)}"
    return raw


def extract_ids(text: str) -> set[str]:
    """All ATT&CK, CWE, CAPEC and CVE IDs in ``text``, normalised (``CWE-79``)."""
    out: set[str] = set()
    for kind, pat in ID_PATTERNS.items():
        for m in pat.finditer(text):
            out.add(norm_id(kind, m.group(0)))
    # "TA0001" also matches nothing else; "T1059" never matches tactic. Done.
    return out


def parent_technique(tid: str) -> str:
    return tid.split(".", 1)[0]


def expand_allowed(ids: Iterable[str]) -> set[str]:
    """Allowed IDs plus the parent of every allowed sub-technique."""
    out = set(ids)
    for i in list(out):
        if i.startswith("T") and "." in i:
            out.add(parent_technique(i))
    return out


# ---------------------------------------------------------------------------
# 13-gram index
# ---------------------------------------------------------------------------


def item_text(obj: dict[str, Any]) -> str:
    """User prompt text plus the answer of one Item-format row."""
    parts = [
        str(m.get("content", ""))
        for m in obj.get("prompt", []) or []
        if m.get("role") == "user"
    ]
    ans = obj.get("answer")
    if ans is not None:
        parts.append(ans if isinstance(ans, str) else json.dumps(ans, ensure_ascii=False))
    return "\n".join(parts)


# CVSS vectors ("CVSS:3.1/AV:N/AC:L/..." or bare "AV:N/AC:L/..."): label strings that
# benchmark options and our CVSS answers share. Replaced by one token on both sides.
CVSS_VECTOR_RE = re.compile(
    r"(?:CVSS:\d\.\d/)?(?:[A-Z]{1,3}:[A-Z]{1,2}/){3,}[A-Z]{1,3}:[A-Z]{1,2}"
)


def mask_vectors(text: str) -> str:
    return CVSS_VECTOR_RE.sub(" cvssvector ", text)


def text_ngrams(text: str, mask: bool = True) -> np.ndarray:
    wh = tokens_to_hashes(tokenize_for_ngrams(mask_vectors(text) if mask else text))
    h1, _ = compute_ngram_hashes(wh, NGRAM)
    return h1


def catalog_label_ngrams(catalog_dir: Path) -> np.ndarray:
    """13-grams made only of catalog labels: an ID with its official name.

    Formats "<ID> <name>", "<name> (<ID>)" and the name alone, for every CWE, CAPEC
    and ATT&CK (technique, "Parent: Sub" technique, tactic, mitigation, software,
    group) entry. Benchmarks list these labels as answer options; a shared label is
    catalog vocabulary, not shared text, so these 13-grams are left out of the index.
    """
    import xml.etree.ElementTree as ET

    labels: list[tuple[str, str]] = []
    for name, tag_set, prefix in (
        ("cwe/cwec_latest.xml", ("Weakness", "Category", "View"), "CWE"),
        ("capec/capec_latest.xml", ("Attack_Pattern", "Category"), "CAPEC"),
    ):
        for e in ET.parse(catalog_dir / name).getroot().iter():
            if e.tag.rsplit("}", 1)[-1] in tag_set and e.attrib.get("ID") and e.attrib.get("Name"):
                labels.append((f"{prefix}-{int(e.attrib['ID'])}", e.attrib["Name"]))
    objs = json.loads((catalog_dir / "attack" / "enterprise-attack.json").read_text(encoding="utf-8"))["objects"]
    by_id = {}
    for o in objs:
        for ref in o.get("external_references", []) or []:
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id") and o.get("name"):
                by_id[str(ref["external_id"])] = o["name"]
    for eid, name in by_id.items():
        labels.append((eid, name))
        if "." in eid and eid.split(".")[0] in by_id:
            labels.append((eid, f"{by_id[eid.split('.')[0]]}: {name}"))
    out = []
    for eid, name in labels:
        for s in (f"{eid} {name}", f"{name} ({eid})", name, f"{eid}: {name}"):
            h = text_ngrams(s)
            if len(h):
                out.append(h)
    return np.unique(np.concatenate(out)) if out else np.empty(0, dtype=np.uint64)


def _file_ngrams(job: tuple[str, bool]) -> tuple[str, np.ndarray, int, int]:
    path, mask = job
    per_item: list[np.ndarray] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            per_item.append(text_ngrams(item_text(json.loads(line)), mask))
    n = len(per_item)
    nonempty = [a for a in per_item if len(a)]
    if not nonempty:
        return path, np.empty(0, dtype=np.uint64), n, 0
    merged = np.concatenate(nonempty)
    vals, counts = np.unique(merged, return_counts=True)
    thr = _template_df_threshold(n, TEMPLATE_MAX_DOC_FREQ)
    n_tpl = 0
    if thr is not None:
        tpl = counts >= thr
        n_tpl = int(tpl.sum())
        vals = vals[~tpl]
    return path, vals, n, n_tpl


class NgramIndex:
    """Sorted 13-gram hashes of the against files, with the file each came from."""

    def __init__(
        self, paths: list[Path], workers: int = 1, exclude: np.ndarray | None = None, mask: bool = True
    ) -> None:
        self.files = [str(p) for p in paths]
        self.mask = mask
        jobs = [(p, mask) for p in self.files]
        if workers > 1:
            import multiprocessing as mp

            with mp.get_context("fork").Pool(workers) as pool:
                results = pool.map(_file_ngrams, jobs, chunksize=1)
        else:
            results = [_file_ngrams(j) for j in jobs]
        keys, fidx = [], []
        self.stats: dict[str, dict[str, int]] = {}
        for i, (path, vals, n, n_tpl) in enumerate(results):
            keys.append(vals)
            fidx.append(np.full(len(vals), i, dtype=np.int16))
            self.stats[Path(path).name] = {
                "items": n,
                "ngrams": len(vals),
                "template_ngrams_dropped": n_tpl,
            }
        k = np.concatenate(keys) if keys else np.empty(0, dtype=np.uint64)
        f = np.concatenate(fidx) if fidx else np.empty(0, dtype=np.int16)
        self.label_ngrams_excluded = 0
        if exclude is not None and len(exclude):
            keep = ~np.isin(k, exclude)
            self.label_ngrams_excluded = int((~keep).sum())
            k, f = k[keep], f[keep]
        order = np.argsort(k, kind="stable")
        self.keys = k[order]
        self.fidx = f[order]

    def matches(self, text: str) -> list[str]:
        """Names of the against files that share a 13-gram with ``text``."""
        h = text_ngrams(text, self.mask)
        if len(h) == 0 or len(self.keys) == 0:
            return []
        pos = np.searchsorted(self.keys, h)
        pos[pos >= len(self.keys)] = len(self.keys) - 1
        hit = self.keys[pos] == h
        if not hit.any():
            return []
        files: set[str] = set()
        for hv in h[hit]:
            lo = np.searchsorted(self.keys, hv, side="left")
            hi = np.searchsorted(self.keys, hv, side="right")
            for fi in set(self.fidx[lo:hi].tolist()):
                files.add(Path(self.files[fi]).name)
        return sorted(files)


def against_paths(benchmarks_dir: Path, tasks_dir: Path) -> list[Path]:
    """Every benchmark file and every CTI test file of the frozen Stage 3 data."""
    bench = sorted(benchmarks_dir.glob("*.jsonl"))
    tests = sorted(tasks_dir.glob("*_test.jsonl"))
    # An empty directory or a wrong path must fail, never build an empty decontamination index.
    if not bench:
        raise FileNotFoundError(f"no benchmark files (*.jsonl) in {benchmarks_dir}")
    if not tests:
        raise FileNotFoundError(f"no CTI test files (*_test.jsonl) in {tasks_dir}")
    return bench + tests


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def git_state(repo: Path) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty_files": [l for l in run("status", "--porcelain").splitlines() if l],
    }


def sha256_path(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_utc() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


# Names the Stage 4 orchestrator reuses for the SFT decontamination (approved Dec 5):
#   mask_cvss(text)              -> text with CVSS vectors replaced by one token
#   label_ngram_hashes(catalogs) -> sorted uint64 13-gram hashes to leave out of an index
#   NgramIndex(paths, workers, exclude=label_ngram_hashes(dir)).matches(text)
mask_cvss = mask_vectors
label_ngram_hashes = catalog_label_ngrams
