"""Text decontamination of new test items against on-disk indexes (Stage 3 rules, reversed).

Stage 3 (``cybercti.data.dedup``) indexes the small "against" side (benchmarks and test splits) in
memory and streams train items through it. The gate checks a few thousand new items against about
3.5 million training rows (13 GB), so the large side is indexed once on disk and reused:

- per source file: sorted uint64 arrays of word 13-gram hashes (first 64 bits of the Stage 3
  96-bit fingerprint) with the row of their first occurrence, of exact-text digests, and of MinHash
  LSH band keys with (row, segment) references; row byte offsets for re-reading a candidate;
- per task: template 13-grams and 5-gram shingles of the task's frozen train, dev and test prompts
  (document frequency over 1%, at least 3 items, as Stage 3's per-file template rule), and template
  13-grams of its substantive answers.

Tokenisation, hashing, MinHash parameters (128 permutations, seed 42, 5-word shingles, Jaccard 0.8,
LSH 18 bands of 7 rows) and the substantive-answer rule are Stage 3's own functions.

Deliberate differences from Stage 3, recorded in the gate report:

- Training rows are not Items. Every text segment of a row is indexed: each message content and
  ``reasoning`` field of chat rows, the user text and the answer of Item rows, and every string of
  other rows (web seeds, pages). Assistant replies and reasoning are included, since rewrites and
  knowledge rows hold source text in the reply. 13-grams never cross a segment border.
- Training-side templates are per file (13-grams and shingles in more than 1% of the file's rows);
  the Stage 3 bridge rule (13-grams that span template shingles) is applied on the item side only.
- The item's answer gets the 13-gram check too when it is substantive (Stage 3 did this for t19
  only), with the task's answer templates removed.
- MinHash signatures are stored for segments of at most ``MAX_SHINGLES`` filtered shingles (a
  Jaccard of 0.8 needs lengths within a factor of 0.8; items above 0.8 x that bound are listed).

Run only through Slurm.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cybercti.data.dedup import (
    _LABEL_ONLY_ANSWER_KEYS,
    choose_lsh_params,
    compute_ngram_hashes,
    compute_shingle_hashes,
    extract_filtered_ngrams_and_shingles,
    extract_substantive_answer,
    extract_user_text,
    make_minhash_params,
    minhash_signature,
    normalize_exact,
    tokenize_for_ngrams,
    tokens_to_hashes,
)

NGRAM = 13
SHINGLE = 5
NUM_PERM = 128
SEED = 42
JACCARD = 0.8
MAX_DOC_FREQ = 0.01
ANSWER_MIN_CHARS = 80
ANSWER_MIN_WORDS = 10
MAX_SHINGLES = 20000
SAME_TASK_NGRAM_CONTAINMENT = 0.5
# A 13-gram-only hit with a counted source fails at containment >= 0.2 (orchestrator, Dec 10); below it
# the hit passes and is recorded as text_overlap_minor.
NGRAM_MIN_CONTAINMENT = 0.2
# Per-file template union (gate-v2). The first index wrote pooled per-task templates to task_templates/.
TEMPLATE_DIR = "task_templates_perfile"
# Files among the 31 benchmarks that are CyberCTI's own test sets: they take the frozen-test rule of
# their task (orchestrator rule of Dec 10: cross-task overlap with our test splits is reported only).
OWN_TEST_BENCHMARKS = {"t18_test": "t18", "sigmahq_t10_test": "t10", "sigmahq_t11_test": "t11"}
FROZEN_TASKS = "$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks"
BENCHMARKS = "$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks"
CVE_REJECTED = "CVE-2023-44354"
TECH_RE = re.compile(r"(?<![A-Za-z0-9])(T\d{4}(?:\.\d{3})?|TA\d{4})(?![A-Za-z0-9])")
CVE_44354_RE = re.compile(r"(?<![A-Za-z0-9])CVE[ _-]{0,3}2023[ _-]{1,3}44354(?![0-9])", re.IGNORECASE)
TASK_FILE_RE = re.compile(r"(t\d{2})_(train|dev|test)(\.clean)?\.jsonl$")
# Roles whose index keeps every (13-gram, row) pair; other roles keep only the first row of each 13-gram.
ALL_PAIRS_ROLES = ("benchmark", "frozen_test", "frozen_train_dev")
# Roles the gate knows; a source with another role is refused (fail closed).
KNOWN_ROLES = ("training", "web_seed", "frozen_train_dev", "benchmark", "frozen_test", "external_baseline")


def _u64(digest: bytes) -> int:
    return int.from_bytes(digest[:8], "little")


def exact_key(text: str) -> int:
    return _u64(hashlib.blake2b(normalize_exact(text).encode("utf-8"), digest_size=16).digest())


def band_keys(sig: np.ndarray, bands: int, rows: int) -> list[int]:
    return [_u64(hashlib.blake2b(bytes([bi]) + sig[bi * rows:(bi + 1) * rows].tobytes(), digest_size=8).digest())
            for bi in range(bands)]


def _df_threshold(n: int) -> int | None:
    if n < 3:
        return None
    return max(3, int(n * MAX_DOC_FREQ) + 1)


def _over(arrays: list[np.ndarray], threshold: int | None) -> np.ndarray:
    arrays = [a for a in arrays if len(a)]
    if threshold is None or not arrays:
        return np.empty(0, dtype=np.uint64)
    vals, counts = np.unique(np.concatenate(arrays), return_counts=True)
    return vals[counts >= threshold]


def _not_in(arr: np.ndarray, sorted_excl: np.ndarray) -> np.ndarray:
    if not len(sorted_excl) or not len(arr):
        return arr
    pos = np.searchsorted(sorted_excl, arr)
    pos[pos >= len(sorted_excl)] = 0
    return arr[sorted_excl[pos] != arr]


def _substantive_raw_answer(answer: str) -> str | None:
    """Stage 3's substantive-answer rule on a raw answer string (no Item object needed)."""
    try:
        parsed = json.loads(answer)
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict) and set(parsed) <= _LABEL_ONLY_ANSWER_KEYS:
        return None
    n = normalize_exact(answer)
    if len(n) < ANSWER_MIN_CHARS or len(tokenize_for_ngrams(n)) < ANSWER_MIN_WORDS:
        return None
    return n


def _present_in(grams: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    """The entries of ``grams`` that occur in the sorted array ``sorted_keys``."""
    if not len(sorted_keys) or not len(grams):
        return np.asarray(grams, dtype=np.uint64)[:0]
    pos = np.searchsorted(sorted_keys, grams)
    pos[pos >= len(sorted_keys)] = 0
    return grams[sorted_keys[pos] == grams]


def _best_rows(job) -> dict:
    """{(item index, kind): (shared 13-grams, row id)} of the best single row of one file.

    ``job`` is (path, {(item index, kind): (item id, sorted query 13-grams)}). Every row is read with
    all of its 13-grams (segments as at indexing, at most 255); a row with the item's own id is skipped.
    """
    path, wanted = job
    union = np.unique(np.concatenate([k for _, k in wanted.values()])) if wanted else np.empty(0, np.uint64)
    best: dict = {}
    if not len(union):
        return best
    with open(path, "rb") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = {"text": line.decode("utf-8", "replace")}
            parts = [compute_ngram_hashes(tokens_to_hashes(tokenize_for_ngrams(s)), NGRAM)[0]
                     for s in segments(row)[:255] if s]
            if not parts:
                continue
            shared = _present_in(np.unique(np.concatenate(parts)), union)
            if not len(shared):
                continue
            rid = row_id(row, line_no)
            for key, (item_id, keys) in wanted.items():
                if rid == item_id:
                    continue
                n = len(np.intersect1d(shared, keys, assume_unique=True))
                if n and n > best.get(key, (0, None))[0]:
                    best[key] = (n, rid)
    return best


def segments(row) -> list[str]:
    """Text segments of one row (see the module docstring)."""
    out: list[str] = []
    if isinstance(row, dict) and isinstance(row.get("prompt"), list) and "answer" in row:
        user = "\n".join(m.get("content", "") for m in row["prompt"]
                         if isinstance(m, dict) and m.get("role") == "user" and isinstance(m.get("content"), str))
        out.append(user)
        ans = row.get("answer")
        if isinstance(ans, str) and ans:
            out.append(ans)
        return out
    if isinstance(row, dict) and isinstance(row.get("messages"), list):
        for m in row["messages"]:
            if isinstance(m, dict):
                for k in ("content", "reasoning", "reasoning_content", "thinking"):
                    v = m.get(k)
                    if isinstance(v, str) and v:
                        out.append(v)
                    elif isinstance(v, list):
                        out.extend(p.get("text", "") for p in v if isinstance(p, dict) and isinstance(p.get("text"), str))
        for k in ("text", "system"):
            if isinstance(row.get(k), str) and row[k]:
                out.append(row[k])
        return out
    from cybercti.benchgate.subject import walk

    walk(row, out)
    return out


def row_id(row, line_no: int) -> str:
    if isinstance(row, dict):
        for k in ("id", "seed_id", "key", "doc_id"):
            if isinstance(row.get(k), (str, int)) and str(row[k]):
                return str(row[k])
    return f"line:{line_no}"


# ---------------------------------------------------------------------------
# Index build


def _sources(root: Path) -> list[dict]:
    """Every file to index: indexed sets (not reference), the 31 benchmarks, the frozen splits."""
    sets = json.loads((root / "subject_index" / "training_sets.json").read_text(encoding="utf-8"))
    out, seen = [], set()

    def add(path, group, role, task=None):
        real = os.path.realpath(path)
        if real in seen:
            for s in out:
                if s["real"] == real:
                    s["also_in"].append(group)
            return
        seen.add(real)
        out.append({"path": path, "real": real, "group": group, "role": role, "task": task, "also_in": []})

    for s in sets:
        if s["role"] == "reference" or s["name"] in ("frozen_train_dev", "frozen_test"):
            continue
        for p in s["paths"]:
            add(p, s["name"], s["role"])
    for p in sorted(glob.glob(f"{BENCHMARKS}/*.jsonl")):
        own = OWN_TEST_BENCHMARKS.get(Path(p).stem)
        add(p, "benchmark:" + Path(p).stem, "frozen_test" if own else "benchmark", own)
    for p in sorted(glob.glob(f"{FROZEN_TASKS}/t??_*.jsonl")) + sorted(
            glob.glob(f"{FROZEN_TASKS}/../cc_by_sa/tasks/t??_*.clean.jsonl")):
        m = TASK_FILE_RE.search(p)
        if not m:
            continue
        task, split, clean = m.group(1), m.group(2), m.group(3)
        if split == "test":
            add(p, f"frozen_test:{task}", "frozen_test", task)
        elif clean:
            add(p, "frozen_train_dev", "frozen_train_dev", task)
    for i, s in enumerate(out):
        s["file_id"] = (hashlib.sha1(s["real"].encode()).hexdigest()[:10] + "_"
                        + re.sub(r"[^A-Za-z0-9]+", "_", Path(s["path"]).stem)[:40])
    return out


_POST_TECH: set[str] = set()


def _index_file(job) -> dict:
    src, out_dir, post_tech = job
    t0 = time.time()
    a, b = make_minhash_params(NUM_PERM, SEED)
    bands, rows_per = choose_lsh_params(NUM_PERM, JACCARD)
    offsets: list[int] = []
    ids: list[str] = []
    row_ngrams: list[np.ndarray] = []
    row_shingles: list[np.ndarray] = []
    seg_shingles: list[tuple[int, int, np.ndarray]] = []
    ex_keys: list[int] = []
    ex_rows: list[int] = []
    block_rows: list[dict] = []
    n_tokens = 0
    with open(src["path"], "rb") as f:
        pos = 0
        line_no = 0
        for line in f:
            here = pos
            pos += len(line)
            line_no += 1
            if not line.strip():
                continue
            ridx = len(offsets)
            offsets.append(here)
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                row = {"text": line.decode("utf-8", "replace")}
            rid = row_id(row, line_no)
            ids.append(rid)
            segs = segments(row)
            ng_parts, sh_parts = [], []
            for si, text in enumerate(segs[:255]):
                if not text:
                    continue
                ex_keys.append(exact_key(text))
                ex_rows.append(ridx)
                toks = tokenize_for_ngrams(text)
                n_tokens += len(toks)
                wh = tokens_to_hashes(toks)
                h1, _ = compute_ngram_hashes(wh, NGRAM)
                sh = compute_shingle_hashes(wh, SHINGLE)
                ng_parts.append(h1)
                sh_parts.append(sh)
                if len(sh):
                    seg_shingles.append((ridx, si, sh))
            row_ngrams.append(np.unique(np.concatenate(ng_parts)) if ng_parts else np.empty(0, np.uint64))
            row_shingles.append(np.unique(np.concatenate(sh_parts)) if sh_parts else np.empty(0, np.uint64))
            if src["role"] not in ("benchmark", "frozen_test"):
                joined = "\n".join(segs)
                tech = sorted(set(TECH_RE.findall(joined)) & post_tech)
                cve = bool(CVE_44354_RE.search(joined))
                if tech or cve:
                    block_rows.append({"set": src["group"], "also_in": src["also_in"], "path": src["path"],
                                       "line": line_no, "row_id": rid, "post_cutoff_ids": tech,
                                       "cve_2023_44354": cve})
    n_rows = len(offsets)
    thr = _df_threshold(n_rows)
    tpl_ng = _over(row_ngrams, thr)
    tpl_sh = _over(row_shingles, thr)
    # 13-gram keys with the first row that holds them, templates removed.
    if row_ngrams:
        keys = np.concatenate(row_ngrams) if any(len(x) for x in row_ngrams) else np.empty(0, np.uint64)
        rows = np.repeat(np.arange(n_rows, dtype=np.uint32), [len(x) for x in row_ngrams])
    else:
        keys, rows = np.empty(0, np.uint64), np.empty(0, np.uint32)
    del row_ngrams, row_shingles
    keep = np.ones(len(keys), dtype=bool)
    if len(tpl_ng):
        pos_ = np.searchsorted(tpl_ng, keys)
        pos_[pos_ >= len(tpl_ng)] = 0
        keep = tpl_ng[pos_] != keys
    keys, rows = keys[keep], rows[keep]
    order = np.lexsort((rows, keys))
    keys, rows = keys[order], rows[order]
    first = np.ones(len(keys), dtype=bool)
    first[1:] = keys[1:] != keys[:-1]
    # Frozen and benchmark files keep every (key, row) pair, for self-match exclusion.
    if src["role"] not in ("benchmark", "frozen_test", "frozen_train_dev"):
        keys, rows = keys[first], rows[first]
    # MinHash LSH band keys per segment, on template-filtered shingles.
    bk, bref = [], []
    for ridx, si, sh in seg_shingles:
        shf = _not_in(sh, tpl_sh)
        if not len(shf) or len(shf) > MAX_SHINGLES:
            continue
        sig = minhash_signature(shf, a, b)
        ref = (ridx << 8) | si
        for k in band_keys(sig, bands, rows_per):
            bk.append(k)
            bref.append(ref)
    bk_a = np.array(bk, dtype=np.uint64)
    bref_a = np.array(bref, dtype=np.uint64)
    o = np.argsort(bk_a, kind="stable")
    ex_a = np.array(ex_keys, dtype=np.uint64)
    exr_a = np.array(ex_rows, dtype=np.uint32)
    o2 = np.argsort(ex_a, kind="stable")
    np.savez(out_dir / f"{src['file_id']}.npz", ng_keys=keys, ng_rows=rows, ex_keys=ex_a[o2], ex_rows=exr_a[o2],
             mh_keys=bk_a[o], mh_refs=bref_a[o], offsets=np.array(offsets, dtype=np.int64), tpl_sh=tpl_sh)
    (out_dir / f"{src['file_id']}.ids.json").write_text(json.dumps(ids), encoding="utf-8")
    if block_rows:
        with open(out_dir / f"{src['file_id']}.blocklist.jsonl", "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in block_rows)
    st = os.stat(src["path"])
    return {**src, "rows": n_rows, "tokens": n_tokens, "ngram_keys": len(keys),
            "template_ngrams": len(tpl_ng), "template_shingles": len(tpl_sh),
            "minhash_segments": int(len(bk_a) // max(1, bands)), "exact_keys": len(ex_a),
            "blocklist_rows": len(block_rows), "bytes": st.st_size,
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "seconds": round(time.time() - t0, 1), "indexed_at": time.strftime("%Y-%m-%d %H:%M:%S")}


def _task_templates(job) -> tuple[str, dict]:
    """Templates of one task: the union of each frozen file's own templates (train.clean, dev.clean,
    test), each with the Stage 3 per-file DF threshold. Stage 3 computes templates per file; pooling
    the files raised the threshold and kept NVD and VulDB boilerplate as content."""
    task, paths = job
    tpl_ng, tpl_sh, tpl_ans = set(), set(), set()
    items = answers = 0
    for p in paths:
        ng, sh, ans = [], [], []
        with open(p, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                user = "\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
                wh = tokens_to_hashes(tokenize_for_ngrams(user))
                ng.append(compute_ngram_hashes(wh, NGRAM)[0])
                sh.append(compute_shingle_hashes(wh, SHINGLE))
                sub = _substantive_raw_answer(row.get("answer", ""))
                if sub:
                    ans.append(compute_ngram_hashes(tokens_to_hashes(tokenize_for_ngrams(sub)), NGRAM)[0])
        thr = _df_threshold(len(ng))
        tpl_ng.update(_over(ng, thr).tolist())
        tpl_sh.update(_over(sh, thr).tolist())
        tpl_ans.update(_over(ans, _df_threshold(len(ans))).tolist())
        items += len(ng)
        answers += len(ans)
    arr = lambda s: np.array(sorted(s), dtype=np.uint64)
    return task, {"tpl_ng": arr(tpl_ng), "tpl_sh": arr(tpl_sh), "tpl_ans": arr(tpl_ans),
                  "items": items, "answers": answers}


def post_cutoff_technique_ids(attack_json: str, cutoff: str = "2025-07-01") -> dict[str, str]:
    """ATT&CK technique and tactic IDs whose object was created on or after the cutoff (20.1 dates)."""
    objs = json.load(open(attack_json, encoding="utf-8"))["objects"]  # noqa: SIM115
    out = {}
    for o in objs:
        if o.get("type") not in ("attack-pattern", "x-mitre-tactic"):
            continue
        ext = next((r.get("external_id") for r in o.get("external_references") or []
                    if r.get("source_name") == "mitre-attack"), None)
        if ext and str(o.get("created", ""))[:10] >= cutoff:
            out[ext] = str(o["created"])[:10]
    return out


def build_text_index(root: Path, cpus: int, only: list[str] | None = None, templates_only: bool = False) -> None:
    out_dir = root / "index"
    files_dir = out_dir / "files"
    files_dir.mkdir(parents=True, exist_ok=True)
    tpl_dir = out_dir / TEMPLATE_DIR
    write_tpl = not tpl_dir.exists()  # templates the gate has used are never rewritten
    if templates_only and not write_tpl:
        raise SystemExit(f"{tpl_dir} exists")
    tpl_dir.mkdir(exist_ok=True)
    attack = "$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs/attack/enterprise-attack.json"
    post = post_cutoff_technique_ids(attack)
    (out_dir / "post_cutoff_technique_ids.json").write_text(json.dumps(post, indent=1, sort_keys=True))
    srcs = _sources(root)
    if only:
        srcs = [s for s in srcs if s["group"] in only or s["file_id"] in only]
    srcs.sort(key=lambda s: -os.path.getsize(s["path"]))
    t0 = time.time()
    by_task = defaultdict(list)
    for p in sorted(glob.glob(f"{FROZEN_TASKS}/t??_*.jsonl")):
        m = TASK_FILE_RE.search(p)
        if m and (m.group(2) == "test" or m.group(3)):
            by_task[m.group(1)].append(p)
    records = []
    with Pool(cpus, maxtasksperchild=4) as pool:
        for task, tpl in pool.imap_unordered(_task_templates, sorted(by_task.items()) if write_tpl else []):
            np.savez(tpl_dir / f"{task}.npz", tpl_ng=tpl["tpl_ng"], tpl_sh=tpl["tpl_sh"], tpl_ans=tpl["tpl_ans"])
            print(f"templates {task}: items {tpl['items']} ng {len(tpl['tpl_ng'])} sh {len(tpl['tpl_sh'])} "
                  f"ans {len(tpl['tpl_ans'])}", flush=True)
        if templates_only:
            return
        jobs = [(s, files_dir, set(post)) for s in srcs]
        for rec in pool.imap_unordered(_index_file, jobs):
            records.append(rec)
            print(f"{rec['file_id']} {rec['group']}: rows {rec['rows']} ngrams {rec['ngram_keys']} "
                  f"mh {rec['minhash_segments']} block {rec['blocklist_rows']} {rec['seconds']}s", flush=True)
    manifest = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1),
                "params": {"ngram": NGRAM, "shingle": SHINGLE, "num_perm": NUM_PERM, "seed": SEED,
                           "jaccard": JACCARD, "max_doc_freq": MAX_DOC_FREQ, "max_shingles": MAX_SHINGLES,
                           "lsh": list(choose_lsh_params(NUM_PERM, JACCARD)),
                           "answer_min_chars": ANSWER_MIN_CHARS, "answer_min_words": ANSWER_MIN_WORDS},
                "files": sorted(records, key=lambda r: r["file_id"])}
    name = "manifest.json" if not only else f"manifest_partial_{time.strftime('%Y%m%dT%H%M%S')}.json"
    (out_dir / name).write_text(json.dumps(manifest, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------
# Query


class TextGate:
    """Check items against the on-disk text index."""

    def __init__(self, index_dir: Path) -> None:
        self.dir = Path(index_dir)
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        by_path = {f["path"]: f for f in self.manifest["files"]}
        self.partials = []
        for p in sorted(self.dir.glob("manifest_partial_*.json")):
            part = json.loads(p.read_text(encoding="utf-8"))
            self.partials.append(p.name)
            for f in part["files"]:
                by_path[f["path"]] = f
        self.files = sorted(by_path.values(), key=lambda f: f["file_id"])
        for f in self.files:
            own = OWN_TEST_BENCHMARKS.get(Path(f["path"]).stem)
            if f["role"] == "benchmark" and own:
                f["role"], f["task"], f["benchmark_role_was"] = "frozen_test", own, "benchmark"
        self.a, self.b = make_minhash_params(NUM_PERM, SEED)
        self.bands, self.rows_per = choose_lsh_params(NUM_PERM, JACCARD)
        self._tpl: dict[str, dict] = {}

    def describe(self) -> dict:
        return {"text_index": str(self.dir), "text_index_built": self.manifest["built"],
                "text_index_files": len(self.files), "params": self.manifest["params"]}

    def stale_files(self) -> list[str]:
        out = []
        for f in self.files:
            if not os.path.exists(f["path"]):
                out.append(f"missing {f['path']}")
                continue
            st = os.stat(f["path"])
            if st.st_size != f["bytes"] or time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)) != f["mtime"]:
                out.append(f"changed {f['path']}")
        return out

    def templates(self, task: str) -> dict:
        if task not in self._tpl:
            p = self.dir / TEMPLATE_DIR / f"{task}.npz"
            if p.is_file():
                z = np.load(p)
                self._tpl[task] = {"ng": frozenset(z["tpl_ng"].tolist()), "sh": frozenset(z["tpl_sh"].tolist()),
                                   "ans": np.sort(z["tpl_ans"]), "found": True}
            else:
                self._tpl[task] = {"ng": frozenset(), "sh": frozenset(), "ans": np.empty(0, np.uint64),
                                   "found": False}
        return self._tpl[task]

    def _query(self, item) -> dict:
        tpl = self.templates(item.task)
        user = extract_user_text(item)
        wh = tokens_to_hashes(tokenize_for_ngrams(user))
        h1, _h2, sh = extract_filtered_ngrams_and_shingles(
            wh, ngram=NGRAM, shingle_size=SHINGLE, template_ngrams=tpl["ng"], template_shingles=tpl["sh"])
        sub = extract_substantive_answer(item, min_chars=ANSWER_MIN_CHARS, min_words=ANSWER_MIN_WORDS)
        ans_ng = np.empty(0, np.uint64)
        if sub:
            ans_ng = _not_in(compute_ngram_hashes(tokens_to_hashes(tokenize_for_ngrams(sub)), NGRAM)[0], tpl["ans"])
        sig_keys = []
        if 0 < len(sh):
            sig_keys = band_keys(minhash_signature(sh, self.a, self.b), self.bands, self.rows_per)
        return {"id": item.id, "task": item.task, "ng": np.unique(h1), "ans_ng": np.unique(ans_ng), "sh": sh,
                "ex": exact_key(user), "ex_ans": exact_key(sub) if sub else None, "mh": sig_keys,
                "templates_found": tpl["found"]}

    def _counted_any_13gram(self, f: dict, task: str, kind: str, ratio: float | None) -> bool:
        """The Stage 3 rule: any shared non-template 13-gram with a counted source fails."""
        role = f["role"]
        if role not in KNOWN_ROLES:
            raise ValueError(f"{f.get('path')}: unknown source role {role!r}")
        if role in ("training", "web_seed", "frozen_train_dev", "benchmark"):
            return True
        if role == "frozen_test" and f["task"] == task:
            # A duplicate or near-duplicate of a frozen test item of the same task.
            if kind in ("exact", "exact_answer", "minhash"):
                return True
            return ratio is not None and ratio >= SAME_TASK_NGRAM_CONTAINMENT
        return False  # frozen test of another task, external baseline

    def _counted(self, f: dict, task: str, kind: str, ratio: float | None, jacc: float | None) -> bool:
        """The gate rule (orchestrator, Dec 10): as Stage 3, but a 13-gram hit counts only at containment
        >= NGRAM_MIN_CONTAINMENT. Exact and MinHash hits always count. Hits under the floor are minor."""
        if not self._counted_any_13gram(f, task, kind, ratio):
            return False
        if kind in ("ngram", "answer_ngram"):
            return ratio is not None and ratio >= NGRAM_MIN_CONTAINMENT
        return True

    def _segment_shingles(self, f: dict, offsets, ref: int, tpl_sh) -> np.ndarray | None:
        ridx, si = ref >> 8, ref & 0xFF
        with open(f["path"], "rb") as fh:
            fh.seek(int(offsets[ridx]))
            line = fh.readline()
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            row = {"text": line.decode("utf-8", "replace")}
        segs = segments(row)
        if si >= len(segs):
            return None
        sh = compute_shingle_hashes(tokens_to_hashes(tokenize_for_ngrams(segs[si])), SHINGLE)
        return _not_in(sh, tpl_sh)

    def check_items(self, items: list, cpus: int = 1) -> list[dict | None]:
        queries = [self._query(it) if it is not None else None for it in items]
        valid = [(i, q) for i, q in enumerate(queries) if q is not None]
        reasons: dict[int, list[dict]] = defaultdict(list)
        # Flatten the query keys once.
        def flat(field):
            ks, owners = [], []
            for i, q in valid:
                v = q[field]
                if isinstance(v, np.ndarray):
                    ks.append(v)
                    owners.append(np.full(len(v), i, dtype=np.int64))
                elif isinstance(v, list):
                    ks.append(np.array(v, dtype=np.uint64))
                    owners.append(np.full(len(v), i, dtype=np.int64))
                elif v is not None:
                    ks.append(np.array([v], dtype=np.uint64))
                    owners.append(np.array([i], dtype=np.int64))
            if not ks:
                return np.empty(0, np.uint64), np.empty(0, np.int64)
            return np.concatenate(ks), np.concatenate(owners)

        q_ng, o_ng = flat("ng")
        q_ans, o_ans = flat("ans_ng")
        q_ex, o_ex = flat("ex")
        q_exa, o_exa = flat("ex_ans")
        q_mh, o_mh = flat("mh")
        n_ng = {i: max(1, len(q["ng"])) for i, q in valid}
        recheck: dict[str, tuple[dict, list]] = {}
        for f in self.files:
            z = np.load(self.dir / "files" / f"{f['file_id']}.npz", mmap_mode="r")
            ids = None

            def rid(r):
                nonlocal ids
                if ids is None:
                    ids = json.loads((self.dir / "files" / f"{f['file_id']}.ids.json").read_text(encoding="utf-8"))  # noqa: B023
                return ids[int(r)]

            def lookup(keys_name, rows_name, q, owners):
                arr = z[keys_name]  # noqa: B023
                if not len(arr) or not len(q):
                    return []
                left = np.searchsorted(arr, q, side="left")
                right = np.searchsorted(arr, q, side="right")
                hit = np.flatnonzero(right > left)
                rows_arr = z[rows_name] if rows_name else None  # noqa: B023
                out = []
                for h in hit.tolist():
                    rows = [int(x) for x in np.asarray(rows_arr[left[h]:right[h]])] if rows_arr is not None else []
                    out.append((int(owners[h]), int(q[h]), rows))
                return out

            def not_self(i, rows):
                return [r for r in rows if rid(r) != queries[i]["id"]]

            # Exact matches.
            for kind, q, o in (("exact", q_ex, o_ex), ("exact_answer", q_exa, o_exa)):
                for i, key, rows in lookup("ex_keys", "ex_rows", q, o):
                    rows = not_self(i, rows)
                    if rows:
                        reasons[i].append(self._reason(f, kind, i, queries, rows[0], rid, key=key))
            # 13-gram matches on the prompt and on a substantive answer.
            for kind, q, o in (("ngram", q_ng, o_ng), ("answer_ngram", q_ans, o_ans)):
                per_item: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
                for i, key, rows in lookup("ng_keys", "ng_rows", q, o):
                    rows = not_self(i, rows)
                    for r in set(rows):
                        per_item[i][r].append(key)
                for i, by_row in per_item.items():
                    best_row, keys = max(by_row.items(), key=lambda kv: (len(kv[1]), -kv[0]))
                    denom = n_ng[i] if kind == "ngram" else max(1, len(queries[i]["ans_ng"]))
                    ratio = len(keys) / denom  # containment of the item in the best row
                    reason = self._reason(f, kind, i, queries, best_row, rid, key=min(keys),
                                          shared=len(keys), ratio=round(ratio, 4), rows_hit=len(by_row),
                                          shared_keys=[f"{k:016x}" for k in sorted(keys)[:64]])
                    reasons[i].append(reason)
                    if reason["minor"] and f["role"] not in ALL_PAIRS_ROLES:
                        # The index holds only the first row of each 13-gram here: recheck every row.
                        recheck.setdefault(f["file_id"], (f, []))[1].append((reason, i, kind, denom))
            # MinHash candidates, confirmed by exact Jaccard on the re-read segment.
            if len(q_mh) and len(z["mh_keys"]):
                cands: dict[int, set[int]] = defaultdict(set)
                arr = z["mh_keys"]
                left = np.searchsorted(arr, q_mh, side="left")
                right = np.searchsorted(arr, q_mh, side="right")
                refs = z["mh_refs"]
                for h in np.flatnonzero(right > left).tolist():
                    for ref in np.asarray(refs[left[h]:right[h]]).tolist():
                        cands[int(o_mh[h])].add(int(ref))
                offsets = z["offsets"]
                tpl_sh = np.asarray(z["tpl_sh"])
                for i, refset in cands.items():
                    sh = queries[i]["sh"]
                    best = None
                    for ref in sorted(refset):
                        if rid(ref >> 8) == queries[i]["id"]:
                            continue
                        other = self._segment_shingles(f, offsets, ref, tpl_sh)
                        if other is None or not len(other):
                            continue
                        inter = len(np.intersect1d(sh, other, assume_unique=True))
                        jac = inter / (len(sh) + len(other) - inter)
                        if jac >= JACCARD and (best is None or jac > best[0]):
                            best = (jac, ref >> 8)
                    if best:
                        reasons[i].append(self._reason(f, "minhash", i, queries, best[1], rid,
                                                       jaccard=round(best[0], 4)))
        self._recheck_rows(recheck, queries, cpus)
        out: list[dict | None] = []
        for i, q in enumerate(queries):
            if q is None:
                out.append(None)
                continue
            rs = sorted(reasons.get(i, []), key=lambda r: (not r["counted"], r["kind"], r["set"], r["file"]))
            long_item = len(q["sh"]) * JACCARD > MAX_SHINGLES * JACCARD * JACCARD
            out.append({"reasons": rs, "summary": {
                "prompt_ngrams": len(q["ng"]), "answer_ngrams": len(q["ans_ng"]),
                "prompt_shingles": len(q["sh"]), "task_templates_found": q["templates_found"],
                "minhash_coverage_incomplete": bool(long_item),
                "counted_text_reasons": sum(r["counted"] for r in rs),
                "fails_any_13gram_rule": any(r["counted_any_13gram"] for r in rs)},
                "text_overlap_minor": [{"set": r["set"], "file": r["file"], "kind": r["kind"],
                                        "containment": r["ratio"], "shared_13gram_hashes": r["shared_keys"]}
                                       for r in rs if r["minor"]]})
        return out

    def _recheck_rows(self, recheck: dict[str, tuple[dict, list]], queries: list, cpus: int = 1) -> None:
        """True best-row containment for 13-gram hits under the floor (PR #11 review, finding 1).

        A training or web_seed index keeps only the first row of each 13-gram, so the containment of
        the best row found there is a lower bound: an item held whole by a later row whose 13-grams
        first appeared across earlier rows looks minor. Every row of such a file is read again with all
        of its 13-grams (the file's templates stay out, since the query keeps only 13-grams the index
        holds). A reason whose true containment reaches the floor becomes counted; every rechecked
        reason records ``first_row_ratio`` and ``rows_rechecked``.
        """
        if not recheck:
            return
        jobs = []
        for _fid, (f, entries) in sorted(recheck.items()):
            z = np.load(self.dir / "files" / f"{f['file_id']}.npz", mmap_mode="r")
            index_keys = np.asarray(z["ng_keys"])
            wanted = {}
            for _reason, i, kind, _denom in entries:
                grams = queries[i]["ng"] if kind == "ngram" else queries[i]["ans_ng"]
                wanted[(i, kind)] = (queries[i]["id"], _present_in(grams, index_keys))
            jobs.append((f["path"], wanted))
        if cpus > 1 and len(jobs) > 1:
            with Pool(min(cpus, len(jobs))) as pool:
                found = pool.map(_best_rows, jobs)
        else:
            found = [_best_rows(j) for j in jobs]
        for (_fid, (f, entries)), best in zip(sorted(recheck.items()), found, strict=True):
            for reason, i, kind, denom in entries:
                shared, row = best.get((i, kind), (0, None))
                ratio = round(shared / denom, 4)
                reason["first_row_ratio"], reason["rows_rechecked"] = reason["ratio"], True
                if ratio > reason["ratio"]:
                    reason.update(ratio=ratio, shared=shared, row_id=row, first_row_id=reason["row_id"])
                    reason["counted"] = self._counted(f, queries[i]["task"], kind, ratio, None)
                    reason["minor"] = reason["counted_any_13gram"] and not reason["counted"]

    def _reason(self, f, kind, i, queries, row, rid, key=None, **kw) -> dict:
        ratio = kw.get("ratio")
        jac = kw.get("jaccard")
        r = {"check": "text", "kind": kind, "set": f["group"], "role": f["role"], "file": Path(f["path"]).name,
             "row_id": rid(row), "counted": self._counted(f, queries[i]["task"], kind, ratio, jac),
             "counted_any_13gram": self._counted_any_13gram(f, queries[i]["task"], kind, ratio)}
        r["minor"] = r["counted_any_13gram"] and not r["counted"]
        if key is not None:
            r["key"] = f"{key:016x}"
        r.update(kw)
        if f.get("also_in"):
            r["also_in"] = f["also_in"]
        return r
