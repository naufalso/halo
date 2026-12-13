"""Deduplication and contamination reporting for CyberCTI datasets.

Checks training items against benchmark and test items (and within the train
split) using three normalized checks after per-file template boilerplate removal:
1. Exact normalized-text match on user prompt text (and substantive answers).
2. Word 13-gram overlap after dropping per-file template n-grams (>1% DF).
3. NumPy MinHash + banded LSH on word 5-gram shingles, confirmed by exact
   Jaccard similarity on the filtered shingle sets.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import math
import multiprocessing
import random
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cybercti.provenance import git_info, sha256_file
from cybercti.schema import Item

_WORD_RE = re.compile(r"[^\W_]+")
_WS_RE = re.compile(r"\s+")

_BASE1 = np.uint64(0x9E3779B97F4A7C15)
_BASE2 = np.uint64(0xD6E8FEB86659FD93)
_SPLITMIX_C1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_C2 = np.uint64(0x94D049BB133111EB)
_MINHASH_PRIME = np.uint64(4294967291)  # 2**32 - 5, largest 32-bit prime

_LABEL_ONLY_ANSWER_KEYS = frozenset(
    {
        "technique",
        "tactics",
        "cwe",
        "vector",
        "mitigations",
        "groups",
        "capec",
        "choice",
        "should_refuse",
        "instruction_id_list",
        "kwargs",
    }
)

_REASON_PRIORITY = {
    "exact": 0,
    "exact_answer": 1,
    "ngram": 2,
    "minhash": 3,
    "train_exact": 4,
    "train_exact_answer": 5,
}

_WORD_HASH_CACHE: dict[str, int] = {}
_WORKER_STATE: dict[str, Any] = {}


@dataclass(frozen=True)
class TemplateStats:
    """Per-file template filtering summary."""

    file: str
    n_items: int
    template_ngrams: frozenset[int]
    template_shingles: frozenset[int]
    template_ngrams_dropped: int
    template_shingles_dropped: int


@dataclass
class AgainstIndex:
    """Compact, read-only index of benchmark and test items for worker lookup."""

    against_files: list[str]
    resolved_files: list[Path]
    item_file_idx: np.ndarray  # int32 [n_against]
    item_ids: list[str]
    exact_prompt: dict[bytes, list[int]]
    exact_answer: dict[bytes, list[int]]
    ngram_keys: np.ndarray  # uint64 sorted
    ngram_tags: np.ndarray  # uint32 aligned with ngram_keys
    ngram_vals: np.ndarray  # int32 against_idx aligned with ngram_keys
    against_ngram_counts: np.ndarray  # int32 [n_against]
    shingle_data: np.ndarray  # uint64 CSR concatenated sorted unique shingles
    shingle_offsets: np.ndarray  # int64 [n_against + 1]
    lsh_tables: list[dict[bytes, int | tuple[int, ...]]]
    template_stats: list[TemplateStats]


def resolve_input_files(patterns: list[str]) -> list[Path]:
    """Expand file paths and globs into a sorted, deduplicated list of Paths."""
    seen: set[Path] = set()
    resolved: list[Path] = []
    for pattern in patterns:
        if glob.has_magic(pattern):
            matches = sorted(glob.glob(pattern, recursive=True))
            if not matches:
                raise FileNotFoundError(f"No files matched pattern: {pattern}")
            candidates = [Path(m) for m in matches if Path(m).is_file()]
            if not candidates:
                raise FileNotFoundError(f"No regular files matched pattern: {pattern}")
        else:
            p = Path(pattern)
            if not p.is_file():
                raise FileNotFoundError(f"Input file not found: {pattern}")
            candidates = [p]
        for cand in candidates:
            real = cand.resolve()
            if real not in seen:
                seen.add(real)
                resolved.append(cand)
    return sorted(resolved, key=lambda p: str(p))


def extract_user_text(item: Item) -> str:
    """Concatenate user message contents, ignoring system and assistant messages."""
    parts = [msg.content for msg in item.prompt if msg.role == "user"]
    return "\n".join(parts)


def normalize_exact(text: str) -> str:
    """Apply NFKC, lowercase, and whitespace collapse for exact text matching."""
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text)
    return _WS_RE.sub(" ", text.lower()).strip()


def tokenize_for_ngrams(text: str) -> list[str]:
    """Apply NFKC, lowercase, punctuation stripping, and word tokenization."""
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text)
    return _WORD_RE.findall(text.lower())


def extract_substantive_answer(
    item: Item, *, min_chars: int = 80, min_words: int = 10
) -> str | None:
    """Return normalized answer text only when the answer is substantive prose or rules."""
    parsed = item.parsed_answer()
    if set(parsed.keys()).issubset(_LABEL_ONLY_ANSWER_KEYS):
        return None
    norm = normalize_exact(item.answer)
    if len(norm) < min_chars:
        return None
    if len(tokenize_for_ngrams(norm)) < min_words:
        return None
    return norm


def _digest_16(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _hash_word(word: str) -> int:
    val = _WORD_HASH_CACHE.get(word)
    if val is None:
        val = int.from_bytes(
            hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(), "little"
        )
        if len(_WORD_HASH_CACHE) < 500_000:
            _WORD_HASH_CACHE[word] = val
    return val


def tokens_to_hashes(tokens: list[str]) -> np.ndarray:
    """Map word tokens deterministically to a uint64 NumPy array."""
    if not tokens:
        return np.empty(0, dtype=np.uint64)
    return np.fromiter(
        (_hash_word(t) for t in tokens), dtype=np.uint64, count=len(tokens)
    )


def _splitmix64_vec(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x ^ (x >> np.uint64(30))
        z = z * _SPLITMIX_C1
        z = z ^ (z >> np.uint64(27))
        z = z * _SPLITMIX_C2
        z = z ^ (z >> np.uint64(31))
    return z


def _compute_raw_ngram_hashes(
    word_hashes: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute positional 96-bit (uint64 h1, uint32 h2) hashes for word k-grams."""
    n = len(word_hashes)
    if n < k or k <= 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint32)
    num_ngrams = n - k + 1
    with np.errstate(over="ignore"):
        h1 = word_hashes[:num_ngrams].copy()
        h2 = word_hashes[:num_ngrams].copy()
        for j in range(1, k):
            sl = word_hashes[j : j + num_ngrams]
            h1 = (h1 * _BASE1) ^ sl
            h2 = (h2 * _BASE2) ^ sl
        h1 = _splitmix64_vec(h1)
        h2_u32 = (_splitmix64_vec(h2) >> np.uint64(32)).astype(np.uint32)
    return h1, h2_u32


def _compute_raw_shingle_hashes(word_hashes: np.ndarray, k: int) -> np.ndarray:
    """Compute positional uint64 hashes for word k-gram shingles."""
    n = len(word_hashes)
    if n < k or k <= 0:
        return np.empty(0, dtype=np.uint64)
    num_ngrams = n - k + 1
    with np.errstate(over="ignore"):
        h1 = word_hashes[:num_ngrams].copy()
        for j in range(1, k):
            h1 = (h1 * _BASE1) ^ word_hashes[j : j + num_ngrams]
        h1 = _splitmix64_vec(h1)
    return h1


def _dedup_ngram_pairs(h1: np.ndarray, h2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num_ngrams = len(h1)
    if num_ngrams <= 1:
        return h1, h2
    order = np.lexsort((h2, h1))
    h1_s = h1[order]
    h2_s = h2[order]
    keep = np.empty(num_ngrams, dtype=bool)
    keep[0] = True
    keep[1:] = (h1_s[1:] != h1_s[:-1]) | (h2_s[1:] != h2_s[:-1])
    return h1_s[keep], h2_s[keep]


def compute_ngram_hashes(
    word_hashes: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unique 96-bit (uint64 h1, uint32 h2) fingerprints for word k-grams."""
    h1, h2_u32 = _compute_raw_ngram_hashes(word_hashes, k)
    return _dedup_ngram_pairs(h1, h2_u32)


def compute_shingle_hashes(word_hashes: np.ndarray, k: int) -> np.ndarray:
    """Compute sorted unique uint64 hashes for word k-gram shingles."""
    raw_sh = _compute_raw_shingle_hashes(word_hashes, k)
    return np.unique(raw_sh) if len(raw_sh) > 0 else raw_sh


def extract_filtered_ngrams_and_shingles(
    word_hashes: np.ndarray,
    *,
    ngram: int,
    shingle_size: int,
    template_ngrams: frozenset[int],
    template_shingles: frozenset[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract template-filtered unique k-grams and 5-gram shingles for one item.

    Also drops k-grams that bridge across short (< k tokens) template boilerplate
    by counting token positions covered by template_shingles.
    """
    raw_sh = _compute_raw_shingle_hashes(word_hashes, shingle_size)
    if template_shingles and len(raw_sh) > 0:
        sh_is_tpl = np.fromiter(
            (int(v) in template_shingles for v in raw_sh.tolist()),
            dtype=bool,
            count=len(raw_sh),
        )
        sh_filtered = np.unique(raw_sh[~sh_is_tpl])
        tok_is_tpl = np.zeros(len(word_hashes), dtype=bool)
        for d in range(shingle_size):
            tok_is_tpl[d : d + len(raw_sh)] |= sh_is_tpl
    else:
        sh_filtered = np.unique(raw_sh) if len(raw_sh) > 0 else raw_sh
        tok_is_tpl = None

    raw_h1, raw_h2 = _compute_raw_ngram_hashes(word_hashes, ngram)
    if len(raw_h1) == 0:
        return raw_h1, raw_h2, sh_filtered

    keep = np.ones(len(raw_h1), dtype=bool)
    if tok_is_tpl is not None:
        bridge_threshold = min(ngram, max(shingle_size + 1, math.ceil(ngram * 0.45)))
        cs = np.empty(len(word_hashes) + 1, dtype=np.int32)
        cs[0] = 0
        np.cumsum(tok_is_tpl, dtype=np.int32, out=cs[1:])
        tpl_tok_counts = cs[ngram:] - cs[:-ngram]
        keep &= tpl_tok_counts < bridge_threshold
    if template_ngrams:
        keep &= np.fromiter(
            (int(v) not in template_ngrams for v in raw_h1.tolist()),
            dtype=bool,
            count=len(raw_h1),
        )

    uniq_h1, uniq_h2 = _dedup_ngram_pairs(raw_h1[keep], raw_h2[keep])
    return uniq_h1, uniq_h2, sh_filtered


def make_minhash_params(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic (a, b) permutation parameters in uint64."""
    if num_perm <= 0:
        raise ValueError(f"num_perm must be positive, got {num_perm}")
    rng = np.random.default_rng(seed)
    a = rng.integers(1, int(_MINHASH_PRIME), size=num_perm, dtype=np.uint64)
    b = rng.integers(0, int(_MINHASH_PRIME), size=num_perm, dtype=np.uint64)
    return a, b


def minhash_signature(shingles: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute a deterministic uint32 MinHash signature for sorted unique shingles."""
    num_perm = len(a)
    if len(shingles) == 0:
        return np.full(num_perm, int(_MINHASH_PRIME), dtype=np.uint32)
    sig = np.full(num_perm, _MINHASH_PRIME, dtype=np.uint64)
    chunk = 4096
    for start in range(0, len(shingles), chunk):
        x = (shingles[start : start + chunk] % _MINHASH_PRIME)[:, None]
        vals = (x * a[None, :] + b[None, :]) % _MINHASH_PRIME
        sig = np.minimum(sig, vals.min(axis=0))
    return sig.astype(np.uint32)


def choose_lsh_params(
    num_perm: int, threshold: float, target_recall: float = 0.95
) -> tuple[int, int]:
    """Pick (bands, rows_per_band) maximizing rows while reaching target recall."""
    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    for r in range(num_perm, 0, -1):
        b = num_perm // r
        if b < 1:
            continue
        recall = 1.0 - (1.0 - (threshold**r)) ** b
        if recall >= target_recall:
            return b, r
    return num_perm, 1


def _template_df_threshold(n_items: int, max_doc_freq: float) -> int | None:
    if max_doc_freq >= 1.0 or n_items < 3:
        return None
    if max_doc_freq <= 0.0:
        return 1
    # Floor at 3 items so small files (<100 items) never drop unique content or pairs.
    return max(3, int(n_items * max_doc_freq) + 1)


def _iter_jsonl_items(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                yield Item.model_validate_json(stripped)
            except Exception as exc:
                raise ValueError(f"Invalid item at {path}:{line_no}: {exc}") from exc


def _count_nonempty_lines(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if raw_line.strip():
                count += 1
    return count


def _count_df_over_threshold(
    arrays: list[np.ndarray], threshold: int
) -> frozenset[int]:
    nonempty = [arr for arr in arrays if len(arr) > 0]
    if not nonempty:
        return frozenset()
    merged = np.concatenate(nonempty)
    vals, counts = np.unique(merged, return_counts=True)
    return frozenset(int(v) for v in vals[counts >= threshold])


def find_template_hashes(
    path: Path,
    *,
    ngram: int,
    shingle_size: int,
    max_doc_freq: float,
    chunk_size: int = 10_000,
    small_file_limit: int = 20_000,
) -> TemplateStats:
    """Identify per-file template n-grams and 5-gram shingles exceeding max_doc_freq.

    For files larger than small_file_limit, uses an exact two-pass pigeonhole
    streaming algorithm so peak memory stays bounded even at 1M+ items.
    """
    n_items = _count_nonempty_lines(path)
    threshold = _template_df_threshold(n_items, max_doc_freq)
    if threshold is None or n_items == 0:
        return TemplateStats(
            file=str(path),
            n_items=n_items,
            template_ngrams=frozenset(),
            template_shingles=frozenset(),
            template_ngrams_dropped=0,
            template_shingles_dropped=0,
        )

    if n_items <= small_file_limit:
        ng_list: list[np.ndarray] = []
        sh_list: list[np.ndarray] = []
        for item in _iter_jsonl_items(path):
            tokens = tokenize_for_ngrams(extract_user_text(item))
            wh = tokens_to_hashes(tokens)
            h1, _ = compute_ngram_hashes(wh, ngram)
            sh = compute_shingle_hashes(wh, shingle_size)
            ng_list.append(h1)
            sh_list.append(sh)
        tpl_ng = _count_df_over_threshold(ng_list, threshold)
        tpl_sh = _count_df_over_threshold(sh_list, threshold)
        return TemplateStats(
            file=str(path),
            n_items=n_items,
            template_ngrams=tpl_ng,
            template_shingles=tpl_sh,
            template_ngrams_dropped=len(tpl_ng),
            template_shingles_dropped=len(tpl_sh),
        )

    num_chunks = math.ceil(n_items / chunk_size)
    min_chunk_df = max(1, math.ceil(threshold / num_chunks))
    cand_ng: set[int] = set()
    cand_sh: set[int] = set()

    ng_buf: list[np.ndarray] = []
    sh_buf: list[np.ndarray] = []
    for item in _iter_jsonl_items(path):
        tokens = tokenize_for_ngrams(extract_user_text(item))
        wh = tokens_to_hashes(tokens)
        h1, _ = compute_ngram_hashes(wh, ngram)
        sh = compute_shingle_hashes(wh, shingle_size)
        ng_buf.append(h1)
        sh_buf.append(sh)
        if len(ng_buf) >= chunk_size:
            cand_ng.update(_count_df_over_threshold(ng_buf, min_chunk_df))
            cand_sh.update(_count_df_over_threshold(sh_buf, min_chunk_df))
            ng_buf.clear()
            sh_buf.clear()
    if ng_buf:
        cand_ng.update(_count_df_over_threshold(ng_buf, min_chunk_df))
        cand_sh.update(_count_df_over_threshold(sh_buf, min_chunk_df))
        ng_buf.clear()
        sh_buf.clear()

    if not cand_ng and not cand_sh:
        return TemplateStats(
            file=str(path),
            n_items=n_items,
            template_ngrams=frozenset(),
            template_shingles=frozenset(),
            template_ngrams_dropped=0,
            template_shingles_dropped=0,
        )

    ng_counts: dict[int, int] = dict.fromkeys(cand_ng, 0)
    sh_counts: dict[int, int] = dict.fromkeys(cand_sh, 0)
    for item in _iter_jsonl_items(path):
        tokens = tokenize_for_ngrams(extract_user_text(item))
        wh = tokens_to_hashes(tokens)
        if cand_ng:
            h1, _ = compute_ngram_hashes(wh, ngram)
            for hv in h1.tolist():
                if hv in ng_counts:
                    ng_counts[hv] += 1
        if cand_sh:
            sh = compute_shingle_hashes(wh, shingle_size)
            for hv in sh.tolist():
                if hv in sh_counts:
                    sh_counts[hv] += 1

    tpl_ng = frozenset(k for k, c in ng_counts.items() if c >= threshold)
    tpl_sh = frozenset(k for k, c in sh_counts.items() if c >= threshold)
    return TemplateStats(
        file=str(path),
        n_items=n_items,
        template_ngrams=tpl_ng,
        template_shingles=tpl_sh,
        template_ngrams_dropped=len(tpl_ng),
        template_shingles_dropped=len(tpl_sh),
    )


def _inspect_train_splits(
    train_paths: list[Path], against_paths: list[Path]
) -> tuple[list[Path], list[Path], dict[Path, bool]]:
    """Separate pure-test files passed under --train into against_paths.

    Returns (filtered_train_paths, merged_against_paths, is_mixed_map).
    """
    against_seen = {p.resolve() for p in against_paths}
    merged_against = list(against_paths)
    kept_train: list[Path] = []
    mixed_files: dict[Path, bool] = {}

    for path in train_paths:
        splits: set[str] = set()
        for item in _iter_jsonl_items(path):
            splits.add(item.split)
            if len(splits) > 1 and "test" in splits:
                break
        real = path.resolve()
        if splits == {"test"}:
            if real not in against_seen:
                against_seen.add(real)
                merged_against.append(path)
            continue
        if "test" in splits:
            if real not in against_seen:
                against_seen.add(real)
                merged_against.append(path)
            mixed_files[real] = True
        else:
            mixed_files[real] = False
        kept_train.append(path)

    return kept_train, merged_against, mixed_files


def build_against_index(
    against_paths: list[Path],
    *,
    ngram: int,
    shingle_size: int,
    num_perm: int,
    threshold_jaccard: float,
    max_doc_freq: float,
    exact_answer_min_chars: int,
    exact_answer_min_words: int,
    seed: int,
    mixed_only_test_files: set[Path] | None = None,
) -> tuple[AgainstIndex, np.ndarray, np.ndarray, int, int]:
    """Load all against files and build exact, 13-gram, and MinHash LSH indices."""
    a, b = make_minhash_params(num_perm, seed)
    lsh_bands, lsh_rows = choose_lsh_params(num_perm, threshold_jaccard)

    against_files = [str(p) for p in against_paths]
    resolved_files = [p.resolve() for p in against_paths]
    item_file_idx_list: list[int] = []
    item_ids: list[str] = []
    exact_prompt: dict[bytes, list[int]] = defaultdict(list)
    exact_answer: dict[bytes, list[int]] = defaultdict(list)

    ng_h1_chunks: list[np.ndarray] = []
    ng_h2_chunks: list[np.ndarray] = []
    ng_idx_chunks: list[np.ndarray] = []
    against_ng_counts: list[int] = []

    sh_chunks: list[np.ndarray] = []
    sh_offsets: list[int] = [0]
    sh_cursor = 0

    lsh_raw: list[dict[bytes, list[int]]] = [
        defaultdict(list) for _ in range(lsh_bands)
    ]
    template_stats: list[TemplateStats] = []

    mixed_set = mixed_only_test_files or set()
    against_idx = 0

    for file_idx, path in enumerate(against_paths):
        tstats = find_template_hashes(
            path,
            ngram=ngram,
            shingle_size=shingle_size,
            max_doc_freq=max_doc_freq,
        )
        template_stats.append(tstats)
        only_test_split = path.resolve() in mixed_set

        for item in _iter_jsonl_items(path):
            if only_test_split and item.split != "test":
                continue

            user_text = extract_user_text(item)
            p_digest = _digest_16(normalize_exact(user_text))
            exact_prompt[p_digest].append(against_idx)

            sub_ans = extract_substantive_answer(
                item, min_chars=exact_answer_min_chars, min_words=exact_answer_min_words
            )
            if sub_ans is not None:
                exact_answer[_digest_16(sub_ans)].append(against_idx)

            tokens = tokenize_for_ngrams(user_text)
            wh = tokens_to_hashes(tokens)
            h1, h2, sh = extract_filtered_ngrams_and_shingles(
                wh,
                ngram=ngram,
                shingle_size=shingle_size,
                template_ngrams=tstats.template_ngrams,
                template_shingles=tstats.template_shingles,
            )
            against_ng_counts.append(len(h1))
            if len(h1) > 0:
                ng_h1_chunks.append(h1)
                ng_h2_chunks.append(h2)
                ng_idx_chunks.append(np.full(len(h1), against_idx, dtype=np.int32))

            sh_chunks.append(sh)
            sh_cursor += len(sh)
            sh_offsets.append(sh_cursor)

            if len(sh) > 0:
                sig = minhash_signature(sh, a, b)
                for bi in range(lsh_bands):
                    band_key = sig[bi * lsh_rows : (bi + 1) * lsh_rows].tobytes()
                    lsh_raw[bi][band_key].append(against_idx)

            item_file_idx_list.append(file_idx)
            item_ids.append(item.id)
            against_idx += 1

    if ng_h1_chunks:
        all_h1 = np.concatenate(ng_h1_chunks)
        all_h2 = np.concatenate(ng_h2_chunks)
        all_vals = np.concatenate(ng_idx_chunks)
        order = np.lexsort((all_vals, all_h2, all_h1))
        ngram_keys = all_h1[order]
        ngram_tags = all_h2[order]
        ngram_vals = all_vals[order]
    else:
        ngram_keys = np.empty(0, dtype=np.uint64)
        ngram_tags = np.empty(0, dtype=np.uint32)
        ngram_vals = np.empty(0, dtype=np.int32)

    shingle_data = (
        np.concatenate(sh_chunks) if sh_chunks else np.empty(0, dtype=np.uint64)
    )
    lsh_tables: list[dict[bytes, int | tuple[int, ...]]] = []
    for raw_tbl in lsh_raw:
        compact: dict[bytes, int | tuple[int, ...]] = {}
        for k, v in raw_tbl.items():
            compact[k] = v[0] if len(v) == 1 else tuple(v)
        lsh_tables.append(compact)

    index = AgainstIndex(
        against_files=against_files,
        resolved_files=resolved_files,
        item_file_idx=np.array(item_file_idx_list, dtype=np.int32),
        item_ids=item_ids,
        exact_prompt=dict(exact_prompt),
        exact_answer=dict(exact_answer),
        ngram_keys=ngram_keys,
        ngram_tags=ngram_tags,
        ngram_vals=ngram_vals,
        against_ngram_counts=np.array(against_ng_counts, dtype=np.int32),
        shingle_data=shingle_data,
        shingle_offsets=np.array(sh_offsets, dtype=np.int64),
        lsh_tables=lsh_tables,
        template_stats=template_stats,
    )
    return index, a, b, lsh_bands, lsh_rows


def _check_chunk_worker(task: tuple[Any, ...]) -> list[tuple[Any, ...]]:
    """Process one chunk of raw JSONL lines against the shared AgainstIndex."""
    (
        train_file_idx,
        train_resolved_path,
        lines_with_no,
        tpl_ngrams,
        tpl_shingles,
    ) = task
    st = _WORKER_STATE
    idx: AgainstIndex = st["index"]
    a: np.ndarray = st["a"]
    b: np.ndarray = st["b"]
    lsh_bands: int = st["lsh_bands"]
    lsh_rows: int = st["lsh_rows"]
    ngram: int = st["ngram"]
    shingle_size: int = st["shingle_size"]
    threshold_jaccard: float = st["threshold_jaccard"]
    min_chars: int = st["exact_answer_min_chars"]
    min_words: int = st["exact_answer_min_words"]

    ngram_keys = idx.ngram_keys
    ngram_tags = idx.ngram_tags
    ngram_vals = idx.ngram_vals
    ag_ng_counts = idx.against_ngram_counts
    shingle_data = idx.shingle_data
    shingle_offsets = idx.shingle_offsets
    item_file_idx = idx.item_file_idx
    item_ids = idx.item_ids
    resolved_files = idx.resolved_files
    lsh_tables = idx.lsh_tables

    results: list[tuple[Any, ...]] = []
    for line_no, raw_line in lines_with_no:
        try:
            item = Item.model_validate_json(raw_line)
        except Exception as exc:
            raise ValueError(
                f"Invalid item at {train_resolved_path}:{line_no}: {exc}"
            ) from exc

        # Skip test-split rows inside a mixed file (those rows live in AgainstIndex).
        if item.split == "test":
            continue

        user_text = extract_user_text(item)
        p_digest = _digest_16(normalize_exact(user_text))
        sub_ans = extract_substantive_answer(
            item, min_chars=min_chars, min_words=min_words
        )
        a_digest = _digest_16(sub_ans) if sub_ans is not None else None

        # Per against_file_idx best match per check type:
        # exact_hits: dict[file_idx, tuple[priority_rank, ag_id, reason, score]]
        exact_by_file: dict[int, tuple[int, str, str, float]] = {}
        for reason_rank, digest, reason_name in (
            (0, p_digest, "exact"),
            (1, a_digest, "exact_answer"),
        ):
            if digest is None:
                continue
            table = idx.exact_prompt if reason_rank == 0 else idx.exact_answer
            for ag_idx in table.get(digest, ()):
                fidx = int(item_file_idx[ag_idx])
                ag_id = item_ids[ag_idx]
                if resolved_files[fidx] == train_resolved_path and ag_id == item.id:
                    continue
                prev = exact_by_file.get(fidx)
                cand = (reason_rank, ag_id, reason_name, 1.0)
                if prev is None or (cand[0], cand[1]) < (prev[0], prev[1]):
                    exact_by_file[fidx] = cand

        tokens = tokenize_for_ngrams(user_text)
        wh = tokens_to_hashes(tokens)

        # 2) 13-gram check after template removal.
        h1, h2, sh = extract_filtered_ngrams_and_shingles(
            wh,
            ngram=ngram,
            shingle_size=shingle_size,
            template_ngrams=tpl_ngrams,
            template_shingles=tpl_shingles,
        )
        tr_ng_count = len(h1)
        ngram_by_file: dict[int, tuple[float, int, str]] = {}
        if tr_ng_count > 0 and len(ngram_keys) > 0:
            lefts = np.searchsorted(ngram_keys, h1, side="left")
            rights = np.searchsorted(ngram_keys, h1, side="right")
            hit_pos = np.flatnonzero(rights > lefts)
            if len(hit_pos) > 0:
                shared_counts: dict[int, int] = defaultdict(int)
                for pos in hit_pos.tolist():
                    lo = int(lefts[pos])
                    hi = int(rights[pos])
                    tag = h2[pos]
                    sub_tags = ngram_tags[lo:hi]
                    if hi - lo == 1:
                        if sub_tags[0] == tag:
                            shared_counts[int(ngram_vals[lo])] += 1
                    else:
                        matched = np.flatnonzero(sub_tags == tag)
                        for m in matched.tolist():
                            shared_counts[int(ngram_vals[lo + m])] += 1
                for ag_idx, shared in shared_counts.items():
                    fidx = int(item_file_idx[ag_idx])
                    ag_id = item_ids[ag_idx]
                    if resolved_files[fidx] == train_resolved_path and ag_id == item.id:
                        continue
                    denom = min(tr_ng_count, int(ag_ng_counts[ag_idx]))
                    if denom <= 0:
                        continue
                    ratio = shared / denom
                    prev = ngram_by_file.get(fidx)
                    if (
                        prev is None
                        or (ratio, shared) > (prev[0], prev[1])
                        or (ratio == prev[0] and shared == prev[1] and ag_id < prev[2])
                    ):
                        ngram_by_file[fidx] = (ratio, shared, ag_id)

        # 3) MinHash + LSH check with exact Jaccard confirmation.
        tr_sh_len = len(sh)
        minhash_by_file: dict[int, tuple[float, str]] = {}
        if tr_sh_len > 0 and len(idx.item_ids) > 0:
            sig = minhash_signature(sh, a, b)
            candidates: set[int] = set()
            for bi in range(lsh_bands):
                band_key = sig[bi * lsh_rows : (bi + 1) * lsh_rows].tobytes()
                bucket = lsh_tables[bi].get(band_key)
                if bucket is None:
                    continue
                if isinstance(bucket, int):
                    candidates.add(bucket)
                else:
                    candidates.update(bucket)

            for ag_idx in candidates:
                fidx = int(item_file_idx[ag_idx])
                ag_id = item_ids[ag_idx]
                if resolved_files[fidx] == train_resolved_path and ag_id == item.id:
                    continue
                s0 = int(shingle_offsets[ag_idx])
                s1 = int(shingle_offsets[ag_idx + 1])
                ag_len = s1 - s0
                if ag_len == 0:
                    continue
                min_len = min(ag_len, tr_sh_len)
                max_len = max(tr_sh_len, ag_len)
                if min_len < threshold_jaccard * max_len:
                    continue
                inter = int(
                    np.intersect1d(sh, shingle_data[s0:s1], assume_unique=True).size
                )
                union = tr_sh_len + ag_len - inter
                if union <= 0:
                    continue
                jacc = inter / union
                if jacc >= threshold_jaccard:
                    prev = minhash_by_file.get(fidx)
                    if (
                        prev is None
                        or jacc > prev[0]
                        or (jacc == prev[0] and ag_id < prev[1])
                    ):
                        minhash_by_file[fidx] = (jacc, ag_id)

        # Compact hits tuple: (fidx, exact_tuple_or_None, ngram_tuple_or_None, minhash_tuple_or_None)
        hit_files = sorted(
            set(exact_by_file) | set(ngram_by_file) | set(minhash_by_file)
        )
        file_hits = [
            (
                fidx,
                exact_by_file.get(fidx),
                ngram_by_file.get(fidx),
                minhash_by_file.get(fidx),
            )
            for fidx in hit_files
        ]
        results.append(
            (
                train_file_idx,
                line_no,
                item.id,
                item.split,
                p_digest,
                a_digest,
                file_hits,
            )
        )
    return results


def _iter_file_chunks(
    train_paths: list[Path],
    train_templates: list[TemplateStats],
    chunk_size: int = 2000,
) -> Any:
    for file_idx, (path, tstats) in enumerate(zip(train_paths, train_templates)):
        resolved = path.resolve()
        buf: list[tuple[int, str]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                buf.append((line_no, stripped))
                if len(buf) >= chunk_size:
                    yield (
                        file_idx,
                        resolved,
                        buf,
                        tstats.template_ngrams,
                        tstats.template_shingles,
                    )
                    buf = []
        if buf:
            yield (
                file_idx,
                resolved,
                buf,
                tstats.template_ngrams,
                tstats.template_shingles,
            )


def _pick_primary_against_match(
    file_hits: list[tuple[int, Any, Any, Any]],
    against_files: list[str],
) -> tuple[str, str, str, float, int]:
    """Choose the single highest-priority against match for removal reporting."""
    candidates: list[tuple[int, float, str, str, str, int]] = []
    for fidx, exact_hit, ng_hit, mh_hit in file_hits:
        ag_file = against_files[fidx]
        if exact_hit is not None:
            rank, ag_id, reason, score = exact_hit
            candidates.append((rank, -score, ag_file, ag_id, reason, fidx))
        if ng_hit is not None:
            ratio, _shared, ag_id = ng_hit
            candidates.append(
                (_REASON_PRIORITY["ngram"], -ratio, ag_file, ag_id, "ngram", fidx)
            )
        if mh_hit is not None:
            jacc, ag_id = mh_hit
            candidates.append(
                (_REASON_PRIORITY["minhash"], -jacc, ag_file, ag_id, "minhash", fidx)
            )
    candidates.sort()
    _, neg_score, ag_file, ag_id, reason, fidx = candidates[0]
    return reason, ag_file, ag_id, round(-neg_score, 6), fidx


def _load_selected_texts(
    targets: dict[str, dict[str, bool]],
) -> dict[tuple[str, str], str]:
    """Load truncated normalized text snippets only for sampled flagged items."""
    texts: dict[tuple[str, str], str] = {}
    for file_str, id_map in sorted(targets.items()):
        remaining = set(id_map)
        if not remaining:
            continue
        for item in _iter_jsonl_items(Path(file_str)):
            if item.id in remaining:
                if id_map[item.id]:
                    snippet = f"[answer] {normalize_exact(item.answer)}"
                else:
                    snippet = normalize_exact(extract_user_text(item))
                if len(snippet) > 300:
                    snippet = snippet[:297] + "..."
                texts[(file_str, item.id)] = snippet
                remaining.discard(item.id)
                if not remaining:
                    break
    return texts


def _write_clean_file(train_path: Path, removed_ids: set[str]) -> tuple[Path, int]:
    clean_path = train_path.with_name(f"{train_path.stem}.clean.jsonl")
    kept = 0
    with (
        train_path.open("r", encoding="utf-8") as src,
        clean_path.open("w", encoding="utf-8") as dst,
    ):
        for raw_line in src:
            stripped = raw_line.strip()
            if not stripped:
                continue
            item = Item.model_validate_json(stripped)
            if item.split == "test" or item.id in removed_ids:
                continue
            dst.write(stripped)
            dst.write("\n")
            kept += 1
    return clean_path, kept


def _render_markdown_report(report: dict[str, Any]) -> str:
    cfg = report["config"]
    totals = report["totals"]
    lines: list[str] = [
        "# Contamination and Deduplication Report",
        "",
        "## Summary",
        "",
        f"- Created UTC: {report['created_utc']}",
        f"- Git commit: {report['git_commit']} (dirty: {report['git_dirty']})",
        f"- Seed: {cfg['seed']}",
        (
            f"- Parameters: ngram={cfg['ngram']}, shingle_size={cfg['shingle_size']}, "
            f"num_perm={cfg['num_perm']}, threshold_jaccard={cfg['threshold_jaccard']}, "
            f"lsh_bands={cfg['lsh_bands']}, lsh_rows={cfg['lsh_rows']}, "
            f"template_max_doc_freq={cfg['template_max_doc_freq']}"
        ),
        f"- Train items checked: {totals['train_items_checked']}",
        f"- Against items indexed: {totals['against_items']}",
        f"- Removed (against match): {totals['against_removed']}",
        f"- Removed (within-train duplicate): {totals['train_dup_removed']}",
        *(
            [f"- Removed (post-dedup steps): {totals['post_dedup_removed']}"]
            if "post_dedup_removed" in totals
            else []
        ),
        f"- Total removed: {totals['total_removed']}",
        f"- Total kept: {totals['kept']}",
        "",
        "## Train Files",
        "",
        "| Train file | Items checked | Template n-grams dropped | Template shingles dropped | Against removed | Within-train removed | Total removed | Kept |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report["train_files"]:
        lines.append(
            f"| {row['file']} | {row['items_checked']} | "
            f"{row['template_ngrams_dropped']} | {row['template_shingles_dropped']} | "
            f"{row['against_removed']} | {row['train_dup_removed']} | "
            f"{row['total_removed']} | {row['kept']} |"
        )

    lines.extend(
        [
            "",
            "## Against Files",
            "",
            "| Against file | Items | Template n-grams dropped | Template shingles dropped |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for row in report["against_files"]:
        lines.append(
            f"| {row['file']} | {row['items']} | "
            f"{row['template_ngrams_dropped']} | {row['template_shingles_dropped']} |"
        )

    lines.extend(
        [
            "",
            "## Pairwise Contamination Table",
            "",
            "| Train file | Against file | Items checked | Exact hits | 13-gram hits | MinHash hits | Removed |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for pair in report["pairs"]:
        lines.append(
            f"| {pair['train_file']} | {pair['against_file']} | {pair['items_checked']} | "
            f"{pair['exact_hits']} | {pair['ngram_hits']} | {pair['minhash_hits']} | "
            f"{pair['removed']} |"
        )

    if report["within_train_pairs"]:
        lines.extend(
            [
                "",
                "## Within-Train Exact Duplicates",
                "",
                "| Train file | Matched train file | Exact hits | Removed |",
                "| --- | --- | ---: | ---: |",
            ]
        )
        for wpair in report["within_train_pairs"]:
            lines.append(
                f"| {wpair['train_file']} | {wpair['matched_train_file']} | "
                f"{wpair['exact_hits']} | {wpair['removed']} |"
            )

    lines.extend(["", "## Sampled Flagged Pairs", ""])
    samples = report.get("flagged_samples", [])
    if not samples:
        lines.append("No flagged pairs.")
    else:
        for idx, s in enumerate(samples, start=1):
            lines.extend(
                [
                    f"### Pair {idx}: {s['reason']} (score={s['score']})",
                    f"- Train: `{s['train_id']}` ({s['train_file']})",
                    f"- Matched: `{s['matched_id']}` ({s['matched_file']})",
                    f"- Train text: `{s['train_text']}`",
                    f"- Matched text: `{s['matched_text']}`",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"


def run_dedup(
    *,
    train_patterns: list[str],
    against_patterns: list[str],
    out_dir: Path,
    threshold_jaccard: float = 0.8,
    ngram: int = 13,
    shingle_size: int = 5,
    num_perm: int = 128,
    template_max_doc_freq: float = 0.01,
    exact_answer_min_chars: int = 80,
    exact_answer_min_words: int = 10,
    workers: int = 8,
    seed: int = 42,
    sample_flagged: int = 10,
    write_clean: bool = False,
) -> dict[str, Any]:
    """Run deduplication and write removed_ids.jsonl and contamination reports."""
    if ngram <= 0:
        raise ValueError(f"ngram must be positive, got {ngram}")
    if shingle_size <= 0:
        raise ValueError(f"shingle_size must be positive, got {shingle_size}")

    raw_train_paths = resolve_input_files(train_patterns)
    raw_against_paths = (
        resolve_input_files(against_patterns) if against_patterns else []
    )

    train_paths, against_paths, mixed_map = _inspect_train_splits(
        raw_train_paths, raw_against_paths
    )
    mixed_only_test_files = {p for p, is_mixed in mixed_map.items() if is_mixed}

    against_index, a, b, lsh_bands, lsh_rows = build_against_index(
        against_paths,
        ngram=ngram,
        shingle_size=shingle_size,
        num_perm=num_perm,
        threshold_jaccard=threshold_jaccard,
        max_doc_freq=template_max_doc_freq,
        exact_answer_min_chars=exact_answer_min_chars,
        exact_answer_min_words=exact_answer_min_words,
        seed=seed,
        mixed_only_test_files=mixed_only_test_files,
    )

    train_templates = [
        find_template_hashes(
            p,
            ngram=ngram,
            shingle_size=shingle_size,
            max_doc_freq=template_max_doc_freq,
        )
        for p in train_paths
    ]

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "index": against_index,
            "a": a,
            "b": b,
            "lsh_bands": lsh_bands,
            "lsh_rows": lsh_rows,
            "ngram": ngram,
            "shingle_size": shingle_size,
            "threshold_jaccard": threshold_jaccard,
            "exact_answer_min_chars": exact_answer_min_chars,
            "exact_answer_min_words": exact_answer_min_words,
        }
    )

    train_files_str = [str(p) for p in train_paths]
    n_train_files = len(train_paths)
    n_against_files = len(against_paths)

    items_checked_per_file = [0] * n_train_files
    pair_exact = np.zeros((n_train_files, n_against_files), dtype=np.int64)
    pair_ngram = np.zeros((n_train_files, n_against_files), dtype=np.int64)
    pair_minhash = np.zeros((n_train_files, n_against_files), dtype=np.int64)
    pair_removed = np.zeros((n_train_files, n_against_files), dtype=np.int64)

    # Hold unremoved train items briefly to resolve dev-before-train within-train dedup.
    clean_candidates: list[tuple[int, int, str, str, bytes, bytes | None]] = []
    removed_records: list[tuple[int, int, dict[str, Any]]] = []
    against_removed_per_file = [0] * n_train_files
    train_dup_per_file = [0] * n_train_files

    try:
        chunk_iter = _iter_file_chunks(train_paths, train_templates)
        if workers > 1 and n_train_files > 0:
            ctx = multiprocessing.get_context("fork")
            with ctx.Pool(processes=workers) as pool:
                chunk_results_iter = pool.imap(_check_chunk_worker, chunk_iter)
                for chunk_res in chunk_results_iter:
                    for (
                        tf_idx,
                        line_no,
                        item_id,
                        item_split,
                        p_digest,
                        a_digest,
                        file_hits,
                    ) in chunk_res:
                        items_checked_per_file[tf_idx] += 1
                        if file_hits:
                            for af_idx, exact_hit, ng_hit, mh_hit in file_hits:
                                if exact_hit is not None:
                                    pair_exact[tf_idx, af_idx] += 1
                                if ng_hit is not None:
                                    pair_ngram[tf_idx, af_idx] += 1
                                if mh_hit is not None:
                                    pair_minhash[tf_idx, af_idx] += 1
                            reason, ag_file, ag_id, score, prim_af_idx = (
                                _pick_primary_against_match(
                                    file_hits, against_index.against_files
                                )
                            )
                            pair_removed[tf_idx, prim_af_idx] += 1
                            against_removed_per_file[tf_idx] += 1
                            removed_records.append(
                                (
                                    tf_idx,
                                    line_no,
                                    {
                                        "id": item_id,
                                        "file": train_files_str[tf_idx],
                                        "reason": reason,
                                        "matched_file": ag_file,
                                        "matched_id": ag_id,
                                        "score": score,
                                    },
                                )
                            )
                        else:
                            clean_candidates.append(
                                (
                                    tf_idx,
                                    line_no,
                                    item_id,
                                    item_split,
                                    p_digest,
                                    a_digest,
                                )
                            )
        else:
            for chunk in chunk_iter:
                chunk_res = _check_chunk_worker(chunk)
                for (
                    tf_idx,
                    line_no,
                    item_id,
                    item_split,
                    p_digest,
                    a_digest,
                    file_hits,
                ) in chunk_res:
                    items_checked_per_file[tf_idx] += 1
                    if file_hits:
                        for af_idx, exact_hit, ng_hit, mh_hit in file_hits:
                            if exact_hit is not None:
                                pair_exact[tf_idx, af_idx] += 1
                            if ng_hit is not None:
                                pair_ngram[tf_idx, af_idx] += 1
                            if mh_hit is not None:
                                pair_minhash[tf_idx, af_idx] += 1
                        reason, ag_file, ag_id, score, prim_af_idx = (
                            _pick_primary_against_match(
                                file_hits, against_index.against_files
                            )
                        )
                        pair_removed[tf_idx, prim_af_idx] += 1
                        against_removed_per_file[tf_idx] += 1
                        removed_records.append(
                            (
                                tf_idx,
                                line_no,
                                {
                                    "id": item_id,
                                    "file": train_files_str[tf_idx],
                                    "reason": reason,
                                    "matched_file": ag_file,
                                    "matched_id": ag_id,
                                    "score": score,
                                },
                            )
                        )
                    else:
                        clean_candidates.append(
                            (tf_idx, line_no, item_id, item_split, p_digest, a_digest)
                        )
    finally:
        _WORKER_STATE.clear()

    # Within-train exact dedup: register dev items before train items so dev is preserved.
    clean_candidates.sort(key=lambda row: (0 if row[3] == "dev" else 1, row[0], row[1]))
    seen_train_prompt: dict[bytes, tuple[str, str]] = {}
    seen_train_answer: dict[bytes, tuple[str, str]] = {}
    within_train_counts: dict[tuple[str, str], int] = Counter()

    for tf_idx, line_no, item_id, _split, p_digest, a_digest in clean_candidates:
        tfile = train_files_str[tf_idx]
        matched = seen_train_prompt.get(p_digest)
        if matched is not None:
            m_file, m_id = matched
            train_dup_per_file[tf_idx] += 1
            within_train_counts[(tfile, m_file)] += 1
            removed_records.append(
                (
                    tf_idx,
                    line_no,
                    {
                        "id": item_id,
                        "file": tfile,
                        "reason": "train_exact",
                        "matched_file": m_file,
                        "matched_id": m_id,
                        "score": 1.0,
                    },
                )
            )
            continue
        if a_digest is not None:
            matched_ans = seen_train_answer.get(a_digest)
            if matched_ans is not None:
                m_file, m_id = matched_ans
                train_dup_per_file[tf_idx] += 1
                within_train_counts[(tfile, m_file)] += 1
                removed_records.append(
                    (
                        tf_idx,
                        line_no,
                        {
                            "id": item_id,
                            "file": tfile,
                            "reason": "train_exact_answer",
                            "matched_file": m_file,
                            "matched_id": m_id,
                            "score": 1.0,
                        },
                    )
                )
                continue
        seen_train_prompt[p_digest] = (tfile, item_id)
        if a_digest is not None:
            seen_train_answer[a_digest] = (tfile, item_id)

    removed_records.sort(key=lambda r: (r[0], r[1]))
    removed_list = [r[2] for r in removed_records]

    out_dir.mkdir(parents=True, exist_ok=True)
    removed_path = out_dir / "removed_ids.jsonl"
    with removed_path.open("w", encoding="utf-8") as handle:
        for rec in removed_list:
            handle.write(json.dumps(rec, sort_keys=True, ensure_ascii=False))
            handle.write("\n")

    removed_ids_by_file: dict[str, set[str]] = defaultdict(set)
    for rec in removed_list:
        removed_ids_by_file[rec["file"]].add(rec["id"])

    clean_files_written: dict[str, str] = {}
    if write_clean:
        for path in train_paths:
            fstr = str(path)
            cpath, _ = _write_clean_file(path, removed_ids_by_file[fstr])
            clean_files_written[fstr] = str(cpath)

    # Deterministic reservoir sample (or random.sample) for false-positive checking.
    rng = random.Random(seed)
    if sample_flagged > 0 and removed_list:
        k_sample = min(sample_flagged, len(removed_list))
        sampled_recs = rng.sample(removed_list, k_sample)
        text_targets: dict[str, dict[str, bool]] = defaultdict(dict)
        for rec in sampled_recs:
            use_ans = rec["reason"] in {"exact_answer", "train_exact_answer"}
            text_targets[rec["file"]][rec["id"]] = use_ans
            text_targets[rec["matched_file"]][rec["matched_id"]] = use_ans
        loaded_texts = _load_selected_texts(text_targets)
        flagged_samples = [
            {
                "train_id": rec["id"],
                "train_file": rec["file"],
                "reason": rec["reason"],
                "matched_id": rec["matched_id"],
                "matched_file": rec["matched_file"],
                "score": rec["score"],
                "train_text": loaded_texts.get((rec["file"], rec["id"]), ""),
                "matched_text": loaded_texts.get(
                    (rec["matched_file"], rec["matched_id"]), ""
                ),
            }
            for rec in sampled_recs
        ]
    else:
        flagged_samples = []

    train_file_rows: list[dict[str, Any]] = []
    for tf_idx, tstats in enumerate(train_templates):
        fstr = train_files_str[tf_idx]
        checked = items_checked_per_file[tf_idx]
        ag_rem = against_removed_per_file[tf_idx]
        tr_rem = train_dup_per_file[tf_idx]
        tot_rem = ag_rem + tr_rem
        entry: dict[str, Any] = {
            "file": fstr,
            "items_checked": checked,
            "template_ngrams_dropped": tstats.template_ngrams_dropped,
            "template_shingles_dropped": tstats.template_shingles_dropped,
            "against_removed": ag_rem,
            "train_dup_removed": tr_rem,
            "total_removed": tot_rem,
            "kept": checked - tot_rem,
        }
        if fstr in clean_files_written:
            entry["clean_file"] = clean_files_written[fstr]
        train_file_rows.append(entry)

    against_file_rows = [
        {
            "file": st.file,
            "items": st.n_items,
            "template_ngrams_dropped": st.template_ngrams_dropped,
            "template_shingles_dropped": st.template_shingles_dropped,
        }
        for st in against_index.template_stats
    ]

    pairs: list[dict[str, Any]] = []
    for tf_idx, tfile in enumerate(train_files_str):
        for af_idx, afile in enumerate(against_index.against_files):
            pairs.append(
                {
                    "train_file": tfile,
                    "against_file": afile,
                    "items_checked": items_checked_per_file[tf_idx],
                    "exact_hits": int(pair_exact[tf_idx, af_idx]),
                    "ngram_hits": int(pair_ngram[tf_idx, af_idx]),
                    "minhash_hits": int(pair_minhash[tf_idx, af_idx]),
                    "removed": int(pair_removed[tf_idx, af_idx]),
                }
            )

    within_train_pairs = [
        {
            "train_file": tfile,
            "matched_train_file": mfile,
            "exact_hits": count,
            "removed": count,
        }
        for (tfile, mfile), count in sorted(within_train_counts.items())
    ]

    total_checked = sum(items_checked_per_file)
    total_ag_rem = sum(against_removed_per_file)
    total_tr_rem = sum(train_dup_per_file)
    total_rem = total_ag_rem + total_tr_rem
    commit, dirty = git_info()

    report: dict[str, Any] = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "git_commit": commit,
        "git_dirty": dirty,
        "config": {
            "seed": seed,
            "ngram": ngram,
            "shingle_size": shingle_size,
            "num_perm": num_perm,
            "threshold_jaccard": threshold_jaccard,
            "lsh_bands": lsh_bands,
            "lsh_rows": lsh_rows,
            "template_max_doc_freq": template_max_doc_freq,
            "exact_answer_min_chars": exact_answer_min_chars,
            "exact_answer_min_words": exact_answer_min_words,
            "workers": workers,
            "write_clean": write_clean,
        },
        "totals": {
            "train_items_checked": total_checked,
            "against_items": len(against_index.item_ids),
            "against_removed": total_ag_rem,
            "train_dup_removed": total_tr_rem,
            "total_removed": total_rem,
            "kept": total_checked - total_rem,
        },
        "train_files": train_file_rows,
        "against_files": against_file_rows,
        "pairs": pairs,
        "within_train_pairs": within_train_pairs,
        "flagged_samples": flagged_samples,
        "outputs": {
            "removed_ids": str(removed_path),
        },
    }

    json_path = out_dir / "contamination_report.json"
    md_path = out_dir / "contamination_report.md"
    report["outputs"]["report_json"] = str(json_path)
    report["outputs"]["report_md"] = str(md_path)

    json_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    return report


def verify_manifest_sha256(
    files: list[Path],
    manifest: Path,
    *,
    root: Path | None = None,
    require_all_under: str | None = None,
) -> None:
    """Check each file's sha256 against the manifest entry whose ``local_path`` matches.

    ``local_path`` values are relative to ``root`` (default: the current directory).
    With ``require_all_under`` (such as ``data/processed/benchmarks/``), every entry
    whose ``local_path`` starts with it must be among ``files``, so a missing file
    cannot silently shrink the set. Raises ValueError listing every file with no
    entry, several entries that disagree, a different hash or a missing file.
    """
    base = root if root is not None else Path.cwd()
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
    expected: dict[Path, set[str]] = defaultdict(set)
    for entry in raw.get("datasets", []) or []:
        local = entry.get("local_path")
        if local:
            expected[(base / local).resolve()].add(str(entry.get("sha256")))
    problems: list[str] = []
    if require_all_under:
        given = {p.resolve() for p in files}
        for entry in raw.get("datasets", []) or []:
            local = entry.get("local_path") or ""
            if (
                local.startswith(require_all_under)
                and (base / local).resolve() not in given
            ):
                problems.append(f"{local}: listed in {manifest} but missing")
    for path in files:
        shas = expected.get(path.resolve())
        if not shas:
            problems.append(f"{path}: no entry with this local_path in {manifest}")
        elif len(shas) > 1:
            problems.append(f"{path}: entries in {manifest} disagree: {sorted(shas)}")
        else:
            actual = sha256_file(path)
            if actual != next(iter(shas)):
                problems.append(
                    f"{path}: sha256 {actual} != {next(iter(shas))} in {manifest}"
                )
    if problems:
        raise ValueError(
            f"{len(problems)} of {len(files)} files fail the manifest check:\n"
            + "\n".join(problems)
        )


def read_removed_rows(dedup_dir: Path) -> list[dict[str, Any]]:
    """Rows of ``removed_ids.jsonl`` in a dedup output directory."""
    with (dedup_dir / "removed_ids.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def apply_post_dedup_removals(
    dedup_dir: Path,
    *,
    step: str,
    reasons: list[str],
    train_paths: list[Path],
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    clean_dir: Path | None = None,
) -> dict[str, Any]:
    """Record a step that runs after ``dedup --write-clean`` and removes more items.

    Appends ``rows`` to ``removed_ids.jsonl``, drops their IDs from the clean files
    (``<stem>.clean.jsonl`` beside each train file, or in ``clean_dir``), writes
    ``<step>.json`` (``summary`` plus every row with one of ``reasons``), and
    recomputes the totals of ``contamination_report.{json,md}`` from all rows whose
    reason is not a dedup reason. Every check (each clean file must then hold exactly
    the kept count) runs before the first write. Refuses to run twice in one
    directory: the summary is the marker.
    """
    summary_path = dedup_dir / f"{step}.json"
    removed_path = dedup_dir / "removed_ids.jsonl"
    report_path = dedup_dir / "contamination_report.json"
    existing = read_removed_rows(dedup_dir)
    if summary_path.exists() or any(r["reason"] in reasons for r in existing):
        raise RuntimeError(
            f"{step} already ran in {dedup_dir} ({summary_path.name} or rows with "
            f"reason {reasons} exist); start from a fresh dedup directory"
        )
    bad = sorted({r["reason"] for r in rows} - set(reasons))
    if bad:
        raise ValueError(f"rows with reasons {bad} not declared for {step}")
    already = {(r["file"], r["id"]) for r in existing}
    dup = [r["id"] for r in rows if (r["file"], r["id"]) in already]
    if dup or len({(r["file"], r["id"]) for r in rows}) != len(rows):
        raise ValueError(f"{step} rows repeat removed IDs, e.g. {dup[:3]}")
    drop_by_file: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        drop_by_file[row["file"]].add(row["id"])
    clean_paths: dict[str, Path] = {}
    for path in train_paths:
        name = f"{path.stem}.clean.jsonl"
        clean_paths[str(path)] = (
            (clean_dir / name) if clean_dir is not None else path.with_name(name)
        )
    unknown = sorted(set(drop_by_file) - set(clean_paths))
    if unknown:
        raise ValueError(f"rows name files not in train_paths: {unknown[:3]}")
    absent = sorted(str(c) for c in clean_paths.values() if not c.is_file())
    if absent:
        raise FileNotFoundError(
            f"clean files missing (run dedup --write-clean): {absent[:3]}"
        )

    # New clean contents, in memory until every check has passed.
    new_clean: dict[str, list[str]] = {}
    clean_counts: dict[str, int] = {}
    for fstr, clean in clean_paths.items():
        lines = [
            ln for ln in clean.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        drop = drop_by_file.get(fstr)
        if drop:
            kept = [ln for ln in lines if json.loads(ln)["id"] not in drop]
            if len(lines) - len(kept) != len(drop):
                raise ValueError(f"{clean}: some removed IDs are not in the clean file")
            new_clean[fstr] = kept
            lines = kept
        clean_counts[fstr] = len(lines)

    all_rows = existing + rows
    step_rows = [r for r in all_rows if r["reason"] in reasons]
    out = dict(summary)
    out["step"] = step
    out["created_utc"] = datetime.datetime.now(datetime.UTC).isoformat(
        timespec="seconds"
    )
    out["removed_by_reason"] = dict(
        sorted(Counter(r["reason"] for r in step_rows).items())
    )
    out["removed"] = step_rows

    report = json.loads(report_path.read_text(encoding="utf-8"))
    post = [r for r in all_rows if r["reason"] not in _REASON_PRIORITY]
    post_by_file = Counter(r["file"] for r in post)
    missing = sorted(set(post_by_file) - {e["file"] for e in report["train_files"]})
    if missing:
        raise ValueError(f"removed rows name files not in the report: {missing[:3]}")
    report.setdefault("post_dedup_steps", {})[step] = {
        "summary": str(summary_path),
        "removed_by_reason": out["removed_by_reason"],
    }
    for entry in report["train_files"]:
        n_post = post_by_file.get(entry["file"], 0)
        entry["post_dedup_removed"] = n_post
        entry["total_removed"] = (
            entry["against_removed"] + entry["train_dup_removed"] + n_post
        )
        entry["kept"] = entry["items_checked"] - entry["total_removed"]
    totals = report["totals"]
    totals["post_dedup_removed"] = len(post)
    totals["total_removed"] = (
        totals["against_removed"] + totals["train_dup_removed"] + len(post)
    )
    totals["kept"] = totals["train_items_checked"] - totals["total_removed"]
    if totals["kept"] != sum(e["kept"] for e in report["train_files"]):
        raise ValueError("report totals do not add up over train files")
    mismatched = [
        f"{clean_paths[e['file']]}: {clean_counts[e['file']]} lines, report kept {e['kept']}"
        for e in report["train_files"]
        if e["file"] in clean_counts and clean_counts[e["file"]] != e["kept"]
    ]
    if mismatched:
        raise ValueError(
            "clean files disagree with the report:\n" + "\n".join(mismatched)
        )

    with removed_path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    for fstr, kept in new_clean.items():
        clean_paths[fstr].write_text(
            "".join(f"{ln}\n" for ln in kept), encoding="utf-8"
        )
    summary_path.write_text(
        json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (dedup_dir / "contamination_report.md").write_text(
        _render_markdown_report(report), encoding="utf-8"
    )
    return out


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--train",
        action="extend",
        nargs="+",
        required=True,
        help="Train/dev item JSONL files or globs.",
    )
    parser.add_argument(
        "--against",
        action="extend",
        nargs="+",
        default=[],
        help="Benchmark and test item JSONL files or globs.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for removed_ids.jsonl and contamination reports.",
    )
    parser.add_argument("--threshold-jaccard", type=float, default=0.8)
    parser.add_argument("--ngram", type=int, default=13)
    parser.add_argument("--shingle-size", type=int, default=5)
    parser.add_argument("--num-perm", type=int, default=128)
    parser.add_argument("--template-max-doc-freq", type=float, default=0.01)
    parser.add_argument("--exact-answer-min-chars", type=int, default=80)
    parser.add_argument("--exact-answer-min-words", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-flagged", type=int, default=10)
    parser.add_argument(
        "--write-clean",
        action="store_true",
        help="Write <name>.clean.jsonl next to each train file.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    report = run_dedup(
        train_patterns=args.train,
        against_patterns=args.against,
        out_dir=args.out_dir,
        threshold_jaccard=args.threshold_jaccard,
        ngram=args.ngram,
        shingle_size=args.shingle_size,
        num_perm=args.num_perm,
        template_max_doc_freq=args.template_max_doc_freq,
        exact_answer_min_chars=args.exact_answer_min_chars,
        exact_answer_min_words=args.exact_answer_min_words,
        workers=args.workers,
        seed=args.seed,
        sample_flagged=args.sample_flagged,
        write_clean=args.write_clean,
    )
    totals = report["totals"]
    print(
        f"dedup: checked={totals['train_items_checked']} "
        f"against={totals['against_items']} "
        f"removed={totals['total_removed']} "
        f"(against={totals['against_removed']}, train_dup={totals['train_dup_removed']}) "
        f"kept={totals['kept']}"
    )
    print(f"report: {report['outputs']['report_md']}")


if __name__ == "__main__":
    main()
