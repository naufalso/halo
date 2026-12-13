"""Remove train/dev items that share their subject CVE or a whole sentence with a test item.

``cybercti.data.dedup`` drops 13-grams that bridge template text. CVE descriptions
are written in stock vendor phrasing, so most of their 13-grams are dropped, and
MinHash misses when the prompt scaffolds differ. A train item can then carry the same
description as a benchmark or test item. This step runs after ``dedup --write-clean``
and applies two checks against every benchmark file and every ``*_test.jsonl``:

``cve_id``
    The train item's subject CVE (``meta.source_id`` when it names a CVE, else the
    ``CVE ID:`` line of its user text) appears in an against item's ``source_id`` or
    user text. A CVE that a train item only cites in prose does not count.
    ``--cve-scope subject`` narrows the against side to each item's own subject CVE
    (drops matches on option lists, NER texts and descriptions that cite a CVE).
``sentence_exact``
    The user text is split into lines and sentences (a leading ``Label:`` of up to
    four words is dropped from each line, so ``Description: X`` matches ``X``), each
    normalised to lowercase words without punctuation. Prose units (mostly plain
    words, so no queries or field lists) of at least ``--min-words`` words are
    compared. A unit is boilerplate, and ignored, if on the against side or on the
    train side its digit-masked form occurs in more than ``--max-contexts`` distinct
    lines (vendor stock sentences reused across descriptions) or in more than
    max(``--max-file-items``, ``--max-file-share`` x file size) items of one file
    (prompt scaffold lines, also those with an ID filled in). Counting distinct
    lines, not items, keeps one description that recurs in several tasks or
    benchmarks (t04 to t06, RCM and VSP) at one. A train item is removed when a
    remaining unit is a whole line in both items, or when it shares at least
    ``--min-sentences`` remaining units (one sentence shared inside different lines
    is mostly stock phrasing with a product name filled in; ``--min-sentences 1``
    removes on any shared sentence).

It appends rows to ``removed_ids.jsonl``, rewrites the affected ``*.clean.jsonl``
files, writes ``core_overlap.json`` (counts, no quoted text) and updates the totals of
``contamination_report.{json,md}``. ``--samples-out`` writes sampled removals with
their text, for review only: it quotes test text, so keep it out of the upload.

Usage (on a compute node):
    python scripts/stage3_core_overlap.py --dedup-dir DIR \
        --train TASKS/*_train.jsonl TASKS/*_dev.jsonl \
        --against data/processed/benchmarks/*.jsonl TASKS/*_test.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from cybercti.data.dedup import (
    apply_post_dedup_removals,
    extract_user_text,
    read_removed_rows,
    tokenize_for_ngrams,
)
from cybercti.schema import Item

STEP = "core_overlap"
REASONS = ["cve_id", "sentence_exact"]
CVE_RE = re.compile(r"CVE-\d{4}-\d{4,}", re.IGNORECASE)
_CVE_LINE_RE = re.compile(
    r"^\s*CVE ID:\s*(CVE-\d{4}-\d{4,})", re.IGNORECASE | re.MULTILINE
)
_LABEL_RE = re.compile(
    r"^\s*[A-Za-z][\w&/().'-]*(?:[ \t]+[\w&/().'-]+){0,3}[ \t]*:[ \t]+"
)
_DESC_RE = re.compile(r"^\s*Description:[ \t]*(.+)$", re.MULTILINE)
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_DF_BUCKETS = (1, 2, 3, 4, 5, 10, 20, 50)
# A whole line shorter than --min-words is a unit only when it reads as a sentence
# (plain words ending in . ! or ?), not a field list, query fragment or ID line, and
# it is boilerplate once it is in more than this many items of one file.
SHORT_LINE_FILE_ITEMS = 3
_SENTENCE_END_RE = re.compile(r"[.!?][)\]\"'”’]*$")
# A labelled description line ("Description: Windows Kernel Elevation of Privilege
# Vulnerability") is a short-line unit even without a closing period: identical
# descriptions are the overlap this step is for. It keeps the short-line limit, which
# counts only above max_file_share of a file, so a title in 8 of 106,000 t05 items
# counts and a stock line in 7 of 1,446 t09 items is boilerplate.
_DESC_LABEL_RE = re.compile(r"^\s*(?:CVE\s+)?description:[ \t]+\S", re.IGNORECASE)


def _cves(text: str) -> set[str]:
    return {c.upper() for c in CVE_RE.findall(text)}


def subject_cves(item: Item) -> set[str]:
    """The CVE a train item is about: its source_id, else its ``CVE ID:`` line."""
    found = _cves(item.meta.source_id or "")
    if found:
        return found
    return {c.upper() for c in _CVE_LINE_RE.findall(extract_user_text(item))}


def against_cves(item: Item) -> set[str]:
    """Every CVE an against item names, in its source_id or its user text."""
    return _cves(item.meta.source_id or "") | _cves(extract_user_text(item))


def normalize_unit(text: str) -> str:
    return " ".join(tokenize_for_ngrams(text))


def _digest(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=12).digest()


_PLAIN_WORD_RE = re.compile(r"^[(\[\"'“‘]*[A-Za-z][A-Za-z'’-]*[)\]\"'”’,.;:!?]*$")


def is_prose(text: str, min_share: float = 0.7) -> bool:
    """Most whitespace tokens are plain words (not code, queries or field lists)."""
    tokens = text.split()
    return bool(tokens) and sum(bool(_PLAIN_WORD_RE.match(t)) for t in tokens) >= (
        min_share * len(tokens)
    )


def mask_digits(norm: str) -> str:
    """Replace every word with a digit by ``#`` (versions, IDs and technique slots)."""
    return " ".join("#" if any(c.isdigit() for c in w) else w for w in norm.split(" "))


def text_units(
    text: str, min_words: int, min_line_words: int | None = None
) -> dict[bytes, tuple[bytes, bytes, bool, bool]]:
    """Prose line and sentence units of ``text``.

    A whole line counts from ``min_line_words`` words (default ``min_words``), so a
    short description identical to another item's is still a unit; sentences need
    ``min_words``. A line shorter than ``min_words`` must be a labelled description
    line, or be all plain words and end like a sentence.

    Maps the hash of each normalised unit to (hash of its digit-masked form, hash of
    the digit-masked line it came from, whether the unit is that whole line, whether
    it is a short line). The exact hash is matched; the masked hashes are only
    counted to find boilerplate.
    """
    units: dict[bytes, tuple[bytes, bytes, bool, bool]] = {}
    for raw in text.splitlines():
        body = _LABEL_RE.sub("", raw, count=1)
        line = normalize_unit(body)
        if not line:
            continue
        ctx = _digest(mask_digits(line))
        line_min = min_words if min_line_words is None else min_line_words
        n_words = line.count(" ") + 1
        if n_words >= min_words and is_prose(body):
            units[_digest(line)] = (ctx, ctx, True, False)
        elif n_words >= line_min and (
            (_DESC_LABEL_RE.match(raw) and is_prose(body))
            or (is_prose(body, 1.0) and _SENTENCE_END_RE.search(body.rstrip()))
        ):
            units[_digest(line)] = (ctx, ctx, True, True)
        for sent in _SENT_RE.split(body):
            norm = normalize_unit(sent)
            if norm and norm.count(" ") + 1 >= min_words and is_prose(sent):
                units.setdefault(
                    _digest(norm), (_digest(mask_digits(norm)), ctx, False, False)
                )
    return units


def description_line(text: str) -> str | None:
    """Normalised ``Description:`` line of a t01 to t06 prompt (recall check only)."""
    match = _DESC_RE.search(text)
    return normalize_unit(match.group(1)) if match else None


def load(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as handle:
        return [Item.model_validate_json(line) for line in handle if line.strip()]


class _CappedSets:
    """Distinct values per key, counted up to ``cap`` (enough to tell boilerplate)."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.sets: dict[bytes, set[bytes]] = {}

    def add(self, key: bytes, value: bytes) -> None:
        s = self.sets.get(key)
        if s is None:
            self.sets[key] = {value}
        elif len(s) < self.cap:
            s.add(value)

    def count(self, key: bytes) -> int:
        return len(self.sets.get(key, ()))


def _bucket(n: int) -> str:
    for b in _DF_BUCKETS:
        if n <= b:
            return str(b) if b <= 5 else f"<={b}"
    return f">{_DF_BUCKETS[-1]}"


def _max_into(
    target: dict[bytes, int], counts: Counter[bytes], n_items: int, share: float
) -> None:
    """Keep, per unit, its largest item count in one file where it exceeds share*n."""
    floor = share * n_items
    for unit, n in counts.items():
        if n > floor and n > target.get(unit, 0):
            target[unit] = n


def find_overlaps(
    train: list[Path],
    against: list[Path],
    *,
    already: set[tuple[str, str]],
    min_words: int,
    max_contexts: int,
    min_line_words: int | None = None,
    max_file_items: int,
    max_file_share: float = 0.001,
    min_sentences: int = 2,
    cve_scope: str = "text",
) -> tuple[list[dict], dict, dict[tuple[str, str], dict]]:
    """Return removal rows, summary statistics and per-row details (for samples).

    A shared unit is boilerplate when it occurs in more than ``max_contexts``
    distinct lines on either side (stock sentences reused across descriptions), or
    in more than max(``max_file_items``, ``max_file_share`` x file size) items of one
    file on either side (prompt scaffold lines, which are one identical line in
    every item of a task; the share lets a large file such as t04_test hold one
    stock description in a few dozen items without it counting as scaffold).
    A train item is removed when a non-boilerplate unit is a whole line in both
    items, or when it shares at least ``min_sentences`` non-boilerplate units (one
    shared sentence inside different lines is mostly stock phrasing with a product
    name filled in).
    """
    cap = max(max_contexts, _DF_BUCKETS[-1]) + 1
    a_ctx = _CappedSets(cap)
    a_fmax: dict[bytes, int] = {}
    a_ref: dict[bytes, tuple[str, str]] = {}
    a_lines: set[bytes] = set()
    short_masked: set[bytes] = set()
    cve_ref: dict[str, tuple[str, str]] = {}
    cve_subject: dict[str, tuple[str, str]] = {}
    a_desc: dict[str, list[tuple[str, str, frozenset[str]]]] = defaultdict(list)
    for path in against:
        file_counts: Counter[bytes] = Counter()
        items = load(path)
        for item in items:
            key = (str(path), item.id)
            text = extract_user_text(item)
            units = text_units(text, min_words, min_line_words)
            file_counts.update({m for m, *_ in units.values()})
            for unit, (masked, ctx, whole, short) in units.items():
                a_ctx.add(masked, ctx)
                if short:
                    short_masked.add(masked)
                a_ref.setdefault(unit, key)
                if whole:
                    a_lines.add(unit)
            cves = against_cves(item)
            for cve in cves:
                cve_ref.setdefault(cve, key)
            for cve in subject_cves(item):
                cve_subject.setdefault(cve, key)
            for raw in text.splitlines():
                line = normalize_unit(_LABEL_RE.sub("", raw, count=1))
                if line.count(" ") + 1 >= 4 and len(a_desc[line]) < 20:
                    a_desc[line].append((*key, frozenset(cves)))
        _max_into(a_fmax, file_counts, len(items), max_file_share)

    t_ctx = _CappedSets(cap)
    t_fmax: dict[bytes, int] = {}
    candidates: dict[tuple[str, str], dict] = {}
    for path in train:
        file_counts = Counter()
        items = load(path)
        for item in items:
            key = (str(path), item.id)
            text = extract_user_text(item)
            units = text_units(text, min_words, min_line_words)
            shared = [u for u in units if u in a_ref]
            file_counts.update({units[u][0] for u in shared})
            for u in shared:
                t_ctx.add(units[u][0], units[u][1])
            if key in already:
                continue
            subj = subject_cves(item)
            cve_index = cve_ref if cve_scope == "text" else cve_subject
            cve_hits = sorted(c for c in subj if c in cve_index)
            desc = description_line(text)
            desc_hits = a_desc.get(desc, []) if desc else []
            if shared or cve_hits or desc_hits:
                candidates[key] = {
                    "task": item.task,
                    "subject": sorted(subj),
                    "shared": shared,
                    "masked": {u: units[u][0] for u in shared},
                    "full_lines": {u for u in shared if units[u][2]},
                    "cve_hits": cve_hits,
                    "desc_hits": desc_hits,
                    "desc_words": desc.count(" ") + 1 if desc else 0,
                }
        _max_into(t_fmax, file_counts, len(items), max_file_share)

    # Boilerplate counts are kept per digit-masked unit (``m``).
    def ctx_df(m: bytes) -> int:
        return max(a_ctx.count(m), t_ctx.count(m))

    def file_df(m: bytes) -> int:
        return max(a_fmax.get(m, 0), t_fmax.get(m, 0))

    def specific(m: bytes, k: int = max_contexts, mi: int = max_file_items) -> bool:
        if m in short_masked:
            mi = min(mi, SHORT_LINE_FILE_ITEMS)
        return ctx_df(m) <= k and file_df(m) <= mi

    def is_line(cand: dict, u: bytes) -> bool:
        return u in cand["full_lines"] and u in a_lines

    def removes(cand: dict, units: list[bytes]) -> bool:
        return any(is_line(cand, u) for u in units) or len(units) >= min_sentences

    grid_k = (1, 2, 3, 5, 10)
    grid_m = (1, 2, 3, 5, 10, 20, 50, 100)
    grid: Counter[tuple[int, int]] = Counter()
    rows: list[dict] = []
    details: dict[tuple[str, str], dict] = {}
    by_task_reason: Counter[tuple[str, str]] = Counter()
    by_against: Counter[tuple[str, str]] = Counter()
    by_kind: Counter[str] = Counter()
    both = 0
    recall: Counter[str] = Counter()
    for key in sorted(candidates):
        cand = candidates[key]
        masked = cand["masked"]
        kept_units = sorted(u for u in cand["shared"] if specific(masked[u]))
        if cand["shared"] and not cand["cve_hits"]:
            dfs = [(u, ctx_df(masked[u]), file_df(masked[u])) for u in cand["shared"]]
            for k in grid_k:
                for m in grid_m:
                    if removes(cand, [u for u, c, f in dfs if c <= k and f <= m]):
                        grid[(k, m)] += 1
        if cand["cve_hits"]:
            subj_hits = [c for c in cand["cve_hits"] if c in cve_subject]
            cve = (subj_hits or cand["cve_hits"])[0]
            mfile, mid = cve_subject[cve] if subj_hits else cve_ref[cve]
            row = {"reason": "cve_id", "score": 1.0, "cve": cve}
            # against_subject: the CVE is the against item's own subject; else the
            # against item only names it (an option list, a report, a NOTE).
            row["match"] = "against_subject" if subj_hits else "against_mention"
            if kept_units:
                both += 1
                details[key] = {"unit": kept_units[0]}
        elif kept_units and removes(cand, kept_units):
            # "line": a whole line (often the full description) is in both items;
            # "sentences": at least min_sentences shared sentences.
            lines = [u for u in kept_units if is_line(cand, u)]
            unit = (lines or kept_units)[0]
            row = {
                "reason": "sentence_exact",
                "score": round(len(kept_units) / max(1, len(cand["shared"])), 6),
                "match": "line" if lines else "sentences",
            }
            details[key] = {"unit": unit}
            mfile, mid = a_ref[unit]
        else:
            row = None
        if cand["desc_hits"]:
            bench = any("/benchmarks/" in f for f, _, _ in cand["desc_hits"])
            other = any(
                "/benchmarks/" not in f and not (set(cand["subject"]) & c)
                for f, _, c in cand["desc_hits"]
            )
            kind = (
                "benchmark"
                if bench
                else ("test_other_cve" if other else "test_same_cve")
            )
            if row is not None:
                recall[f"{kind}:caught_{row['reason']}"] += 1
            elif cand["desc_words"] < (
                min_words if min_line_words is None else min_line_words
            ):
                recall[f"{kind}:missed_short"] += 1
            else:
                recall[f"{kind}:missed_filtered"] += 1
        if row is None:
            continue
        row.update(
            {"file": key[0], "id": key[1], "matched_file": mfile, "matched_id": mid}
        )
        rows.append(row)
        by_task_reason[(cand["task"], row["reason"])] += 1
        by_against[(Path(mfile).name, row["reason"])] += 1
        by_kind[f"{cand['task']}:{row['reason']}:{row['match']}"] += 1

    shared_units = list(t_ctx.sets)
    stats = {
        "shared_units_masked": len(shared_units),
        "shared_units_by_distinct_lines": dict(
            sorted(Counter(_bucket(ctx_df(u)) for u in shared_units).items())
        ),
        "shared_units_by_max_items_in_one_file_above_share": dict(
            sorted(Counter(_bucket(file_df(u)) for u in shared_units).items())
        ),
        "sentence_removals_by_max_contexts_K_and_max_file_items_M": {
            f"K={k},M={m}": grid[(k, m)] for k in grid_k for m in grid_m
        },
        "removed_by_task_reason": {
            f"{t}:{r}": n for (t, r), n in sorted(by_task_reason.items())
        },
        "removed_by_matched_file_reason": {
            f"{f}:{r}": n for (f, r), n in sorted(by_against.items())
        },
        "removed_by_task_reason_match": dict(sorted(by_kind.items())),
        "cve_id_rows_also_sharing_a_sentence": both,
        "description_match_recall": dict(sorted(recall.items())),
    }
    return rows, stats, details


def _trim(text: str, n: int = 400) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ..."


def write_samples(
    out: Path, rows: list[dict], details: dict, *, k: int, seed: int
) -> None:
    rng = random.Random(seed)
    picked: list[dict] = []
    for kind in sorted({(r["reason"], r.get("match", "")) for r in rows}):
        pool = [r for r in rows if (r["reason"], r.get("match", "")) == kind]
        picked.extend(rng.sample(pool, min(k, len(pool))))
    want: dict[str, set[str]] = defaultdict(set)
    for r in picked:
        want[r["file"]].add(r["id"])
        want[r["matched_file"]].add(r["matched_id"])
    texts: dict[tuple[str, str], str] = {}
    for file, ids in want.items():
        for item in load(Path(file)):
            if item.id in ids:
                texts[(file, item.id)] = extract_user_text(item)
    samples = []
    for r in picked:
        train_text = texts.get((r["file"], r["id"]), "")
        matched_text = texts.get((r["matched_file"], r["matched_id"]), "")
        shared = ""
        unit = details.get((r["file"], r["id"]), {}).get("unit")
        if unit is not None:
            for raw in train_text.splitlines():
                body = _LABEL_RE.sub("", raw, count=1)
                for cand in [body, *_SENT_RE.split(body)]:
                    norm = normalize_unit(cand)
                    if norm and _digest(norm) == unit:
                        shared = cand.strip()
        samples.append(
            {
                **r,
                "shared_sentence": _trim(shared),
                "train_text": _trim(train_text),
                "matched_text": _trim(matched_text),
            }
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(samples, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--against", type=Path, nargs="+", required=True)
    parser.add_argument("--dedup-dir", type=Path, required=True)
    parser.add_argument("--min-words", type=int, default=12)
    parser.add_argument(
        "--max-contexts",
        type=int,
        default=3,
        help="A unit in more distinct lines than this (either side) is boilerplate",
    )
    parser.add_argument(
        "--max-file-items",
        type=int,
        default=10,
        help="A unit in more items of one file than this and than --max-file-share "
        "of the file (either side) is boilerplate",
    )
    parser.add_argument(
        "--max-file-share",
        type=float,
        default=0.001,
        help="Share of a file's items a unit may occur in before it counts as scaffold",
    )
    parser.add_argument(
        "--min-line-words",
        type=int,
        default=6,
        help="Words a whole shared line needs (sentences need --min-words)",
    )
    parser.add_argument(
        "--min-sentences",
        type=int,
        default=2,
        help="Shared sentences needed when no whole line is shared",
    )
    parser.add_argument(
        "--cve-scope",
        choices=["text", "subject"],
        default="text",
        help="Against-side CVEs: source_id and every CVE in the user text (text), or "
        "only the item's own subject CVE (subject)",
    )
    parser.add_argument(
        "--clean-dir",
        type=Path,
        default=None,
        help="Directory of the *.clean.jsonl files (default: beside each train file)",
    )
    parser.add_argument("--samples-out", type=Path, default=None)
    parser.add_argument(
        "--samples-per-kind",
        type=int,
        default=3,
        help="Samples per reason and match kind",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if (args.dedup_dir / f"{STEP}.json").exists():
        raise SystemExit(f"{STEP}.json exists in {args.dedup_dir}; already ran")
    already = {(r["file"], r["id"]) for r in read_removed_rows(args.dedup_dir)}
    rows, stats, details = find_overlaps(
        list(args.train),
        list(args.against),
        already=already,
        min_words=args.min_words,
        max_contexts=args.max_contexts,
        min_line_words=args.min_line_words,
        max_file_items=args.max_file_items,
        max_file_share=args.max_file_share,
        min_sentences=args.min_sentences,
        cve_scope=args.cve_scope,
    )
    for name, n in stats["removed_by_task_reason"].items():
        print(f"{name}: {n}")
    apply_post_dedup_removals(
        args.dedup_dir,
        step=STEP,
        reasons=REASONS,
        train_paths=list(args.train),
        rows=rows,
        clean_dir=args.clean_dir,
        summary={
            "against": [str(p) for p in args.against],
            "min_words": args.min_words,
            "min_line_words": args.min_line_words,
            "max_contexts": args.max_contexts,
            "max_file_items": args.max_file_items,
            "max_file_share": args.max_file_share,
            "min_sentences": args.min_sentences,
            "cve_scope": args.cve_scope,
            "seed": args.seed,
            **stats,
        },
    )
    print(f"{STEP}: {len(rows)} removed -> {args.dedup_dir / (STEP + '.json')}")
    if args.samples_out is not None:
        write_samples(
            args.samples_out,
            rows,
            details,
            k=args.samples_per_kind,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
