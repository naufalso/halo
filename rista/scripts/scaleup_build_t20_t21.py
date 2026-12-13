"""Build the t20 (NER) and t21 (catalog MCQ) train and dev files and remove overlap.

Run on a compute node (never the login node), with the git checkout as the current
directory (the recorded commit is read from it) and the shared data root::

    PYTHONPATH=src CYBERCTI_RAW_DIR=<data-root>/data/raw \\
        python scripts/scaleup_build_t20_t21.py --data-root <data-root> [--install]

Steps:

1. Refuse a dirty code tree (``--allow-dirty`` records ``git_dirty: true``) and check
   every ``data/processed/benchmarks/*.jsonl`` against ``datasets.yaml``.
2. Build ``t20.generate`` (CyNER and native AZERG), ``t20.generate_annoctr`` (CC-BY-SA:
   AnnoCTR and AZERG AnnoCTRPlus, in its own ``cc_by_sa/`` directory) and
   ``t21.generate`` into a fresh work directory
   ``data/processed/stage3/<cutoff>/scaleup_t20_t21/``. Every item passes the Stage 3
   ``check_items`` rules.
3. ``cybercti.data.dedup`` with clean output against every benchmark file and every
   Stage 3 ``*_test.jsonl`` (exact, 13-gram after template removal, MinHash 0.8, and
   exact duplicates within train and dev).
4. Extra checks, recorded as one post-dedup step (``t20_t21_overlap``):

   * t20, on the text after ``Text:`` (lowercase words, no punctuation): equal to the
     text of any NER benchmark item or MINERVA AZERG/AnnoCTR STIX test passage; any
     shared word 13-gram with any benchmark, test or passage text; any shared sentence
     or whole text of 8 to 12 words with them (``ner_*`` reasons). Permissive items
     that share text with the AnnoCTR train or dev files are dropped
     (``annoctr_isolation``).
   * t21, against every benchmark scored by ``mcq``: stem (user text before the first
     option) equal after normalisation; a 13-gram of the stem in a benchmark item's
     user text (13-grams in more than 1% of t21 stems are template and ignored);
     lexical cosine similarity of stem plus gold text at or above
     ``--sim-threshold`` (default 0.5) or, for description questions,
     ``--desc-sim-threshold`` (default 0.4) (TF-IDF over word unigrams and bigrams, no embedding model is
     available locally). Every t21 gold text is a catalog label, so a gold text equal
     to a benchmark gold text, or sharing a 13-gram with a benchmark, is counted but
     not removed (``extract_substantive_answer`` convention).
   * held-out: a train item is dropped when it shares with a dev item of the same task
     (t20: equal text, a 13-gram or an 8 to 12 word sentence; t21: the same fact, the
     same stem and answer, or a non-template 13-gram of the description paragraph).

5. Write ``report.json`` and, with ``--install``, copy the built and clean files to
   ``data/processed/stage3/<cutoff>/tasks/`` and ``.../cc_by_sa/tasks/`` without
   overwriting anything.

``--build-only DIR`` only runs step 2 into DIR (for the determinism check).
"""

from __future__ import annotations

import argparse
import datetime
import json
import re
import shutil
import sys
import zlib
from collections import Counter
from collections.abc import Iterable
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np

from cybercti.data.build import check_items
from cybercti.data.config import GenContext, load_data_config
from cybercti.data.dedup import (
    apply_post_dedup_removals,
    compute_ngram_hashes,
    extract_user_text,
    normalize_exact,
    run_dedup,
    tokenize_for_ngrams,
    tokens_to_hashes,
    verify_manifest_sha256,
)
from cybercti.provenance import require_clean_code, sha256_file
from cybercti.schema import Item, load_items, save_items
from cybercti.tasks import get_default_registry, t20, t21

STEP = "t20_t21_overlap"
REASONS = [
    "ner_text_exact",
    "ner_ngram13",
    "ner_short_sentence",
    "annoctr_isolation",
    "mcq_stem_exact",
    "mcq_stem_ngram13",
    "mcq_lexical_sim",
    "heldout_dev",
]
NGRAM = 13
SHORT_MIN, SHORT_MAX = 8, 12
TEMPLATE_DF = 0.01
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_OPTION_RE = re.compile(r"\n\n(?=A\) )")
_MCQ_LINE_RE = re.compile(r"^([A-J])\)\s?(.*)$")


# Text units -----------------------------------------------------------------------


def ner_body(item: Item) -> str:
    user = extract_user_text(item)
    _, sep, body = user.partition("\nText:\n")
    return body if sep else user


def words(text: str) -> list[str]:
    return tokenize_for_ngrams(text)


def joined(tokens: list[str]) -> str:
    return " ".join(tokens)


def ngram_h1(tokens: list[str], n: int = NGRAM) -> np.ndarray:
    if len(tokens) < n:
        return np.empty(0, dtype=np.uint64)
    return compute_ngram_hashes(tokens_to_hashes(tokens), n)[0]


def short_units(text: str) -> set[str]:
    """Sentences (and the whole text) of 8 to 12 words, as joined lowercase words."""
    out: set[str] = set()
    for part in [text, *_SENT_SPLIT.split(text)]:
        toks = words(part)
        if SHORT_MIN <= len(toks) <= SHORT_MAX:
            out.add(joined(toks))
    return out


def windows(toks: list[str]) -> Iterable[str]:
    """Every run of 8 to 12 consecutive words."""
    for k in range(SHORT_MIN, SHORT_MAX + 1):
        for i in range(len(toks) - k + 1):
            yield joined(toks[i : i + k])


class TextIndex:
    """Exact texts, 13-gram hashes and short units of an against side.

    ``exact=True`` sources (NER benchmark texts, passages, dev items) also index every
    8 to 12 word run, so a short sentence of a train item found anywhere inside them
    counts; for the other sources only whole short sentences are indexed.
    """

    def __init__(self) -> None:
        self.exact: dict[str, str] = {}
        self.short: dict[str, str] = {}
        self.windows: dict[str, str] = {}
        self._grams: list[np.ndarray] = []
        self._gram_src: list[np.ndarray] = []
        self.sources: list[str] = []
        self.grams = np.empty(0, dtype=np.uint64)
        self.gram_src = np.empty(0, dtype=np.int32)

    def add(self, text: str, source: str, *, exact: bool) -> None:
        toks = words(text)
        if not toks:
            return
        idx = len(self.sources)
        self.sources.append(source)
        if exact:
            self.exact.setdefault(joined(toks), source)
            for win in windows(toks):
                self.windows.setdefault(win, source)
        for unit in short_units(text):
            self.short.setdefault(unit, source)
        h = ngram_h1(toks)
        if len(h):
            self._grams.append(h)
            self._gram_src.append(np.full(len(h), idx, dtype=np.int32))

    def freeze(self) -> None:
        if self._grams:
            grams = np.concatenate(self._grams)
            src = np.concatenate(self._gram_src)
            order = np.argsort(grams, kind="stable")
            self.grams, self.gram_src = grams[order], src[order]
        self._grams, self._gram_src = [], []

    def gram_hit(self, hashes: np.ndarray) -> str | None:
        if not len(hashes) or not len(self.grams):
            return None
        pos = np.searchsorted(self.grams, hashes)
        pos = np.minimum(pos, len(self.grams) - 1)
        hit = np.nonzero(self.grams[pos] == hashes)[0]
        if not len(hit):
            return None
        return self.sources[int(self.gram_src[pos[hit[0]]])]

    def short_hit(self, text: str) -> str | None:
        """An indexed short sentence inside ``text``, or a short sentence of ``text``
        inside an ``exact`` source."""
        for win in windows(words(text)):
            if win in self.short:
                return self.short[win]
        for unit in sorted(short_units(text)):
            if unit in self.windows:
                return self.windows[unit]
        return None

    def hit(self, text: str) -> tuple[str, str] | None:
        """(reason suffix, matched source) of the first check that matches."""
        toks = words(text)
        src = self.exact.get(joined(toks))
        if src:
            return "text_exact", src
        src = self.gram_hit(ngram_h1(toks))
        if src:
            return "ngram13", src
        src = self.short_hit(text)
        if src:
            return "short_sentence", src
        return None


def iter_item_texts(paths: Iterable[Path]) -> Iterable[tuple[str, str]]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    user = "\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
                    yield f"{path.name}:{row['id']}", user


def ner_benchmark_bodies(paths: Iterable[Path]) -> Iterable[tuple[str, str]]:
    for path in paths:
        for item in load_items(path):
            yield f"{path.name}:{item.id}", ner_body(item)


def passage_texts(paths: Iterable[Path]) -> Iterable[tuple[str, str]]:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    text = "\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
                    yield f"{path.name}:{row['id']}", text


# MCQ parsing ------------------------------------------------------------------------


def split_mcq(user: str) -> tuple[str, dict[str, str]]:
    """Stem and {letter: option text} of an MCQ user message."""
    parts = _OPTION_RE.split(user, maxsplit=1)
    stem = parts[0].strip()
    options: dict[str, str] = {}
    if len(parts) == 2:
        for line in parts[1].splitlines():
            m = _MCQ_LINE_RE.match(line.strip())
            if m:
                options[m.group(1)] = m.group(2).strip()
    return stem, options


def mcq_stem_gold(item: Item) -> tuple[str, str]:
    stem, options = split_mcq(extract_user_text(item))
    gold = str(item.parsed_answer().get("choice", "")).strip().upper()
    return stem, options.get(gold, "")


_FEATURES = 1 << 22


def _features(text: str) -> Counter[int]:
    toks = words(text)
    feats = [f"u:{t}" for t in toks] + [f"b:{a} {b}" for a, b in pairwise(toks)]
    return Counter(zlib.crc32(f.encode("utf-8")) % _FEATURES for f in feats)


def tfidf_max_similarity(queries: list[str], refs: list[str], chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Max cosine of each query against ``refs`` and the index of the best ref."""
    from scipy import sparse

    docs = [_features(t) for t in queries + refs]
    df: Counter[int] = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)
    idf = {f: np.log((1 + n) / (1 + c)) + 1.0 for f, c in df.items()}

    def matrix(rows: list[Counter[int]]) -> Any:
        data, ind, ptr = [], [], [0]
        for d in rows:
            vals = {f: (1.0 + np.log(c)) * idf[f] for f, c in d.items()}
            norm = float(np.sqrt(sum(v * v for v in vals.values()))) or 1.0
            for f in sorted(vals):
                ind.append(f)
                data.append(vals[f] / norm)
            ptr.append(len(ind))
        return sparse.csr_matrix((data, ind, ptr), shape=(len(rows), _FEATURES))

    q = matrix(docs[: len(queries)])
    r = matrix(docs[len(queries) :]).T.tocsc()
    best = np.zeros(len(queries))
    arg = np.zeros(len(queries), dtype=np.int64)
    for start in range(0, len(queries), chunk):
        sims = (q[start : start + chunk] @ r).toarray()
        if sims.shape[1]:
            arg[start : start + chunk] = sims.argmax(axis=1)
            best[start : start + chunk] = sims.max(axis=1)
    return best, arg


# Checks ----------------------------------------------------------------------------


def removal(item_id: str, file: Path, reason: str, matched: str, score: float = 1.0) -> dict[str, Any]:
    mfile, _, mid = matched.partition(":")
    return {
        "id": item_id,
        "file": str(file),
        "reason": reason,
        "matched_file": mfile,
        "matched_id": mid,
        "score": round(float(score), 4),
    }


def t20_checks(
    files: dict[Path, list[Item]],
    against: TextIndex,
    annoctr: TextIndex,
    permissive: set[Path],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path, items in files.items():
        for item in items:
            body = ner_body(item)
            hit = against.hit(body)
            if hit:
                rows.append(removal(item.id, path, f"ner_{hit[0]}", hit[1]))
                continue
            if path in permissive:
                hit = annoctr.hit(body)
                if hit:
                    rows.append(removal(item.id, path, "annoctr_isolation", hit[1]))
    return rows


def t20_heldout(train: dict[Path, list[Item]], dev: dict[Path, list[Item]], removed: set[str]) -> list[dict[str, Any]]:
    idx = TextIndex()
    for path, items in dev.items():
        for item in items:
            idx.add(ner_body(item), f"{path.name}:{item.id}", exact=True)
    idx.freeze()
    rows: list[dict[str, Any]] = []
    for path, items in train.items():
        for item in items:
            if item.id in removed:
                continue
            hit = idx.hit(ner_body(item))
            if hit:
                rows.append(removal(item.id, path, "heldout_dev", hit[1]))
    return rows


def template_grams(stems: list[str]) -> set[int]:
    df: Counter[int] = Counter()
    for stem in stems:
        df.update({int(h) for h in ngram_h1(words(stem))})
    limit = max(1, int(TEMPLATE_DF * len(stems)))
    return {h for h, c in df.items() if c > limit}


def t21_checks(
    files: dict[Path, list[Item]],
    bench: list[tuple[str, str, str, str]],
    sim_threshold: float,
    desc_sim_threshold: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    """Benchmark overlap of t21 items; ``bench`` holds (source, stem, gold text, user text).

    Every t21 gold text is a catalog label (a name with its ID). Following the
    ``extract_substantive_answer`` convention, a label shared with a benchmark is
    counted in the stats, not removed; the stem checks and the similarity of stem plus
    gold text decide removal. Description questions (``*_from_description``) use the
    lower ``desc_sim_threshold``: a benchmark that asks about the same catalog entry
    often quotes the same description sentence with a different question around it.
    """
    if desc_sim_threshold is None:
        desc_sim_threshold = sim_threshold
    bench_stems: dict[str, str] = {}
    gram_index = TextIndex()
    gold_labels: dict[str, str] = {}
    for src, stem, gold, user in bench:
        bench_stems.setdefault(joined(words(stem)), src)
        gram_index.add(f"{user}\n{gold}", src, exact=False)
        if gold:
            gold_labels.setdefault(joined(words(gold)), src)
    gram_index.freeze()
    all_items = [(path, it) for path, items in files.items() for it in items]
    parsed = [mcq_stem_gold(it) for _, it in all_items]
    template = template_grams([s for s, _ in parsed])
    best, arg = tfidf_max_similarity(
        [f"{s} {g}" for s, g in parsed], [f"{s} {g}" for _, s, g, _ in bench]
    )
    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "label_answer_equals_benchmark_gold": 0,
        "label_answer_13gram_in_benchmark": 0,
    }
    review: list[dict[str, Any]] = []
    sims_kept: list[float] = []
    for i, ((path, item), (stem, gold)) in enumerate(zip(all_items, parsed, strict=True)):
        stoks = words(stem)
        reason = matched = None
        score = 1.0
        hit = bench_stems.get(joined(stoks))
        if hit:
            reason, matched = "mcq_stem_exact", hit
        if reason is None:
            h = np.array([g for g in ngram_h1(stoks) if int(g) not in template], dtype=np.uint64)
            hit = gram_index.gram_hit(h)
            if hit:
                reason, matched = "mcq_stem_ngram13", hit
        limit = desc_sim_threshold if is_description(item) else sim_threshold
        if reason is None and best[i] >= limit:
            reason, matched, score = "mcq_lexical_sim", bench[int(arg[i])][0], best[i]
        if joined(words(gold)) in gold_labels:
            stats["label_answer_equals_benchmark_gold"] += 1
        if gram_index.gram_hit(ngram_h1(words(gold))):
            stats["label_answer_13gram_in_benchmark"] += 1
        if best[i] >= 0.4:
            ref = bench[int(arg[i])]
            review.append(
                {
                    "score": round(float(best[i]), 4),
                    "id": item.id,
                    "ours": f"{stem} || {gold}",
                    "bench_id": ref[0],
                    "bench": f"{ref[1]} || {ref[2]}",
                    "removed_as": reason,
                }
            )
        if reason is not None:
            rows.append(removal(item.id, path, reason, str(matched), score))
        else:
            sims_kept.append(float(best[i]))
    edges = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    stats["max_similarity_histogram_all"] = {
        f"{lo:.1f}-{hi:.1f}": int(((best >= lo) & (best < hi)).sum()) for lo, hi in pairwise(edges)
    }
    stats["max_similarity_kept_max"] = round(max(sims_kept), 4) if sims_kept else None
    stats["template_13grams"] = len(template)
    review.sort(key=lambda r: -r["score"])
    return rows, stats, review


def is_description(item: Item) -> bool:
    return str(item.meta.extra.get("question_type", "")).endswith("_from_description")


def description_body(stem: str) -> str:
    """The description paragraph of a description stem, without the question around it.

    Held-out 13-grams are taken from this part only, so a gram that spans the fixed
    question text and the first words of a description does not count as overlap.
    """
    body = max(stem.split("\n\n"), key=len).strip()
    return body.removeprefix("Description:").strip()


def t21_fact(item: Item) -> frozenset[str]:
    extra = item.meta.extra
    return frozenset({str(extra["subject"]), str(extra["answer_id"])})


def t21_heldout(
    train: dict[Path, list[Item]], dev: dict[Path, list[Item]], removed: set[str]
) -> list[dict[str, Any]]:
    dev_items = [it for items in dev.values() for it in items]
    facts = {t21_fact(it): it.id for it in dev_items}
    pairs = {
        (joined(words(s)), normalize_exact(g)): it.id
        for it in dev_items
        for s, g in [mcq_stem_gold(it)]
    }
    all_desc = [
        description_body(mcq_stem_gold(it)[0])
        for items in [*train.values(), *dev.values()]
        for it in items
        if is_description(it)
    ]
    template = template_grams(all_desc)
    idx = TextIndex()
    for it in dev_items:
        if is_description(it):
            idx.add(description_body(mcq_stem_gold(it)[0]), f"dev:{it.id}", exact=False)
    idx.freeze()
    rows: list[dict[str, Any]] = []
    for path, items in train.items():
        for it in items:
            if it.id in removed:
                continue
            stem, gold = mcq_stem_gold(it)
            hit = facts.get(t21_fact(it)) or pairs.get((joined(words(stem)), normalize_exact(gold)))
            if hit:
                hit = f"dev:{hit}"
            elif is_description(it):
                body = words(description_body(stem))
                h = np.array([g for g in ngram_h1(body) if int(g) not in template], dtype=np.uint64)
                hit = idx.gram_hit(h)
            if hit:
                rows.append(removal(it.id, path, "heldout_dev", hit))
    return rows


# Build --------------------------------------------------------------------------------


def build_raw(ctx: GenContext, out: Path) -> dict[str, Path]:
    """Generate every set, run the Stage 3 checks, write one file per split."""
    registry = get_default_registry()
    for tid in ("t20", "t21"):
        registry.get(tid)
    sets = {
        "t20": (t20.generate(ctx), out / "tasks"),
        "t20_cc_by_sa": (t20.generate_annoctr(ctx), out / "cc_by_sa" / "tasks"),
        "t21": (t21.generate(ctx), out / "tasks"),
    }
    paths: dict[str, Path] = {}
    for name, (items, folder) in sets.items():
        task = name.split("_")[0]
        check_items(task, items, ctx)
        for split in ("train", "dev"):
            rows = [it for it in items if it.split == split]
            path = folder / f"{task}_{split}.jsonl"
            save_items(rows, path)
            paths[f"{name}_{split}"] = path
            print(f"{name} {split}: {len(rows)} -> {path}", flush=True)
    return paths


def summarize(items: list[Item]) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": len(items)}
    out["by_source"] = dict(sorted(Counter(i.meta.source for i in items).items()))
    if items and items[0].task == "t21":
        out["by_question_type"] = dict(sorted(Counter(i.meta.extra["question_type"] for i in items).items()))
        out["by_letter"] = dict(sorted(Counter(i.parsed_answer()["choice"] for i in items).items()))
    if items and items[0].task == "t20":
        out["empty_answers"] = sum(1 for i in items if not i.parsed_answer()["entities"])
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", type=Path, required=True, help="checkout that holds data/")
    ap.add_argument("--cutoff", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sim-threshold", type=float, default=0.5)
    ap.add_argument("--desc-sim-threshold", type=float, default=0.4)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--build-only", type=Path, default=None)
    args = ap.parse_args(argv)

    commit, dirty = require_clean_code(allow_dirty=args.allow_dirty)
    cfg = load_data_config()
    ctx = GenContext.from_config(cfg, cutoff_date=args.cutoff, seed=args.seed, raw_dir=args.data_root / "data" / "raw")
    if args.build_only:
        paths = build_raw(ctx, args.build_only)
        for name, path in sorted(paths.items()):
            print(f"sha256 {name} {sha256_file(path)}")
            print(json.dumps(summarize(load_items(path)), sort_keys=True))
        print(f"t21 generation drops: {json.dumps(t21.collect_questions(ctx)[1], sort_keys=True)}")
        return

    root = args.data_root
    base = root / "data" / "processed" / "stage3" / ctx.cutoff_date
    work = base / "scaleup_t20_t21"
    if work.exists():
        sys.exit(f"{work} exists; move it away first")
    bench_dir = root / "data" / "processed" / "benchmarks"
    bench_files = sorted(bench_dir.glob("*.jsonl"))
    manifest = Path("data/manifests/datasets.yaml")
    verify_manifest_sha256(bench_files, manifest, root=root, require_all_under="data/processed/benchmarks/")
    print(f"{len(bench_files)} benchmark files match {manifest}", flush=True)
    test_files = sorted((base / "tasks").glob("*_test.jsonl"))
    passages = sorted((root / "outputs/stage5/eval/_data/azerg_stix/processed/passages").glob("*.jsonl"))
    if not test_files or len(passages) != 2:
        sys.exit(f"expected Stage 3 test files and 2 MINERVA passage files, got {len(test_files)} and {len(passages)}")

    paths = build_raw(ctx, work)
    dedup_dir = work / "dedup"
    train_paths = [paths[k] for k in sorted(paths)]
    report = run_dedup(
        train_patterns=[str(p) for p in train_paths],
        against_patterns=[str(p) for p in [*bench_files, *test_files]],
        out_dir=dedup_dir,
        workers=args.workers,
        seed=ctx.seed,
        write_clean=True,
    )
    print(f"dedup: {report['totals']}", flush=True)
    clean = {k: p.with_name(f"{p.stem}.clean.jsonl") for k, p in paths.items()}
    loaded = {k: load_items(p) for k, p in clean.items()}

    # Against sides for t20.
    registry = get_default_registry()
    ner_bench = [p for p in bench_files if p.stem in registry and registry.get(p.stem).scorer == "ner_f1"]
    if len(ner_bench) != 4:
        sys.exit(f"expected 4 NER benchmark files, got {[p.name for p in ner_bench]}")
    against = TextIndex()
    for src, body in ner_benchmark_bodies(ner_bench):
        against.add(body, src, exact=True)
    for src, text in passage_texts(passages):
        against.add(text, src, exact=True)
    for src, text in iter_item_texts([*bench_files, *test_files]):
        against.add(text, src, exact=False)
    against.freeze()
    print(f"t20 against index: {len(against.sources)} texts, {len(against.grams)} 13-grams", flush=True)
    annoctr = TextIndex()
    for rec in t20.annoctr_records(ctx.raw_dir / "scaleup/cti/annoctr_cc_by_sa/train.json", "train") + t20.annoctr_records(
        ctx.raw_dir / "scaleup/cti/annoctr_cc_by_sa/dev.json", "dev"
    ):
        annoctr.add(rec.text, f"annoctr_{rec.key}", exact=True)
    annoctr.freeze()

    t20_keys = ["t20_train", "t20_dev", "t20_cc_by_sa_train", "t20_cc_by_sa_dev"]
    rows = t20_checks(
        {paths[k]: loaded[k] for k in t20_keys},
        against,
        annoctr,
        permissive={paths["t20_train"], paths["t20_dev"]},
    )
    del against

    # Against side for t21: every benchmark scored by mcq.
    bench_mcq: list[tuple[str, str, str, str]] = []
    mcq_files = [p for p in bench_files if p.stem in registry and registry.get(p.stem).scorer == "mcq"]
    for p in mcq_files:
        for item in load_items(p):
            stem, gold = mcq_stem_gold(item)
            bench_mcq.append((f"{p.name}:{item.id}", stem, gold, extract_user_text(item)))
    print(f"t21 against: {len(bench_mcq)} MCQ items from {[p.name for p in mcq_files]}", flush=True)
    t21_rows, t21_stats, t21_review = t21_checks(
        {paths[k]: loaded[k] for k in ("t21_train", "t21_dev")},
        bench_mcq,
        args.sim_threshold,
        args.desc_sim_threshold,
    )
    # Quotes benchmark text: local review only, never uploaded.
    with (work / "review_t21_similarity.jsonl").open("w", encoding="utf-8") as fh:
        for row in t21_review:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    rows += t21_rows
    removed = {r["id"] for r in rows}
    rows += t20_heldout(
        {paths[k]: loaded[k] for k in ("t20_train", "t20_cc_by_sa_train")},
        {paths[k]: loaded[k] for k in ("t20_dev", "t20_cc_by_sa_dev")},
        removed,
    )
    rows += t21_heldout({paths["t21_train"]: loaded["t21_train"]}, {paths["t21_dev"]: loaded["t21_dev"]}, removed)

    by_reason = Counter(r["reason"] for r in rows)
    by_reason_file = Counter(f"{Path(r['file']).relative_to(work)}:{r['reason']}" for r in rows)
    by_matched = Counter(f"{r['reason']}:{r['matched_file']}" for r in rows)
    summary = {
        "by_reason": dict(sorted(by_reason.items())),
        "by_file_reason": dict(sorted(by_reason_file.items())),
        "by_matched_file": dict(sorted(by_matched.items())),
        "t21_stats": t21_stats,
        "sim_threshold": args.sim_threshold,
        "desc_sim_threshold": args.desc_sim_threshold,
        "similarity": "TF-IDF cosine over hashed word unigrams and bigrams (no local embedding model)",
    }
    apply_post_dedup_removals(
        dedup_dir, step=STEP, reasons=REASONS, train_paths=train_paths, rows=rows, summary=summary
    )

    dedup_rows = [json.loads(line) for line in (dedup_dir / "removed_ids.jsonl").open(encoding="utf-8")]
    dedup_counts = Counter(
        f"{Path(r['file']).relative_to(work)}:{r['reason']}" for r in dedup_rows if r["reason"] not in REASONS
    )
    built = {k: load_items(p) for k, p in paths.items()}
    final = {k: load_items(p) for k, p in clean.items()}
    out: dict[str, Any] = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "cutoff_date": ctx.cutoff_date,
        "seed": ctx.seed,
        "split_seed": ctx.split_seed,
        "generator_versions": {"t20": t20.GENERATOR_VERSION, "t21": t21.GENERATOR_VERSION},
        "t21_generation_drops": t21.collect_questions(ctx)[1],
        "dedup_removals": dict(sorted(dedup_counts.items())),
        "overlap_removals": summary,
        "files": {},
    }
    for k in sorted(paths):
        out["files"][k] = {
            "built": {"path": str(paths[k]), "sha256": sha256_file(paths[k]), **summarize(built[k])},
            "clean": {"path": str(clean[k]), "sha256": sha256_file(clean[k]), **summarize(final[k])},
        }
    (work / "report.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, sort_keys=True))

    if args.install:
        targets: list[tuple[Path, Path]] = []
        for k, p in paths.items():
            dest_dir = base / "cc_by_sa" / "tasks" if "cc_by_sa" in k else base / "tasks"
            targets += [(p, dest_dir / p.name), (clean[k], dest_dir / clean[k].name)]
        clash = [str(d) for _, d in targets if d.exists()]
        if clash:
            sys.exit(f"refusing to overwrite: {clash}")
        for src, dest in targets:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            print(f"installed {dest} sha256 {sha256_file(dest)}")


if __name__ == "__main__":
    main()
