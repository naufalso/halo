"""Stage 4 mid-training (branch B), step 3: checks without paid APIs, then the corpus.

Reads the raw rewrites of one or more generation runs and applies, in order:
1. format: finish_reason "stop", thinking-off rows only (unless --keep-thinking),
   a leading preamble line ("Here is ...:") removed, at least --min-words words;
2. ID check: every ATT&CK, CWE, CAPEC, CVE and mitigation ID in the rewrite must be
   in the seed's ``allowed_ids`` (IDs in the record, the record's own ID, its
   train-filtered catalog relations, parents of allowed sub-techniques);
3. 13-gram decontamination against every benchmark file and every CTI test item
   (user prompt and answer), per-file 1% template removal;
4. exact duplicates (normalised text), then near duplicates (MinHash on word
   5-grams, 128 permutations, Jaccard >= 0.8 confirmed on the shingle sets).

Writes ``corpus-XXXXX.jsonl`` shards (columns: text, source, source_id, form, model,
seed, id), ``judge_queue.jsonl`` (seed record plus rewrite), ``filter_report.json``
(counts per kind and form at each step, drop rates, tokens) and ``samples.md``.
Token counts are the server's completion-token counts (Gemma tokenizer).

Run on a compute node: scripts/slurm/stage4_midtrain_filter.sbatch.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_midtrain_lib import (
    NgramIndex,
    against_paths,
    catalog_label_ngrams,
    extract_ids,
    git_state,
    now_utc,
    sha256_path,
    write_json,
)

from cybercti.data.dedup import (
    choose_lsh_params,
    compute_ngram_hashes,
    compute_shingle_hashes,
    make_minhash_params,
    minhash_signature,
    normalize_exact,
    tokenize_for_ngrams,
    tokens_to_hashes,
)

REPO = Path(__file__).resolve().parents[1]
_PREAMBLE = re.compile(r"^\s*(?:sure|certainly|of course|here is|here's|here are|below is)\b[^\n]{0,200}:\s*\n", re.IGNORECASE)
SHARD_ROWS = 50_000


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


_QA_LINE = re.compile(r"^\s*(?:\*\*)?(Q|A)(?:\*\*)?\s*[:.]\s*(?:\*\*)?\s*(.*)$")


def parse_qa(text: str) -> list[dict[str, str]] | None:
    """Q:/A: pairs from a QA rewrite; None unless every Q has one A and there are 3 or more."""
    pairs: list[dict[str, str]] = []
    cur: str | None = None
    for line in text.split("\n"):
        m = _QA_LINE.match(line)
        if m:
            tag, body = m.group(1), m.group(2).strip()
            if tag == "Q":
                if cur == "Q":
                    return None
                pairs.append({"question": body, "answer": ""})
                cur = "Q"
            else:
                if cur != "Q":
                    return None
                pairs[-1]["answer"] = body
                cur = "A"
        elif line.strip():
            if cur == "Q":
                pairs[-1]["question"] += " " + line.strip()
            elif cur == "A":
                pairs[-1]["answer"] += "\n" + line.strip()
            else:
                return None
    if cur != "A" or len(pairs) < 3 or any(not p["question"] or not p["answer"] for p in pairs):
        return None
    return pairs


def display_title(seed: dict[str, Any]) -> str:
    base = str(seed["source_id"]).split("#", 1)[0]
    title = str(seed.get("title") or "")
    kind = seed["kind"]
    if kind in ("nvd_cve",):
        return base
    if kind in ("sentinel_rule", "splunk_detection"):
        return title
    if kind == "attack_procedures_group":
        return f"{title} ({base})"
    return f"{base}: {title}" if title and title != base else base


def percentiles(vals: list[int]) -> dict[str, Any]:
    if not vals:
        return {}
    a = np.array(vals)
    return {
        "n": len(vals),
        "sum": int(a.sum()),
        "mean": round(float(a.mean()), 1),
        "p50": int(np.percentile(a, 50)),
        "p90": int(np.percentile(a, 90)),
        "p99": int(np.percentile(a, 99)),
        "max": int(a.max()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", nargs="+", required=True, type=Path, help="raw.jsonl files")
    ap.add_argument("--seeds", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tasks-dir", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks"))
    ap.add_argument("--benchmarks-dir", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks"))
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--keep-thinking", action="store_true")
    ap.add_argument("--near-dup-threshold", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--catalog-dir", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs"))
    ap.add_argument("--strict-labels", action="store_true", help="no catalog-label exemption in the 13-gram index")
    args = ap.parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    seeds = {r["seed_id"]: r for r in iter_jsonl(args.seeds)}
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for p in args.raw:
        for r in iter_jsonl(p):
            if r["id"] in seen_ids:
                continue
            seen_ids.add(r["id"])
            rows.append(r)
    rows.sort(key=lambda r: r["id"])

    steps: dict[str, Counter[str]] = defaultdict(Counter)  # step -> kind|form -> n
    tokens: dict[str, Counter[str]] = defaultdict(Counter)

    def fkey(r: dict[str, Any]) -> str:
        return r["form"] + ("|think-on" if r.get("thinking") else "|think-off") if args.keep_thinking else r["form"]

    def tally(step: str, rs: list[dict[str, Any]]) -> None:
        for r in rs:
            steps[step][f"{r['kind']}|{fkey(r)}"] += 1
            tokens[step][f"{r['kind']}|{fkey(r)}"] += r.get("completion_tokens") or 0

    tally("0_generated", rows)
    gen_tokens_all = sum((r.get("completion_tokens") or 0) for r in rows)

    # 1. format
    fmt_drop: Counter[str] = Counter()
    kept = []
    for r in rows:
        if r.get("thinking") and not args.keep_thinking:
            fmt_drop["thinking_on_row"] += 1
            continue
        if r.get("finish_reason") != "stop":
            fmt_drop[f"finish_{r.get('finish_reason')}"] += 1
            continue
        text = (r.get("content") or "").strip()
        m = _PREAMBLE.match(text)
        if m:
            text = text[m.end():].strip()
            fmt_drop["preamble_line_removed_kept"] += 1
        if len(text.split()) < args.min_words:
            fmt_drop["too_short"] += 1
            continue
        if r["seed_id"] not in seeds:
            fmt_drop["seed_missing"] += 1
            continue
        r["text"] = text
        kept.append(r)
    tally("1_format", kept)

    # 2. ID check
    id_drop_by_form: Counter[str] = Counter()
    id_total_by_form: Counter[str] = Counter()
    id_drop_by_kf: Counter[str] = Counter()
    id_total_by_kf: Counter[str] = Counter()
    bad_id_examples: list[dict[str, Any]] = []
    bad_kinds: Counter[str] = Counter()
    kept2 = []
    for r in kept:
        allowed = set(seeds[r["seed_id"]]["allowed_ids"])
        found = extract_ids(r["text"])
        bad = sorted(found - allowed)
        id_total_by_form[fkey(r)] += 1
        id_total_by_kf[f"{r['kind']}|{fkey(r)}"] += 1
        if bad:
            id_drop_by_form[fkey(r)] += 1
            id_drop_by_kf[f"{r['kind']}|{fkey(r)}"] += 1
            for b in bad:
                bad_kinds[re.match(r"[A-Z]+", b).group(0)] += 1  # type: ignore[union-attr]
            if len(bad_id_examples) < 2000:
                bad_id_examples.append({"id": r["id"], "bad_ids": bad})
            continue
        kept2.append(r)
    tally("2_id_check", kept2)
    id_rates = {
        f: {"checked": id_total_by_form[f], "dropped": id_drop_by_form[f],
            "drop_rate": round(id_drop_by_form[f] / max(id_total_by_form[f], 1), 4)}
        for f in sorted(id_total_by_form)
    }

    # 3. 13-gram decontamination
    print(f"[{time.time() - t0:.0f}s] building 13-gram index", flush=True)
    exclude = None if args.strict_labels else catalog_label_ngrams(args.catalog_dir)
    index = NgramIndex(against_paths(args.benchmarks_dir, args.tasks_dir), workers=args.workers, exclude=exclude)
    index_strict = NgramIndex(against_paths(args.benchmarks_dir, args.tasks_dir), workers=args.workers, exclude=None, mask=False)
    strict_removed: Counter[str] = Counter()
    decon_files: Counter[str] = Counter()
    decon_examples: list[dict[str, Any]] = []
    kept3 = []
    for r in kept2:
        if index_strict.matches(r["text"]):
            strict_removed[fkey(r)] += 1
        hits = index.matches(r["text"])
        if hits:
            r["_decon"] = 1
        if hits:
            for f in hits:
                decon_files[f] += 1
            if len(decon_examples) < 500:
                decon_examples.append({"id": r["id"], "files": hits})
            continue
        kept3.append(r)
    tally("3_decontam", kept3)

    # 4a. exact duplicates
    seen: set[str] = set()
    kept4 = []
    exact_dups = 0
    for r in kept3:
        key = normalize_exact(r["text"])
        if key in seen:
            exact_dups += 1
            continue
        seen.add(key)
        kept4.append(r)
    tally("4a_exact_dedup", kept4)

    # 4b. near duplicates (first kept wins, in ID order)
    print(f"[{time.time() - t0:.0f}s] near-duplicate pass on {len(kept4)} rows", flush=True)
    num_perm = 128
    a, b = make_minhash_params(num_perm, args.seed)
    bands, rows_per = choose_lsh_params(num_perm, args.near_dup_threshold)
    tables: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(bands)]
    shingles: list[np.ndarray] = []
    kept5 = []
    near_dups = 0
    for r in kept4:
        sh = compute_shingle_hashes(tokens_to_hashes(tokenize_for_ngrams(r["text"])), 5)
        sig = minhash_signature(sh, a, b)
        cands: set[int] = set()
        keys = []
        for bi in range(bands):
            k = sig[bi * rows_per : (bi + 1) * rows_per].tobytes()
            keys.append(k)
            cands.update(tables[bi].get(k, ()))
        dup = False
        for c in cands:
            other = shingles[c]
            inter = len(np.intersect1d(sh, other, assume_unique=True))
            union = len(sh) + len(other) - inter
            if union and inter / union >= args.near_dup_threshold:
                dup = True
                break
        if dup:
            near_dups += 1
            continue
        idx = len(shingles)
        shingles.append(sh)
        for bi, k in enumerate(keys):
            tables[bi][k].append(idx)
        kept5.append(r)
    tally("4b_near_dedup", kept5)

    # Near-copy of the seed: share of the rewrite's word 8-grams found in its seed record.
    def grams8(text: str) -> np.ndarray:
        h1, _ = compute_ngram_hashes(tokens_to_hashes(tokenize_for_ngrams(text)), 8)
        return h1

    seed_grams: dict[str, np.ndarray] = {}
    copy_by: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for r in kept:
        sid = r["seed_id"]
        if sid not in seed_grams:
            seed_grams[sid] = grams8(seeds[sid]["text"])
        g = grams8(r["text"])
        ratio = float(np.isin(g, seed_grams[sid]).mean()) if len(g) else 0.0
        r["copy8"] = ratio
        copy_by[fkey(r)].append((ratio, r.get("completion_tokens") or 0))
    copy_stats = {}
    for k, vals in sorted(copy_by.items()):
        ratios = np.array([v[0] for v in vals])
        toks = np.array([v[1] for v in vals], dtype=float)
        tot = max(toks.sum(), 1.0)
        copy_stats[k] = {
            "rows": len(vals),
            "mean": round(float(ratios.mean()), 3),
            "p50": round(float(np.percentile(ratios, 50)), 3),
            "p90": round(float(np.percentile(ratios, 90)), 3),
            "copied_token_share": round(float((ratios * toks).sum() / tot), 3),
            "token_share_rows_ge_0.5": round(float(toks[ratios >= 0.5].sum() / tot), 3),
            "token_share_rows_ge_0.8": round(float(toks[ratios >= 0.8].sum() / tot), 3),
        }

    # QA pairs for chat wrapping at bake time (Stage 5 request).
    qa_stats: Counter[str] = Counter()
    for r in kept5:
        if r["form"] == "qa":
            r["qa"] = parse_qa(r["text"])
            qa_stats["parsed" if r["qa"] is not None else "failed"] += 1
            if r["qa"] is not None:
                qa_stats["pairs"] += len(r["qa"])
        else:
            r["qa"] = None

    # Outputs
    for old in args.out_dir.glob("corpus-*.jsonl"):
        old.unlink()
    shard_paths = []
    for si in range(0, max(len(kept5), 1), SHARD_ROWS):
        path = args.out_dir / f"corpus-{si // SHARD_ROWS:05d}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in kept5[si : si + SHARD_ROWS]:
                fh.write(json.dumps({
                    "text": r["text"],
                    "title": display_title(seeds[r["seed_id"]]),
                    "qa": r.get("qa"),
                    "source": str(r["source"]),
                    "source_id": str(r["source_id"]),
                    "form": str(r["form"]),
                    "model": str(r["model"]),
                    "seed": int(r["seed"]),
                    "id": str(r["id"]),
                }, ensure_ascii=False) + "\n")
        shard_paths.append(path.name)
    with (args.out_dir / "judge_queue.jsonl").open("w", encoding="utf-8") as fh:
        for r in kept5:
            s = seeds[r["seed_id"]]
            fh.write(json.dumps({
                "id": r["id"], "kind": r["kind"], "form": r["form"],
                "source": r["source"], "source_id": r["source_id"],
                "source_record": s["text"], "rewrite": r["text"],
            }, ensure_ascii=False) + "\n")

    final_tokens = [r.get("completion_tokens") or 0 for r in kept5]
    tok_by_form: dict[str, list[int]] = defaultdict(list)
    for r in kept5:
        tok_by_form[fkey(r)].append(r.get("completion_tokens") or 0)
    report = {
        "inputs": [str(p) for p in args.raw],
        "rows_read": len(rows),
        "generated_completion_tokens": gen_tokens_all,
        "format_drops": dict(fmt_drop),
        "id_check_by_form": id_rates,
        "id_check_by_kind_form": {
            k: {"checked": id_total_by_kf[k], "dropped": id_drop_by_kf[k], "drop_rate": round(id_drop_by_kf[k] / max(id_total_by_kf[k], 1), 4)}
            for k in sorted(id_total_by_kf)
        },
        "id_check_bad_id_types": dict(bad_kinds),
        "decontam_rows_removed_by_matched_file": dict(decon_files.most_common()),
        "decontam_rows_removed_by_form": dict(sorted(Counter(fkey(r) for r in kept2 if r.get("_decon")).items())),
        "decontam_rows_removed_by_form_strict_no_exemption": dict(sorted(strict_removed.items())),
        "seed_copy_ratio": copy_stats,
        "exact_duplicates_removed": exact_dups,
        "qa_parse": dict(qa_stats),
        "near_duplicates_removed": near_dups,
        "counts_by_step": {k: dict(sorted(v.items())) for k, v in steps.items()},
        "tokens_by_step": {k: dict(sorted(v.items())) for k, v in tokens.items()},
        "rows_by_step": {k: sum(v.values()) for k, v in steps.items()},
        "tokens_total_by_step": {k: sum(v.values()) for k, v in tokens.items()},
        "final_token_lengths": percentiles(final_tokens),
        "final_token_lengths_by_form": {f: percentiles(v) for f, v in sorted(tok_by_form.items())},
        "corpus_shards": shard_paths,
        "against_files": index.stats,
        "label_exemption": {"on": not args.strict_labels, "index_ngrams_removed": index.label_ngrams_excluded, "cvss_vectors_masked": True},
        "git": git_state(REPO),
        "script_sha256": sha256_path(Path(__file__)),
        "seeds_sha256": sha256_path(args.seeds),
        "finished_utc": now_utc(),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(args.out_dir / "filter_report.json", report)
    write_json(args.out_dir / "filter_drops_detail.json", {"bad_id_examples": bad_id_examples, "decontam_examples": decon_examples})

    # Samples: 2 per form from the final corpus, with their seed record.
    by_form: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kept5:
        by_form[r["form"]].append(r)
    lines = ["# Mid-training corpus samples (seeded)", ""]
    for f in sorted(by_form):
        for r in rng.sample(by_form[f], min(2, len(by_form[f]))):
            lines += [f"## {f}: {r['id']}", "", "Source record:", "", "```", seeds[r["seed_id"]]["text"], "```", "", "Rewrite:", "", r["text"], ""]
    (args.out_dir / "samples.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("rows_by_step", "tokens_total_by_step", "id_check_by_form", "final_token_lengths")}, indent=1))


if __name__ == "__main__":
    main()
