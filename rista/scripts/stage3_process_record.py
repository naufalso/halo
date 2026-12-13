"""Write the Stage 3 process record (counts, dedup samples, cleaning cases, CISA labels).

Reads the final freeze, the superseded freezes kept from the PR #4 review rounds and
the CISA label snapshots, and writes tables and samples for report writing into
``--out-dir`` (default ``docs/stage3_record``). Sampling is seeded.

Test and benchmark text is not copied: a dedup sample shows the removed train item,
the matched item's ID and file, and the span the two share (which is also in the
train item). Cleaning samples show train items only.

Usage (on a compute node, from the repository root):
    python scripts/stage3_process_record.py --seed 42
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

CUTOFF = "2025-07-01"
TASKS = [
    f"t{i:02d}" for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19)
]
SPLITS = ("train", "dev", "test")
REASONS = ("exact", "ngram", "train_exact", "cve_id", "sentence_exact", "answer_ngram")
FREEZES = (
    # label, directory, what it is
    (
        "pre_review",
        "data/processed/superseded/stage3_2025-07-01_pre_review",
        "first freeze, uploaded before the PR #4 review",
    ),
    (
        "review_r1",
        "data/processed/superseded/stage3_2025-07-01_review_r1",
        "after review round 1 fixes (87d34c9)",
    ),
    (
        "review_r2",
        "data/processed/superseded/stage3_2025-07-01_review_r2",
        "after review round 2 fixes (ccd2784)",
    ),
    (
        "review_r3",
        "data/processed/superseded/stage3_2025-07-01_review_r3",
        "after review round 3 fixes (2b78e34)",
    ),
    ("final", f"data/processed/stage3/{CUTOFF}", "final freeze"),
)
CISA_SNAPSHOTS = (
    ("original", "outputs/stage3/review/cisa_backup/advisories.jsonl"),
    ("review_r1", "outputs/stage3/review/cisa_backup/advisories.r1.jsonl"),
    ("review_r2", "outputs/stage3/review/cisa_backup/advisories.r2.jsonl"),
    ("review_r3", "outputs/stage3/review/cisa_backup/advisories.r3.jsonl"),
    ("final", "data/raw/sources/cisa_advisories/advisories.jsonl"),
)
_WS = re.compile(r"\s+")


def user_text(item: dict[str, Any]) -> str:
    return next(
        (m["content"] for m in reversed(item["prompt"]) if m["role"] == "user"), ""
    )


def load_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [json.loads(line)["id"] for line in path.open(encoding="utf-8")]


def load_items(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            item = json.loads(line)
            out[item["id"]] = item
    return out


def removed_rows(freeze: Path) -> list[dict[str, Any]]:
    path = freeze / "dedup" / "removed_ids.jsonl"
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def counts_table(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, rel, _ in FREEZES:
        freeze = root / rel
        if not (freeze / "dedup" / "removed_ids.jsonl").exists():
            continue
        by_file: dict[str, Counter[str]] = defaultdict(Counter)
        for r in removed_rows(freeze):
            by_file[Path(r["file"]).name][r["reason"]] += 1
        for task in TASKS:
            for split in SPLITS:
                built = len(load_ids(freeze / "tasks" / f"{task}_{split}.jsonl"))
                name = f"{task}_{split}.jsonl"
                removed = by_file.get(name, Counter())
                kept = (
                    built
                    if split == "test"
                    else len(load_ids(freeze / "tasks" / f"{task}_{split}.clean.jsonl"))
                )
                rows.append(
                    {
                        "freeze": label,
                        "task": task,
                        "split": split,
                        "built": built,
                        "kept": kept,
                        **{f"removed_{k}": removed.get(k, 0) for k in REASONS},
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


_INSTRUCTION_RE = re.compile(r"format:|reply with|answer with", re.IGNORECASE)


def without_instructions(text: str) -> str:
    """Drop prompt paragraphs that hold the task instruction and output format."""
    paras = [p for p in text.split("\n\n") if not _INSTRUCTION_RE.search(p)]
    return "\n\n".join(paras)


def _longest(a: str, b: str) -> list[str]:
    wa, wb = _WS.sub(" ", a).split(), _WS.sub(" ", b).split()
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    m = sm.find_longest_match(0, len(wa), 0, len(wb))
    return wa[m.a : m.a + m.size]


def shared_span(a: str, b: str, max_words: int = 80) -> str:
    """Longest run of words the two texts share outside instruction paragraphs (the
    fixed task wording); the full texts only when that leaves nothing shared."""
    words = _longest(without_instructions(a), without_instructions(b))
    if not words:
        words = _longest(a, b)
    span = " ".join(words[:max_words])
    return span + (" ..." if len(words) > max_words else "")


def short_note(span: str) -> str:
    """Flag literal spans too short to be the evidence the matcher used."""
    if len(span.split()) >= 8:
        return ""
    return (
        " (literal span only; the matcher compares lowercased tokens without "
        "punctuation or line breaks, so the overlapping 13-gram or sentence is "
        "longer than this)"
    )


def clip(text: str, n: int = 600) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n] + " ..."


def dedup_samples(root: Path, rng: random.Random, per_cell: int) -> str:
    freeze = root / FREEZES[-1][1]
    rows = removed_rows(freeze)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        task = Path(r["file"]).name.split("_")[0]
        cells[(r["reason"], task)].append(r)
    picked: list[dict[str, Any]] = []
    for key in sorted(cells):
        group = sorted(cells[key], key=lambda r: (r["file"], r["id"]))
        picked += rng.sample(group, min(per_cell, len(group)))
    needed: dict[Path, set[str]] = defaultdict(set)
    for r in picked:
        needed[root / r["file"]].add(r["id"])
        needed[root / r["matched_file"]].add(r["matched_id"])
    texts: dict[str, str] = {}
    answers: dict[str, str] = {}
    for path, ids in needed.items():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                if item["id"] in ids:
                    texts[f"{path.name}::{item['id']}"] = user_text(item)
                    answers[f"{path.name}::{item['id']}"] = str(item.get("answer", ""))
    out = [
        "# Dedup removal samples (final freeze)\n",
        (
            f"Seeded sample (seed {rng_seed}) of up to {per_cell} removals per reason and task "
            "from `dedup/removed_ids.jsonl`. Each shows the removed train or dev item's prompt "
            "(user message), the matched item's file and ID, and the longest word span the two "
            "share. The matched item's own text is not copied (test and benchmark text stays out "
            "of the repository); the shared span is also in the train item.\n"
        ),
        (
            "Reasons: `exact` (same normalised prompt), `ngram` (a 13-gram shared after template "
            "removal, or MinHash Jaccard 0.8; the score is the share of the train item's "
            "13-grams that match), `train_exact` (duplicate inside train/dev), `cve_id` (the "
            "train item's subject CVE is in a test or benchmark item), `sentence_exact` (a "
            "shared whole line or two distinctive sentences), `answer_ngram` (a t19 gold rule "
            "shares a 13-gram with a SigmaHQ test rule).\n"
        ),
    ]
    for r in picked:
        task = Path(r["file"]).name.split("_")[0]
        train = texts.get(f"{Path(r['file']).name}::{r['id']}", "")
        matched = texts.get(f"{Path(r['matched_file']).name}::{r['matched_id']}", "")
        out.append(f"## {r['reason']} / {task}: `{r['id']}`\n")
        detail = f"- Matched: `{r['matched_file']}` `{r['matched_id']}`, score {r.get('score')}"
        if r.get("cve"):
            detail += f", CVE {r['cve']} ({r.get('match')})"
        elif r.get("match"):
            detail += f", match type `{r['match']}`"
        out.append(detail)
        if r["reason"] == "answer_ngram":
            gold = answers.get(f"{Path(r['file']).name}::{r['id']}", "")
            span = shared_span(gold, matched)
            out.append(
                f'- Gold answer span shared ({len(span.split())} words): "{span}"'
                + short_note(span)
            )
        elif r["reason"] != "cve_id" and train and matched:
            span = shared_span(train, matched)
            out.append(
                f'- Shared span ({len(span.split())} words): "{span}"'
                + (short_note(span) if r["reason"] == "ngram" else "")
            )
        out.append("- Removed item prompt:\n")
        out.append("```text\n" + clip(train) + "\n```\n")
    return "\n".join(out) + "\n"


def per_against_table(root: Path) -> list[dict[str, Any]]:
    freeze = root / FREEZES[-1][1]
    counts: Counter[tuple[str, str, str]] = Counter()
    for r in removed_rows(freeze):
        counts[(Path(r["file"]).name, Path(r["matched_file"]).name, r["reason"])] += 1
    return [
        {"train_file": f, "matched_file": m, "reason": reason, "removed": n}
        for (f, m, reason), n in sorted(counts.items())
    ]


def cleaning_samples(root: Path, rng: random.Random, per_task: int) -> str:
    """Prompts whose source text was cleaned, from the final train files."""
    freeze = root / FREEZES[-1][1] / "tasks"
    out = [
        "# Answer-leak cleaning samples (final freeze, train items)\n",
        (
            "What the generators remove from prompts so the answer is not in the input. "
            "Raw NVD descriptions next to the cleaned t04 to t06 prompt text are in "
            "`nvd_cleaning_before_after.md`. Below: train prompts where cleaning acted.\n"
        ),
    ]
    checks = {
        "t07": ("removed_id_count", "ATT&CK IDs, tags and URLs masked"),
        "t08": ("removed_id_count", "ATT&CK IDs, tags and URLs masked"),
        "t09": ("removed_id_count", "ATT&CK IDs, tags and URLs masked"),
        "t12": ("removed_id_count", "ATT&CK IDs removed from procedure text"),
        "t13": ("removed_id_count", "ATT&CK IDs removed from procedure text"),
        "t14": ("removed_id_count", "ATT&CK IDs removed from procedure text"),
    }
    for task, (field, what) in checks.items():
        path = freeze / f"{task}_train.clean.jsonl"
        hits = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                extra = item["meta"].get("extra", {})
                value = extra.get(field)
                text = user_text(item)
                if value or "[TECHNIQUE_ID]" in text or "[TACTIC_ID]" in text:
                    hits.append(item)
        out.append(
            f"## {task}: {what} ({len(hits)} train items with a change marker)\n"
        )
        if not hits:
            out.append(
                "No final train item needed this cleaning: ATT&CK procedure sentences "
                "in this ATT&CK release name no technique IDs. The rule stays as a "
                "safeguard.\n"
            )
        for item in rng.sample(hits, min(per_task, len(hits))):
            extra = item["meta"].get("extra", {})
            keep = {
                k: extra[k]
                for k in ("removed_id_count", "gold_name_in_text")
                if k in extra
            }
            out.append(f"- `{item['id']}` answer `{item['answer']}` {keep}\n")
            out.append("```text\n" + clip(user_text(item), 700) + "\n```\n")
    return "\n".join(out) + "\n"


_DESC_LINE_RE = re.compile(r"^Description:[ \t]*(.*)$", re.MULTILINE)
_CWE_RE = re.compile(r"CWE", re.IGNORECASE)


def nvd_before_after(root: Path, rng: random.Random, per_kind: int) -> str:
    """Raw NVD description against the cleaned prompt text of t04 to t06 train items."""
    from cybercti.data import nvd
    from cybercti.data.config import GenContext

    ctx = GenContext.from_config(cutoff_date=CUTOFF)
    original = nvd.clean_description
    nvd.clean_description = lambda text: text  # keep the raw text in the records
    try:
        records = nvd.load_nvd(ctx).records
    finally:
        nvd.clean_description = original
    out = [
        "# NVD description cleaning, before and after (final freeze, train items)\n",
        (
            "Every CVE task removes CVSS vectors, scores and metric strings (they give t05 and "
            "t06 away); t04 also removes CWE IDs, CWE names of two words or more and "
            "cwe.mitre.org links (they give t04 away). Raw = the NVD description; After = the "
            "`Description:` line of the prompt. Kinds: `cvss` (the raw text names CVSS), "
            "`cwe` (it names a CWE), `words_removed` (words are gone, mostly a CWE name "
            "without the word CWE), `spacing_or_punctuation` (only spacing or punctuation "
            "changed).\n"
        ),
    ]
    freeze = root / FREEZES[-1][1] / "tasks"
    for task in ("t04", "t05", "t06"):
        by_kind: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        total = 0
        with (freeze / f"{task}_train.clean.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                item = json.loads(line)
                total += 1
                extra = item["meta"].get("extra", {})
                cve = extra.get("cve_id") or item["meta"].get("source_id")
                rec = records.get(cve)
                m = _DESC_LINE_RE.search(user_text(item))
                if rec is None or not m:
                    continue
                raw = _WS.sub(" ", rec.description).strip()
                after = m.group(1).strip()
                if raw == after:
                    continue
                dropped = set(re.findall(r"\w+", raw.lower())) - set(
                    re.findall(r"\w+", after.lower())
                )
                kind = (
                    "cvss"
                    if "cvss" in raw.lower()
                    else "cwe"
                    if _CWE_RE.search(raw)
                    else "words_removed"
                    if dropped
                    else "spacing_or_punctuation"
                )
                by_kind[kind].append((item["id"], raw, after))
        counts = {k: len(v) for k, v in sorted(by_kind.items())}
        out.append(
            f"## {task}: {sum(counts.values())} of {total} train prompts changed {counts}\n"
        )
        for kind in sorted(by_kind):
            for iid, raw, after in rng.sample(
                by_kind[kind], min(per_kind, len(by_kind[kind]))
            ):
                out.append(f"### {kind}: `{iid}`\n")
                out.append("Raw:\n\n```text\n" + clip(raw, 800) + "\n```\n")
                out.append("After:\n\n```text\n" + clip(after, 800) + "\n```\n")
    return "\n".join(out) + "\n"


def cisa_table(root: Path) -> tuple[list[dict[str, Any]], dict[str, Counter[str]]]:
    snaps: dict[str, dict[str, dict[str, Any]]] = {}
    for label, rel in CISA_SNAPSHOTS:
        path = root / rel
        if path.exists():
            snaps[label] = {
                json.loads(line)["id"]: json.loads(line)
                for line in path.open(encoding="utf-8")
            }
    final = snaps["final"]
    rows = []
    for aid in sorted(final):
        rec = final[aid]
        row = {
            "id": aid,
            "release_date": rec.get("release_date", ""),
            "title": rec.get("title", ""),
        }
        for label, snap in snaps.items():
            row[f"label_{label}"] = snap.get(aid, {}).get("license_note", "")
        row["final_reason"] = rec.get("license_reason", "")
        rows.append(row)
    totals = {
        label: Counter(r["license_note"] for r in s.values())
        for label, s in snaps.items()
    }
    return rows, totals


def main() -> None:
    global rng_seed
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/stage3_record"))
    parser.add_argument("--per-cell", type=int, default=2)
    parser.add_argument("--per-task", type=int, default=4)
    args = parser.parse_args()
    rng_seed = args.seed
    root = Path(".")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    write_csv(out / "counts_by_freeze.csv", counts_table(root))
    write_csv(out / "dedup_removals_by_matched_file.csv", per_against_table(root))
    (out / "dedup_samples.md").write_text(
        dedup_samples(root, random.Random(args.seed), args.per_cell), encoding="utf-8"
    )
    (out / "cleaning_samples.md").write_text(
        cleaning_samples(root, random.Random(args.seed), args.per_task),
        encoding="utf-8",
    )
    (out / "nvd_cleaning_before_after.md").write_text(
        nvd_before_after(root, random.Random(args.seed), 2), encoding="utf-8"
    )
    rows, totals = cisa_table(root)
    write_csv(out / "cisa_labels.csv", rows)
    (out / "cisa_label_totals.json").write_text(
        json.dumps({k: dict(v) for k, v in totals.items()}, indent=2) + "\n",
        encoding="utf-8",
    )
    # Final freeze reports, with any quoted item text dropped as on the Hub.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "push", "scripts/push_stage3_to_hub.py"
    )
    push = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(push)
    final = root / FREEZES[-1][1]
    rep = out / "final_freeze"
    rep.mkdir(exist_ok=True)
    for name in ("contamination_report.json", "contamination_report.md"):
        text = (final / "dedup" / name).read_text(encoding="utf-8")
        (rep / name).write_text(push.strip_report_text(name, text), encoding="utf-8")
    for name in ("core_overlap.json", "answer_overlap.json"):
        shutil.copyfile(final / "dedup" / name, rep / name)
    shutil.copyfile(final / "tasks" / "build_report.json", rep / "build_report.json")
    print(f"wrote {sorted(p.name for p in out.iterdir())}")


rng_seed = 42

if __name__ == "__main__":
    main()
