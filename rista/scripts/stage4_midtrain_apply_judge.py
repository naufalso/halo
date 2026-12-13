"""Stage 4 mid-training (branch B): apply judge verdicts to a built corpus (no API calls).

Reads the corpus shards of ``--corpus-dir``, its ``judge_queue.jsonl`` (seed kind and
seed record) and one or more judged files. A row whose form is in ``--forms`` and whose
verdict is ``unsupported`` is dropped, unless its seed record is over ``--long-chars``
characters (calibration showed false positives on long records). Rows of other forms,
and rows of the judged forms with no parsed verdict, are kept and counted. Writes
``corpus-XXXXX.jsonl`` shards to ``--out-dir`` (same columns), ``apply_report.json``
(rows and tokens per kind x form before and after, drops, unjudged counts, judge
spend from the returned usage, the unsupported rate for the runs named in
``--split-runs`` separately) and ``SHA256SUMS``. Token counts are the generation
server's completion_tokens, read from the raw files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SHARD_ROWS = 50_000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--corpus-dir", required=True, type=Path)
    ap.add_argument("--judged", required=True, nargs="+", type=Path)
    ap.add_argument("--raw-root", required=True, type=Path, help="gen/ directory holding <run>/shard_*/raw.jsonl")
    ap.add_argument("--runs", nargs="+", required=True, help="generation runs in the corpus, e.g. r1 r2")
    ap.add_argument("--split-runs", nargs="*", default=[], help="runs whose rates are also reported on their own")
    ap.add_argument("--forms", default="analysis,lesson")
    ap.add_argument("--long-chars", type=int, default=8000)
    ap.add_argument("--price-in", type=float, default=0.3)
    ap.add_argument("--price-out", type=float, default=1.2)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=42, help="unused; recorded for the pipeline convention")
    args = ap.parse_args(argv)
    forms = set(args.forms.split(","))

    tokens: dict[str, int] = {}
    run_of: dict[str, str] = {}
    for run in args.runs:
        for p in sorted((args.raw_root / run).glob("shard_*/raw.jsonl")):
            for line in p.open(encoding="utf-8"):
                r = json.loads(line)
                tokens[r["id"]] = int(r.get("completion_tokens") or 0)
                run_of[r["id"]] = run
    meta: dict[str, tuple[str, int]] = {}
    for line in (args.corpus_dir / "judge_queue.jsonl").open(encoding="utf-8"):
        q = json.loads(line)
        meta[q["id"]] = (q["kind"], len(q["source_record"]))
    verdict: dict[str, str] = {}
    usage_in = usage_out = 0
    for path in args.judged:
        for line in path.open(encoding="utf-8"):
            if not line.strip():
                continue
            j = json.loads(line)
            if j["id"] in verdict:
                continue
            u = j.get("usage") or {}
            usage_in += int(u.get("prompt_tokens") or 0)
            usage_out += int(u.get("completion_tokens") or 0)
            verdict[j["id"]] = j.get("verdict") if j.get("parsed") else "unparsed"

    before: dict[str, Counter[str]] = defaultdict(Counter)
    after: dict[str, Counter[str]] = defaultdict(Counter)
    by_run: dict[str, Counter[str]] = defaultdict(Counter)
    kept: list[str] = []
    for p in sorted(args.corpus_dir.glob("corpus-*.jsonl")):
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            rid = r["id"]
            kind, seed_len = meta[rid]
            key = f"{kind}|{r['form']}"
            tok = tokens[rid]
            before[key]["rows"] += 1
            before[key]["tokens"] += tok
            v = verdict.get(rid)
            drop = False
            if r["form"] in forms:
                if v is None or v == "unparsed":
                    before[key]["unjudged_kept"] += 1
                elif v == "unsupported" and seed_len > args.long_chars:
                    before[key]["unsupported_kept_long_seed"] += 1
                elif v == "unsupported":
                    drop = True
                if v in ("supported", "unsupported"):
                    before[key]["judged"] += 1
                    before[key][v] += 1
                    run = run_of[rid]
                    if run in args.split_runs:
                        by_run[f"{run}|{key}"]["judged"] += 1
                        by_run[f"{run}|{key}"][v] += 1
            if drop:
                before[key]["dropped"] += 1
                before[key]["dropped_tokens"] += tok
                continue
            after[key]["rows"] += 1
            after[key]["tokens"] += tok
            kept.append(line if line.endswith("\n") else line + "\n")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("corpus-*.jsonl"):
        old.unlink()
    shards = []
    for si in range(0, max(len(kept), 1), SHARD_ROWS):
        path = args.out_dir / f"corpus-{si // SHARD_ROWS:05d}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            fh.writelines(kept[si : si + SHARD_ROWS])
        shards.append(path)
    sums = {p.name: sha256(p) for p in shards}
    (args.out_dir / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()), encoding="utf-8")

    def rate(c: Counter[str]) -> float | None:
        return round(c["unsupported"] / c["judged"], 4) if c["judged"] else None

    groups = {}
    for key in sorted(before):
        b, a = before[key], after[key]
        groups[key] = {**dict(b), "rows_after": a["rows"], "tokens_after": a["tokens"], "unsupported_rate": rate(b)}
    by_form: dict[str, Counter[str]] = defaultdict(Counter)
    for key, b in before.items():
        form = key.split("|")[1]
        by_form[form].update(b)
        by_form[form]["rows_after"] += after[key]["rows"]
        by_form[form]["tokens_after"] += after[key]["tokens"]
    report = {
        "corpus_dir": str(args.corpus_dir),
        "judged_files": [str(p) for p in args.judged],
        "judged_forms": sorted(forms),
        "long_chars": args.long_chars,
        "rows_before": sum(b["rows"] for b in before.values()),
        "tokens_before": sum(b["tokens"] for b in before.values()),
        "rows_after": len(kept),
        "tokens_after": sum(a["tokens"] for a in after.values()),
        "judge_usage_all_verdicts_used": {
            "input_tokens": usage_in, "output_tokens": usage_out,
            "usd": round((usage_in * args.price_in + usage_out * args.price_out) / 1e6, 4),
        },
        "by_form": {f: {**dict(c), "unsupported_rate": rate(c)} for f, c in sorted(by_form.items())},
        "by_kind_form": groups,
        "split_runs": {k: {**dict(c), "unsupported_rate": rate(c)} for k, c in sorted(by_run.items())},
        "shards": sums,
    }
    (args.out_dir / "apply_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("by_kind_form",)}, indent=1))


if __name__ == "__main__":
    main()
