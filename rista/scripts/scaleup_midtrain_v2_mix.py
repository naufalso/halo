"""Mid-training v2 mix: filtered corpus rows in chat form plus the general replay rows.

Steps:
  1. Reads the filtered corpus shards (scripts/stage4_midtrain_filter.py output) and drops every
     row whose seed (the row id before the first "|") the Gemma seed judge marked DROP
     (--drop-ids: one seed id per line, or lines like `"seed_id": "<id>"`).
  2. Renders each kept row as a chat row the way scripts/stage4_midtrain_chat.py does (same
     phrasings, same hash choice; a user request built from the title and form, the rewrite as
     the reply, reasoning_effort "off"). Web synthesis rows get their own phrasings. Web titles
     lose the page-hash prefix ("<16 hex>-<n>: ") and a trailing " | <site name>".
  3. Adds the general replay rows (messages kept as they are, reasoning_effort "off"); with
     --general-token-share, only as many as keep general replies at or below that share of all
     reply characters, the same fraction from every domain (seeded hash order within a domain).
  4. Orders all rows by a seeded sha256 of the id and writes shards of --shard-rows rows, plus
     report.json (rows by part, source, form and domain; characters; inputs and outputs with
     sha256; git commit).

Usage: python scripts/scaleup_midtrain_v2_mix.py --corpus-dir <dir> --drop-ids <file> \
    --general data/raw/scaleup/general/midtrain_v2_general_replay.jsonl --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_midtrain_chat import PHRASINGS, RULE_SOURCES, pick

from cybercti.provenance import git_info, sha256_file

SYNTHESIS = [
    "Write a threat intelligence summary of the reporting on {title}.",
    "Summarize what defenders should know from the reporting on {title}.",
    "Write an analyst note on {title}.",
    "Give a short threat intelligence brief on {title}.",
    "What are the key findings about {title}? Write a brief summary.",
]
PHRASES = {**PHRASINGS, "synthesis": SYNTHESIS}
WEB_PREFIX = re.compile(r"^[0-9a-f]{16}-\d+:\s*")
SITE_SUFFIX = re.compile(r"\s+\|\s+[^|]{2,60}$")
QUOTED = re.compile(r'"([^"]+)"\s*$')


def load_drop_ids(path: Path) -> set[str]:
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = QUOTED.search(line)
        out.add(m.group(1) if m else line)
    return out


def clean_title(title: str, source: str) -> str:
    t = title.strip()
    if source.startswith("web:"):
        t = WEB_PREFIX.sub("", t)
        t2 = SITE_SUFFIX.sub("", t)
        if len(t2) >= 8:
            t = t2
    return t.strip()


def chat_row(r: dict, seed: int) -> dict:
    form = r["form"]
    title = clean_title(r.get("title") or "", r["source"])
    if not title:
        raise SystemExit(f"row {r['id']} has no title")
    k = pick(seed, r["id"], len(PHRASES[form]))
    subject = f"the detection rule {title}" if r["source"] in RULE_SOURCES else title
    return {
        "messages": [
            {"role": "user", "content": PHRASES[form][k].format(title=subject)},
            {"role": "assistant", "content": r["text"]},
        ],
        "reasoning_effort": "off",
        "id": r["id"],
        "source": r["source"],
        "source_id": r["source_id"],
        "form": form,
        "title": title,
        "phrasing": k,
    }


def general_row(r: dict) -> dict:
    msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in r["messages"]]
    if not msgs or msgs[-1]["role"] != "assistant" or not msgs[-1]["content"].strip():
        raise ValueError("general row must end in a non-empty assistant turn")
    return {
        "messages": msgs,
        "reasoning_effort": "off",
        "id": r["id"],
        "source": r.get("dataset") or r.get("source") or "general",
        "source_id": r["id"],
        "form": "general",
        "title": "",
        "domain": r.get("domain") or "",
        "license": r.get("license") or "",
    }


def reply_chars(row: dict) -> int:
    return sum(len(m["content"]) for m in row["messages"] if m["role"] == "assistant")


def select_general(general: list[dict], corpus_chars: int, share: float | None, seed: int) -> list[dict]:
    """All general rows, or, with a share, the rows that keep general replies at or below that
    share of all reply characters: every domain keeps the same fraction of its reply characters,
    taking its rows in seeded hash order, so the domain mix is unchanged."""
    if share is None:
        return general
    total = sum(reply_chars(r) for r in general)
    budget = share / (1 - share) * corpus_chars
    frac = min(1.0, budget / total) if total else 1.0
    by_domain: dict[str, list[dict]] = collections.defaultdict(list)
    for r in general:
        by_domain[r["domain"]].append(r)
    keep = []
    for _d, rs in sorted(by_domain.items()):
        rs.sort(key=lambda r: hashlib.sha256(f"{seed}:general:{r['id']}".encode()).hexdigest())
        limit, used = frac * sum(reply_chars(r) for r in rs), 0
        for r in rs:
            if used + reply_chars(r) > limit:
                continue
            keep.append(r)
            used += reply_chars(r)
    return keep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--drop-ids", type=Path, required=True)
    ap.add_argument("--general", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shard-rows", type=int, default=50000)
    ap.add_argument("--general-token-share", type=float, default=None,
                    help="cap general replies at this share of all reply characters (default: all rows)")
    args = ap.parse_args(argv)
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} exists and is not empty; not overwriting")
    args.out.mkdir(parents=True, exist_ok=True)

    drop = load_drop_ids(args.drop_ids)
    inputs = [{"file": str(args.drop_ids), "sha256": sha256_file(args.drop_ids), "ids": len(drop)}]
    rows: list[dict] = []
    c: dict[str, collections.Counter] = {k: collections.Counter() for k in
                                         ("part", "source", "form", "domain", "chars", "dropped")}
    for f in sorted(args.corpus_dir.glob("corpus-*.jsonl")):
        inputs.append({"file": str(f), "sha256": sha256_file(f)})
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                sid = r["id"].split("|", 1)[0]
                if sid in drop:
                    c["dropped"][r["source"]] += 1
                    continue
                row = chat_row(r, args.seed)
                rows.append(row)
                c["part"]["corpus"] += 1
                c["source"][row["source"]] += 1
                c["form"][row["form"]] += 1
                c["chars"]["corpus"] += len(r["text"])
    inputs.append({"file": str(args.general), "sha256": sha256_file(args.general)})
    general: list[dict] = []
    with open(args.general, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                general.append(general_row(json.loads(line)))
    general = select_general(general, c["chars"]["corpus"], args.general_token_share, args.seed)
    for row in general:
        rows.append(row)
        c["part"]["general"] += 1
        c["domain"][row["domain"]] += 1
        c["chars"]["general"] += reply_chars(row)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate ids across corpus and general rows")
    rows.sort(key=lambda r: hashlib.sha256(f"{args.seed}:mix:{r['id']}".encode()).hexdigest())

    outputs = []
    for i in range(0, len(rows), args.shard_rows):
        dst = args.out / f"midtrain-{i // args.shard_rows:05d}.jsonl"
        with open(dst, "w", encoding="utf-8") as out:
            for r in rows[i:i + args.shard_rows]:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
        outputs.append({"file": str(dst), "sha256": sha256_file(dst)})
    commit, dirty = git_info()
    report = {
        "rows": len(rows),
        "rows_by_part": dict(c["part"]),
        "dropped_by_seed_judge": dict(c["dropped"]),
        "rows_by_source": dict(c["source"].most_common()),
        "rows_by_form": dict(c["form"]),
        "general_by_domain": dict(c["domain"]),
        "reply_chars": dict(c["chars"]),
        "tokens_est_replies": {k: v // 4 for k, v in c["chars"].items()},
        "token_note": "characters / 4 over assistant turns, an estimate, not a tokenizer count",
        "general_token_share": args.general_token_share,
        "seed": args.seed,
        "git_commit": commit,
        "git_dirty": dirty,
        "inputs": inputs,
        "outputs": outputs,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("rows", "rows_by_part", "dropped_by_seed_judge")}))


if __name__ == "__main__":
    main()
