"""Derive the chat rendering of the mid-training corpus (spec from Stage 5, Dec 5 about 23:55).

One row per corpus row, same id: a short user request built from the row's title and form (no
system turn, no source record), the rewrite as the assistant reply, and reasoning_effort "off" so
Halo renders the empty thought channel of Gemma 4's thinking-off format. The request wording is
one of several phrasings per form, chosen by a sha256 of (seed, row id); the index is recorded.
Sentinel and Splunk titles are rule names, so their requests say "the detection rule <title>".
QA rows keep the whole question and answer block as one reply. Reply text is unchanged, so the
corpus's 13-gram decontamination still holds; requests contain only the catalog title.

Usage: python scripts/stage4_midtrain_chat.py --corpus-dir outputs/stage4/midtrain/corpus/final \
    --out outputs/stage4/midtrain/corpus/v1-chat [--seed 42]
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.provenance import git_info, sha256_file

PHRASINGS = {
    "lesson": [
        "Write a short lesson about {title}.",
        "Teach me about {title}.",
        "Explain {title} as a short lesson for a security analyst.",
        "Give a brief lesson on {title}.",
        "I am new to this. Can you explain {title}?",
    ],
    "paraphrase": [
        "Describe {title}.",
        "What is {title}?",
        "Give a description of {title}.",
        "Summarize what is known about {title}.",
        "Tell me about {title}.",
    ],
    "qa": [
        "Write question and answer pairs about {title}.",
        "Write a few questions and answers about {title}.",
        "Create study questions with answers about {title}.",
        "Quiz me on {title}: give the questions and their answers.",
        "Write a short Q&A about {title}.",
    ],
    "analysis": [
        "Write an analysis of {title}.",
        "Analyze {title} from a threat intelligence point of view.",
        "Give a threat intelligence analysis of {title}.",
        "What should a defender know about {title}? Write an analysis.",
        "Write a short analyst note on {title}.",
    ],
}


# Detection-rule titles are rule names; the request says what they are (Stage 5, Dec 5 about 23:55).
RULE_SOURCES = {"azure_sentinel", "splunk_security_content"}


def pick(seed: int, rid: str, n: int) -> int:
    return int(hashlib.sha256(f"{seed}:phrasing:{rid}".encode()).hexdigest(), 16) % n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    counts: collections.Counter = collections.Counter()
    inputs, outputs, examples = [], [], {}
    for f in sorted(args.corpus_dir.glob("corpus-*.jsonl")):
        inputs.append({"file": str(f), "sha256": sha256_file(f)})
        dst = args.out / f.name
        with open(f, encoding="utf-8") as src, open(dst, "w", encoding="utf-8") as out:
            for line in src:
                r = json.loads(line)
                form, title = r["form"], (r.get("title") or "").strip()
                if not title:
                    raise SystemExit(f"row {r['id']} has no title")
                k = pick(args.seed, r["id"], len(PHRASINGS[form]))
                subject = (
                    f"the detection rule {title}"
                    if r["source"] in RULE_SOURCES
                    else title
                )
                request = PHRASINGS[form][k].format(title=subject)
                row = {
                    "messages": [
                        {"role": "user", "content": request},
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
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                counts[(form, k)] += 1
                counts["rows"] += 1
                key = f"{r['source']}|{form}"
                if key not in examples:
                    examples[key] = request
        outputs.append({"file": str(dst), "sha256": sha256_file(dst)})
    commit, dirty = git_info()
    report = {
        "seed": args.seed,
        "git_commit": commit,
        "git_dirty": dirty,
        "rows": counts.pop("rows"),
        "phrasing_counts": {f"{f}#{k}": n for (f, k), n in sorted(counts.items())},
        "phrasings": PHRASINGS,
        "example_request_per_source_form": examples,
        "inputs": inputs,
        "outputs": outputs,
    }
    (args.out / "chat_report.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8"
    )
    (args.out / "SHA256SUMS").write_text(
        "".join(f"{o['sha256']}  {Path(o['file']).name}\n" for o in outputs),
        encoding="utf-8",
    )
    print(json.dumps({k: report[k] for k in ("rows", "git_commit", "git_dirty")}))
    print(json.dumps(examples, indent=1))


if __name__ == "__main__":
    main()
