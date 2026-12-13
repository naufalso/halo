"""Push the Stage 4 mid-training corpus (work item E) to a private Hub dataset.

Dry run by default: checks every shard against SHA256SUMS, writes the dataset card and prints
the upload plan. With --push it checks the org and that the repo is private (creating it
private if absent), uploads in one commit, downloads every file back to compare sha256, and
appends one entry per shard to data/manifests/datasets.yaml.

Hub layout: README.md, NOTICE.md (MITRE notices and licence texts, from
data/manifests/third_party_notices.md), midtrain/<version>/corpus-0000N.jsonl,
filter_report.json, SHA256SUMS, report.md. Files that quote test or benchmark text, and the
judge queue, stay local.

Usage: python scripts/stage4_push_midtrain.py --corpus-dir outputs/stage4/midtrain/corpus/final \
    --report outputs/stage4/midtrain/report.md --version v1 [--push]
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import date
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.provenance import git_info, sha256_file

REPO = "RISys-Lab/CyberCTI-Midtrain"
NOTICES = Path("data/manifests/third_party_notices.md")


def card(version: str, shards: list[dict], fr: dict, judged: bool) -> str:
    rows = sum(s["rows"] for s in shards)
    files = "\n".join(
        f"- `{s['hub']}`: {s['rows']} rows, sha256 `{s['sha256']}`" for s in shards
    )
    status = (
        "Analysis and lesson rows were judged against their source record by DeepSeek V4.1 Flash; "
        "rows judged unsupported were dropped."
        if judged
        else "Not judged row by row. A seeded sample of 10,000 rows of the first run was judged "
        "against its source record by DeepSeek V4.1 Flash: 23.2% had at least one unsupported "
        "statement (analysis 48.3%, lesson 23.2%, QA 11.1%, paraphrase 7.2%); mostly inferences "
        "the analysis prompt invited, some wrong mappings. See report.md."
    )
    return f"""---
license: other
pretty_name: CyberCTI mid-training corpus {version}
private: true
---

# CyberCTI mid-training corpus {version}

Plain-text rewrites of train-split security records by Gemma 4 26B-A4B
(`google/gemma-4-26B-A4B-it@4d7ae49`, thinking off) for continued training of the CyberCTI
model. {rows} rows. Sources: MITRE ATT&CK (techniques, tactics, mitigations, software,
procedure examples), CWE, CAPEC, NVD CVE records, Azure Sentinel and Splunk detections, Atomic
Red Team tests, all from the Stage 3 train split (cutoff 2025-07-01). Each record is rewritten
in up to four forms: lesson, paraphrase, question and answer, analysis.

## Files

{files}
- `midtrain/{version}/filter_report.json`: rows and tokens per source and form at each check.
- `midtrain/{version}/report.md`: how the corpus was built, checks, judge results, costs.

## Columns

`text` (plain prose, no `<bos>`, no chat markers, one document per row), `title` (seed display
title), `qa` (list of question and answer pairs for QA rows, else null), `source`, `source_id`,
`form`, `model`, `seed` (int), `id`.

## Checks

Rows under 60 words were dropped. Rows naming an ATT&CK, CWE or CAPEC ID that the source record
does not contain were dropped. Every row was checked with word 13-grams against all benchmark
files and every CTI test file (CVSS vectors masked, 13-grams made only of a catalog label
exempt); rows sharing any other 13-gram were removed (counts in filter_report.json).
Exact and near duplicates were removed. {status}

## Licenses

Model outputs of Gemma 4 (Apache-2.0) rewriting third-party records; each row keeps the licence
of its seed source (`source` column): MITRE ATT&CK, CWE and CAPEC Terms of Use (notices and
licence texts in NOTICE.md), CVE Terms of Use for CVE text (NVD data is US government work),
Azure Sentinel (MIT), Splunk security_content (Apache-2.0), Atomic Red Team (MIT). Private;
for the CyberCTI project only.
"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument(
        "--judged", action="store_true", help="the corpus went through the judge"
    )
    ap.add_argument("--card-out", type=Path, default=None)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--push", action="store_true", help="upload (needs user approval)")
    args = ap.parse_args(argv)

    d, v = args.corpus_dir, args.version
    sums = {}
    for ln in (d / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        sha, name = ln.split()
        sums[name.lstrip("*")] = sha
    problems, shards = [], []
    for f in sorted(d.glob("corpus-*.jsonl")):
        sha = sha256_file(f)
        if sums.get(f.name) != sha:
            problems.append(f"{f.name} does not match SHA256SUMS")
        with open(f, encoding="utf-8") as fh:
            n = sum(1 for _ in fh)
        shards.append(
            {"local": f, "hub": f"midtrain/{v}/{f.name}", "sha256": sha, "rows": n}
        )
    if set(sums) != {s["local"].name for s in shards}:
        problems.append("SHA256SUMS lists other files than the shards")
    fr = json.loads((d / "filter_report.json").read_text(encoding="utf-8"))
    commit, dirty = git_info()
    card_out = args.card_out or d / "README.md"
    card_out.write_text(card(v, shards, fr, args.judged), encoding="utf-8")
    files = [(card_out, "README.md"), (NOTICES, "NOTICE.md")]
    files += [(s["local"], s["hub"]) for s in shards]
    files += [
        (d / "filter_report.json", f"midtrain/{v}/filter_report.json"),
        (d / "SHA256SUMS", f"midtrain/{v}/SHA256SUMS"),
        (args.report, f"midtrain/{v}/report.md"),
    ]
    plan = [
        {"local": str(p), "hub": h, "bytes": p.stat().st_size, "sha256": sha256_file(p)}
        for p, h in files
    ]
    print(
        json.dumps(
            {
                "repo": args.repo,
                "push": args.push,
                "git_commit": commit,
                "git_dirty": dirty,
                "problems": problems,
                "rows": sum(s["rows"] for s in shards),
                "files": plan,
            },
            indent=1,
        )
    )
    if not args.push:
        print("dry run: nothing uploaded")
        return
    if problems or dirty:
        raise SystemExit("refusing to push: fix the problems above and commit first")

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from huggingface_hub.errors import RepositoryNotFoundError

    api = HfApi()
    org = args.repo.split("/", 1)[0]
    info = api.whoami()
    if org not in {info.get("name")} | {o.get("name") for o in info.get("orgs") or []}:
        raise SystemExit(f"the Hugging Face token does not belong to {org!r}")
    try:
        ri = api.repo_info(args.repo, repo_type="dataset")
    except RepositoryNotFoundError:
        api.create_repo(args.repo, repo_type="dataset", private=True)
        ri = api.repo_info(args.repo, repo_type="dataset")
    if not ri.private:
        raise SystemExit(f"{args.repo} is public; refusing to upload")
    res = api.create_commit(
        args.repo,
        repo_type="dataset",
        operations=[
            CommitOperationAdd(path_in_repo=h, path_or_fileobj=str(p)) for p, h in files
        ],
        commit_message=f"Stage 4 mid-training corpus {v} (git {commit[:7]})",
    )
    rev = res.oid
    with tempfile.TemporaryDirectory() as tmp:
        for f in plan:
            got = hf_hub_download(
                args.repo, f["hub"], repo_type="dataset", revision=rev, local_dir=tmp
            )
            if sha256_file(Path(got)) != f["sha256"]:
                raise SystemExit(f"download check failed for {f['hub']} at {rev}")
    today = date.today().isoformat()
    entries = [
        {
            "name": f"stage4_midtrain_{v}_{s['local'].stem}".replace("-", "_"),
            "hf_repo": args.repo,
            "hf_revision": rev,
            "hf_path": s["hub"],
            "git_commit": commit,
            "git_dirty": dirty,
            "seed": 42,
            "rows": s["rows"],
            "created": today,
            "sha256": s["sha256"],
            "local_path": str(s["local"]),
            "train_ok": True,
            "notes": "Stage 4 mid-training corpus (Gemma rewrites of train-split records); "
            + ("judged" if args.judged else "not judged row by row; see report.md"),
        }
        for s in shards
    ]
    man = Path("data/manifests/datasets.yaml")
    text = man.read_text(encoding="utf-8")
    if not text.endswith("\n"):
        text += "\n"
    man.write_text(
        text + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    assert len(yaml.safe_load(man.read_text(encoding="utf-8"))["datasets"]) >= len(
        entries
    )
    print(
        f"pushed {args.repo}@{rev}; all {len(plan)} files downloaded back and matched; "
        f"{len(entries)} entries appended to {man}"
    )


if __name__ == "__main__":
    main()
