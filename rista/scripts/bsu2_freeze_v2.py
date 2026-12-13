"""Freeze CyberCTI benchmark v2 and publish it to the private Hub repo next to v1.

v2 is the scored test set: the 19 benchmarks of the test19 set (17 Stage 3 test tasks, cutoff 2025-07-01,
plus the SigmaHQ t10 and t11 test benchmarks), where a v1 file with more than 300 items is capped at 300
by the test19 rule (first 300 by sha256("42:<task>:<id>")), plus the new items in task means of build
rv_v2p_20261211b (Dec 11) or rv_v2p_20261212a (Dec 12 re-freeze, ``--build-id``). The experimental CVE
subset is written apart and is never in a task mean. v1 files are only read.

    python scripts/bsu2_freeze_v2.py freeze --out DIR [--build-id ID --scores DIR --table MD
                                            --supersedes OLD_DIR --supersedes-revision REV --change TEXT]
    python scripts/bsu2_freeze_v2.py publish --frozen DIR --staging NEWDIR [--dry-run]
    python scripts/bsu2_freeze_v2.py update --frozen DIR --old OLD_DIR --base-revision REV --staging NEWDIR [--dry-run]

``publish`` converts every JSONL file to Parquet and back (the bytes must match), adds one config per
file to the repo README (old front matter keys and body kept), uploads one commit under ``v2/`` (refused
if any path exists), reads every config back with ``load_dataset`` and compares it row by row, and checks
that the repo is private before and after. The token is read from the project .env and never printed.

``update`` replaces a published freeze by a re-freeze with the same files and rows: it uploads, as one
commit on ``--base-revision``, only the ``v2/`` files whose bytes differ from the old freeze (refused if
the repo head is not that revision, or if a file, config or row count differs), deletes nothing, then
checks that no other file changed and reads every config back row by row.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path

ROOT = Path("$PROJECT_DIR/workspace/CyberCTI")
STAGE3 = ROOT / "data/processed/stage3/2025-07-01/tasks"
BENCH = ROOT / "data/processed/benchmarks"
P2 = ROOT / "outputs/benchmark_scaleup/phase2"
BUILD_ID = "rv_v2p_20261211b"
BUILD = P2 / "benchmark_v2_provisional" / BUILD_ID
SCORE_TABLE = P2 / "reeval/scores/table_rv_v2p_20261211b_v2label.md"
SCORES = P2 / "reeval/scores/rv_v2p_20261211b/20261211T070935Z"
TEST19_MANIFEST = Path("$PROJECT_DIR/workspace/CyberCTI-s5-eval/outputs/stage5/open_models/runs/"
                      "ours_qwen35_9b/inputs/test19/manifest.json")
REPO = "RISys-Lab/CyberCTI-Benchmarks"
HUB_DIR = "v2"
CAP, SEED = 300, 42
STAGE3_TASKS = ["t01", "t02", "t03", "t04", "t05", "t06", "t07", "t08", "t09", "t12", "t13", "t14", "t15",
                "t16", "t17", "t18", "t19"]
SIGMAHQ = ["sigmahq_t10_test", "sigmahq_t11_test"]
NEW_TASKS = {"t01", "t02", "t03", "t15", "t18", "t19"}
NAMES = {"t01": "CVE→Technique", "t02": "CVE→Primary impact", "t03": "CVE→Secondary impact", "t04": "CVE→CWE",
         "t05": "CVSS v3.1", "t06": "CVSS v4.0", "t07": "KQL→Technique", "t08": "SPL→Technique",
         "t09": "Atomic→Technique", "t12": "Procedure→Technique", "t13": "Procedure→Tactics",
         "t14": "Procedure→Mitigations", "t15": "Attribution", "t16": "CAPEC example→Pattern",
         "t17": "CAPEC→CWE", "t18": "Actor profile", "t19": "Sigma rule writing",
         "sigmahq_t10_test": "SigmaHQ rule→Technique (t10)", "sigmahq_t11_test": "SigmaHQ rule→Tactics (t11)"}
PROVENANCE = {
    "frozen_v1": "v1 item, unchanged bytes (Stage 3 test split, cutoff 2025-07-01, or the SigmaHQ test benchmark)",
    "new_attack_software_bundle": "ATT&CK objects created on or after 2025-07-01; label from ATT&CK (source); "
                                  "accepted after the automatic checks, no human review",
    "new_attack_source_t15_existing": "as new_attack_software_bundle",
    "new_attack_t18_dossier": "ATT&CK group dossier after the cutoff; label from ATT&CK (source); automatic checks",
    "new_attack_campaign_dossier": "as new_attack_t18_dossier, campaign dossiers",
    "new_attack_t18_recut8": "as new_attack_t18_dossier, re-cut of group dossiers",
    "new_attack_software_dossier": "as new_attack_t18_dossier, software dossiers with a target-software prompt",
    "new_attack_software_dossier_nogroup": "as new_attack_software_dossier, software without a group",
    "new_attack_t18_leftover": "as new_attack_t18_dossier, leftover dossiers (1 or 2 targets)",
    "new_download_source": "Splunk detection and attack_data logs after the cutoff; label from the source pipeline",
    "new_generator_change_source": "as new_download_source, items added by a generator change",
    "new_ai_translated_behaviour_checked": "Splunk detection translated to Sigma by one model, fidelity voted by "
                                           "three models, a second translation matches the same events; no person "
                                           "decided these labels (see the subset card)",
    "new_ai_translated_user_approved_ai_assisted": "as above, but the second translation failed or the gold rule "
                                                   "matched normal events; review decisions written with an AI "
                                                   "assistant and approved by the user (see the subset card)",
    "new_kev_ai_experimental": "post-cutoff KEV CVEs labelled by an AI judge majority, no person; experimental, "
                               "never in a task or suite mean (see the subset card)",
    "new_ai_translated_pending_review": "Splunk detection translated to Sigma by one model, awaiting review; never in "
                                        "a task or suite mean",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lines_of(path: Path) -> list[str]:
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def sha256_lines(lines: list[str]) -> str:
    return hashlib.sha256("".join(x + "\n" for x in lines).encode("utf-8")).hexdigest()


def write_lines(path: Path, lines: list[str]) -> str:
    with open(path, "x", encoding="utf-8") as fh:
        fh.write("".join(x + "\n" for x in lines))
    return sha256_file(path)


def subset_of(line: str) -> str:
    return (json.loads(line)["meta"].get("extra") or {}).get("subset") or "frozen_v1"


def in_task_mean(line: str) -> bool:
    """meta.extra.in_task_mean of a new item; a new item without it is refused."""
    d = json.loads(line)
    ex = d["meta"].get("extra") or {}
    if not isinstance(ex.get("in_task_mean"), bool):
        raise SystemExit(f"{d['id']}: a new item without meta.extra.in_task_mean")
    return ex["in_task_mean"]


def as_v1(line: str) -> dict:
    """A carried v1 item without the assembler's annotation: it adds benchmark_version, label_source, subset and a
    known_limit, and keeps a Stage 3 label_source or subset as stage3_<key> (benchlabel.assemble)."""
    d = json.loads(line)
    ex = d["meta"]["extra"]
    for k in ("benchmark_version", "known_limit", "label_source", "subset"):
        ex.pop(k, None)
    for k in ("label_source", "subset"):
        if f"stage3_{k}" in ex:
            ex[k] = ex.pop(f"stage3_{k}")
    return d


def capped(lines: list[str]) -> list[str]:
    """The test19 rule: keep the first CAP items ranked by sha256('<seed>:<task>:<id>'), in source order."""
    from cybercti.eval.subsets import _rank

    keys = [(str(r["task"]), str(r["id"])) for r in map(json.loads, lines)]
    picked = set(sorted(keys, key=lambda k: _rank(SEED, *k))[:CAP])
    return [x for x, k in zip(lines, keys, strict=True) if k in picked]


def git_head() -> dict:
    run = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


# ------------------------------------------------------------------ freeze


def freeze(out: Path, supersedes: dict | None = None) -> dict:
    """Write the frozen folder. ``supersedes``: {folder, hub_revision, change} of an earlier freeze this one
    replaces; it is recorded in the manifest and the data card."""
    from cybercti.schema import Item

    if out.exists():
        raise SystemExit(f"{out} exists; a frozen version is never overwritten")
    test19 = {b["benchmark"]: b for b in json.loads(TEST19_MANIFEST.read_text())["benchmarks"]}
    build_manifest = json.loads((BUILD / "manifest.json").read_text(encoding="utf-8"))
    scores_meta = json.loads((SCORES / "results.json").read_text(encoding="utf-8"))["meta"]
    entries, writes, known_limits = [], [], {}
    for bench in [f"{t}_test" for t in STAGE3_TASKS] + SIGMAHQ:
        task = bench.removesuffix("_test") if bench.startswith("t") else bench
        src = (STAGE3 if bench[0] == "t" else BENCH) / f"{bench}.jsonl"
        v1 = lines_of(src)
        exp: list[str] = []
        if task in NEW_TASKS:
            built = lines_of(BUILD / "tasks" / f"{bench}.jsonl")
            for x in built:
                d = json.loads(x)
                if (d["meta"].get("extra") or {}).get("known_limit"):
                    if known_limits.get(d["id"], d["meta"]["extra"]["known_limit"]) != d["meta"]["extra"]["known_limit"]:
                        raise SystemExit(f"{d['id']}: two known limits for one id")
                    known_limits[d["id"]] = d["meta"]["extra"]["known_limit"]
            # The assembler annotated the v1 items it carried; v2 keeps the v1 bytes after checking that
            # the annotation is the only difference.
            frozen = [as_v1(x) for x in built if subset_of(x) == "frozen_v1"]
            if frozen != [json.loads(x) for x in v1]:
                raise SystemExit(f"{bench}: the build's v1 items differ from {src}")
            # Items outside every task mean (experimental, pending review) go to experimental/; the item says
            # so in meta.extra.in_task_mean, which must agree with the build manifest.
            out_listed = set(build_manifest.get("subsets_out_of_task_means") or [])
            newer = [x for x in built if subset_of(x) != "frozen_v1"]
            for x in newer:
                if in_task_mean(x) == (subset_of(x) in out_listed):
                    raise SystemExit(f"{json.loads(x)['id']}: in_task_mean disagrees with the build manifest")
            main = v1 + [x for x in newer if in_task_mean(x)]
            exp = [x for x in newer if not in_task_mean(x)]
            how = "v1 file unchanged, plus the new items in task means of build " + BUILD_ID
        elif len(v1) > CAP:
            main = capped(v1)
            how = f"v1 file capped at {CAP} by the test19 rule (seed {SEED})"
        else:
            main = v1
            how = "v1 file unchanged"
        if task not in NEW_TASKS:  # the scored v1 part must equal the test19 subset all v1 scores used
            want = test19[bench]["subset_sha256"]
            got = hashlib.sha256("".join(x + "\n" for x in main).encode("utf-8")).hexdigest()
            if got != want:
                raise SystemExit(f"{bench}: {got} differs from the test19 subset {want}")
        for group in (main, exp):
            ids = [Item.model_validate_json(x).id for x in group]
            if len(set(ids)) != len(ids):
                raise SystemExit(f"{bench}: duplicate ids")
        entry = {"benchmark": bench, "task": task, "name": NAMES[task], "rows": len(main),
                 "file": f"tasks/{bench}.jsonl", "sha256": sha256_lines(main),
                 "v1_source": str(src), "v1_source_sha256": sha256_file(src), "v1_rows": len(v1),
                 "derivation": how, "per_subset": dict(Counter(map(subset_of, main))),
                 "licenses": dict(Counter(json.loads(x)["meta"].get("license") for x in main))}
        if exp:
            entry["experimental"] = {"rows": len(exp), "file": f"experimental/{bench}.jsonl",
                                     "sha256": sha256_lines(exp),
                                     "per_subset": dict(Counter(map(subset_of, exp)))}
        entries.append(entry)
        writes += [(f"tasks/{bench}.jsonl", main)] + ([(f"experimental/{bench}.jsonl", exp)] if exp else [])
    subsets = sorted({s for e in entries for s in [*e["per_subset"], *e.get("experimental", {}).get("per_subset", {})]})
    missing = [s for s in subsets if s not in PROVENANCE]
    if missing:
        raise SystemExit(f"no provenance text for {missing}")
    manifest = {
        "version": "v2", "frozen_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "freeze_git": git_head(), "build_id": BUILD_ID, "build_git": build_manifest.get("git_commit"),
        "scoring": {"commit": scores_meta["git"].get("commit"), "commit_dirty": scores_meta["git"].get("dirty"),
                    "scores": str(SCORES), "results_sha256": sha256_file(SCORES / "results.json"),
                    "table": str(SCORE_TABLE), "table_sha256": sha256_file(SCORE_TABLE)},
        "rule": {"cap": CAP, "seed": SEED, "rank": "sha256('<seed>:<task>:<id>')", "test19_manifest": str(TEST19_MANIFEST),
                 "test19_manifest_sha256": sha256_file(TEST19_MANIFEST)},
        "total_rows": sum(e["rows"] for e in entries),
        "experimental_rows": sum(e.get("experimental", {}).get("rows", 0) for e in entries),
        "subsets_out_of_task_means": sorted({s for e in entries for s in e.get("experimental", {}).get("per_subset", {})}),
        "label_provenance": {s: PROVENANCE[s] for s in subsets},
        "subset_cards": build_manifest.get("subset_cards", {}),
        "dropped_regate_fail": build_manifest.get("dropped_regate_fail"),
        "known_limits": dict(sorted(known_limits.items())),
        "benchmarks": entries,
        "note": "Benchmark test items. Never training data.",
    }
    if supersedes:
        old = Path(supersedes["folder"])
        manifest["supersedes"] = {"folder": str(old), "manifest_sha256": sha256_file(old / "manifest.json"),
                                  "hub_revision": supersedes.get("hub_revision"), "change": supersedes["change"]}
    (out / "tasks").mkdir(parents=True)  # every check passed; write
    (out / "experimental").mkdir()
    for rel, lines in writes:
        if write_lines(out / rel, lines) != sha256_lines(lines):
            raise SystemExit(f"{rel}: written bytes differ")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "README.md").write_text(card(manifest), encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256_file(p)}  {p.relative_to(out)}\n" for p in files),
                                    encoding="utf-8")
    return manifest


def changes(m: dict) -> str:
    """The data card's section on the freeze this one replaces (empty for the first freeze)."""
    s = m.get("supersedes")
    if not s:
        return ""
    rev = f" (Hub revision `{s['hub_revision']}`)" if s.get("hub_revision") else ""
    return f"\n## Changes\n\nThis freeze replaces the one of `{s['folder']}`{rev}. {s['change']}\n"


def card(m: dict) -> str:
    rows = "\n".join(
        f"| {NAMES[e['task']]} | `{e['benchmark']}` | {e['rows']} | {e['v1_rows']} | "
        f"{', '.join(f'{k} {v}' for k, v in e['per_subset'].items())} | {', '.join(e['licenses'])} |"
        for e in m["benchmarks"])
    exp = "\n".join(f"| {NAMES[e['task']]} | `{e['experimental']['file']}` | {e['experimental']['rows']} |"
                    for e in m["benchmarks"] if "experimental" in e)
    prov = "\n".join(f"- `{k}`: {v}." for k, v in m["label_provenance"].items())
    sigma = m["subset_cards"].get("new_ai_translated_user_approved_ai_assisted", {})
    checked = m["subset_cards"].get("new_ai_translated_behaviour_checked", {})
    cve = m["subset_cards"].get("new_kev_ai_experimental", {})
    return f"""# CyberCTI benchmark v2 (test only)

Benchmark test items. **Never train on them.** Frozen on {m['frozen_utc'][:10]} from build `{m['build_id']}`.
v1 is unchanged: the Stage 3 test files (cutoff 2025-07-01) and the SigmaHQ test benchmarks at their pinned
revisions. v2 has {m['total_rows']} items in 19 benchmarks, plus {m['experimental_rows']} items
kept outside every task mean (subsets: {", ".join(m["subsets_out_of_task_means"]) or "none"}).

## What v2 is

v2 is the scored test set. For each of the 19 benchmarks it holds the items the scores use:

- a v1 file with at most {m['rule']['cap']} items is taken whole;
- a larger v1 file (CVE→CWE, CVSS v3.1, CVSS v4.0, KQL→Technique, SPL→Technique, Atomic→Technique and the three
  Procedure tasks) is capped at {m['rule']['cap']} items: the first {m['rule']['cap']} ranked by
  {m['rule']['rank']} with seed {m['rule']['seed']}, kept in source order. This is the rule of the test19 set
  that every earlier score used; the capped files equal its subset files byte for byte;
- Attribution, Actor profile and Sigma rule writing add new items written after the cutoff.

The full v1 files stay the store of record for the capped tasks. v1 items keep their v1 bytes. New items keep the
bytes of the scored build, so their `meta.extra.benchmark_version` reads `v2-provisional`; `meta.extra.subset` names
their subset, and a v1 item has no subset field (`frozen_v1` in the tables).

## Benchmarks

| Task | File | Items | v1 items | Items per subset | Licenses |
| --- | --- | ---: | ---: | --- | --- |
{rows}

## Experimental subset (outside every mean)

| Task | File | Items |
| --- | --- | ---: |
{exp}

These items have AI judge majority labels and no human review. On 68 held-out CVEs with CTID labels the judge
majority agreed with CTID on 26 (38%), about the level of a constant answer. Report them apart, never inside a
CVE task mean or a suite mean. Card: {json.dumps(cve, ensure_ascii=False)}

## Label provenance per subset

{prov}

Sigma rule writing, behaviour-checked subset: {checked.get('blind_spot', '')}.

Sigma rule writing, user-approved AI-assisted subset: {sigma.get('review', '')}. Reviewer field:
{', '.join(sigma.get('reviewer_verbatim', []))}. Earlier blind anchors judged non-blind:
{sigma.get('earlier_blind_anchors_judged_non_blind', {}).get('count', 0)}.

Judge, drafting and review-assistant outputs are test material only and never training data. New items passed
the decontamination gate (subject check plus 13-gram, MinHash and exact text checks) against the training sets
of every CyberCTI-trained model, and a re-gate against SFT Stage 2 v4 and v5; 3 items that failed it were dropped.

## Scoring

Scores: `{m['scoring']['table']}`, scoring commit `{m['scoring']['commit']}`. Freeze commit
`{m['freeze_git']['commit']}`. `manifest.json` lists every file's sha256, its v1 source and derivation, the
subset cards and the licenses; `SHA256SUMS` covers every file.
{changes(m)}
## Licenses

Each item keeps its source license in `meta.license` (MITRE ATT&CK Terms of Use, CVE Terms of Use, Apache-2.0,
MIT, DRL-1.1 and others, as listed above). Several v1 sources are non-commercial; see the repo LICENSE.md.
"""


# ------------------------------------------------------------------ publish


def token() -> str:
    for line in (ROOT / ".env").read_text().splitlines():
        line = line.strip().removeprefix("export ")
        if line.startswith("HF_TOKEN="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit("HF_TOKEN is not in .env")


def readme_with_v2(old: str, configs: list[dict], section: str) -> str:
    import yaml

    if not old.startswith("---\n"):
        raise SystemExit("README has no front matter")
    head, body = old[4:].split("\n---\n", 1)
    meta = yaml.safe_load(head)
    names = {c["config_name"] for c in meta.get("configs", [])}
    clash = names & {c["config_name"] for c in configs}
    if clash:
        raise SystemExit(f"configs exist: {sorted(clash)}")
    new_meta = {**meta, "configs": [*meta.get("configs", []), *configs]}
    new = "---\n" + yaml.safe_dump(new_meta, sort_keys=False, allow_unicode=True) + "---\n" + body.rstrip("\n") \
        + "\n\n" + section
    check_head, check_body = new[4:].split("\n---\n", 1)
    reread = yaml.safe_load(check_head)
    if {k: v for k, v in reread.items() if k != "configs"} != {k: v for k, v in meta.items() if k != "configs"} \
            or reread["configs"][:len(meta.get("configs", []))] != meta.get("configs", []) \
            or not check_body.startswith(body.rstrip("\n")):
        raise SystemExit("README check failed")
    return new


def publish(frozen: Path, staging: Path, dry_run: bool) -> dict:
    from datasets import load_dataset
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from cybercti.hub import jsonl_bytes, read_parquet_items, write_parquet
    from cybercti.schema import load_items

    if staging.exists():
        raise SystemExit(f"{staging} exists")
    sums = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in (frozen / "SHA256SUMS").read_text().splitlines()}
    for rel, sha in sums.items():
        if sha256_file(frozen / rel) != sha:
            raise SystemExit(f"{rel}: sha256 differs from SHA256SUMS")
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    files, configs = [], []
    for e in manifest["benchmarks"]:
        for rel, cfg in [(e["file"], f"v2_{e['benchmark']}")] + (
                [(e["experimental"]["file"], f"v2_experimental_{e['benchmark']}")] if "experimental" in e else []):
            src = frozen / rel
            items = load_items(src)
            part = rel.split("/")[0]
            hub_rel = f"{HUB_DIR}/{part}/{Path(rel).stem}/test.parquet"
            sha = write_parquet(items, staging / hub_rel)
            if jsonl_bytes(read_parquet_items(staging / hub_rel)) != src.read_bytes():
                raise SystemExit(f"{rel}: Parquet round trip changed the bytes")
            files.append({"config": cfg, "jsonl": rel, "jsonl_sha256": sums[rel], "hub_path": hub_rel,
                          "parquet_sha256": sha, "rows": len(items)})
            configs.append({"config_name": cfg, "data_files": [{"split": "test", "path": hub_rel}]})
    for rel in ("README.md", "manifest.json", "SHA256SUMS"):
        (staging / HUB_DIR).mkdir(parents=True, exist_ok=True)
        shutil.copy2(frozen / rel, staging / HUB_DIR / rel)

    api = HfApi(token=token())
    info = api.dataset_info(REPO)
    if not info.private:
        raise SystemExit("the repo is not private; refusing to upload")
    parent = info.sha
    existing = set(api.list_repo_files(REPO, repo_type="dataset", revision=parent))
    clash = sorted(p for p in existing if p.startswith(f"{HUB_DIR}/"))
    if clash:
        raise SystemExit(f"paths exist on the repo: {clash[:5]}")
    old_readme = Path(hf_hub_download(REPO, "README.md", repo_type="dataset", revision=parent,
                                      token=api.token)).read_text(encoding="utf-8")
    table = "\n".join(f"| `{f['config']}` | {f['rows']} | `{f['hub_path']}` |" for f in files)
    section = ("## Benchmark v2 (Dec 11 2026)\n\n"
               f"`{HUB_DIR}/` holds CyberCTI benchmark v2: {manifest['total_rows']} test items in 19 benchmarks and "
               f"{manifest['experimental_rows']} items kept outside every mean. v1 files above are "
               f"unchanged. Data card: `{HUB_DIR}/README.md`; sha256 of every file: `{HUB_DIR}/SHA256SUMS`. "
               "Test only. Never train on these items.\n\n"
               "| Config | Rows | Path |\n| --- | ---: | --- |\n" + table + "\n")
    new_readme = readme_with_v2(old_readme, configs, section)
    (staging / "README.md").write_text(new_readme, encoding="utf-8")
    record = {"repo": REPO, "parent_revision": parent, "files": files, "git": git_head(), "dry_run": dry_run}
    if dry_run:
        (staging / "publish_plan.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(json.dumps({"parent": parent, "files": len(files), "rows": sum(f["rows"] for f in files)}))
        return record
    ops = [CommitOperationAdd(path_in_repo=str(p.relative_to(staging)), path_or_fileobj=str(p))
           for p in sorted(staging.rglob("*")) if p.is_file()]
    commit = api.create_commit(REPO, repo_type="dataset", operations=ops, parent_commit=parent,
                               commit_message="Add CyberCTI benchmark v2 under v2/ (v1 unchanged)")
    rev = commit.oid
    after = api.dataset_info(REPO, revision=rev)
    if not api.dataset_info(REPO).private:
        raise SystemExit("the repo is not private after the upload")
    old_files = {s.rfilename: s.blob_id for s in api.dataset_info(REPO, revision=parent, files_metadata=True).siblings}
    new_files = {s.rfilename: s.blob_id for s in after.siblings} if after.siblings else {}
    new_meta = {s.rfilename: s.blob_id for s in api.dataset_info(REPO, revision=rev, files_metadata=True).siblings}
    changed_old = sorted(f for f, b in old_files.items() if f != "README.md" and new_meta.get(f) != b)
    checks = []
    for f in files:
        local = load_items(frozen / f["jsonl"])
        p = hf_hub_download(REPO, f["hub_path"], repo_type="dataset", revision=rev, token=api.token)
        ds = load_dataset(REPO, f["config"], split="test", revision=rev, token=api.token)
        rows = list(ds)
        same = len(rows) == len(local) and all(
            r["id"] == it.id and r["task"] == it.task and r["split"] == it.split and r["answer"] == it.answer
            and r["prompt"] == [{"role": m.role, "content": m.content} for m in it.prompt]
            and r["meta"] == it.meta.model_dump_json()
            for r, it in zip(rows, local, strict=False))
        checks.append({"config": f["config"], "rows": len(rows), "row_by_row_equal": same,
                       "parquet_sha256_equal": sha256_file(Path(p)) == f["parquet_sha256"]})
    record.update({"revision": rev, "private_after": True, "earlier_files_changed": changed_old,
                   "readback": checks, "files_on_repo_before": len(old_files), "files_listed_after": len(new_files)})
    (staging / "publish_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    bad = [c for c in checks if not (c["row_by_row_equal"] and c["parquet_sha256_equal"])]
    print(json.dumps({"revision": rev, "readback_failures": bad, "earlier_files_changed": changed_old}))
    if bad or changed_old:
        raise SystemExit("read-back check failed")
    return record


# ------------------------------------------------------------------ update


def checked_sums(folder: Path) -> dict[str, str]:
    """{relative path: sha256} of SHA256SUMS, after checking every file against it."""
    sums = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in (folder / "SHA256SUMS").read_text().splitlines()}
    for rel, sha in sums.items():
        if sha256_file(folder / rel) != sha:
            raise SystemExit(f"{folder / rel}: sha256 differs from SHA256SUMS")
    return sums


def hub_files(manifest: dict) -> dict[str, tuple[str, str]]:
    """{JSONL path in the frozen folder: (config name, Parquet path on the repo)}, as ``publish`` names them."""
    out = {}
    for e in manifest["benchmarks"]:
        for rel, cfg in [(e["file"], f"v2_{e['benchmark']}")] + (
                [(e["experimental"]["file"], f"v2_experimental_{e['benchmark']}")] if "experimental" in e else []):
            out[rel] = (cfg, f"{HUB_DIR}/{rel.split('/')[0]}/{Path(rel).stem}/test.parquet")
    return out


def update_plan(frozen: Path, old: Path) -> list[str]:
    """The files of ``frozen`` whose bytes differ from ``old``. Refused unless both folders match their
    SHA256SUMS and hold the same files, benchmarks, configs and row counts."""
    new_sums, old_sums = checked_sums(frozen), checked_sums(old)
    if set(new_sums) != set(old_sums):
        raise SystemExit(f"the file lists differ: {sorted(set(new_sums) ^ set(old_sums))}")
    nm, om = (json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in (frozen, old))

    def shape(m: dict) -> list:
        return [(e["benchmark"], e["file"], e["rows"], (e.get("experimental") or {}).get("file"),
                 (e.get("experimental") or {}).get("rows")) for e in m["benchmarks"]]

    if shape(nm) != shape(om) or hub_files(nm) != hub_files(om):
        raise SystemExit("benchmarks, files, configs or row counts differ from the old freeze")
    changed = [r for r in new_sums if new_sums[r] != old_sums[r]]
    if (frozen / "SHA256SUMS").read_bytes() != (old / "SHA256SUMS").read_bytes():
        changed.append("SHA256SUMS")  # not listed in itself
    return sorted(changed)


def update(frozen: Path, old: Path, base_revision: str, staging: Path, dry_run: bool) -> dict:
    from datasets import load_dataset
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from cybercti.hub import jsonl_bytes, read_parquet_items, write_parquet
    from cybercti.schema import load_items

    if staging.exists():
        raise SystemExit(f"{staging} exists")
    changed = update_plan(frozen, old)
    manifest = json.loads((frozen / "manifest.json").read_text(encoding="utf-8"))
    hub_of = hub_files(manifest)
    uploads = []
    for rel in changed:
        if rel in hub_of:
            cfg, hub_rel = hub_of[rel]
            items = load_items(frozen / rel)
            sha = write_parquet(items, staging / hub_rel)
            if jsonl_bytes(read_parquet_items(staging / hub_rel)) != (frozen / rel).read_bytes():
                raise SystemExit(f"{rel}: Parquet round trip changed the bytes")
            uploads.append({"jsonl": rel, "config": cfg, "hub_path": hub_rel, "sha256": sha, "rows": len(items)})
        elif rel in ("README.md", "manifest.json", "SHA256SUMS"):
            (staging / HUB_DIR).mkdir(parents=True, exist_ok=True)
            shutil.copy2(frozen / rel, staging / HUB_DIR / rel)
            uploads.append({"file": rel, "hub_path": f"{HUB_DIR}/{rel}", "sha256": sha256_file(frozen / rel)})
        else:
            raise SystemExit(f"{rel}: not a file the repo holds")

    api = HfApi(token=token())
    info = api.dataset_info(REPO)
    if not info.private:
        raise SystemExit("the repo is not private; refusing to upload")
    if info.sha != base_revision:
        raise SystemExit(f"the repo head is {info.sha}, not {base_revision}")
    before = {s.rfilename: s.blob_id for s in api.dataset_info(REPO, revision=base_revision, files_metadata=True).siblings}
    new_paths = [u["hub_path"] for u in uploads if u["hub_path"] not in before]
    if new_paths:
        raise SystemExit(f"an update only replaces files; not on the repo: {new_paths}")
    record = {"repo": REPO, "parent_revision": base_revision, "old_freeze": str(old), "frozen": str(frozen),
              "changed_files": changed, "uploads": uploads, "git": git_head(), "dry_run": dry_run}
    if dry_run:
        (staging / "update_plan.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
        print(json.dumps({"parent": base_revision, "uploads": [u["hub_path"] for u in uploads]}))
        return record
    ops = [CommitOperationAdd(path_in_repo=u["hub_path"], path_or_fileobj=str(staging / u["hub_path"]))
           for u in uploads]
    change = (manifest.get("supersedes") or {}).get("change", "")
    commit = api.create_commit(REPO, repo_type="dataset", operations=ops, parent_commit=base_revision,
                               commit_message=f"Re-freeze of CyberCTI benchmark v2 ({manifest['frozen_utc'][:10]})",
                               commit_description=change)
    rev = commit.oid
    if not api.dataset_info(REPO).private:
        raise SystemExit("the repo is not private after the upload")
    after = {s.rfilename: s.blob_id for s in api.dataset_info(REPO, revision=rev, files_metadata=True).siblings}
    uploaded = {u["hub_path"] for u in uploads}
    gone = sorted(set(before) - set(after))
    added = sorted(set(after) - set(before))
    other_changed = sorted(f for f, b in before.items() if f not in uploaded and after.get(f) != b)
    checks = []
    for rel, (cfg, hub_rel) in hub_of.items():
        local = load_items(frozen / rel)
        rows = list(load_dataset(REPO, cfg, split="test", revision=rev, token=api.token))
        same = len(rows) == len(local) and all(
            r["id"] == it.id and r["task"] == it.task and r["split"] == it.split and r["answer"] == it.answer
            and r["prompt"] == [{"role": m.role, "content": m.content} for m in it.prompt]
            and r["meta"] == it.meta.model_dump_json()
            for r, it in zip(rows, local, strict=False))
        checks.append({"config": cfg, "rows": len(rows), "row_by_row_equal": same})
    for u in uploads:
        p = hf_hub_download(REPO, u["hub_path"], repo_type="dataset", revision=rev, token=api.token)
        u["sha256_equal_after"] = sha256_file(Path(p)) == u["sha256"]
    record.update({"revision": rev, "private_after": True, "files_gone": gone, "files_added": added,
                   "other_files_changed": other_changed, "readback": checks})
    (staging / "update_record.json").write_text(json.dumps(record, indent=1), encoding="utf-8")
    bad = [c for c in checks if not c["row_by_row_equal"]] + [u for u in uploads if not u["sha256_equal_after"]]
    print(json.dumps({"revision": rev, "readback_failures": bad, "files_gone": gone, "files_added": added,
                      "other_files_changed": other_changed}))
    if bad or gone or added or other_changed:
        raise SystemExit("read-back check failed")
    return record


def main(argv: list[str] | None = None) -> None:
    global BUILD_ID, BUILD, SCORES, SCORE_TABLE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--build-id", default=BUILD_ID, help="build under benchmark_v2_provisional/")
    f.add_argument("--scores", type=Path, default=SCORES, help="score folder of that build")
    f.add_argument("--table", type=Path, default=SCORE_TABLE, help="score table of that build")
    f.add_argument("--supersedes", type=Path, help="the frozen folder this freeze replaces")
    f.add_argument("--supersedes-revision", help="the Hub revision of the replaced freeze")
    f.add_argument("--change", help="what changed against the replaced freeze (data card and manifest)")
    p = sub.add_parser("publish")
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--staging", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    u = sub.add_parser("update")
    u.add_argument("--frozen", type=Path, required=True)
    u.add_argument("--old", type=Path, required=True, help="the published frozen folder this one replaces")
    u.add_argument("--base-revision", required=True, help="the repo head the update must apply to")
    u.add_argument("--staging", type=Path, required=True)
    u.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        if bool(args.supersedes) != bool(args.change):
            raise SystemExit("--supersedes and --change go together")
        BUILD_ID, SCORES, SCORE_TABLE = args.build_id, args.scores, args.table
        BUILD = P2 / "benchmark_v2_provisional" / BUILD_ID
        sup = {"folder": args.supersedes, "hub_revision": args.supersedes_revision, "change": args.change} \
            if args.supersedes else None
        m = freeze(args.out, sup)
        print(json.dumps({"total_rows": m["total_rows"], "experimental_rows": m["experimental_rows"],
                          "rows": {e["benchmark"]: e["rows"] for e in m["benchmarks"]}}, indent=1))
    elif args.cmd == "publish":
        publish(args.frozen, args.staging, args.dry_run)
    else:
        update(args.frozen, args.old, args.base_revision, args.staging, args.dry_run)


if __name__ == "__main__":
    main()
