"""Upload a frozen Stage 3 cutoff to private Hugging Face repos.

Train and dev go to the training repo, test splits to the benchmark repo, so a test
item cannot reach training by path (docs/decisions.md, Step 18 and "Stage 3 data
rules"). A new cutoff only adds its own datasets; ``README.md``, ``NOTICE.md`` and
``raw/`` are shared and replaced (each upload's revision in hub_stage3.yaml keeps the
raw files it listed). ``--update`` replaces this cutoff's changed datasets and
deletes this cutoff's raw files that are no longer in the local inventory (for
example CISA pages reclassified as not US-government work). Other cutoffs' datasets
are never touched.

Training repo layout:
    stage3/c<cutoff>/<task>/{train,dev}.parquet   frozen items (dedup clean files)
    stage3/c<cutoff>/reports/                     build and dedup reports
    stage3/c<cutoff>/manifests/                   datasets.yaml entries, sources.yaml,
                                                  data.yaml, attack_procedure_blocklist.json
    raw/sources/<source>/...                      data/raw/sources without .git
                                                  directories; CISA: us_gov pages only
    raw/interim/*_dates.json                      git date caches (Sentinel, Atomic)
    README.md                                     dataset card
Benchmark repo: benchmarks/<task>_test_c<cutoff>/test.parquet.

Steps: check every built JSONL against the build report and each clean train/dev
file against the build minus removed_ids.jsonl, convert to Parquet and back (the
bytes must match), stage, check which staged paths already exist on the repos
(refused unless replaceable, see above), then with ``--dry-run`` stop. Otherwise
create the training repo as private if missing (a public repo is refused), upload one
commit per repo, and add the entries to data/manifests/datasets.yaml and
data/manifests/hub_stage3.yaml.

The token comes from the Hugging Face login cache or ``HF_TOKEN`` and is never printed.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from cybercti.hub import (
    DEFAULT_DATASETS_MANIFEST,
    hub_path,
    jsonl_bytes,
    load_yaml,
    read_parquet_items,
    sha256_bytes,
    write_datasets_manifest,
    write_parquet,
)
from cybercti.provenance import require_clean_code, sha256_file
from cybercti.schema import load_items

TRAIN_REPO = "RISys-Lab/CyberCTI-Train"
BENCH_REPO = "RISys-Lab/CyberCTI-Benchmarks"
TASKS = tuple(
    f"t{n:02d}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19)
)
STAGING_MARKER = ".cybercti_hub_stage3_staging"
HUB_STAGE3_MANIFEST = Path("data/manifests/hub_stage3.yaml")
HUB_STAGE3_HEADER = (
    "# Stage 3 Hub uploads (scripts/push_stage3_to_hub.py): repo revisions and the\n"
    "# sha256 of every raw file mirrored to the training repo, per cutoff.\n"
)
INTERIM_FILES = (
    Path("data/interim/azure_sentinel_dates.json"),
    Path("data/interim/atomic_red_team_dates.json"),
)
CISA = "cisa_advisories"
LICENSES_DIR = Path("data/raw/licenses")
NOTICES = Path("data/manifests/third_party_notices.md")
STAGE3_SOURCES = (
    "mitre_attack_enterprise_stix",
    "mitre_cwe",
    "mitre_capec",
    "nvd",
    "cisa_kev",
    "ctid_mappings_explorer",
    "ctid_attack_to_cve",
    "azure_sentinel",
    "splunk_security_content",
    "atomic_red_team",
    "splunk_attack_data",
    "cisa_advisories",
)


def _check_repo(api: Any, repo: str, *, create: bool) -> None:
    from huggingface_hub.errors import RepositoryNotFoundError

    org = repo.split("/", 1)[0]
    info = api.whoami()
    names = {info.get("name")} | {o.get("name") for o in info.get("orgs", []) or []}
    if org not in names:
        raise SystemExit(f"The Hugging Face token does not belong to {org!r}.")
    try:
        repo_info = api.repo_info(repo, repo_type="dataset")
    except RepositoryNotFoundError:
        if not create:
            raise SystemExit(f"{repo} not found") from None
        api.create_repo(repo, repo_type="dataset", private=True)
        repo_info = api.repo_info(repo, repo_type="dataset")
    if not repo_info.private:
        raise SystemExit(f"{repo} is public. Refusing to upload.")


def _cisa_allowed(src: Path) -> tuple[set[str], list[str]]:
    """Markdown files of us_gov advisories, and the us_gov metadata lines."""
    keep, lines = set(), []
    with (src / "advisories.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("license_note") == "us_gov":
                keep.add(row["markdown_file"])
                lines.append(line if line.endswith("\n") else line + "\n")
    return keep, lines


def raw_inventory(raw_sources: Path, staging: Path) -> dict[str, Path]:
    """path_in_repo -> local file for the raw mirror (no .git, CISA filtered)."""
    files: dict[str, Path] = {}
    cisa_md, cisa_lines = _cisa_allowed(raw_sources / CISA)
    paths: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(raw_sources):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        paths.extend(Path(dirpath) / f for f in filenames)
    for path in sorted(paths):
        rel = path.relative_to(raw_sources)
        if path.is_symlink():
            raise SystemExit(f"Refusing to upload a symlink: {path}")
        if rel.parts[0] == CISA:
            name = rel.parts[-1]
            if len(rel.parts) > 2:  # page copies from a Tavily comparison: not cleared
                continue
            is_page = name.endswith(".md") and name not in {
                "REPORT.md",
                "site_terms.md",
            }
            if is_page and name not in cisa_md:
                continue
            if name == "advisories.jsonl":
                out = staging / "raw" / "sources" / CISA / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text("".join(cisa_lines), encoding="utf-8")
                files[f"raw/sources/{rel.as_posix()}"] = out
                continue
        files[f"raw/sources/{rel.as_posix()}"] = path
    for path in INTERIM_FILES:
        files[f"raw/interim/{path.name}"] = path
    for path in sorted(LICENSES_DIR.glob("*")):
        files[f"raw/licenses/{path.name}"] = path
    return files


def _ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line)["id"] for line in handle if line.strip()]


def check_clean(built: Path, clean: Path, removed_ids: set[str]) -> None:
    """The clean file's item IDs must be the built file's minus the recorded removals,
    in order.

    Catches clean files left over from an earlier build or dedup run. It compares IDs,
    not bytes; the dedup steps copy kept lines unchanged.
    """
    expected = [i for i in _ids(built) if i not in removed_ids]
    if _ids(clean) != expected:
        raise SystemExit(
            f"{clean} is not {built} minus the removals in removed_ids.jsonl; "
            "rerun dedup for this build"
        )


REPLACEABLE = ("README.md", "NOTICE.md", "raw/")


def clashing_paths(
    on_hub: set[str], staged: set[str], own: set[str], *, update: bool
) -> set[str]:
    """Staged paths that already exist on the repo and may not be replaced.

    The card, NOTICE and raw mirror are shared by all cutoffs and always replaced.
    With ``update``, this upload's own dataset paths (``own``) and its cutoff's
    reports and manifests may be replaced too.
    """
    clash = {p for p in on_hub & staged if not p.startswith(REPLACEABLE)}
    if update:
        tags = {p.split("/")[1] for p in own if p.startswith("stage3/")}
        clash = {
            p
            for p in clash
            if p not in own and not any(p.startswith(f"stage3/{t}/") for t in tags)
        }
    return clash


def latest_raw_files(hub_manifest: dict[str, Any], cutoff: str) -> dict[str, str]:
    """Raw file inventory of the last upload of ``cutoff`` that recorded one.

    Each upload records the full inventory it left on the Hub, so only the latest
    counts; a union of all uploads would list files an earlier update already deleted.
    """
    latest: dict[str, str] = {}
    for upload in hub_manifest.get("uploads") or []:
        if upload.get("cutoff") == cutoff and upload.get("raw_files"):
            latest = dict(upload["raw_files"])
    return latest


def raw_to_delete(
    previous: dict[str, str], current: dict[str, str], raw_sources: Path
) -> list[str]:
    """Raw files of an earlier upload of this cutoff that are no longer in the inventory.

    Refuses when the source directory itself is missing locally, so a checkout without
    the raw data cannot delete the Hub copy.
    """
    gone = sorted(set(previous) - set(current))
    missing = sorted(
        {
            rel.split("/")[2]
            for rel in gone
            if rel.startswith("raw/sources/")
            and not (raw_sources / rel.split("/")[2]).is_dir()
        }
    )
    if missing:
        raise SystemExit(
            f"Raw sources missing locally: {', '.join(missing)}. Fetch them before --update."
        )
    return gone


def _notice(entries: list[dict[str, Any]]) -> str:
    """NOTICE.md: a per-source license table, then the MITRE license texts in full."""
    sources = {
        s["name"]: s
        for s in load_yaml(Path("data/manifests/sources.yaml")).get("sources", []) or []
    }
    rows = []
    for name in STAGE3_SOURCES:
        src = sources[name]
        version = src.get("revision") or src.get("version") or ""
        rows.append(f"| {name} | {src['url']} | {version} | {src['license']} |")
    used = sorted({lic for e in entries for lic in e["licenses"]})
    return (
        "# NOTICE\n\n## Sources and licenses\n\n"
        "| Source | URL | Version | License |\n| --- | --- | --- | --- |\n"
        + "\n".join(rows)
        + "\n\nLicense strings on the rows (`meta.license`): "
        + "; ".join(f"`{lic}`" for lic in used)
        + ".\n\n"
        + NOTICES.read_text(encoding="utf-8").replace(
            "# Third-party notices", "## Notices", 1
        )
    )


def card_sections(
    manifest_entries: list[dict[str, Any]], current: list[dict[str, Any]], repo: str
) -> list[tuple[str, list[dict[str, Any]]]]:
    """(cutoff, entries) for every cutoff on the training repo, the current upload's
    entries replacing the manifest's entries of the same name."""
    names = {e["name"] for e in current}
    by_cutoff: dict[str, list[dict[str, Any]]] = {}
    for e in [*(m for m in manifest_entries if m["name"] not in names), *current]:
        path = e.get("hf_path") or ""
        if e.get("hf_repo") != repo or not path.startswith("stage3/c"):
            continue
        by_cutoff.setdefault(path.split("/")[1].removeprefix("c"), []).append(e)
    return sorted(by_cutoff.items())


def _card(sections: list[tuple[str, list[dict[str, Any]]]], licenses: list[str]) -> str:
    """Dataset card listing the train and dev configs of every cutoff on the repo."""
    configs = []
    blocks = []
    for cutoff, entries in sections:
        tag = f"c{cutoff}"
        for task in TASKS:
            data_files = [
                {
                    "split": "validation"
                    if e["hf_path"].endswith("/dev.parquet")
                    else "train",
                    "path": e["hf_path"],
                }
                for e in sorted(entries, key=lambda e: e["hf_path"], reverse=True)
                if e["hf_path"].startswith(f"stage3/{tag}/{task}/")
            ]
            if data_files:
                configs.append(
                    {"config_name": f"{task}_{tag}", "data_files": data_files}
                )
        commits = ", ".join(
            f"`{c}`" for c in sorted({e["git_commit"] for e in entries})
        )
        rows = "\n".join(f"| {e['name']} | {e['rows']} |" for e in entries)
        blocks.append(
            f"## Cutoff {cutoff}\n\n"
            f"Built from git commit {commits} (scripts/slurm/stage3_freeze.sbatch). "
            f"Reports: `stage3/{tag}/reports/`; manifests: `stage3/{tag}/manifests/`. "
            "Test splits: `RISys-Lab/CyberCTI-Benchmarks`, "
            f"`benchmarks/<task>_test_{tag}/test.parquet`.\n\n"
            "| Dataset | Rows |\n| --- | --- |\n" + rows + "\n"
        )
    header = yaml.safe_dump({"configs": configs}, sort_keys=False)
    return (
        f"---\n{header}---\n\n"
        "# CyberCTI training data (private)\n\n"
        "Stage 3 train and dev items, one frozen set per cutoff. Each task's test split "
        "is in `RISys-Lab/CyberCTI-Benchmarks`, never here.\n\n"
        "Rows are the dedup clean files: train and dev items that share no 13-gram (after "
        "template removal), MinHash near-duplicate or exact text with any benchmark or "
        "test item, and that share no subject CVE, whole description line or two "
        "distinctive sentences with one (scripts/stage3_core_overlap.py); t19 gold rules "
        "also share no 13-gram with SigmaHQ rules (see each cutoff's reports).\n\n"
        "Columns: `id`, `task`, `split`, `prompt` (list of role/content), `answer` and "
        "`meta` (JSON strings). Converting rows back to JSONL reproduces the frozen files "
        "byte for byte.\n\n"
        "`raw/` mirrors the downloaded sources (`data/raw/sources`) without `.git` "
        "directories. CISA advisories: only those authored by US government agencies "
        "alone. The raw files of each upload are listed, with hashes and the repo "
        "revision, in the code repo's `data/manifests/hub_stage3.yaml`.\n\n"
        f"Licenses of the items: {'; '.join(licenses)}. See `NOTICE.md` for each "
        "source's license and the MITRE license texts.\n\n" + "\n".join(blocks)
    )


REPORTS_WITH_TEXT = ("contamination_report.md", "contamination_report.json")


def strip_report_text(name: str, text: str) -> str:
    """Drop the quoted item text of sampled pairs (test and benchmark text) from a report.

    IDs, files, reasons and scores stay. The training repo must not hold test text.
    """
    if name.endswith(".json"):
        data = json.loads(text)
        for sample in data.get("flagged_samples", []):
            sample.pop("train_text", None)
            sample.pop("matched_text", None)
        return json.dumps(data, indent=2) + "\n"
    kept = [
        line
        for line in text.splitlines(keepends=True)
        if not line.startswith(("- Train text:", "- Matched text:"))
    ]
    return "".join(kept)


def replace_reports(args: argparse.Namespace, commit: str) -> None:
    """Upload text-free copies of the two dedup reports over the earlier ones."""
    from huggingface_hub import CommitOperationAdd, HfApi

    tag = f"c{args.cutoff}"
    out_dir = args.staging_dir / "reports_fix"
    out_dir.mkdir(parents=True, exist_ok=True)
    ops = []
    for name in REPORTS_WITH_TEXT:
        src = Path("data/processed/stage3") / args.cutoff / "dedup" / name
        clean = strip_report_text(name, src.read_text(encoding="utf-8"))
        if "Matched text" in clean or '"matched_text"' in clean:
            raise SystemExit(f"{name}: quoted text left after stripping")
        (out_dir / name).write_text(clean, encoding="utf-8")
        ops.append(
            CommitOperationAdd(
                path_in_repo=f"stage3/{tag}/reports/{name}",
                path_or_fileobj=str(out_dir / name),
            )
        )
    if args.dry_run:
        print(f"Dry run: {len(ops)} text-free reports in {out_dir}. Nothing uploaded.")
        return
    api = HfApi()
    _check_repo(api, args.train_repo, create=False)
    info = api.create_commit(
        repo_id=args.train_repo,
        repo_type="dataset",
        operations=ops,
        commit_message="Remove quoted test and benchmark text from the dedup reports",
    )
    print(f"Replaced {len(ops)} reports in {args.train_repo} at revision {info.oid}")
    manifest = load_yaml(HUB_STAGE3_MANIFEST)
    for upload in manifest.get("uploads") or []:
        if upload["cutoff"] == args.cutoff:
            upload["reports_fix"] = {"revision": info.oid, "git_commit": commit}
    HUB_STAGE3_MANIFEST.write_text(
        HUB_STAGE3_HEADER + yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--train-repo", default=TRAIN_REPO)
    parser.add_argument("--bench-repo", default=BENCH_REPO)
    parser.add_argument("--raw-sources", type=Path, default=Path("data/raw/sources"))
    parser.add_argument(
        "--staging-dir", type=Path, default=Path("data/interim/hub_stage3")
    )
    parser.add_argument(
        "--datasets-manifest", type=Path, default=DEFAULT_DATASETS_MANIFEST
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument(
        "--replace-reports",
        action="store_true",
        help="Only upload text-free dedup reports over those of an earlier upload",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Replace datasets of an earlier upload of this cutoff whose bytes changed; "
        "unchanged datasets and raw files are not uploaded again",
    )
    args = parser.parse_args()
    commit, dirty = require_clean_code(allow_dirty=args.allow_dirty)
    if args.replace_reports:
        replace_reports(args, commit)
        return

    tag = f"c{args.cutoff}"
    base = Path("data/processed/stage3") / args.cutoff
    report = json.loads(
        (base / "tasks" / "build_report.json").read_text(encoding="utf-8")
    )
    staging: Path = args.staging_dir
    if (staging / STAGING_MARKER).is_file():
        shutil.rmtree(staging)
    elif staging.exists() and any(staging.iterdir()):
        raise SystemExit(f"Refusing to delete {staging}: not made by this script")
    (staging / "train").mkdir(parents=True)
    (staging / "bench").mkdir(parents=True)
    (staging / STAGING_MARKER).write_text("staging for push_stage3_to_hub.py\n")

    existing = {
        e["name"]: e
        for e in load_yaml(args.datasets_manifest).get("datasets", []) or []
    }
    removed: dict[str, set[str]] = {}
    with (base / "dedup" / "removed_ids.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            removed.setdefault(Path(row["file"]).as_posix(), set()).add(row["id"])
    unchanged: set[str] = set()
    entries: list[dict[str, Any]] = []
    for task in TASKS:
        info = report["tasks"][task]
        if info["git_dirty"]:
            raise SystemExit(f"{task}: built from a dirty tree")
        if info["cutoff_date"] != args.cutoff:
            raise SystemExit(f"{task}: built at cutoff {info['cutoff_date']}")
        for split in ("train", "dev", "test"):
            if split not in info["files"]:
                continue
            src = (
                base
                / "tasks"
                / (
                    f"{task}_{split}.jsonl"
                    if split == "test"
                    else f"{task}_{split}.clean.jsonl"
                )
            )
            built = base / "tasks" / f"{task}_{split}.jsonl"
            if sha256_file(built) != info["files"][split]["sha256"]:
                raise SystemExit(f"{built} does not match the build report")
            if split != "test":
                check_clean(built, src, removed.get(built.as_posix(), set()))
            items = load_items(src)
            if not items:
                continue
            if any(
                it.split != split or it.meta.train_ok != (split != "test")
                for it in items
            ):
                raise SystemExit(f"{src}: wrong split or train_ok")
            name = f"{task}_{split}_{tag}"
            if name in existing and not args.update:
                raise SystemExit(f"{name} is already in {args.datasets_manifest}")
            if split == "test":
                repo, path_in_repo, root = (
                    args.bench_repo,
                    hub_path(name, "test"),
                    "bench",
                )
            else:
                repo, path_in_repo = (
                    args.train_repo,
                    f"stage3/{tag}/{task}/{split}.parquet",
                )
                root = "train"
            out = staging / root / path_in_repo
            parquet_sha = write_parquet(items, out)
            jsonl_sha = sha256_file(src)
            if sha256_bytes(jsonl_bytes(read_parquet_items(out))) != jsonl_sha:
                raise SystemExit(f"{name}: Parquet round trip does not reproduce {src}")
            entries.append(
                {
                    "name": name,
                    "hf_repo": repo,
                    "hf_revision": None,
                    "hf_path": path_in_repo,
                    "parquet_sha256": parquet_sha,
                    "git_commit": info["git_commit"],
                    "git_dirty": False,
                    "seed": info.get("seed", report.get("seed")),
                    "rows": len(items),
                    "created": datetime.date.today().isoformat(),
                    "sha256": jsonl_sha,
                    "local_path": src.as_posix(),
                    "train_ok": split != "test",
                    "notes": (
                        f"Stage 3 {task} {split}, cutoff={args.cutoff}, "
                        f"generator {info['generator_version']}"
                        + ("" if split == "test" else ", dedup clean")
                    ),
                    "task": task,
                    "split": split,
                    "licenses": sorted({it.meta.license for it in items}),
                }
            )
            if name in existing and existing[name]["sha256"] == jsonl_sha:
                unchanged.add(name)
                out.unlink()
            print(f"{name}: {len(items)} rows -> {repo}:{path_in_repo}")

    meta_dir = staging / "train" / "stage3" / tag
    (meta_dir / "reports").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(
        base / "tasks" / "build_report.json", meta_dir / "reports/build_report.json"
    )
    for name in REPORTS_WITH_TEXT:
        text = (base / "dedup" / name).read_text(encoding="utf-8")
        (meta_dir / "reports" / name).write_text(
            strip_report_text(name, text), encoding="utf-8"
        )
    for name in ("removed_ids.jsonl", "core_overlap.json", "answer_overlap.json"):
        shutil.copyfile(base / "dedup" / name, meta_dir / "reports" / name)
    (meta_dir / "manifests").mkdir(exist_ok=True)
    for path in (
        Path("data/manifests/sources.yaml"),
        Path("configs/data.yaml"),
        Path("configs/attack_procedure_blocklist.json"),
    ):
        shutil.copyfile(path, meta_dir / "manifests" / path.name)
    # A dataset whose bytes did not change keeps its entry (and Hub revision).
    public = [
        existing[e["name"]]
        if e["name"] in unchanged
        else {k: v for k, v in e.items() if k not in ("task", "split", "licenses")}
        for e in entries
    ]
    write_datasets_manifest(meta_dir / "manifests" / "datasets.yaml", public)
    current = [e for e in public if not e["hf_path"].startswith("benchmarks/")]
    sections = card_sections(list(existing.values()), current, args.train_repo)
    licenses = sorted({lic for e in entries for lic in e["licenses"]})
    (staging / "train" / "README.md").write_text(
        _card(sections, licenses), encoding="utf-8"
    )
    (staging / "train" / "NOTICE.md").write_text(_notice(entries), encoding="utf-8")

    raw = raw_inventory(args.raw_sources, staging / "train")
    raw_sha = {rel: sha256_file(path) for rel, path in raw.items()}
    previous_raw = latest_raw_files(load_yaml(HUB_STAGE3_MANIFEST), args.cutoff)
    gone: list[str] = []
    if args.update:
        gone = raw_to_delete(previous_raw, raw_sha, args.raw_sources)
        raw = {
            rel: p for rel, p in raw.items() if previous_raw.get(rel) != raw_sha[rel]
        }
    staged = {
        p.relative_to(staging / "train").as_posix(): p
        for p in sorted((staging / "train").rglob("*"))
        if p.is_file()
        and not p.relative_to(staging / "train").as_posix().startswith("raw/")
    }
    train_ops = {**staged, **raw}
    bench_ops = {
        p.relative_to(staging / "bench").as_posix(): p
        for p in sorted((staging / "bench").rglob("*"))
        if p.is_file()
    }
    size = sum(p.stat().st_size for p in train_ops.values()) / 1e9
    print(
        f"train repo: {len(train_ops)} files, {size:.2f} GB "
        f"({len(raw)} raw, {len(gone)} raw to delete); bench repo: {len(bench_ops)} files"
    )
    for rel in gone:
        print(f"  delete {rel}")

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
    from huggingface_hub.utils import RepositoryNotFoundError

    api = HfApi()
    on_hub: dict[str, set[str]] = {}
    for repo, ops in ((args.train_repo, train_ops), (args.bench_repo, bench_ops)):
        try:
            on_hub[repo] = set(api.list_repo_files(repo_id=repo, repo_type="dataset"))
        except RepositoryNotFoundError:
            on_hub[repo] = set()
        own = {e["hf_path"] for e in entries if e["hf_repo"] == repo}
        clash = clashing_paths(on_hub[repo], set(ops), own, update=args.update)
        if clash:
            raise SystemExit(
                f"{repo} already has {len(clash)} of these files, e.g. {min(clash)}"
            )
    gone = [rel for rel in gone if rel in on_hub[args.train_repo]]
    if args.dry_run:
        print(f"Dry run: staged in {staging}. Nothing uploaded.")
        return

    _check_repo(api, args.train_repo, create=True)
    _check_repo(api, args.bench_repo, create=False)
    revisions: dict[str, str] = {}
    for repo, ops in ((args.train_repo, train_ops), (args.bench_repo, bench_ops)):
        deletes = gone if repo == args.train_repo else []
        if not ops and not deletes:
            continue
        info = api.create_commit(
            repo_id=repo,
            repo_type="dataset",
            operations=[
                *(
                    CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(path))
                    for rel, path in sorted(ops.items())
                ),
                *(CommitOperationDelete(path_in_repo=rel) for rel in deletes),
            ],
            commit_message=(
                f"Stage 3 {'update' if args.update else 'frozen data'}, "
                f"cutoff {args.cutoff}, from {commit[:7]}"
            ),
        )
        if not info.oid:
            raise SystemExit(f"{repo}: the Hub returned no commit id")
        revisions[repo] = info.oid
        print(f"Uploaded {len(ops)} files to {repo} at revision {info.oid}")

    for entry in public:
        if entry["name"] not in unchanged:
            entry["hf_revision"] = revisions[entry["hf_repo"]]
    by_name = {e["name"]: e for e in public}
    old = load_yaml(args.datasets_manifest).get("datasets") or []
    kept = [by_name.pop(e["name"], e) for e in old]
    write_datasets_manifest(args.datasets_manifest, [*kept, *by_name.values()])
    previous = load_yaml(HUB_STAGE3_MANIFEST).get("uploads") or []
    HUB_STAGE3_MANIFEST.write_text(
        HUB_STAGE3_HEADER
        + yaml.safe_dump(
            {
                "uploads": [
                    *previous,
                    {
                        "cutoff": args.cutoff,
                        "uploaded": datetime.date.today().isoformat(),
                        "git_commit": commit,
                        "git_dirty": dirty,
                        "revisions": revisions,
                        "raw_files": raw_sha,
                    },
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    print(f"Manifests updated: {args.datasets_manifest}, {HUB_STAGE3_MANIFEST}")


if __name__ == "__main__":
    main()
