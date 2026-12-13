"""Upload the frozen Stage 1 benchmarks and data/raw to a private Hugging Face repo.

Steps (docs/decisions.md, Step 18):

1. Check every local benchmark JSONL against its sha256 in datasets.yaml.
2. Convert each to Parquet and convert it back: the rebuilt JSONL must match the
   frozen sha256 byte for byte, or nothing is uploaded.
3. Hash every file under data/raw.
4. With ``--dry-run``, stop here. Otherwise check that the token can see the
   org, create the repo as private (an existing public repo is refused), and
   upload everything in one commit.
5. Record the commit in datasets.yaml (``hf_*`` fields) and data/manifests/hub.yaml.

The token comes from the Hugging Face login cache or ``HF_TOKEN`` and is never printed.
"""

from __future__ import annotations

import argparse
import datetime
import shutil
from pathlib import Path
from typing import Any

import yaml

from cybercti.hub import (
    DEFAULT_DATASETS_MANIFEST,
    DEFAULT_HUB_MANIFEST,
    DEFAULT_RAW_DIR,
    HUB_MANIFEST_HEADER,
    HUB_REPO,
    RAW_PREFIX,
    check_raw_inventory,
    hub_path,
    jsonl_bytes,
    load_yaml,
    read_parquet_items,
    sha256_bytes,
    stale_repo_files,
    with_hub_fields,
    write_datasets_manifest,
    write_parquet,
)
from cybercti.provenance import require_clean_code, sha256_file
from cybercti.schema import load_items

DEFAULT_SOURCES_MANIFEST = Path("data/manifests/sources.yaml")
DEFAULT_STAGING_DIR = Path("data/interim/hub_push")
STAGING_MARKER = ".cybercti_hub_staging"
SEED = 42
REQUIRED_FIELDS = ("name", "local_path", "sha256", "rows")


def _stage_benchmarks(
    entries: list[dict[str, Any]], staging: Path, repo: str
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    """Convert and verify every benchmark. Returns updated entries and licenses by name."""
    updated: list[dict[str, Any]] = []
    licenses: dict[str, list[str]] = {}
    for entry in entries:
        name = str(entry["name"])
        src = Path(entry["local_path"])
        if sha256_file(src) != entry["sha256"]:
            raise SystemExit(f"{name}: {src} does not match its sha256 in the manifest")
        items = load_items(src)
        splits = {item.split for item in items}
        if len(splits) != 1:
            raise SystemExit(f"{name}: expected one split, found {sorted(splits)}")
        path_in_repo = hub_path(name, splits.pop())
        out = staging / path_in_repo
        parquet_sha = write_parquet(items, out)
        if sha256_bytes(jsonl_bytes(read_parquet_items(out))) != entry["sha256"]:
            raise SystemExit(f"{name}: Parquet round trip does not reproduce the frozen JSONL")
        licenses[name] = sorted({item.meta.license for item in items})
        updated.append(
            with_hub_fields(
                entry,
                {
                    "hf_repo": repo,
                    "hf_revision": None,
                    "hf_path": path_in_repo,
                    "parquet_sha256": parquet_sha,
                },
            )
        )
        print(f"{name}: {len(items)} rows verified -> {path_in_repo}")
    return updated, licenses


def _raw_files(raw_dir: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for path in sorted(raw_dir.rglob("*")):
        if path.relative_to(raw_dir).parts[:1] == ("sources",):
            continue  # Stage 3 sources go to the training repo (push_stage3_to_hub.py)
        if path.is_symlink():
            raise SystemExit(f"Refusing to upload a symlink: {path}")
        if path.is_file():
            files[path.relative_to(raw_dir).as_posix()] = sha256_file(path)
    return files


def _dataset_card(
    repo: str, entries: list[dict[str, Any]], licenses: dict[str, list[str]], commit: str
) -> str:
    configs = [
        {
            "config_name": e["name"],
            "data_files": [{"split": Path(e["hf_path"]).stem, "path": e["hf_path"]}],
        }
        for e in entries
    ]
    front = yaml.safe_dump(
        {
            "license": "other",
            "license_name": "mixed-source-licenses",
            "license_link": "LICENSE.md",
            "pretty_name": "CyberCTI frozen benchmarks (test only)",
            "tags": ["cybersecurity", "cti", "benchmark", "test-only"],
            "configs": configs,
        },
        sort_keys=False,
    )
    rows = "\n".join(
        f"| `{e['name']}` | {e['rows']} | {', '.join(licenses[e['name']])} |" for e in entries
    )
    first = entries[0]["name"] if entries else "ctibench_ate"
    return (
        f"---\n{front}---\n\n"
        "# CyberCTI frozen benchmarks\n\n"
        "Private store of record for the Stage 1 test sets of the CyberCTI project, "
        f"uploaded from git commit `{commit}`.\n\n"
        "**Test only. Never train on these items.** Several sources are licensed for "
        "non-commercial use only; each benchmark keeps its source license, listed below. "
        "This repo stays private.\n\n"
        "## Load\n\n"
        "```python\n"
        "from datasets import load_dataset\n"
        f'ds = load_dataset("{repo}", "{first}", revision="<hf_revision>")\n'
        "```\n\n"
        "The project loads benchmarks with `python -m cybercti.hub pull`, which pins the "
        "revision from `data/manifests/datasets.yaml` and checks every file's sha256. "
        "`answer` and `meta` are JSON strings because `meta.extra` differs from row to row.\n\n"
        "## Benchmarks\n\n"
        "| Config | Rows | License |\n| --- | --- | --- |\n"
        f"{rows}\n\n"
        "## Raw sources\n\n"
        f"`{RAW_PREFIX}/` mirrors the project's `data/raw`: the downloaded upstream files "
        "and the MITRE and FIRST catalogs. Upstream Hugging Face datasets are not copied; "
        "their revisions are pinned in `data/manifests/sources.yaml`.\n"
    )


def _license_file(entries: list[dict[str, Any]], licenses: dict[str, list[str]]) -> str:
    rows = "\n".join(f"- `{e['name']}`: {', '.join(licenses[e['name']])}" for e in entries)
    return (
        "# Licenses\n\n"
        "This repo collects benchmarks from many sources. Each keeps its source license; "
        "there is no single license for the repo. Files under `raw/` keep the license of "
        "their source in `manifests/sources.yaml`.\n\n"
        f"{rows}\n"
    )


def _check_access_and_repo(api: Any, repo: str) -> None:
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    org = repo.split("/", 1)[0]
    info = api.whoami()
    names = {info.get("name")} | {o.get("name") for o in info.get("orgs", []) or []}
    if org not in names:
        raise SystemExit(f"The Hugging Face token does not belong to {org!r} or its members.")
    try:
        repo_info = api.repo_info(repo, repo_type="dataset")
    except RepositoryNotFoundError:
        try:
            api.create_repo(repo, repo_type="dataset", private=True)
            repo_info = api.repo_info(repo, repo_type="dataset")
        except (HfHubHTTPError, RepositoryNotFoundError) as exc:
            raise SystemExit(
                f"Cannot see or create {repo}. The token may lack write access to {org!r}. "
                f"({type(exc).__name__})"
            ) from None
    if not repo_info.private:
        raise SystemExit(f"{repo} exists and is public. Refusing to upload.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", default=HUB_REPO)
    parser.add_argument("--datasets-manifest", type=Path, default=DEFAULT_DATASETS_MANIFEST)
    parser.add_argument("--sources-manifest", type=Path, default=DEFAULT_SOURCES_MANIFEST)
    parser.add_argument("--hub-manifest", type=Path, default=DEFAULT_HUB_MANIFEST)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Convert and verify only")
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument(
        "--allow-raw-removal",
        action="store_true",
        help="Allow raw files tracked in hub.yaml to be missing under --raw-dir (drops them)",
    )
    parser.add_argument(
        "--seed", type=int, default=SEED, help="Recorded for provenance; nothing is random."
    )
    args = parser.parse_args()
    commit, dirty = require_clean_code(allow_dirty=args.allow_dirty)

    all_entries = load_yaml(args.datasets_manifest).get("datasets", []) or []
    # Entries registered to another repo (Stage 3 train and dev) are not this script's;
    # they are written back unchanged.
    entries = [e for e in all_entries if e.get("hf_repo") in (None, args.repo)]
    others = [e for e in all_entries if e.get("hf_repo") not in (None, args.repo)]
    if not entries:
        raise SystemExit(f"No datasets in {args.datasets_manifest}")
    bad = [str(e.get("name")) for e in entries if not all(e.get(k) for k in REQUIRED_FIELDS)]
    if bad:
        raise SystemExit(f"Manifest entries missing one of {', '.join(REQUIRED_FIELDS)}: {bad}")
    raw_files = _raw_files(args.raw_dir)
    previous_raw = load_yaml(args.hub_manifest).get("raw_files") or {}
    try:
        check_raw_inventory(raw_files, previous_raw, allow_removal=args.allow_raw_removal)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    staging: Path = args.staging_dir
    if (staging / STAGING_MARKER).is_file():
        shutil.rmtree(staging)
    elif staging.exists() and any(staging.iterdir()):
        raise SystemExit(
            f"Refusing to delete {staging}: it was not made by this script ({STAGING_MARKER} "
            "missing). Pick an empty or new --staging-dir."
        )
    staging.mkdir(parents=True, exist_ok=True)
    (staging / STAGING_MARKER).write_text("staging for push_datasets_to_hub.py\n", encoding="utf-8")
    updated, licenses = _stage_benchmarks(entries, staging, args.repo)
    print(f"raw: {len(raw_files)} files under {args.raw_dir}")

    (staging / "README.md").write_text(
        _dataset_card(args.repo, updated, licenses, commit), encoding="utf-8"
    )
    (staging / "LICENSE.md").write_text(_license_file(updated, licenses), encoding="utf-8")
    # The repo's copy of the manifest cannot name the commit it is part of.
    write_datasets_manifest(staging / "manifests" / "datasets.yaml", updated)
    shutil.copyfile(args.sources_manifest, staging / "manifests" / "sources.yaml")
    if args.dry_run:
        print(f"Dry run: {len(updated)} benchmarks verified, staged in {staging}. Nothing uploaded.")
        return

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    _check_access_and_repo(api, args.repo)
    operations: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd(path_in_repo=p.relative_to(staging).as_posix(), path_or_fileobj=str(p))
        for p in sorted(staging.rglob("*"))
        if p.is_file() and p.name != STAGING_MARKER
    ]
    operations += [
        CommitOperationAdd(
            path_in_repo=f"{RAW_PREFIX}/{rel}", path_or_fileobj=str(args.raw_dir / rel)
        )
        for rel in raw_files
    ]
    # Remove benchmarks and raw files the manifests no longer list, so the Hub
    # mirrors them (e.g. a benchmark replaced by another version).
    stale = stale_repo_files(
        api.list_repo_files(repo_id=args.repo, repo_type="dataset"),
        {op.path_in_repo for op in operations},
    )
    stale_raw = [p for p in stale if p.startswith(f"{RAW_PREFIX}/")]
    if stale_raw and not args.allow_raw_removal:
        raise SystemExit(
            f"{len(stale_raw)} raw file(s) on the Hub are no longer under {args.raw_dir} "
            f"(first: {stale_raw[0]}). Pass --allow-raw-removal to delete them."
        )
    for path in stale:
        print(f"delete: {path}")
    operations += [CommitOperationDelete(path_in_repo=path) for path in stale]
    info = api.create_commit(
        repo_id=args.repo,
        repo_type="dataset",
        operations=operations,
        commit_message=f"Stage 1 frozen benchmarks and raw sources from {commit[:7]}",
    )
    revision = info.oid
    if not revision:
        raise SystemExit("The Hub returned no commit id; manifests left unchanged.")
    print(f"Uploaded {len(operations)} files to {args.repo} at revision {revision}")

    for entry in updated:
        entry["hf_revision"] = revision
    write_datasets_manifest(args.datasets_manifest, [*updated, *others])
    args.hub_manifest.write_text(
        HUB_MANIFEST_HEADER
        + yaml.safe_dump(
            {
                "repo": args.repo,
                "revision": revision,
                "uploaded": datetime.date.today().isoformat(),
                "git_commit": commit,
                "git_dirty": dirty,
                "seed": args.seed,
                "raw_files": raw_files,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
