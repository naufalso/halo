"""Hugging Face Hub storage for the frozen Stage 1 data (docs/decisions.md, Step 18).

The private dataset repo ``RISys-Lab/CyberCTI-Benchmarks`` is the store of
record. Each benchmark is one Parquet file at ``benchmarks/<name>/<split>.parquet``
(one dataset config per benchmark) and ``raw/`` mirrors ``data/raw``. The git
repo pins what to fetch: ``data/manifests/datasets.yaml`` records each
benchmark's ``hf_repo``, ``hf_revision``, ``hf_path`` and ``parquet_sha256``,
and ``data/manifests/hub.yaml`` records the revision and sha256 of every raw file.

Parquet holds one schema per file, but ``meta.extra`` differs from row to row,
so ``answer`` and ``meta`` are JSON strings. Converting the Parquet rows back to
JSONL reproduces the frozen file byte for byte, and ``pull`` checks that against
the JSONL ``sha256`` in the manifest before writing anything.

Usage (from the repository root): ``python -m cybercti.hub pull [--raw] [--names a,b]``.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from cybercti.provenance import sha256_file
from cybercti.schema import ChatMessage, Item, ItemMeta

HUB_REPO = "RISys-Lab/CyberCTI-Benchmarks"
HUB_FIELDS: tuple[str, ...] = ("hf_repo", "hf_revision", "hf_path", "parquet_sha256")
# Provenance of the build that made a dataset's bytes; kept across identical rebuilds.
BUILD_FIELDS: tuple[str, ...] = ("git_commit", "git_dirty", "seed", "created")
DEFAULT_DATASETS_MANIFEST = Path("data/manifests/datasets.yaml")
DEFAULT_HUB_MANIFEST = Path("data/manifests/hub.yaml")
DEFAULT_HUB_STAGE3_MANIFEST = Path("data/manifests/hub_stage3.yaml")
STAGE3_TRAIN_REPO = "RISys-Lab/CyberCTI-Train"
STAGE3_TEST_PATH_RE = re.compile(r"benchmarks/t\d{2}_test_c\d{4}-\d{2}-\d{2}/")
DEFAULT_RAW_DIR = Path("data/raw")
RAW_PREFIX = "raw"
DATASETS_MANIFEST_HEADER = (
    "# One entry per frozen dataset. Fields:\n"
    "#   name, hf_repo, hf_revision, hf_path, git_commit, git_dirty, seed, rows, created,\n"
    "#   sha256 (of the JSONL file), parquet_sha256, local_path, train_ok, notes\n"
)
HUB_MANIFEST_HEADER = (
    "# Hugging Face store of record for data/raw (docs/decisions.md, Step 18).\n"
    "# raw_files maps each path under data/raw to its sha256.\n"
)

PARQUET_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("task", pa.string()),
        ("split", pa.string()),
        ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
        ("answer", pa.string()),
        ("meta", pa.string()),
    ]
)

Downloader = Callable[..., str]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl_bytes(items: Iterable[Item]) -> bytes:
    """The exact bytes ``save_items`` writes for these items."""
    return "".join(item.to_jsonl_line() + "\n" for item in items).encode("utf-8")


def items_to_table(items: list[Item]) -> pa.Table:
    rows = [
        {
            "id": item.id,
            "task": item.task,
            "split": item.split,
            "prompt": [{"role": m.role, "content": m.content} for m in item.prompt],
            "answer": item.answer,
            "meta": item.meta.model_dump_json(),
        }
        for item in items
    ]
    return pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)


def table_to_items(table: pa.Table) -> list[Item]:
    if not table.schema.equals(PARQUET_SCHEMA):
        raise ValueError(f"Unexpected Parquet schema: {table.schema}")
    return [
        Item(
            id=row["id"],
            task=row["task"],
            split=row["split"],
            prompt=[ChatMessage(**m) for m in row["prompt"]],
            answer=row["answer"],
            meta=ItemMeta.model_validate_json(row["meta"]),
        )
        for row in table.to_pylist()
    ]


def write_parquet(items: list[Item], path: Path) -> str:
    """Write items as Parquet and return the file's sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(items_to_table(items), path, compression="zstd")
    return sha256_file(path)


def read_parquet_items(path: Path) -> list[Item]:
    return table_to_items(pq.read_table(path))


def hub_path(name: str, split: str) -> str:
    return f"benchmarks/{name}/{split}.parquet"


def stale_repo_files(repo_files: Iterable[str], keep: set[str]) -> list[str]:
    """Repo files under ``benchmarks/`` or ``raw/`` that a push no longer uploads.

    Stage 3 test sets (``benchmarks/<task>_test_c<cutoff>/``) are uploaded by
    scripts/push_stage3_to_hub.py and are never stale here, so a Stage 1 push from a
    checkout without their manifest entries cannot delete them.
    """
    managed = ("benchmarks/", f"{RAW_PREFIX}/")
    return sorted(
        p
        for p in repo_files
        if p.startswith(managed) and p not in keep and not STAGE3_TEST_PATH_RE.match(p)
    )


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a mapping in {path}")
    return raw


def write_datasets_manifest(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump({"datasets": entries}, sort_keys=False)
    path.write_text(DATASETS_MANIFEST_HEADER + body, encoding="utf-8")


def with_hub_fields(entry: dict[str, Any], fields: dict[str, Any]) -> dict[str, Any]:
    """Return ``entry`` with the hub fields placed right after ``name``."""
    out: dict[str, Any] = {"name": entry["name"]}
    out.update({key: fields.get(key) for key in HUB_FIELDS})
    out.update({k: v for k, v in entry.items() if k != "name" and k not in HUB_FIELDS})
    return out


def carry_hub_fields(manifest_path: Path, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the recorded build and Hub location of datasets whose sha256 did not change.

    Builders call this before writing the manifest. A dataset rebuilt with the
    same bytes keeps its ``hf_*`` fields and the provenance of the build that
    first made those bytes (``BUILD_FIELDS``), so the entry and its Hub copy
    name the same commit. A changed dataset (``--update-manifest``) is not on
    the Hub yet, so its ``hf_*`` fields become null and it records the new build.
    """
    old = {
        str(e["name"]): e
        for e in load_yaml(manifest_path).get("datasets", []) or []
        if isinstance(e, dict) and "name" in e
    }
    out = []
    for entry in entries:
        prev = old.get(str(entry["name"]))
        if prev is not None and prev.get("sha256") == entry.get("sha256"):
            kept = {k: prev.get(k, v) if k in BUILD_FIELDS else v for k, v in entry.items()}
            out.append(with_hub_fields(kept, prev))
        else:
            out.append(with_hub_fields(entry, {}))
    return out


def _safe_target(root: Path, rel: str) -> Path:
    """``root / rel``, refusing any path that resolves outside ``root``."""
    target = root / rel
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Refusing to write outside {root.resolve()}: {rel}")
    return target


def _check_local(path: Path, sha: str, *, force: bool) -> bool:
    """True if ``path`` must be written. Raises if it holds other content and not ``force``."""
    if not path.exists():
        return True
    if sha256_file(path) == sha:
        return False
    if not force:
        raise FileExistsError(f"{path} exists with different content. Move it away or pass --force.")
    return True


def _write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically.

    The temporary file is created exclusively with a random name, so a symlink
    or a concurrent pull cannot redirect or clobber it. Permissions follow the umask.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.chmod(tmp, 0o666 & ~_umask())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


def check_raw_inventory(
    current: dict[str, str], previous: dict[str, str], *, allow_removal: bool = False
) -> None:
    """Refuse an upload whose ``data/raw`` lacks files that ``hub.yaml`` already tracks.

    A checkout restored without ``pull --raw`` has an empty or partial ``data/raw``;
    uploading from it would drop those files from ``hub.yaml``.
    """
    if not current:
        raise ValueError("data/raw is empty or missing. Run `python -m cybercti.hub pull --raw` first.")
    missing = sorted(set(previous) - set(current))
    if missing and not allow_removal:
        raise ValueError(
            f"{len(missing)} raw file(s) tracked in hub.yaml are missing locally "
            f"(first: {missing[0]}). Run `python -m cybercti.hub pull --raw`, or pass "
            "--allow-raw-removal to drop them from hub.yaml on purpose."
        )


def _default_downloader() -> Downloader:
    from huggingface_hub import hf_hub_download

    return hf_hub_download


def pull_datasets(
    manifest_path: Path = DEFAULT_DATASETS_MANIFEST,
    *,
    names: list[str] | None = None,
    force: bool = False,
    download: Downloader | None = None,
    warn: Callable[[str], None] = print,
    root: Path = Path(),
) -> list[Path]:
    """Fetch frozen benchmarks from the Hub at their pinned revisions.

    Three passes, so a failure leaves no partial update: check the manifest and
    every local file, then download and verify everything, then write. Each
    download is checked twice: the Parquet file against ``parquet_sha256`` and
    the rebuilt JSONL against ``sha256``. Local files that already match are not
    downloaded. Without ``names``, datasets that are not on the Hub yet (no
    ``hf_*`` fields after an ``--update-manifest`` rebuild) are skipped with a
    warning; naming one is an error. Every ``local_path`` must resolve under
    ``root`` (the repository root by default). Returns the paths written.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"No datasets manifest at {manifest_path}. Run from the repo root.")
    entries = load_yaml(manifest_path).get("datasets", []) or []
    if not entries:
        raise ValueError(f"{manifest_path} lists no datasets")
    if names:
        unknown = set(names) - {str(e["name"]) for e in entries}
        if unknown:
            raise ValueError(f"Not in the manifest: {', '.join(sorted(unknown))}")
        entries = [e for e in entries if str(e["name"]) in set(names)]
    todo: list[dict[str, Any]] = []
    for entry in entries:
        missing = [k for k in HUB_FIELDS if not entry.get(k)]
        if missing:
            msg = (
                f"{entry['name']}: manifest has no {', '.join(missing)}; it is not on the Hub. "
                "Run scripts/push_datasets_to_hub.py after a deliberate rebuild."
            )
            if names:
                raise ValueError(msg)
            warn(f"skipped {msg}")
            continue
        target = _safe_target(root, str(entry["local_path"]))
        if _check_local(target, str(entry["sha256"]), force=force):
            todo.append(entry)
    if todo and download is None:
        download = _default_downloader()
    verified: list[tuple[Path, bytes]] = []
    for entry in todo:
        name = str(entry["name"])
        local = Path(
            download(
                repo_id=entry["hf_repo"],
                filename=entry["hf_path"],
                revision=entry["hf_revision"],
                repo_type="dataset",
            )
        )
        if sha256_file(local) != entry["parquet_sha256"]:
            raise ValueError(f"{name}: downloaded Parquet sha256 differs from the manifest")
        data = jsonl_bytes(read_parquet_items(local))
        if sha256_bytes(data) != entry["sha256"]:
            raise ValueError(f"{name}: rebuilt JSONL sha256 differs from the manifest")
        verified.append((_safe_target(root, str(entry["local_path"])), data))
    for path, data in verified:
        _write(path, data)
    return [path for path, _ in verified]


def pull_raw(
    hub_manifest: Path = DEFAULT_HUB_MANIFEST,
    raw_dir: Path = DEFAULT_RAW_DIR,
    *,
    force: bool = False,
    download: Downloader | None = None,
) -> list[Path]:
    """Fetch ``data/raw`` from the Hub at the pinned revision, checking each sha256.

    Like ``pull_datasets``, every local file and download is checked before
    anything is written.
    """
    if not hub_manifest.is_file():
        raise FileNotFoundError(f"No hub manifest at {hub_manifest}. Run from the repo root.")
    hub = load_yaml(hub_manifest)
    if not hub.get("repo") or not hub.get("revision"):
        raise ValueError(f"{hub_manifest} has no repo or revision")
    raw_files = hub.get("raw_files") or {}
    if not raw_files:
        raise ValueError(f"{hub_manifest} lists no raw_files")
    todo = [
        (rel, sha)
        for rel, sha in sorted(raw_files.items())
        if _check_local(_safe_target(raw_dir, rel), sha, force=force)
    ]
    if todo and download is None:
        download = _default_downloader()
    verified: list[tuple[Path, Path]] = []
    for rel, sha in todo:
        local = Path(
            download(
                repo_id=hub["repo"],
                filename=f"{RAW_PREFIX}/{rel}",
                revision=hub["revision"],
                repo_type="dataset",
            )
        )
        if sha256_file(local) != sha:
            raise ValueError(f"raw/{rel}: sha256 differs from {hub_manifest}")
        verified.append((raw_dir / rel, local))
    for path, local in verified:
        _write(path, local.read_bytes())
    return [path for path, _ in verified]

def _stage3_target(root: Path, rel: str) -> Path:
    """Local path of a Stage 3 raw file: ``raw/interim/x`` -> data/interim, else data/raw."""
    if rel.startswith("raw/interim/"):
        return _safe_target(root / "data" / "interim", rel.removeprefix("raw/interim/"))
    if not rel.startswith("raw/"):
        raise ValueError(f"{rel}: not under raw/")
    return _safe_target(root / "data" / "raw", rel.removeprefix("raw/"))


def pull_stage3_raw(
    manifest: Path = DEFAULT_HUB_STAGE3_MANIFEST,
    *,
    cutoff: str | None = None,
    only: str | None = None,
    force: bool = False,
    download: Downloader | None = None,
    root: Path = Path(),
) -> list[Path]:
    """Fetch the Stage 3 raw sources from the training repo, checking each sha256.

    Uses the last upload of ``cutoff`` (default: the last upload in the manifest) at
    its training-repo revision, which holds every raw file of that cutoff. ``only``
    keeps paths that start with it (for example ``raw/sources/nvd/``). Like
    ``pull_raw``, every local file and download is checked before anything is written.
    The CISA ``advisories.jsonl`` on the Hub holds the us_gov rows only, so a full
    local copy differs from it and is refused without ``force``.
    """
    if not manifest.is_file():
        raise FileNotFoundError(
            f"No Stage 3 hub manifest at {manifest}. Run from the repo root."
        )
    uploads = load_yaml(manifest).get("uploads") or []
    if cutoff:
        uploads = [u for u in uploads if u.get("cutoff") == cutoff]
    if not uploads:
        raise ValueError(f"{manifest} has no upload for cutoff {cutoff}")
    upload = uploads[-1]
    revision = (upload.get("revisions") or {}).get(STAGE3_TRAIN_REPO)
    raw_files = upload.get("raw_files") or {}
    if not revision or not raw_files:
        raise ValueError(
            f"{manifest}: the upload has no {STAGE3_TRAIN_REPO} revision or raw_files"
        )
    if only:
        raw_files = {rel: sha for rel, sha in raw_files.items() if rel.startswith(only)}
    todo = [
        (rel, sha)
        for rel, sha in sorted(raw_files.items())
        if _check_local(_stage3_target(root, rel), sha, force=force)
    ]
    if todo and download is None:
        download = _default_downloader()
    verified: list[tuple[Path, Path]] = []
    for rel, sha in todo:
        local = Path(
            download(
                repo_id=STAGE3_TRAIN_REPO,
                filename=rel,
                revision=revision,
                repo_type="dataset",
            )
        )
        if sha256_file(local) != sha:
            raise ValueError(f"{rel}: sha256 differs from {manifest}")
        verified.append((_stage3_target(root, rel), local))
    for path, local in verified:
        _write(path, local.read_bytes())
    return [path for path, _ in verified]



def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch the frozen Stage 1 data from the Hub.")
    sub = parser.add_subparsers(dest="command", required=True)
    pull = sub.add_parser("pull", help="Download and verify benchmarks (and optionally data/raw).")
    pull.add_argument("--datasets-manifest", type=Path, default=DEFAULT_DATASETS_MANIFEST)
    pull.add_argument("--hub-manifest", type=Path, default=DEFAULT_HUB_MANIFEST)
    pull.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    pull.add_argument("--names", default=None, help="Comma-separated benchmark names (default all)")
    pull.add_argument("--raw", action="store_true", help="Also fetch data/raw")
    pull.add_argument(
        "--stage3-raw",
        action="store_true",
        help="Also fetch the Stage 3 raw sources (hub_stage3.yaml) from the training repo",
    )
    pull.add_argument("--stage3-cutoff", default=None, help="Stage 3 upload to use (default: last)")
    pull.add_argument("--stage3-only", default=None, help="Only Stage 3 raw paths with this prefix")
    pull.add_argument("--no-benchmarks", action="store_true", help="Skip the benchmarks")
    pull.add_argument("--force", action="store_true", help="Overwrite local files that differ")
    pull.add_argument("--seed", type=int, default=42, help="Project rule; nothing is random.")
    args = parser.parse_args(argv)
    if args.no_benchmarks and not (args.raw or args.stage3_raw):
        parser.error("--no-benchmarks without --raw or --stage3-raw fetches nothing")
    if args.no_benchmarks and args.names:
        parser.error("--names selects benchmarks; it cannot be used with --no-benchmarks")

    names = [n.strip() for n in args.names.split(",") if n.strip()] if args.names else None
    if not args.no_benchmarks:
        written = pull_datasets(args.datasets_manifest, names=names, force=args.force)
        print(f"benchmarks: {len(written)} written, the rest already matched or were skipped")
    if args.raw:
        written = pull_raw(args.hub_manifest, args.raw_dir, force=args.force)
        print(f"raw: {len(written)} written, the rest already matched")
    if args.stage3_raw:
        written = pull_stage3_raw(cutoff=args.stage3_cutoff, only=args.stage3_only, force=args.force)
        print(f"stage3 raw: {len(written)} written, the rest already matched")


if __name__ == "__main__":
    main()
