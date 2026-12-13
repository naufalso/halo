"""Git provenance for datasets and eval results.

AGENTS.md requires every dataset and result to record the git commit that made
it. A commit only describes the code that ran if the code paths were clean, so
the dirty check covers the code (``src``, ``scripts``, ``configs`` and
``pyproject.toml``) and ignores the manifests and docs that builders and agents
write while working.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

import yaml

from cybercti.schema import Item, save_items

CODE_PATHS: tuple[str, ...] = ("src", "scripts", "configs", "pyproject.toml")


def git_info(paths: tuple[str, ...] = CODE_PATHS) -> tuple[str, bool]:
    """Return ``(HEAD commit, dirty)``, where ``dirty`` covers only ``paths``.

    Returns ``("unknown", True)`` when git is unavailable, so an unknown state is
    never recorded as clean.
    """
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
        dirty_out = (
            subprocess.check_output(
                ["git", "--no-optional-locks", "status", "--porcelain", "--", *paths],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
        return commit, bool(dirty_out)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def code_fingerprint(paths: tuple[str, ...] = CODE_PATHS) -> str:
    """Return a sha256 of the uncommitted state of ``paths``: the diff against HEAD and the
    contents of untracked files.

    Two equal fingerprints at the same commit mean the code did not change in between, even
    when the tree was dirty both times. Returns ``"unknown"`` when git is unavailable.
    """
    try:
        digest = hashlib.sha256()
        digest.update(
            subprocess.check_output(
                ["git", "diff", "HEAD", "--binary", "--", *paths], stderr=subprocess.DEVNULL
            )
        )
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z", "--", *paths],
            stderr=subprocess.DEVNULL,
        )
        for name in sorted(n for n in untracked.decode("utf-8").split("\0") if n):
            digest.update(name.encode("utf-8") + b"\0")
            try:
                digest.update(Path(name).read_bytes())
            except OSError:
                digest.update(b"<unreadable>")
        return digest.hexdigest()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def require_clean_code(*, allow_dirty: bool = False) -> tuple[str, bool]:
    """Return ``(commit, dirty)`` for a dataset build, refusing a dirty code tree.

    Raises ``SystemExit`` when the code paths have uncommitted changes and
    ``allow_dirty`` is false, because the recorded commit would not reproduce the
    build.
    """
    commit, dirty = git_info()
    if dirty and not allow_dirty:
        raise SystemExit(
            "Refusing to build: uncommitted changes under "
            f"{', '.join(CODE_PATHS)} (HEAD {commit}). Commit them first, or pass "
            "--allow-dirty to build anyway and record git_dirty: true."
        )
    return commit, dirty


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frozen_hashes(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
    return {
        str(entry["name"]): str(entry["sha256"])
        for entry in raw.get("datasets", []) or []
        if isinstance(entry, dict) and entry.get("name") and entry.get("sha256")
    }


def write_frozen_datasets(
    built: Mapping[str, Iterable[Item]],
    out_dir: Path,
    manifest_path: Path,
    *,
    update_manifest: bool = False,
) -> dict[str, tuple[Path, int, str]]:
    """Write each dataset to ``out_dir/<name>.jsonl``; return name -> (path, rows, sha256).

    A dataset already listed in ``manifest_path`` is frozen. Every file is first
    written to a ``.new`` file next to its target. If any rebuilt file's sha256
    differs from the recorded one, nothing is replaced and ``SystemExit`` names
    the changed datasets, unless ``update_manifest`` is true. New datasets are
    written without a check.
    """
    frozen = _frozen_hashes(manifest_path)
    staged: dict[str, tuple[Path, Path, int, str]] = {}
    for name, items in built.items():
        final = out_dir / f"{name}.jsonl"
        tmp = final.with_name(final.name + ".new")
        rows = save_items(items, tmp)
        staged[name] = (tmp, final, rows, sha256_file(tmp))
    changed = [
        name for name, (_, _, _, sha) in staged.items() if name in frozen and frozen[name] != sha
    ]
    if changed and not update_manifest:
        for tmp, _, _, _ in staged.values():
            tmp.unlink(missing_ok=True)
        raise SystemExit(
            "Refusing to replace frozen datasets whose content changed: "
            f"{', '.join(changed)} (sha256 differs from {manifest_path}). The sources or "
            "code changed since the freeze. Nothing was written. Pass --update-manifest "
            "only to make a deliberate new benchmark version."
        )
    result: dict[str, tuple[Path, int, str]] = {}
    for name, (tmp, final, rows, sha) in staged.items():
        os.replace(tmp, final)
        result[name] = (final, rows, sha)
    return result
