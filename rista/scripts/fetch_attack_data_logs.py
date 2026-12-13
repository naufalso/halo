"""Fetch splunk/attack_data LFS pointers and, separately, the log files they point to.

Two steps, each run in a Slurm prod job (never on the login node):

1. ``pointers``: read the Git LFS pointer blobs for the given log paths from the
   blob:none clone (batched ``git fetch`` of the missing blobs), and write
   ``<out-dir>/pointers.json`` with path, sha256 and size per file.
2. ``download``: download the files listed in ``pointers.json`` from
   media.githubusercontent.com at the clone's commit, keep only files that fit the
   per-file and total caps (smallest first within the selection order), and check
   every file's size and sha256 against its pointer. Writes ``<out-dir>/<repo path>``
   and ``<out-dir>/DOWNLOAD.json``.

Usage::

    python scripts/fetch_attack_data_logs.py pointers --repo REPO --paths PATHS.json --out-dir DIR
    python scripts/fetch_attack_data_logs.py download --repo REPO --out-dir DIR \
        [--max-file-mb 150] [--max-total-mb 2048] [--only PATHS.json]
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cybercti.data.attack_data import parse_lfs_pointer

MEDIA_URL = (
    "https://media.githubusercontent.com/media/splunk/attack_data/{commit}/{path}"
)
USER_AGENT = "CyberCTI/0.1 (defensive research)"


def _git(repo: Path, *args: str, stdin: str | None = None, lazy: bool = False) -> str:
    env = dict(os.environ)
    if not lazy:
        env["GIT_NO_LAZY_FETCH"] = "1"
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        input=stdin,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args[:3])} failed: {res.stderr.strip()[:500]}"
        )
    return res.stdout


def _blob_ids(repo: Path, paths: list[str]) -> dict[str, str]:
    out = _git(repo, "ls-files", "-s", "--", *paths)
    ids: dict[str, str] = {}
    for line in out.splitlines():
        meta, path = line.split("\t", 1)
        ids[path] = meta.split()[1]
    return ids


def _missing(repo: Path, oids: list[str]) -> list[str]:
    # In a partial clone, --batch-check on a missing blob tries a lazy fetch and
    # aborts, so list the objects that are present instead.
    out = _git(repo, "cat-file", "--batch-all-objects", "--batch-check=%(objectname)")
    local = set(out.split())
    return [oid for oid in oids if oid not in local]


def cmd_pointers(args: argparse.Namespace) -> None:
    repo = Path(args.repo)
    paths = sorted(set(json.loads(Path(args.paths).read_text())))
    ids = _blob_ids(repo, paths)
    absent = [p for p in paths if p not in ids]
    if absent:
        raise SystemExit(
            f"{len(absent)} paths are not in the git index, e.g. {absent[:3]}"
        )
    oids = sorted(set(ids.values()))
    missing = _missing(repo, oids)
    print(
        f"{len(paths)} paths, {len(oids)} blobs, {len(missing)} not local", flush=True
    )
    for start in range(0, len(missing), 200):
        chunk = missing[start : start + 200]
        _git(
            repo,
            "-c",
            "fetch.negotiationAlgorithm=noop",
            "fetch",
            "--no-tags",
            "--no-write-fetch-head",
            "--recurse-submodules=no",
            "--filter=blob:none",
            "origin",
            *chunk,
            lazy=True,
        )
        print(f"fetched {start + len(chunk)}/{len(missing)}", flush=True)
    still = _missing(repo, oids)
    if still:
        raise SystemExit(f"{len(still)} blobs still missing after fetch")
    batch = _git(
        repo, "cat-file", "--batch", stdin="\n".join(ids[p] for p in paths) + "\n"
    )
    # --batch output: "<oid> blob <len>\n<content>\n" per object, in input order.
    records = []
    pos = 0
    for path in paths:
        header_end = batch.index("\n", pos)
        _oid, _type, length = batch[pos:header_end].split()
        content = batch[header_end + 1 : header_end + 1 + int(length)]
        pos = header_end + 1 + int(length) + 1
        ptr = parse_lfs_pointer(content)
        records.append(
            {
                "path": path,
                "sha256": ptr[0] if ptr else None,
                "size": ptr[1] if ptr else len(content.encode()),
                "lfs": ptr is not None,
            }
        )
    commit = _git(repo, "rev-parse", "HEAD").strip()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "repo_commit": commit,
        "created_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "files": records,
    }
    (out_dir / "pointers.json").write_text(json.dumps(payload, indent=1) + "\n")
    sizes = sorted((r["size"] for r in records), reverse=True)
    total = sum(sizes)
    cap = args.max_file_mb * 2**20
    print(
        f"files={len(records)} lfs={sum(r['lfs'] for r in records)} total_mb={total / 2**20:.1f} "
        f"over_cap={sum(1 for s in sizes if s > cap)} "
        f"total_under_cap_mb={sum(s for s in sizes if s <= cap) / 2**20:.1f}"
    )
    for r in sorted(records, key=lambda r: -r["size"])[:15]:
        print(f"  {r['size'] / 2**20:8.1f} MB  {r['path']}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cmd_download(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    pointers = json.loads((out_dir / "pointers.json").read_text())
    commit = pointers["repo_commit"]
    files = [r for r in pointers["files"] if r["lfs"]]
    if args.only:
        keep = set(json.loads(Path(args.only).read_text()))
        files = [r for r in files if r["path"] in keep]
    cap = args.max_file_mb * 2**20
    budget = args.max_total_mb * 2**20
    chosen, skipped, total = [], [], 0
    for r in sorted(files, key=lambda r: (r["size"], r["path"])):
        if r["size"] > cap or total + r["size"] > budget:
            skipped.append(r["path"])
            continue
        chosen.append(r)
        total += r["size"]
    print(
        f"download {len(chosen)} files, {total / 2**20:.1f} MB; skipped {len(skipped)}",
        flush=True,
    )
    results = []
    for i, r in enumerate(sorted(chosen, key=lambda r: r["path"]), 1):
        dest = out_dir / r["path"]
        status = "ok"
        if not (
            dest.exists()
            and dest.stat().st_size == r["size"]
            and _sha256(dest) == r["sha256"]
        ):
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            url = MEDIA_URL.format(commit=commit, path=r["path"])
            status = "failed"
            for attempt in range(4):
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": USER_AGENT}
                    )
                    with (
                        urllib.request.urlopen(req, timeout=120) as resp,
                        tmp.open("wb") as fh,
                    ):
                        while block := resp.read(1 << 20):
                            fh.write(block)
                    if tmp.stat().st_size == r["size"] and _sha256(tmp) == r["sha256"]:
                        tmp.replace(dest)
                        status = "ok"
                        break
                    status = "checksum_mismatch"
                except OSError as exc:
                    status = f"error: {exc}"
                time.sleep(5 * (attempt + 1))
            if tmp.exists():
                tmp.unlink()
            time.sleep(0.5)
        results.append({**r, "status": status})
        if i % 25 == 0:
            print(f"{i}/{len(chosen)}", flush=True)
    report = {
        "repo_commit": commit,
        "url_template": MEDIA_URL,
        "finished_utc": datetime.datetime.now(datetime.UTC).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "max_file_mb": args.max_file_mb,
        "max_total_mb": args.max_total_mb,
        "downloaded": results,
        "skipped_by_cap": skipped,
    }
    (out_dir / "DOWNLOAD.json").write_text(json.dumps(report, indent=1) + "\n")
    bad = [r for r in results if r["status"] != "ok"]
    print(f"ok={len(results) - len(bad)} failed={len(bad)} skipped={len(skipped)}")
    if bad:
        for r in bad[:10]:
            print("  FAILED", r["path"], r["status"])
        raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pointers")
    p.add_argument("--repo", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--max-file-mb", type=int, default=150)
    d = sub.add_parser("download")
    d.add_argument("--repo", required=True)
    d.add_argument("--out-dir", required=True)
    d.add_argument("--max-file-mb", type=int, default=150)
    d.add_argument("--max-total-mb", type=int, default=2048)
    d.add_argument("--only")
    args = ap.parse_args()
    {"pointers": cmd_pointers, "download": cmd_download}[args.cmd](args)


if __name__ == "__main__":
    main()
