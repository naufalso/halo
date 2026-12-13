"""Download raw actor/attribution external benchmarks and build fixed test-only JSONL files."""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from cybercti.catalogs import AttackCatalog, normalize_technique_id
from cybercti.hub import DATASETS_MANIFEST_HEADER, carry_hub_fields
from cybercti.provenance import require_clean_code, write_frozen_datasets
from cybercti.schema import (
    ChatMessage,
    Item,
    ItemMeta,
    canonical_answer_json,
)
from cybercti.tasks import generate_t18_items, validate_item

USER_AGENT = "CyberCTI/0.1 (RISys-Lab; defensive research)"
DEFAULT_RAW_DIR = Path("data/raw/benchmarks")
DEFAULT_OUT_DIR = Path("data/processed/benchmarks")
DEFAULT_ATTACK_PATH = Path("data/raw/catalogs/attack/enterprise-attack.json")
DEFAULT_SOURCES_MANIFEST = Path("data/manifests/sources.yaml")
DEFAULT_DATASETS_MANIFEST = Path("data/manifests/datasets.yaml")
T18_CUTOFF_DATE = "2025-01-01"
T18_SEED = 42

CTIBENCH_TAA_URLS = (
    "https://raw.githubusercontent.com/xashru/cti-bench/main/data/cti-taa.tsv",
    "https://huggingface.co/datasets/AI4Sec/cti-bench/resolve/main/data/cti-taa.tsv",
)
CTIBENCH_TAA_RESP_URLS = (
    "https://raw.githubusercontent.com/xashru/cti-bench/main/evaluation/responses/cti-taa-responses.tsv",
)
CTIBENCH_ATE_URLS = (
    "https://raw.githubusercontent.com/xashru/cti-bench/main/data/cti-ate.tsv",
    "https://huggingface.co/datasets/AI4Sec/cti-bench/resolve/main/data/cti-ate.tsv",
)
ATHENABENCH_TAA_URLS = (
    "https://raw.githubusercontent.com/Athena-Software-Group/athenabench/main/benchmark/athena-cti-taa.jsonl",
    "https://media.githubusercontent.com/media/Athena-Software-Group/athenabench/main/benchmark/athena-cti-taa.jsonl",
)
ATHENABENCH_ATE_URLS = (
    "https://raw.githubusercontent.com/Athena-Software-Group/athenabench/main/benchmark/athena-cti-ate.jsonl",
    "https://media.githubusercontent.com/media/Athena-Software-Group/athenabench/main/benchmark/athena-cti-ate.jsonl",
)

TAA_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Attribute the threat report below "
    "to the responsible threat actor group(s). Return up to 3 ranked group names in "
    "a single JSON object."
)
ATE_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique "
    "described below. Return a single JSON object."
)
# Both source benchmarks score the main technique (CTIBench excludes sub-techniques; AthenaBench
# asks for T#### and counts the parent of a sub-technique gold as correct).
ATE_PARENT_INSTRUCTION = "Give the main technique ID only (Txxxx), without a sub-technique suffix."


def _download_if_needed(urls: tuple[str, ...], dest: Path, *, force: bool = False) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        head = dest.read_bytes()[:64]
        if not head.startswith(b"version https://git-lfs.github.com/spec/v1"):
            return urls[0]
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
                continue
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return url
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {dest.name} from {urls}: {last_err}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _upsert_yaml_list(
    path: Path,
    key: str,
    header: str,
    entries: list[dict[str, Any]],
) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.exists() else {}
    existing = raw.get(key) or []
    by_name = {
        str(item["name"]): dict(item)
        for item in existing
        if isinstance(item, dict) and "name" in item
    }
    for entry in entries:
        by_name[str(entry["name"])] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump({key: list(by_name.values())}, sort_keys=False)
    path.write_text(header + body, encoding="utf-8")


def _taa_aliases(group_name: str, attack: AttackCatalog) -> list[str]:
    aliases = sorted(attack.aliases_for_group_name(group_name))
    return aliases if aliases else [group_name]


def _build_ctibench_taa(
    tsv_path: Path,
    resp_path: Path,
    attack: AttackCatalog,
) -> list[Item]:
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    with resp_path.open("r", encoding="utf-8", newline="") as handle:
        resp_rows = list(csv.DictReader(handle, delimiter="\t"))
    if len(rows) != len(resp_rows):
        raise ValueError(
            f"Row mismatch between {tsv_path} ({len(rows)}) and {resp_path} ({len(resp_rows)})"
        )

    items: list[Item] = []
    for idx, (row, resp) in enumerate(zip(rows, resp_rows, strict=True)):
        gt = str(resp["GT"]).strip()
        if not gt:
            raise ValueError(f"Empty GT at ctibench_taa row {idx}")
        text = str(row["Text"]).strip()
        url = str(row["URL"]).strip()
        user_msg = (
            'Output JSON format: {"groups": ["<group1>"]}\n\n'
            f"Threat report:\n{text}"
        )
        item = Item(
            id=f"ctibench_taa_{idx:04d}",
            task="ctibench_taa",
            split="test",
            prompt=[
                ChatMessage(role="system", content=TAA_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json({"groups": [gt]}),
            meta=ItemMeta(
                source="ctibench_taa",
                source_id=f"row_{idx:04d}",
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={"url": url, "gold_aliases": _taa_aliases(gt, attack)},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_ctibench_ate(tsv_path: Path) -> list[Item]:
    with tsv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))

    items: list[Item] = []
    for idx, row in enumerate(rows):
        raw_gt = str(row["GT"]).strip()
        techs: list[str] = []
        for tok in raw_gt.split(","):
            norm = normalize_technique_id(tok)
            if norm and norm not in techs:
                techs.append(norm)
        if not techs:
            raise ValueError(f"No valid ATT&CK technique ID in ctibench_ate row {idx}: {raw_gt!r}")
        platform = str(row.get("Platform", "")).strip()
        desc = str(row["Description"]).strip()
        user_msg = (
            f"Platform: {platform}\n"
            f"{ATE_PARENT_INSTRUCTION}\n"
            'Output JSON format: {"technique": "Txxxx"}\n\n'
            f"Description:\n{desc}"
        )
        item = Item(
            id=f"ctibench_ate_{idx:04d}",
            task="ctibench_ate",
            split="test",
            prompt=[
                ChatMessage(role="system", content=ATE_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json({"technique": techs[0]}),
            meta=ItemMeta(
                source="ctibench_ate",
                source_id=f"row_{idx:04d}",
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={
                    "url": str(row.get("URL", "")).strip(),
                    "platform": platform,
                    "valid_techniques": techs,
                },
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_athenabench_taa(jsonl_path: Path, attack: AttackCatalog) -> list[Item]:
    items: list[Item] = []
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, raw_line in enumerate(lines):
        row = json.loads(raw_line)
        gt = str(row["answer"]).strip()
        if not gt:
            raise ValueError(f"Empty answer at athenabench_taa row {idx}")
        desc = str(row["description"]).strip()
        ts = str(row.get("timestamp", "")).strip()
        iso_day = ts[:10] if len(ts) >= 10 and ts[:4].isdigit() else None
        user_msg = (
            'Output JSON format: {"groups": ["<group1>"]}\n\n'
            f"Threat report:\n{desc}"
        )
        item = Item(
            id=f"athenabench_taa_{idx:04d}",
            task="athenabench_taa",
            split="test",
            prompt=[
                ChatMessage(role="system", content=TAA_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json({"groups": [gt]}),
            meta=ItemMeta(
                source="athenabench_taa",
                source_id=str(row.get("prompt_hash") or f"row_{idx:04d}"),
                date=iso_day,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={
                    "url": str(row.get("url", "")).strip(),
                    "gold_aliases": _taa_aliases(gt, attack),
                },
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_athenabench_ate(jsonl_path: Path) -> list[Item]:
    items: list[Item] = []
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for idx, raw_line in enumerate(lines):
        row = json.loads(raw_line)
        tech = normalize_technique_id(str(row.get("answer") or row.get("technique_id") or ""))
        if not tech:
            raise ValueError(f"Invalid technique ID at athenabench_ate row {idx}")
        scenario = str(row["scenario"]).strip()
        user_msg = (
            f"{ATE_PARENT_INSTRUCTION}\n"
            'Output JSON format: {"technique": "Txxxx"}\n\n'
            f"Attack scenario:\n{scenario}"
        )
        item = Item(
            id=f"athenabench_ate_{idx:04d}",
            task="athenabench_ate",
            split="test",
            prompt=[
                ChatMessage(role="system", content=ATE_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json({"technique": tech}),
            meta=ItemMeta(
                source="athenabench_ate",
                source_id=str(row.get("prompt_hash") or f"row_{idx:04d}"),
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={"valid_techniques": [tech]},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the fixed actor/attribution benchmark subset.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--attack-path", type=Path, default=DEFAULT_ATTACK_PATH)
    parser.add_argument("--sources-manifest", type=Path, default=DEFAULT_SOURCES_MANIFEST)
    parser.add_argument("--datasets-manifest", type=Path, default=DEFAULT_DATASETS_MANIFEST)
    parser.add_argument("--t18-cutoff", default=T18_CUTOFF_DATE)
    parser.add_argument("--seed", "--t18-seed", dest="seed", type=int, default=T18_SEED)
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Build even with uncommitted code changes (recorded as git_dirty: true).",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Replace frozen datasets whose sha256 changed (a deliberate new version).",
    )
    args = parser.parse_args()
    commit, git_dirty = require_clean_code(allow_dirty=args.allow_dirty)

    raw_dir: Path = args.raw_dir
    out_dir: Path = args.out_dir
    today = datetime.date.today().isoformat()

    cti_taa_tsv = raw_dir / "ctibench_taa.tsv"
    cti_taa_resp = raw_dir / "ctibench_taa_responses.tsv"
    cti_ate_tsv = raw_dir / "ctibench_ate.tsv"
    ath_taa_jsonl = raw_dir / "athena-cti-taa.jsonl"
    ath_ate_jsonl = raw_dir / "athena-cti-ate.jsonl"

    _download_if_needed(CTIBENCH_TAA_URLS, cti_taa_tsv, force=args.force_download)
    _download_if_needed(CTIBENCH_TAA_RESP_URLS, cti_taa_resp, force=args.force_download)
    _download_if_needed(CTIBENCH_ATE_URLS, cti_ate_tsv, force=args.force_download)
    _download_if_needed(ATHENABENCH_TAA_URLS, ath_taa_jsonl, force=args.force_download)
    _download_if_needed(ATHENABENCH_ATE_URLS, ath_ate_jsonl, force=args.force_download)

    attack = AttackCatalog.from_stix_file(args.attack_path)

    t18_items = generate_t18_items(
        attack,
        split="test",
        cutoff_date=args.t18_cutoff,
        seed=args.seed,
    )
    for item in t18_items:
        validate_item(item)

    benchmarks: dict[str, list[Item]] = {
        "t18_test": t18_items,
        "ctibench_taa": _build_ctibench_taa(cti_taa_tsv, cti_taa_resp, attack),
        "ctibench_ate": _build_ctibench_ate(cti_ate_tsv),
        "athenabench_taa": _build_athenabench_taa(ath_taa_jsonl, attack),
        "athenabench_ate": _build_athenabench_ate(ath_ate_jsonl),
    }

    dataset_entries: list[dict[str, Any]] = []
    written = write_frozen_datasets(
        benchmarks, out_dir, args.datasets_manifest, update_manifest=args.update_manifest
    )
    for name, (out_path, rows, sha) in written.items():
        dataset_entries.append(
            {
                "name": name,
                "hf_repo": None,
                "git_commit": commit,
                "git_dirty": git_dirty,
                "seed": args.seed,
                "rows": rows,
                "created": today,
                "sha256": sha,
                "local_path": str(out_path),
                "train_ok": False,
                "notes": (
                    f"cutoff={args.t18_cutoff}, seed={args.seed}"
                    if name == "t18_test"
                    else "test-only external benchmark"
                ),
            }
        )
        print(f"{name}: {rows} items -> {out_path}")

    source_entries = [
        {
            "name": "ctibench_taa_ate",
            "url": "https://github.com/xashru/cti-bench",
            "version": "main",
            "fetched": today,
            "license": "CC-BY-NC-SA-4.0",
            "train_ok": False,
            "sha256": _sha256_file(cti_taa_tsv),
            "local_path": str(raw_dir),
        },
        {
            "name": "athenabench_taa_ate",
            "url": "https://github.com/Athena-Software-Group/athenabench",
            "version": "main",
            "fetched": today,
            "license": "CC-BY-NC-SA-4.0",
            "train_ok": False,
            "sha256": _sha256_file(ath_taa_jsonl),
            "local_path": str(raw_dir),
        },
    ]
    _upsert_yaml_list(
        args.sources_manifest,
        "sources",
        "# One entry per source. Fields:\n#   name, url, version, revision (Hugging Face sources), fetched, license, train_ok\n",
        source_entries,
    )
    _upsert_yaml_list(
        args.datasets_manifest,
        "datasets",
        DATASETS_MANIFEST_HEADER,
        carry_hub_fields(args.datasets_manifest, dataset_entries),
    )


if __name__ == "__main__":
    main()
