"""Download and build CTI extraction and QA benchmarks (Step 8).

CyberSOCEval threat-intel questions are deferred (docs/decisions.md, D-d, Dec 4):
they need the source report text in the prompt and a multi-answer scorer.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

import yaml

from cybercti.catalogs import (
    normalize_capec_id,
    normalize_cwe_id,
    normalize_technique_id,
)
from cybercti.hub import DATASETS_MANIFEST_HEADER, carry_hub_fields
from cybercti.provenance import require_clean_code, write_frozen_datasets
from cybercti.schema import (
    ChatMessage,
    Item,
    ItemMeta,
    canonical_answer_json,
)
from cybercti.tasks import validate_item

USER_AGENT = "CyberCTI/0.1 (RISys-Lab; defensive research)"
DEFAULT_RAW_DIR = Path("data/raw/benchmarks")
DEFAULT_OUT_DIR = Path("data/processed/benchmarks")
DEFAULT_SOURCES_MANIFEST = Path("data/manifests/sources.yaml")
DEFAULT_DATASETS_MANIFEST = Path("data/manifests/datasets.yaml")
SEED = 42
# Upstream Hugging Face revisions the frozen benchmarks were built from.
CTI_REALM_REVISION = "0fa6744b0e1d8b5b65cad0d5356a8e968bd22b02"
AZERG_REVISION = "7c2abf6913a95430165e431c27980b1f592a7782"

ANNOCTR_URL = "https://raw.githubusercontent.com/boschresearch/anno-ctr-lrec-coling-2024/main/AnnoCTR/ner_json/test.json"
APTNER_URL = "https://raw.githubusercontent.com/wangxuren/APTNER/main/APTNERtest.txt"
CYNER_URL = "https://raw.githubusercontent.com/aiforsec/CyNER/main/dataset/mitre/test.txt"

CTICONNECT_URLS = {
    "cticonnect_ata": "https://raw.githubusercontent.com/peng-gao-lab/CTIConnect/main/data/entity_attribution/ata.jsonl",
    "cticonnect_atd": "https://raw.githubusercontent.com/peng-gao-lab/CTIConnect/main/data/entity_linking/atd.jsonl",
    "cticonnect_rcm": "https://raw.githubusercontent.com/peng-gao-lab/CTIConnect/main/data/entity_linking/rcm.jsonl",
    "cticonnect_vca": "https://raw.githubusercontent.com/peng-gao-lab/CTIConnect/main/data/entity_attribution/vca.jsonl",
    "cticonnect_esd": "https://raw.githubusercontent.com/peng-gao-lab/CTIConnect/main/data/entity_linking/esd.jsonl",
}

NER_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Extract all named entities from the text "
    'and classify each with its exact entity type. Return JSON: {"entities": [{"text": "...", "type": "..."}]}.'
)
# CTIConnect questions ask the model to explain its mapping; the JSON-only line keeps the
# reply parseable. Format examples use placeholders, never a real ID a model could copy.
JSON_ONLY_INSTRUCTION = (
    " Reply with the JSON object only, with no explanation, even if the question asks for one."
)
TECHNIQUE_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique ID "
    'for the question below. Return JSON: {"technique": "Txxxx.xxx"}.' + JSON_ONLY_INSTRUCTION
)
CWE_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the CWE ID(s) for the "
    'question below. Return JSON: {"cwe": ["CWE-<num>"]}.' + JSON_ONLY_INSTRUCTION
)
CAPEC_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the CAPEC attack pattern ID "
    'for the question below. Return JSON: {"capec": "CAPEC-<num>"}.' + JSON_ONLY_INSTRUCTION
)
# CTI-REALM gold answers are all main techniques, so it is asked and scored at that level
# (technique_level: parent in configs/tasks.yaml), as CTIBench and AthenaBench ATE are.
REALM_PARENT_INSTRUCTION = "Give the main technique ID only (Txxxx), without a sub-technique suffix."
REALM_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique ID "
    'for the detection below. Return JSON: {"technique": "Txxxx"}.'
)


def _download_file(url: str, dest: Path, *, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _upsert_yaml_list(path: Path, key: str, header: str, entries: list[dict[str, Any]]) -> None:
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


def _decode_bio_bmes_entities(
    tokens: list[str],
    tags: list[str],
) -> list[dict[str, str]]:
    """Decode BIO/BMES token tags into deduplicated ``{"text", "type"}`` dicts."""
    entities: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    cur_type: str | None = None
    cur_tokens: list[str] = []

    def _flush() -> None:
        nonlocal cur_type, cur_tokens
        if cur_type and cur_tokens:
            text = " ".join(cur_tokens).strip()
            key = (text.lower(), cur_type.upper())
            if text and key not in seen:
                seen.add(key)
                entities.append({"text": text, "type": cur_type})
        cur_type = None
        cur_tokens = []

    for tok, tag in zip(tokens, tags, strict=True):
        clean_tag = tag.strip()
        if not clean_tag or clean_tag == "O" or "-" not in clean_tag:
            _flush()
            continue
        prefix, ent_type = clean_tag.split("-", 1)
        prefix = prefix.upper()
        if prefix == "S":
            _flush()
            cur_type = ent_type
            cur_tokens = [tok]
            _flush()
        elif prefix == "B":
            _flush()
            cur_type = ent_type
            cur_tokens = [tok]
        elif prefix in ("I", "M"):
            if cur_type == ent_type:
                cur_tokens.append(tok)
            else:
                _flush()
                cur_type = ent_type
                cur_tokens = [tok]
        elif prefix == "E":
            if cur_type == ent_type:
                cur_tokens.append(tok)
                _flush()
            else:
                _flush()
                cur_type = ent_type
                cur_tokens = [tok]
                _flush()
        else:
            _flush()
    _flush()
    return entities


def _parse_conll_sentences(text: str) -> list[tuple[list[str], list[str]]]:
    sentences: list[tuple[list[str], list[str]]] = []
    tokens: list[str] = []
    tags: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if tokens:
                sentences.append((tokens, tags))
                tokens, tags = [], []
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        tokens.append(parts[0])
        tags.append(parts[-1])
    if tokens:
        sentences.append((tokens, tags))
    return sentences


def _build_ner_item(
    *,
    item_id: str,
    task: str,
    text: str,
    entities: list[dict[str, str]],
    allowed_types: list[str],
    source: str,
    source_id: str,
    license_str: str,
) -> Item:
    types_str = ", ".join(sorted(allowed_types))
    user_msg = (
        f"Entity types: {types_str}\n"
        'Output JSON format: {"entities": [{"text": "...", "type": "..."}]}\n\n'
        f"Text:\n{text}"
    )
    item = Item(
        id=item_id,
        task=task,
        split="test",
        prompt=[
            ChatMessage(role="system", content=NER_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_msg),
        ],
        answer=canonical_answer_json({"entities": entities}),
        meta=ItemMeta(
            source=source,
            source_id=source_id,
            date=None,
            license=license_str,
            generator_version="0.1.0",
            train_ok=False,
        ),
    )
    validate_item(item)
    return item


def _build_annoctr(path: Path) -> list[Item]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_types = sorted(
        {
            tag.split("-", 1)[1]
            for row in rows
            for tag in row.get("all_tags", [])
            if "-" in str(tag)
        }
    )
    items: list[Item] = []
    for idx, row in enumerate(rows):
        tokens = [str(t) for t in row["tokens"]]
        tags = [str(t) for t in row["all_tags"]]
        if len(tokens) < 3 or len(tokens) != len(tags):
            continue
        text = " ".join(tokens).strip()
        entities = _decode_bio_bmes_entities(tokens, tags)
        items.append(
            _build_ner_item(
                item_id=f"annoctr_ner_{idx:04d}",
                task="annoctr_ner",
                text=text,
                entities=entities,
                allowed_types=all_types,
                source="annoctr",
                source_id=str(row.get("id") or f"row_{idx:04d}"),
                license_str="CC-BY-SA-4.0",
            )
        )
    return items


def _build_conll_ner(path: Path, *, task: str, source: str, license_str: str) -> list[Item]:
    sents = _parse_conll_sentences(path.read_text(encoding="utf-8", errors="replace"))
    all_types = sorted(
        {
            tag.split("-", 1)[1]
            for _toks, tags in sents
            for tag in tags
            if "-" in tag
        }
    )
    items: list[Item] = []
    for idx, (tokens, tags) in enumerate(sents):
        if len(tokens) < 3:
            continue
        entities = _decode_bio_bmes_entities(tokens, tags)
        items.append(
            _build_ner_item(
                item_id=f"{task}_{idx:04d}",
                task=task,
                text=" ".join(tokens),
                entities=entities,
                allowed_types=all_types,
                source=source,
                source_id=f"sent_{idx:04d}",
                license_str=license_str,
            )
        )
    return items


def _build_azerg(azerg_path: Path) -> list[Item]:
    rows = json.loads(azerg_path.read_text(encoding="utf-8"))
    all_types = sorted(
        {str(e["type"]).strip() for row in rows for e in row.get("entities", []) if e.get("type")}
    )
    items: list[Item] = []
    for idx, row in enumerate(rows):
        seen: set[tuple[str, str]] = set()
        entities: list[dict[str, str]] = []
        for ent in row.get("entities", []):
            name = str(ent.get("name", "")).strip()
            etype = str(ent.get("type", "")).strip()
            key = (name.lower(), etype.upper())
            if name and etype and key not in seen:
                seen.add(key)
                entities.append({"text": name, "type": etype})
        items.append(
            _build_ner_item(
                item_id=f"azerg_ner_{idx:04d}",
                task="azerg_ner",
                text=str(row["paragraph"]).strip(),
                entities=entities,
                allowed_types=all_types,
                source="azerg",
                source_id=str(row.get("record_id") or f"row_{idx:04d}"),
                license_str="Apache-2.0",
            )
        )
    return items


def _build_cticonnect(task: str, path: Path) -> list[Item]:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items: list[Item] = []
    for idx, row in enumerate(rows):
        gt = row["ground_truth"]
        question = str(row["question"]).strip()
        extra: dict[str, Any] = {"category": row.get("category")}

        raw_all = [
            gt.get("target_id"),
            *(gt.get("target_ids") or []),
            *(gt.get("valid_target_ids") or []),
        ]
        dedup_raw = list(dict.fromkeys(str(r) for r in raw_all if r))

        if task in ("cticonnect_ata", "cticonnect_atd"):
            techs = [t for r in dedup_raw if (t := normalize_technique_id(r)) is not None]
            if not techs:
                continue
            sys_prompt = TECHNIQUE_SYSTEM_PROMPT
            user_msg = f'Output JSON format: {{"technique": "Txxxx.xxx"}}\n\n{question}'
            ans = {"technique": techs[0]}
            extra["valid_techniques"] = list(dict.fromkeys(techs))
        elif task in ("cticonnect_rcm", "cticonnect_vca"):
            cwes = list(
                dict.fromkeys(c for r in dedup_raw if (c := normalize_cwe_id(r)) is not None)
            )
            if not cwes:
                continue
            sys_prompt = CWE_SYSTEM_PROMPT
            user_msg = f'Output JSON format: {{"cwe": ["CWE-<num>"]}}\n\n{question}'
            if row.get("eval_type") == "single_id_match":
                ans = {"cwe": [cwes[0]]}
                if len(cwes) > 1:
                    extra["valid_cwe_alternatives"] = cwes[1:]
            else:
                ans = {"cwe": cwes}
        elif task == "cticonnect_esd":
            capecs = list(
                dict.fromkeys(c for r in dedup_raw if (c := normalize_capec_id(r)) is not None)
            )
            if not capecs:
                continue
            sys_prompt = CAPEC_SYSTEM_PROMPT
            user_msg = f'Output JSON format: {{"capec": "CAPEC-<num>"}}\n\n{question}'
            ans = {"capec": capecs[0]}
            extra["valid_capecs"] = capecs
        else:
            raise ValueError(f"Unknown CTIConnect task {task!r}")

        item = Item(
            id=f"{task}_{idx:04d}",
            task=task,
            split="test",
            prompt=[
                ChatMessage(role="system", content=sys_prompt),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json(ans),
            meta=ItemMeta(
                source="cticonnect",
                source_id=str(row.get("id") or f"row_{idx:04d}"),
                date=None,
                license="CC-BY-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra=extra,
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_cti_realm() -> tuple[list[Item], Path]:
    from huggingface_hub import hf_hub_download

    samples_p = Path(
        hf_hub_download(
            "arjun180-new/cti_realm",
            "cti_realm/data/dataset_samples_stratified_50.jsonl",
            repo_type="dataset",
            revision=CTI_REALM_REVISION,
        )
    )
    answers_p = Path(
        hf_hub_download(
            "arjun180-new/cti_realm",
            "cti_realm/data/dataset_answers_stratified_50.jsonl",
            repo_type="dataset",
            revision=CTI_REALM_REVISION,
        )
    )
    desc_by_id: dict[str, str] = {}
    for ln in answers_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            desc_by_id[str(obj["id"])] = str(obj["detection_description"]).strip()

    items: list[Item] = []
    for idx, ln in enumerate(samples_p.read_text(encoding="utf-8").splitlines()):
        if not ln.strip():
            continue
        row = json.loads(ln)
        sid = str(row["id"])
        gt = row.get("ground_truth", {})
        techs = [
            t
            for raw in gt.get("mitre_techniques", [])
            if (t := normalize_technique_id(str(raw))) is not None
        ]
        desc = desc_by_id.get(sid, "")
        if not techs or not desc:
            continue
        sources = ", ".join(str(s) for s in gt.get("data_sources", []))
        user_msg = (
            f"Telemetry data sources: {sources}\n"
            f"{REALM_PARENT_INSTRUCTION}\n"
            'Output JSON format: {"technique": "Txxxx"}\n\n'
            f"Detection description:\n{desc}"
        )
        item = Item(
            id=f"cti_realm_{idx:04d}",
            task="cti_realm",
            split="test",
            prompt=[
                ChatMessage(role="system", content=REALM_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json({"technique": techs[0]}),
            meta=ItemMeta(
                source="cti_realm",
                source_id=sid,
                date=None,
                license="MIT",
                generator_version="0.1.0",
                train_ok=False,
                extra={"valid_techniques": techs, "simulation": row.get("simulation")},
            ),
        )
        validate_item(item)
        items.append(item)
    return items, samples_p


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Step 8 CTI extraction and QA benchmarks.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sources-manifest", type=Path, default=DEFAULT_SOURCES_MANIFEST)
    parser.add_argument("--datasets-manifest", type=Path, default=DEFAULT_DATASETS_MANIFEST)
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
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Recorded in the manifest. This build has no random step.",
    )
    args = parser.parse_args()
    commit, git_dirty = require_clean_code(allow_dirty=args.allow_dirty)

    from huggingface_hub import hf_hub_download

    raw_dir: Path = args.raw_dir
    out_dir: Path = args.out_dir
    today = datetime.date.today().isoformat()

    anno_path = _download_file(ANNOCTR_URL, raw_dir / "annoctr_test.json", force=args.force_download)
    aptner_path = _download_file(APTNER_URL, raw_dir / "APTNERtest.txt", force=args.force_download)
    cyner_path = _download_file(CYNER_URL, raw_dir / "cyner_mitre_test.txt", force=args.force_download)
    azerg_path = Path(
        hf_hub_download(
            "QCRI/AZERG-Dataset",
            "consolidated/test.json",
            repo_type="dataset",
            revision=AZERG_REVISION,
        )
    )

    cticonn_paths: dict[str, Path] = {}
    for task_id, url in CTICONNECT_URLS.items():
        cticonn_paths[task_id] = _download_file(
            url,
            raw_dir / f"{task_id}.jsonl",
            force=args.force_download,
        )

    realm_items, realm_path = _build_cti_realm()

    built: dict[str, list[Item]] = {
        "annoctr_ner": _build_annoctr(anno_path),
        "aptner_ner": _build_conll_ner(
            aptner_path, task="aptner_ner", source="aptner", license_str="Unspecified-Academic"
        ),
        "cyner_ner": _build_conll_ner(
            cyner_path, task="cyner_ner", source="cyner", license_str="MIT"
        ),
        "azerg_ner": _build_azerg(azerg_path),
        "cti_realm": realm_items,
    }
    for task_id, cpath in cticonn_paths.items():
        built[task_id] = _build_cticonnect(task_id, cpath)

    dataset_entries: list[dict[str, Any]] = []
    written = write_frozen_datasets(
        built, out_dir, args.datasets_manifest, update_manifest=args.update_manifest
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
                "notes": "test-only external benchmark",
            }
        )
        print(f"{name}: {rows} items -> {out_path}")

    source_entries = [
        {
            "name": "annoctr",
            "url": ANNOCTR_URL,
            "version": "main",
            "fetched": today,
            "license": "CC-BY-SA-4.0",
            "train_ok": False,
            "sha256": _sha256_file(anno_path),
            "local_path": str(anno_path),
        },
        {
            "name": "aptner",
            "url": APTNER_URL,
            "version": "main",
            "fetched": today,
            "license": "Unspecified-Academic",
            "train_ok": False,
            "sha256": _sha256_file(aptner_path),
            "local_path": str(aptner_path),
        },
        {
            "name": "cyner",
            "url": CYNER_URL,
            "version": "main",
            "fetched": today,
            "license": "MIT",
            "train_ok": False,
            "sha256": _sha256_file(cyner_path),
            "local_path": str(cyner_path),
        },
        {
            "name": "azerg",
            "url": "https://huggingface.co/datasets/QCRI/AZERG-Dataset",
            "version": "main",
            "revision": AZERG_REVISION,
            "fetched": today,
            "license": "Apache-2.0",
            "train_ok": False,
            "sha256": _sha256_file(azerg_path),
            "local_path": "hf://QCRI/AZERG-Dataset/consolidated/test.json",
        },
        {
            "name": "cticonnect",
            "url": "https://github.com/peng-gao-lab/CTIConnect",
            "version": "main",
            "fetched": today,
            "license": "CC-BY-4.0",
            "train_ok": False,
            "sha256": _sha256_file(cticonn_paths["cticonnect_ata"]),
            "local_path": str(raw_dir),
        },
        {
            "name": "cti_realm",
            "url": "https://huggingface.co/datasets/arjun180-new/cti_realm",
            "version": "main",
            "revision": CTI_REALM_REVISION,
            "fetched": today,
            "license": "MIT",
            "train_ok": False,
            "sha256": _sha256_file(realm_path),
            "local_path": "hf://arjun180-new/cti_realm",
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
