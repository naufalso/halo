"""Download and build core remaining CTI benchmarks (Step 7)."""

from __future__ import annotations

import argparse
import ast
import csv
import datetime
import hashlib
import json
import re
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import yaml

from cybercti.catalogs import (
    AttackCatalog,
    normalize_cwe_id,
    normalize_mitigation_id,
    parse_cvss31,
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
DEFAULT_ATTACK_PATH = Path("data/raw/catalogs/attack/enterprise-attack.json")
DEFAULT_SOURCES_MANIFEST = Path("data/manifests/sources.yaml")
DEFAULT_DATASETS_MANIFEST = Path("data/manifests/datasets.yaml")
SEED = 42
# Upstream Hugging Face revision the frozen redsage_cti benchmark was built from.
REDSAGE_MCQ_REVISION = "f2af018c90323d6e34fcabc5dac699851718e9f5"

CTIBENCH_MCQ_URL = "https://raw.githubusercontent.com/xashru/cti-bench/main/data/cti-mcq.tsv"
CTIBENCH_RCM_URL = "https://raw.githubusercontent.com/xashru/cti-bench/main/data/cti-rcm.tsv"
CTIBENCH_VSP_URL = "https://raw.githubusercontent.com/xashru/cti-bench/main/data/cti-vsp.tsv"

ATHENA_CKT_URL = "https://raw.githubusercontent.com/Athena-Software-Group/athenabench/main/benchmark/athena-cti-ckt-3k.jsonl"
ATHENA_RCM_URL = "https://raw.githubusercontent.com/Athena-Software-Group/athenabench/main/benchmark/athena-cti-rcm.jsonl"
ATHENA_VSP_URL = "https://raw.githubusercontent.com/Athena-Software-Group/athenabench/main/benchmark/athena-cti-vsp.jsonl"
ATHENA_RMS_URL = "https://raw.githubusercontent.com/Athena-Software-Group/athenabench/main/benchmark/athena-cti-rms.jsonl"

# CyberMetric-500: with the 80 set, the only sizes the paper reports as fully
# validated by human experts (arXiv 2402.07688, Contributions and Sec. IV-C).
CYBERMETRIC_500_URL = (
    "https://raw.githubusercontent.com/cybermetric/CyberMetric/main/CyberMetric-500-v1.json"
)
SIGMAHQ_ZIP_URL = "https://github.com/SigmaHQ/sigma/archive/refs/heads/master.zip"
# Rules created on or after this date form the SigmaHQ test sets. Each item keeps
# its rule date in meta.date, so Stage 2 can score each base model on the rules
# newer than its own training cutoff with `--min-item-date` (D-c, Dec 4).
SIGMAHQ_CUTOFF = "2025-07-01"
SIGMAHQ_MIN_RULES = 100

_SIGMA_TECH_TAG_RE = re.compile(r"^attack\.(t\d{4}(?:\.\d{3})?)$", re.IGNORECASE)
_SIGMA_DATE_RE = re.compile(r"^(\d{4})[-/](\d{2})[-/](\d{2})$")

MCQ_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Answer the multiple-choice question "
    'by returning a single JSON object with format {"choice": "<LETTER>"}.'
)
RCM_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Map the CVE description below to the "
    'most appropriate CWE ID(s). Return JSON with format {"cwe": ["CWE-<num>"]}.'
)
VSP_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Determine the CVSS v3.1 vector string "
    'for the CVE description below. Return JSON with format {"vector": "CVSS:3.1/..."}.'
)
RMS_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Recommend the appropriate MITRE ATT&CK "
    'mitigation ID(s) for the attack scenario. Return JSON with format {"mitigations": ["Mxxxx"]}.'
)
SIGMA_T10_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique "
    'detected by the Sigma rule below. Return JSON with format {"technique": "Txxxx.xxx"}.'
)
SIGMA_T11_SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK tactic ID(s) "
    'corresponding to the Sigma rule below. Return JSON with format {"tactics": ["TAxxxx"]}.'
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


def _format_mcq_user(question: str, options: dict[str, str]) -> str:
    lines = [question.strip(), ""]
    for letter in sorted(options):
        lines.append(f"{letter}) {options[letter].strip()}")
    lines.append('\nOutput JSON format: {"choice": "<LETTER>"}')
    return "\n".join(lines)


def _build_ctibench_mcq(path: Path) -> list[Item]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    items: list[Item] = []
    for idx, row in enumerate(rows):
        gt = str(row["GT"]).strip().upper()
        if gt not in ("A", "B", "C", "D"):
            continue
        options = {
            "A": str(row["Option A"]),
            "B": str(row["Option B"]),
            "C": str(row["Option C"]),
            "D": str(row["Option D"]),
        }
        item = Item(
            id=f"ctibench_mcq_{idx:04d}",
            task="ctibench_mcq",
            split="test",
            prompt=[
                ChatMessage(role="system", content=MCQ_SYSTEM_PROMPT),
                ChatMessage(role="user", content=_format_mcq_user(str(row["Question"]), options)),
            ],
            answer=canonical_answer_json({"choice": gt}),
            meta=ItemMeta(
                source="ctibench_mcq",
                source_id=f"row_{idx:04d}",
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={"url": str(row.get("URL", "")).strip()},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_rcm(
    rows: list[dict[str, Any]],
    *,
    task: str,
    desc_key: str,
    gt_key: str,
    id_key: str | None,
) -> tuple[list[Item], int]:
    items: list[Item] = []
    skipped = 0
    for idx, row in enumerate(rows):
        raw_gt = str(row.get(gt_key, "")).strip()
        if "NVD-CWE-" in raw_gt.upper() or not raw_gt:
            skipped += 1
            continue
        cwes = [
            norm
            for tok in re.split(r"[,;\s]+", raw_gt)
            if (norm := normalize_cwe_id(tok)) is not None
        ]
        if not cwes:
            skipped += 1
            continue
        desc = str(row[desc_key]).strip()
        item = Item(
            id=f"{task}_{idx:04d}",
            task=task,
            split="test",
            prompt=[
                ChatMessage(role="system", content=RCM_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=f'Output JSON format: {{"cwe": ["CWE-79"]}}\n\nCVE description:\n{desc}',
                ),
            ],
            answer=canonical_answer_json({"cwe": list(dict.fromkeys(cwes))}),
            meta=ItemMeta(
                source=task,
                source_id=str(row.get(id_key) or f"row_{idx:04d}") if id_key else f"row_{idx:04d}",
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
        validate_item(item)
        items.append(item)
    return items, skipped


def _build_vsp(
    rows: list[dict[str, Any]],
    *,
    task: str,
    desc_key: str,
    gt_key: str,
    id_key: str | None,
) -> tuple[list[Item], int]:
    items: list[Item] = []
    skipped = 0
    for idx, row in enumerate(rows):
        raw_vec = str(row.get(gt_key, "")).strip()
        if parse_cvss31(raw_vec) is None:
            skipped += 1
            continue
        desc = str(row[desc_key]).strip()
        item = Item(
            id=f"{task}_{idx:04d}",
            task=task,
            split="test",
            prompt=[
                ChatMessage(role="system", content=VSP_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=(
                        'Output JSON format: {"vector": "CVSS:3.1/AV:_/AC:_/PR:_/UI:_/S:_/C:_/I:_/A:_"}\n\n'
                        f"CVE description:\n{desc}"
                    ),
                ),
            ],
            answer=canonical_answer_json({"vector": raw_vec}),
            meta=ItemMeta(
                source=task,
                source_id=str(row.get(id_key) or f"row_{idx:04d}") if id_key else f"row_{idx:04d}",
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
        validate_item(item)
        items.append(item)
    return items, skipped


def _build_athena_ckt(path: Path) -> list[Item]:
    items: list[Item] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        gt = str(row.get("answer") or row.get("updated_answer") or "").strip().upper()
        if gt not in ("A", "B", "C", "D", "E"):
            continue
        options = {
            letter: str(row[f"option_{letter.lower()}"])
            for letter in ("A", "B", "C", "D", "E")
            if row.get(f"option_{letter.lower()}") is not None
        }
        item = Item(
            id=f"athenabench_ckt_{idx:04d}",
            task="athenabench_ckt",
            split="test",
            prompt=[
                ChatMessage(role="system", content=MCQ_SYSTEM_PROMPT),
                ChatMessage(role="user", content=_format_mcq_user(str(row["question"]), options)),
            ],
            answer=canonical_answer_json({"choice": gt}),
            meta=ItemMeta(
                source="athenabench_ckt",
                source_id=str(row.get("prompt_hash") or f"row_{idx:04d}"),
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={"url": str(row.get("url", "")), "source_type": str(row.get("source_type", ""))},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_athena_rms(path: Path) -> list[Item]:
    items: list[Item] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        mids = [
            norm
            for tok in str(row["answer"]).split(",")
            if (norm := normalize_mitigation_id(tok)) is not None
        ]
        if not mids:
            continue
        scenario = str(row["scenario"]).strip()
        item = Item(
            id=f"athenabench_rms_{idx:04d}",
            task="athenabench_rms",
            split="test",
            prompt=[
                ChatMessage(role="system", content=RMS_SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=(
                        'Output JSON format: {"mitigations": ["Mxxxx"]}\n\n'
                        f"Attack scenario:\n{scenario}"
                    ),
                ),
            ],
            answer=canonical_answer_json({"mitigations": list(dict.fromkeys(mids))}),
            meta=ItemMeta(
                source="athenabench_rms",
                source_id=str(row.get("prompt_hash") or f"row_{idx:04d}"),
                date=None,
                license="CC-BY-NC-SA-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={"technique": str(row.get("technique_id", "")).strip()},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_cybermetric(path: Path) -> list[Item]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions = raw["questions"] if isinstance(raw, dict) else raw
    items: list[Item] = []
    for idx, row in enumerate(questions):
        sol = str(row["solution"]).strip().upper()
        answers = {str(k).upper(): str(v) for k, v in dict(row["answers"]).items()}
        if sol not in answers:
            continue
        item = Item(
            id=f"cybermetric_500_{idx:04d}",
            task="cybermetric_500",
            split="test",
            prompt=[
                ChatMessage(role="system", content=MCQ_SYSTEM_PROMPT),
                ChatMessage(role="user", content=_format_mcq_user(str(row["question"]), answers)),
            ],
            answer=canonical_answer_json({"choice": sol}),
            meta=ItemMeta(
                source="cybermetric_500",
                source_id=f"q_{idx:04d}",
                date=None,
                license="Apache-2.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_redsage_cti() -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset(
        "RISys-Lab/Benchmarks_CyberSec_RedSageMCQ",
        "cybersecurity_knowledge_frameworks",
        split="test",
        revision=REDSAGE_MCQ_REVISION,
    )
    items: list[Item] = []
    for idx, row in enumerate(ds):
        if str(row.get("verdict", "True")).lower() not in ("true", "1"):
            continue
        sol = str(row["solution"]).strip().upper()
        raw_ans = row["answers"]
        ans_dict = ast.literal_eval(raw_ans) if isinstance(raw_ans, str) else dict(raw_ans)
        options = {str(k).strip().upper(): str(v) for k, v in ans_dict.items()}
        if sol not in options:
            continue
        item = Item(
            id=f"redsage_cti_{idx:04d}",
            task="redsage_cti",
            split="test",
            prompt=[
                ChatMessage(role="system", content=MCQ_SYSTEM_PROMPT),
                ChatMessage(role="user", content=_format_mcq_user(str(row["question"]), options)),
            ],
            answer=canonical_answer_json({"choice": sol}),
            meta=ItemMeta(
                source="redsage_bench_frameworks",
                source_id=str(row.get("id") or f"idx_{idx}"),
                date=None,
                license="CC-BY-NC-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={"framework_source": str(row.get("source", ""))},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _parse_sigma_iso_date(raw: Any) -> str | None:
    if isinstance(raw, datetime.date):
        return raw.isoformat()
    match = _SIGMA_DATE_RE.match(str(raw or "").strip())
    if not match:
        return None
    iso = f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    try:
        datetime.date.fromisoformat(iso)
    except ValueError:
        return None
    return iso


def _build_sigmahq(
    sigma_dir: Path,
    attack: AttackCatalog,
    *,
    force: bool = False,
) -> tuple[list[Item], list[Item], str]:
    zip_path = sigma_dir / "sigma-master.zip"
    _download_file(SIGMAHQ_ZIP_URL, zip_path, force=force)

    parsed_rules: list[tuple[str, str, dict[str, Any], list[str], list[str]]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if "/rules/" not in member or not member.endswith((".yml", ".yaml")):
                continue
            try:
                doc = yaml.safe_load(zf.read(member).decode("utf-8"))
            except (UnicodeDecodeError, yaml.YAMLError):
                continue
            if not isinstance(doc, dict):
                continue
            if str(doc.get("status", "")).lower() in ("deprecated", "unsupported"):
                continue
            rule_date = _parse_sigma_iso_date(doc.get("date"))
            if rule_date is None:
                continue
            raw_tags = doc.get("tags") or []
            if not isinstance(raw_tags, list):
                continue

            techs: list[str] = []
            tactics: list[str] = []
            for tag in raw_tags:
                tag_str = str(tag).strip().lower()
                tech_m = _SIGMA_TECH_TAG_RE.match(tag_str)
                if tech_m:
                    tid = tech_m.group(1).upper()
                    if tid not in techs:
                        techs.append(tid)
                    continue
                if tag_str.startswith("attack."):
                    slug = tag_str[len("attack.") :].replace("_", "-")
                    ta_id = attack.tactic_shortname_to_id.get(slug)
                    if ta_id and ta_id not in tactics:
                        tactics.append(ta_id)

            if not techs and not tactics:
                continue

            safe_keys = (
                "title",
                "id",
                "status",
                "description",
                "author",
                "date",
                "modified",
                "logsource",
                "detection",
                "level",
                "fields",
            )
            sanitized = {k: doc[k] for k in safe_keys if k in doc}
            rel_path = member.split("/rules/", 1)[-1]
            parsed_rules.append((rule_date, rel_path, sanitized, techs, sorted(tactics)))

    cutoff = SIGMAHQ_CUTOFF
    recent = [r for r in parsed_rules if r[0] >= cutoff]
    if len(recent) < SIGMAHQ_MIN_RULES:
        raise SystemExit(
            f"Only {len(recent)} SigmaHQ rules dated on or after {cutoff}; "
            f"need at least {SIGMAHQ_MIN_RULES}. Refusing to fall back to an older cutoff."
        )

    leak_re = re.compile(r"(?:attack\.|\bT\d{4}(?:\.\d{3})?\b|\bTA\d{4}\b)", re.IGNORECASE)
    t10_items: list[Item] = []
    t11_items: list[Item] = []
    for idx, (rule_date, rel_path, sanitized, techs, tactics) in enumerate(recent):
        rule_yaml = yaml.safe_dump(sanitized, sort_keys=False, allow_unicode=True)
        if leak_re.search(rule_yaml):
            continue
        if techs:
            it10 = Item(
                id=f"sigmahq_t10_{idx:04d}",
                task="t10",
                split="test",
                prompt=[
                    ChatMessage(role="system", content=SIGMA_T10_SYSTEM_PROMPT),
                    ChatMessage(
                        role="user",
                        content=(
                            'Output JSON format: {"technique": "Txxxx.xxx"}\n\n'
                            f"Sigma rule:\n```yaml\n{rule_yaml}```"
                        ),
                    ),
                ],
                answer=canonical_answer_json({"technique": techs[0]}),
                meta=ItemMeta(
                    source="sigmahq",
                    source_id=rel_path,
                    date=rule_date,
                    license="DRL-1.1",
                    generator_version="0.1.0",
                    train_ok=False,
                    extra={"valid_techniques": techs, "cutoff": cutoff},
                ),
            )
            validate_item(it10)
            t10_items.append(it10)
        if tactics:
            it11 = Item(
                id=f"sigmahq_t11_{idx:04d}",
                task="t11",
                split="test",
                prompt=[
                    ChatMessage(role="system", content=SIGMA_T11_SYSTEM_PROMPT),
                    ChatMessage(
                        role="user",
                        content=(
                            'Output JSON format: {"tactics": ["TAxxxx"]}\n\n'
                            f"Sigma rule:\n```yaml\n{rule_yaml}```"
                        ),
                    ),
                ],
                answer=canonical_answer_json({"tactics": tactics}),
                meta=ItemMeta(
                    source="sigmahq",
                    source_id=rel_path,
                    date=rule_date,
                    license="DRL-1.1",
                    generator_version="0.1.0",
                    train_ok=False,
                    extra={"cutoff": cutoff},
                ),
            )
            validate_item(it11)
            t11_items.append(it11)
    return t10_items, t11_items, cutoff


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Step 7 core full CTI benchmarks.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--attack-path", type=Path, default=DEFAULT_ATTACK_PATH)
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

    raw_dir: Path = args.raw_dir
    out_dir: Path = args.out_dir
    today = datetime.date.today().isoformat()
    attack = AttackCatalog.from_stix_file(args.attack_path)

    cti_mcq_path = _download_file(CTIBENCH_MCQ_URL, raw_dir / "ctibench_mcq.tsv", force=args.force_download)
    cti_rcm_path = _download_file(CTIBENCH_RCM_URL, raw_dir / "ctibench_rcm.tsv", force=args.force_download)
    cti_vsp_path = _download_file(CTIBENCH_VSP_URL, raw_dir / "ctibench_vsp.tsv", force=args.force_download)

    ath_ckt_path = _download_file(ATHENA_CKT_URL, raw_dir / "athena-cti-ckt-3k.jsonl", force=args.force_download)
    ath_rcm_path = _download_file(ATHENA_RCM_URL, raw_dir / "athena-cti-rcm.jsonl", force=args.force_download)
    ath_vsp_path = _download_file(ATHENA_VSP_URL, raw_dir / "athena-cti-vsp.jsonl", force=args.force_download)
    ath_rms_path = _download_file(ATHENA_RMS_URL, raw_dir / "athena-cti-rms.jsonl", force=args.force_download)

    cm_path = _download_file(CYBERMETRIC_500_URL, raw_dir / "CyberMetric-500-v1.json", force=args.force_download)

    with cti_rcm_path.open("r", encoding="utf-8", newline="") as handle:
        cti_rcm_rows = list(csv.DictReader(handle, delimiter="\t"))
    with cti_vsp_path.open("r", encoding="utf-8", newline="") as handle:
        cti_vsp_rows = list(csv.DictReader(handle, delimiter="\t"))
    ath_rcm_rows = [json.loads(ln) for ln in ath_rcm_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ath_vsp_rows = [json.loads(ln) for ln in ath_vsp_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    cti_rcm_items, cti_rcm_skip = _build_rcm(
        cti_rcm_rows, task="ctibench_rcm", desc_key="Description", gt_key="GT", id_key=None
    )
    cti_vsp_items, cti_vsp_skip = _build_vsp(
        cti_vsp_rows, task="ctibench_vsp", desc_key="Description", gt_key="GT", id_key=None
    )
    ath_rcm_items, ath_rcm_skip = _build_rcm(
        ath_rcm_rows, task="athenabench_rcm", desc_key="description", gt_key="answer", id_key="cve_id"
    )
    ath_vsp_items, ath_vsp_skip = _build_vsp(
        ath_vsp_rows, task="athenabench_vsp", desc_key="description", gt_key="answer", id_key="cve_id"
    )

    sigma_dir = raw_dir / "sigmahq_test_only"
    t10_items, t11_items, sigma_cutoff = _build_sigmahq(sigma_dir, attack, force=args.force_download)

    built: dict[str, list[Item]] = {
        "ctibench_mcq": _build_ctibench_mcq(cti_mcq_path),
        "ctibench_rcm": cti_rcm_items,
        "ctibench_vsp": cti_vsp_items,
        "athenabench_ckt": _build_athena_ckt(ath_ckt_path),
        "athenabench_rcm": ath_rcm_items,
        "athenabench_vsp": ath_vsp_items,
        "athenabench_rms": _build_athena_rms(ath_rms_path),
        "cybermetric_500": _build_cybermetric(cm_path),
        "redsage_cti": _build_redsage_cti(),
        "sigmahq_t10_test": t10_items,
        "sigmahq_t11_test": t11_items,
    }
    print(
        f"Skipped counts: ctibench_rcm={cti_rcm_skip} ctibench_vsp={cti_vsp_skip} "
        f"athena_rcm={ath_rcm_skip} athena_vsp={ath_vsp_skip} sigma_cutoff={sigma_cutoff}"
    )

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
                "notes": (
                    f"test-only SigmaHQ cutoff={sigma_cutoff}"
                    if name.startswith("sigmahq_")
                    else "test-only external benchmark"
                ),
            }
        )
        print(f"{name}: {rows} items -> {out_path}")

    source_entries = [
        {
            "name": "ctibench_mcq_rcm_vsp",
            "url": "https://github.com/xashru/cti-bench",
            "version": "main",
            "fetched": today,
            "license": "CC-BY-NC-SA-4.0",
            "train_ok": False,
            "sha256": _sha256_file(cti_mcq_path),
            "local_path": str(raw_dir),
        },
        {
            "name": "athenabench_ckt_rcm_vsp_rms",
            "url": "https://github.com/Athena-Software-Group/athenabench",
            "version": "main",
            "fetched": today,
            "license": "CC-BY-NC-SA-4.0",
            "train_ok": False,
            "sha256": _sha256_file(ath_ckt_path),
            "local_path": str(raw_dir),
        },
        {
            "name": "cybermetric_500",
            "url": CYBERMETRIC_500_URL,
            "version": "v1",
            "fetched": today,
            "license": "Apache-2.0",
            "train_ok": False,
            "sha256": _sha256_file(cm_path),
            "local_path": str(cm_path),
        },
        {
            "name": "redsage_bench_frameworks",
            "url": "https://huggingface.co/datasets/RISys-Lab/Benchmarks_CyberSec_RedSageMCQ",
            "version": "main",
            "revision": REDSAGE_MCQ_REVISION,
            "fetched": today,
            "license": "CC-BY-NC-4.0",
            "train_ok": False,
            "sha256": dataset_entries[-3]["sha256"],
            "local_path": str(out_dir / "redsage_cti.jsonl"),
        },
        {
            "name": "sigmahq_rules",
            "url": SIGMAHQ_ZIP_URL,
            "version": "master",
            "fetched": today,
            "license": "DRL-1.1",
            "train_ok": False,
            "sha256": _sha256_file(sigma_dir / "sigma-master.zip"),
            "local_path": str(sigma_dir),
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
