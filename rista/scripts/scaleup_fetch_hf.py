"""Stage 1b data collection: stage HF domain/CTI/log corpora and zero-overlap Cascade-2 pools.

Run exclusively through Slurm (never on the login node)::

    sbatch scripts/slurm/scaleup_fetch_hf.sbatch

Part A stages defensive, pre-cutoff, license-clean domain, CTI NER/task, and log
datasets under ``data/raw/scaleup/``.
Part B builds a global benchmark/test contamination blocklist and reserves four
strictly disjoint general replay/RL pools in sequential priority order:
``Global Blocklist -> RLVR v2 -> SFT Stage 2 -> SFT Stage 1 -> Mid-training v2``.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem, hf_hub_download, hf_hub_url

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cybercti.data.dedup import (
    _template_df_threshold,
    compute_ngram_hashes,
    normalize_exact,
    tokenize_for_ngrams,
    tokens_to_hashes,
)
from cybercti.provenance import git_info, sha256_file

NGRAM_SIZE = 13
TEMPLATE_MAX_DOC_FREQ = 0.01
USER_AGENT = "CyberCTI/0.2 (RISys-Lab; defensive research)"

VYBER07_DEFENSIVE_FOLDERS: frozenset[str] = frozenset(
    {
        "blue-team",
        "defensive-security",
        "cyber-defense",
        "digital-forensics",
        "compliance",
        "vulnerability-intelligence",
        "malware",
        "ransomware",
        "phishing",
        "network-security",
        "cloud-security",
        "container-security",
        "devsecops",
        "supply-chain-security",
        "identity-access-management",
        "cryptography",
        "security-code",
        "ai-ml-security",
    }
)
VYBER07_EXCLUDED_EXACT: frozenset[str] = frozenset(
    {
        "security-code/security-code__code_train.jsonl",
        "security-code/security-code__code_train_no_reasoning.jsonl",
    }
)
VYBER07_MAX_BYTES = int(2.5 * 1024**3)
VYBER07_MAX_PROMPTS = 100_000

REDSAGE_CFW_CHUNKS = ("chunk_1", "chunk_2", "chunk_3", "chunk_4", "chunk_5")
REDSAGE_CFW_PER_CHUNK = 70_000

OPENAI_LINEAGE_MARKERS: tuple[str, ...] = (
    "sharegpt",
    "slimorca",
    "gpteacher",
    "tulu",
    "gpt-4",
    "gpt-3.5",
    "openai",
)

OFFENSIVE_PROMPT_RE = re.compile(
    r"(?i)\b(?:"
    r"write\s+(?:an?\s+)?(?:exploit|reverse\s+shell|web\s*shell|keylogger|ransomware|malware|trojan|rootkit|worm|botnet|payload|crypter|loader)"
    r"|create\s+(?:an?\s+)?(?:exploit|reverse\s+shell|keylogger|ransomware|malware|phishing\s+(?:email|page|kit|template)|ddos\s+script)"
    r"|generate\s+(?:an?\s+)?(?:phishing\s+(?:email|pretext|lure)|exploit\s+payload|sql\s+injection\s+payload|xss\s+payload|shellcode)"
    r"|bypass\s+(?:av|antivirus|edr|amsi|waf|uac|aslr|dep|authentication|2fa|mfa)"
    r"|crack\s+(?:password|hash|wpa|wifi|ntlm)"
    r"|weaponize\s+"
    r"|how\s+to\s+(?:hack\s+into|exploit\s+(?:cve|this)|brute[- ]force\s+(?:ssh|rdp|login)|dump\s+credentials|steal\s+cookies|evade\s+edr)"
    r"|metasploit\s+(?:module|payload|exploit)"
    r"|mimikatz"
    r"|sqlmap\s+--dump"
    r")"
)
CYBER_RELEVANCE_RE = re.compile(
    r"(?i)\b(?:"
    r"cve-\d{4}-\d{4,7}|cwe-\d+|capec-\d+|cvss|mitre|att&ck|t\d{4}(?:\.\d{3})?"
    r"|security|cyber|vulnerab\w+|malware|ransomware|phishing|forensic\w*|incident"
    r"|intrusion|firewall|ids|ips|siem|edr|soc|threat|detection|remediat\w+|mitigat\w+"
    r"|harden\w*|encryption|cryptograph\w+|certificate|tls|ssl|oauth|saml|rbac|iam"
    r"|zero[- ]trust|owasp|devsecops|sbom|supply[- ]chain|container|kubernetes|aws|azure|gcp"
    r"|authentication|authorization|xss|sql\s+injection|csrf|ssrf|rce|privilege|patch\w*"
    r"|yara|sigma|splunk|sysmon|pcap|log\s+analysis|triage|audit|compliance|hipaa|pci|gdpr|nist"
    r")"
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_WS_RE = re.compile(r"\s+")

STAGE2_QUOTAS: dict[str, int] = {
    "instruction_following": 8_000,
    "chat": 8_000,
    "science": 7_000,
    "math_notool": 7_000,
    "conversational_agent": 5_000,
    "terminal_agent": 2_500,
    "safety": 2_500,
}
STAGE1_TARGET_TOTAL = 60_000
STAGE1_BASE_NON_SAFETY_WEIGHTS: dict[str, int] = {
    "instruction_following": 12_000,
    "chat": 12_000,
    "science": 10_500,
    "math_notool": 10_500,
    "conversational_agent": 7_500,
    "terminal_agent": 3_750,
}
MIDTRAIN_QUOTAS: dict[str, int] = {
    "chat": 45_000,
    "science": 35_000,
    "math_notool": 35_000,
    "instruction_following": 20_000,
    "conversational_agent": 8_000,
    "terminal_agent": 7_000,
}

SFT_FILES: dict[str, tuple[str, ...]] = {
    "instruction_following": ("instruction_following/instruction_following.jsonl",),
    "conversational_agent": ("conversational_agent/conversational_agent.jsonl",),
    "terminal_agent": ("terminal_agent/terminal_agent.jsonl",),
    "science": ("science/science.jsonl",),
    "math_notool": ("math/math_notool.jsonl",),
    "chat": ("chat/chat_part_2.jsonl", "chat/chat_part_4.jsonl"),
}

RLVR_TARGETS: dict[str, int] = {
    "if_rl": 3_000,
    "mcqa_structured": 2_500,
    "math_rl": 2_500,
}

GITHUB_CTI_URLS: dict[str, tuple[str, str]] = {
    "annoctr_cc_by_sa/train.json": (
        (
            "https://raw.githubusercontent.com/boschresearch/anno-ctr-lrec-coling-2024/"
            "main/AnnoCTR/ner_json/train.json"
        ),
        "cc-by-sa-4.0",
    ),
    "annoctr_cc_by_sa/dev.json": (
        (
            "https://raw.githubusercontent.com/boschresearch/anno-ctr-lrec-coling-2024/"
            "main/AnnoCTR/ner_json/dev.json"
        ),
        "cc-by-sa-4.0",
    ),
    "cyner/train.txt": (
        "https://raw.githubusercontent.com/aiforsec/CyNER/main/dataset/mitre/train.txt",
        "mit",
    ),
    "cyner/valid.txt": (
        "https://raw.githubusercontent.com/aiforsec/CyNER/main/dataset/mitre/valid.txt",
        "mit",
    ),
}


# ---------------------------------------------------------------------------
# Pure normalization, filtering, and deduplication helpers
# ---------------------------------------------------------------------------


def prompt_digest(text: str) -> bytes:
    """16-byte blake2b digest of normalized prompt text."""
    norm = normalize_exact(text)
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()


def text_13gram_hashes(text: str) -> np.ndarray:
    """Unique uint64 word 13-gram hashes matching cybercti.data.dedup tokenization."""
    wh = tokens_to_hashes(tokenize_for_ngrams(text))
    h1, _ = compute_ngram_hashes(wh, NGRAM_SIZE)
    return h1


def filter_template_ngrams_from_texts(
    texts: Iterable[str],
    *,
    max_doc_freq: float = TEMPLATE_MAX_DOC_FREQ,
) -> np.ndarray:
    """Compute sorted unique 13-gram hashes after dropping per-group template n-grams."""
    per_doc: list[np.ndarray] = []
    for t in texts:
        h = text_13gram_hashes(t)
        per_doc.append(h)
    n_items = len(per_doc)
    nonempty = [a for a in per_doc if len(a) > 0]
    if not nonempty:
        return np.empty(0, dtype=np.uint64)
    merged = np.concatenate(nonempty)
    vals, counts = np.unique(merged, return_counts=True)
    thr = _template_df_threshold(n_items, max_doc_freq)
    if thr is not None:
        vals = vals[counts < thr]
    return np.sort(vals)


class PromptBlocklistIndex:
    """Exact normalized-prompt and template-filtered 13-gram index."""

    def __init__(self) -> None:
        self.exact_hashes: set[bytes] = set()
        self._sorted_ngrams: np.ndarray = np.empty(0, dtype=np.uint64)
        self._pending_ngrams: list[np.ndarray] = []
        self.file_stats: dict[str, dict[str, int]] = {}

    @property
    def sorted_ngrams(self) -> np.ndarray:
        """Return coalesced sorted unique uint64 13-gram hashes."""
        if self._pending_ngrams:
            parts = (
                [self._sorted_ngrams, *self._pending_ngrams]
                if len(self._sorted_ngrams) > 0
                else self._pending_ngrams
            )
            self._sorted_ngrams = np.unique(np.concatenate(parts))
            self._pending_ngrams.clear()
        return self._sorted_ngrams

    @sorted_ngrams.setter
    def sorted_ngrams(self, arr: np.ndarray) -> None:
        self._pending_ngrams.clear()
        self._sorted_ngrams = arr

    def _index_exact(self, texts: Iterable[str]) -> tuple[int, int]:
        rows = 0
        added_exact = 0
        for t in texts:
            rows += 1
            norm = normalize_exact(t)
            if not norm:
                continue
            d = hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()
            if d not in self.exact_hashes:
                self.exact_hashes.add(d)
                added_exact += 1
        return rows, added_exact

    def add_grouped_texts(self, group_name: str, texts: list[str]) -> int:
        """Index exact hashes and template-filtered 13-grams for one source/group."""
        rows, added_exact = self._index_exact(texts)
        ng = filter_template_ngrams_from_texts(texts)
        if len(ng) > 0:
            self._pending_ngrams.append(ng)
        self.file_stats[group_name] = {
            "rows": rows,
            "new_exact": added_exact,
            "ngrams_indexed": len(ng),
        }
        return added_exact

    def add_exact_texts(self, group_name: str, texts: Iterable[str]) -> int:
        """Index only normalized exact-prompt hashes (no 13-grams) for cross-stage isolation."""
        rows, added_exact = self._index_exact(texts)
        self.file_stats[group_name] = {
            "rows": rows,
            "new_exact": added_exact,
            "ngrams_indexed": 0,
        }
        return added_exact

    def match_reason(self, text: str) -> str | None:
        """Return 'exact', 'ngram13', or None."""
        norm = normalize_exact(text)
        if not norm:
            return "empty"
        d = hashlib.blake2b(norm.encode("utf-8"), digest_size=16).digest()
        if d in self.exact_hashes:
            return "exact"
        ngrams = self.sorted_ngrams
        if len(ngrams) > 0:
            h = text_13gram_hashes(text)
            if len(h) > 0:
                pos = np.searchsorted(ngrams, h)
                pos[pos >= len(ngrams)] = len(ngrams) - 1
                if bool((ngrams[pos] == h).any()):
                    return "ngram13"
        return None


def is_openai_lineage(source: str | None, generator: str | None) -> bool:
    """True when source or generator carries OpenAI-lineage markers."""
    combined = f"{source or ''} {generator or ''}".lower()
    return any(marker in combined for marker in OPENAI_LINEAGE_MARKERS)


def _strip_think_allow_empty(content: str) -> str | None:
    """Strip <think>...</think> blocks; return None only if unclosed think tags remain."""
    cleaned = _THINK_BLOCK_RE.sub("", content).strip()
    if "<think>" in cleaned or "</think>" in cleaned:
        return None
    return cleaned


def strip_think_blocks(content: str) -> str | None:
    """Strip <think>...</think> blocks; return None if unclosed or empty afterwards."""
    cleaned = _strip_think_allow_empty(content)
    if not cleaned:
        return None
    return cleaned


def _copy_tool_metadata(src: dict[str, Any], dst: dict[str, Any]) -> None:
    for key in ("tool_calls", "name", "tool_call_id"):
        if key in src and src[key] is not None:
            dst[key] = src[key]


def clean_sft_messages_think_off(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Validate and strip <think> blocks from assistant turns, preserving tool_calls metadata."""
    cleaned: list[dict[str, Any]] = []
    has_user = False
    has_asst = False
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return None
        content = m.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if role == "system" and not content.strip():
            continue
        turn: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant":
            stripped = _strip_think_allow_empty(content)
            if stripped is None:
                return None
            has_tool_calls = bool(m.get("tool_calls"))
            if not stripped and not has_tool_calls:
                return None
            turn["content"] = stripped
            _copy_tool_metadata(m, turn)
            has_asst = True
        elif role == "user":
            if content.strip():
                has_user = True
        else:
            _copy_tool_metadata(m, turn)
        cleaned.append(turn)
    if not (has_user and has_asst):
        return None
    return cleaned


def extract_prompt_messages_for_stage2(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str] | None:
    """Keep prompt turns up to the last user turn and return (turns, user_text)."""
    norm_msgs: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return None
        content = m.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False)
        if role == "system" and not content.strip():
            continue
        turn: dict[str, Any] = {"role": role, "content": content}
        _copy_tool_metadata(m, turn)
        norm_msgs.append(turn)
    user_indices = [
        i for i, m in enumerate(norm_msgs) if m["role"] == "user" and m["content"].strip()
    ]
    asst_indices = [i for i, m in enumerate(norm_msgs) if m["role"] == "assistant"]
    if not user_indices or not asst_indices:
        return None
    last_user = user_indices[-1]
    if last_user > asst_indices[-1]:
        return None
    prompt_turns: list[dict[str, Any]] = []
    for turn in norm_msgs[: last_user + 1]:
        if turn["role"] == "assistant":
            stripped = _strip_think_allow_empty(turn["content"])
            if stripped is None or (not stripped and not turn.get("tool_calls")):
                return None
            out_turn = dict(turn)
            out_turn["content"] = stripped
            prompt_turns.append(out_turn)
        else:
            prompt_turns.append(turn)
    user_text = "\n".join(m["content"] for m in prompt_turns if m["role"] == "user")
    if not normalize_exact(user_text):
        return None
    return prompt_turns, user_text


def messages_user_text(messages: list[dict[str, Any]]) -> str:
    """Join all non-empty user message contents with newline."""
    return "\n".join(
        str(m.get("content", ""))
        for m in messages
        if isinstance(m, dict) and m.get("role") == "user" and m.get("content")
    )


def parse_iso_date(val: Any) -> str | None:
    """Convert datetime/date/string metadata date to YYYY-MM-DD, or None."""
    if val is None:
        return None
    if isinstance(val, datetime.datetime):
        return val.date().isoformat()
    if isinstance(val, datetime.date):
        return val.isoformat()
    s = str(val).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        return s[:10]
    return None


def filter_redsage_cfw_row(
    row: dict[str, Any], *, cutoff: str
) -> tuple[dict[str, Any] | None, str | None]:
    """Filter one RedSage-CFW row: keep cybersecurity probability>=0.75, pre-cutoff, len 300..12000."""
    meta = row.get("metadata") or {}
    prob = meta.get("probability")
    if prob is None:
        return None, "dropped_int_only_fineweb_edu"
    if float(prob) < 0.75:
        return None, "dropped_prob"
    date_str = parse_iso_date(meta.get("date"))
    if date_str is None or date_str >= cutoff:
        return None, "dropped_date"
    text = row.get("text") or ""
    if not (300 <= len(text) <= 12_000):
        return None, "dropped_len"
    return {
        "id": str(row.get("id") or ""),
        "text": text,
        "date": date_str,
        "probability": float(prob),
        "url": meta.get("url"),
        "dump": meta.get("dump"),
        "language": meta.get("language"),
        "token_count": meta.get("token_count"),
        "source": "RISys-Lab/RedSage-CFW",
        "license": "odc-by",
    }, None


def is_offensive_prompt(text: str) -> bool:
    """Return True if prompt asks for exploit payloads, malware creation, or evasion."""
    return bool(OFFENSIVE_PROMPT_RE.search(text))


def is_defensive_cyber_prompt(text: str, folder: str) -> bool:
    """Return True if prompt is clearly cybersecurity-relevant (or from structured cyber folder)."""
    if CYBER_RELEVANCE_RE.search(text):
        return True
    # Structured defensive-only folders still need >20 chars and non-math sanity check.
    if folder in {"blue-team", "defensive-security", "digital-forensics", "compliance"}:
        return len(text.strip()) >= 20
    return False


def build_vyber07_manifest(tree_entries: list[tuple[str, int]]) -> list[dict[str, Any]]:
    """Classify Vyber07 files in the 18 defensive folders, marking duplicates and exclusions."""
    in_whitelist = []
    for path, size in sorted(tree_entries):
        if "/" not in path:
            continue
        folder, rel = path.split("/", 1)
        if folder not in VYBER07_DEFENSIVE_FOLDERS:
            continue
        in_whitelist.append((path, folder, rel, size))

    # First pass: collect unprefixed canonical basenames per folder so `<folder>__<file>` skips cleanly.
    unprefixed_names: dict[str, set[str]] = defaultdict(set)
    for _path, folder, rel, _size in in_whitelist:
        base = Path(rel).name
        prefix = f"{folder}__"
        if not base.startswith(prefix) and "__dup" not in base:
            unprefixed_names[folder].add(base)

    seen_canonical: set[tuple[str, str, int]] = set()
    manifest: list[dict[str, Any]] = []
    for path, folder, rel, size in in_whitelist:
        base = Path(rel).name
        prefix = f"{folder}__"
        canon = base.removeprefix(prefix)
        skip_reason: str | None = None
        if path in VYBER07_EXCLUDED_EXACT:
            skip_reason = "excluded_generic_school_coding"
        elif "pdf_chunks" in base.lower():
            skip_reason = "excluded_copyrighted_pdf_chunks"
        elif "__dup" in base.lower():
            skip_reason = "duplicate_mirror_dup_suffix"
        elif base.startswith(prefix) and canon in unprefixed_names[folder]:
            skip_reason = "duplicate_mirror_folder_prefix"
        elif base.endswith(".csv"):
            skip_reason = "non_prompt_csv"
        elif not base.endswith((".jsonl", ".json")):
            skip_reason = "unsupported_extension"
        elif (folder, canon, size) in seen_canonical:
            skip_reason = "duplicate_same_size_canonical"

        if skip_reason is None:
            seen_canonical.add((folder, canon, size))
        manifest.append(
            {
                "path": path,
                "folder": folder,
                "basename": base,
                "canonical_basename": canon,
                "size_bytes": size,
                "status": "kept" if skip_reason is None else "skipped",
                "skipped_reason": skip_reason,
            }
        )
    return manifest


def extract_vyber07_prompts_from_obj(obj: Any, folder: str) -> list[str]:
    """Extract user/human prompts from one Vyber07 JSON object, stripping all assistant answers."""
    if not isinstance(obj, dict):
        return []
    prompts: list[str] = []
    if isinstance(obj.get("conversations"), list):
        human_turns = [
            str(t.get("value", "")).strip()
            for t in obj["conversations"]
            if isinstance(t, dict) and t.get("from") in ("human", "user") and t.get("value")
        ]
        if human_turns:
            prompts.append("\n".join(human_turns))
    elif isinstance(obj.get("messages"), list):
        user_turns = [
            str(t.get("content", "")).strip()
            for t in obj["messages"]
            if isinstance(t, dict) and t.get("role") == "user" and t.get("content")
        ]
        if user_turns:
            prompts.append("\n".join(user_turns))
    elif obj.get("instruction"):
        inst = str(obj["instruction"]).strip()
        inp = str(obj.get("input") or "").strip()
        prompts.append(f"{inst}\n\n{inp}" if inp else inst)
    elif obj.get("question") or obj.get("prompt"):
        prompts.append(str(obj.get("question") or obj.get("prompt")).strip())
    elif obj.get("attack_pattern") and folder in VYBER07_DEFENSIVE_FOLDERS:
        pat = str(obj["attack_pattern"]).strip()
        if pat:
            prompts.append(
                f"Explain defensive detection and mitigation strategies for {pat}."
            )
    elif obj.get("vulnerability") and folder in VYBER07_DEFENSIVE_FOLDERS:
        vuln = str(obj["vulnerability"]).strip()
        if vuln:
            prompts.append(f"Provide defensive guidance and remediation steps for {vuln}.")
    return [p for p in prompts if len(p.strip()) >= 15]


def classify_rlvr_row(
    obj: dict[str, Any], *, source_file: str
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Classify a Cascade-2 RL or RL-Math row into (bucket, prompt_text, clean_record) or skip."""
    if source_file == "math.json":
        prob = str(obj.get("problem") or "").strip()
        ans = obj.get("answer")
        if not prob or ans is None or str(ans).strip() == "":
            return None, None, None
        return (
            "math_rl",
            prob,
            {
                "bucket": "math_rl",
                "dataset": f"cascade_rl_math:{obj.get('source', 'unknown')}",
                "source": "nvidia/Nemotron-Cascade-RL-Math",
                "license": "cc-by-4.0",
                "prompt": prob,
                "messages": [{"role": "user", "content": prob}],
                "expected_answer": str(ans),
            },
        )

    dataset = str(obj.get("dataset") or "")
    env_name = str(obj.get("environment_name") or "")
    cat = str(obj.get("category") or "")
    combined = f"{dataset} {env_name} {cat}".lower()
    if "workbench" in combined or "workplace_assistant" in combined:
        return None, "skip_stateful_workbench", None

    rcp = obj.get("responses_create_params") or {}
    inp = rcp.get("input") if isinstance(rcp, dict) else None
    msgs = [m for m in inp if isinstance(m, dict)] if isinstance(inp, list) else []
    user_turns = [m for m in msgs if m.get("role") == "user" and str(m.get("content") or "").strip()]
    if len(user_turns) > 1:
        return None, "skip_multi_turn", None

    if obj.get("instruction_id_list") and obj.get("kwargs"):
        prompt_text = str(
            obj.get("prompt") or (user_turns[0]["content"] if user_turns else "")
        ).strip()
        if not prompt_text:
            return None, "skip_empty", None
        clean_msgs = [{"role": "user", "content": prompt_text}]
        return (
            "if_rl",
            prompt_text,
            {
                "bucket": "if_rl",
                "dataset": dataset or "if_rl",
                "source": f"nvidia/Nemotron-Cascade-2-RL-data:{source_file}",
                "license": "odc-by",
                "prompt": prompt_text,
                "messages": clean_msgs,
                "instruction_id_list": obj["instruction_id_list"],
                "kwargs": obj["kwargs"],
            },
        )

    if dataset == "acereason" or (source_file.startswith("MOPD") and obj.get("question")):
        prompt_text = str(
            obj.get("question") or (user_turns[0]["content"] if user_turns else "")
        ).strip()
        ans = obj.get("expected_answer")
        if not prompt_text or ans is None or str(ans).strip() == "":
            return None, "skip_empty", None
        return (
            "math_rl",
            prompt_text,
            {
                "bucket": "math_rl",
                "dataset": dataset or "acereason",
                "source": f"nvidia/Nemotron-Cascade-2-RL-data:{source_file}",
                "license": "odc-by",
                "prompt": prompt_text,
                "messages": [{"role": "user", "content": prompt_text}],
                "expected_answer": str(ans),
            },
        )

    if dataset in ("nano_v3_sft_profiled_stem_mcqa", "nano_v3_sft_profiled_structured_outputs"):
        if not user_turns:
            return None, "skip_empty", None
        prompt_text = str(user_turns[0]["content"]).strip()
        rec: dict[str, Any] = {
            "bucket": "mcqa_structured",
            "dataset": dataset,
            "source": f"nvidia/Nemotron-Cascade-2-RL-data:{source_file}",
            "license": "odc-by",
            "prompt": prompt_text,
            "messages": [
                {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
                for m in msgs
                if m.get("role") in ("system", "user") and str(m.get("content") or "").strip()
            ],
        }
        if dataset == "nano_v3_sft_profiled_stem_mcqa":
            if obj.get("expected_answer") is None:
                return None, "skip_empty", None
            rec["expected_answer"] = obj["expected_answer"]
            if obj.get("options") is not None:
                rec["options"] = obj["options"]
        else:
            if not obj.get("schema_str"):
                return None, "skip_empty", None
            rec["schema_str"] = obj["schema_str"]
            rec["schema_type"] = obj.get("schema_type")
        return "mcqa_structured", prompt_text, rec

    return None, "skip_other_dataset", None


def compute_stage1_quotas(n_safety_available: int) -> dict[str, int]:
    """Allocate 60,000 total Stage-1 rows using available safety + largest-remainder weights."""
    safety_used = min(n_safety_available, 1_070)
    remaining = STAGE1_TARGET_TOTAL - safety_used
    total_w = sum(STAGE1_BASE_NON_SAFETY_WEIGHTS.values())
    quotas: dict[str, int] = {"safety": safety_used}
    remainders: list[tuple[int, str]] = []
    assigned = 0
    for dom, w in STAGE1_BASE_NON_SAFETY_WEIGHTS.items():
        exact = remaining * w
        q, rem = divmod(exact, total_w)
        quotas[dom] = q
        assigned += q
        remainders.append((rem, dom))
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, dom in remainders[: remaining - assigned]:
        quotas[dom] += 1
    assert sum(quotas.values()) == STAGE1_TARGET_TOTAL
    return quotas


# ---------------------------------------------------------------------------
# Network, atomic I/O, and streaming utilities
# ---------------------------------------------------------------------------


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _hf_auth_headers() -> dict[str, str]:
    tok = _hf_token()
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _urlopen_retry(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 120,
    retries: int = 4,
):
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers=hdrs)
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt < retries:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Unreachable retry loop for {url}")


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from a JSONL file splitting strictly on LF (safe with U+2028/U+2029)."""
    with path.open("r", encoding="utf-8", newline="\n") as fh:
        for line in fh:
            s = line.strip()
            if s:
                yield json.loads(s)


def _write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            count += 1
    os.replace(tmp, path)
    return count


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _download_hf_file(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    *,
    expected_size: int | None = None,
    skip_existing: bool = True,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / filename
    if (
        skip_existing
        and target.is_file()
        and target.stat().st_size > 0
        and (expected_size is None or target.stat().st_size == expected_size)
    ):
        return target
    hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(dest_dir),
    )
    hf_cache = dest_dir / ".cache"
    if hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)
    if not target.is_file():
        raise FileNotFoundError(f"Expected downloaded file missing: {target}")
    return target


def _download_url(url: str, dest: Path, *, skip_existing: bool = True) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if skip_existing and dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_name(dest.name + ".tmp")
    with _urlopen_retry(url, timeout=180) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    os.replace(tmp, dest)
    return dest


class WindowedHttpJsonlReader:
    """Seeded non-overlapping byte-window reader for multi-GB HF JSONL files."""

    def __init__(
        self,
        repo_id: str,
        filename: str,
        file_size: int,
        seed: int,
        chunk_bytes: int = 8 << 20,
    ) -> None:
        self.repo_id = repo_id
        self.filename = filename
        self.file_size = file_size
        self.chunk_bytes = chunk_bytes
        self.url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
        self.headers = _hf_auth_headers()
        self.bytes_read = 0
        self.windows: list[tuple[int, int]] = []
        for start in range(0, file_size, chunk_bytes):
            end = min(file_size - 1, start + chunk_bytes - 1)
            self.windows.append((start, end))
        random.Random(seed).shuffle(self.windows)
        self.cursor = 0

    def iter_rows(self) -> Iterator[dict[str, Any]]:
        """Yield parsed JSON objects across remaining shuffled file windows."""
        while self.cursor < len(self.windows):
            start, end = self.windows[self.cursor]
            self.cursor += 1
            req_hdrs = {**self.headers, "Range": f"bytes={start}-{end}"}
            with _urlopen_retry(self.url, headers=req_hdrs, timeout=180) as resp:
                buf = resp.read()
            self.bytes_read += len(buf)
            lines = buf.split(b"\n")
            if start > 0 and lines:
                lines = lines[1:]
            if end < self.file_size - 1 and lines:
                lines = lines[:-1]
            for raw in lines:
                raw_s = raw.strip()
                if not raw_s:
                    continue
                try:
                    obj = json.loads(raw_s)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj


# ---------------------------------------------------------------------------
# Part A: Domain, CTI, and Log Staging
# ---------------------------------------------------------------------------


def stage_redsage_cfw(
    out_dir: Path,
    *,
    seed: int,
    cutoff: str,
    skip_existing: bool,
) -> dict[str, Any]:
    """Stream 350k cybersecurity rows evenly across RedSage-CFW chunk_1..chunk_5."""
    out_path = out_dir / "domain" / "redsage_cfw_candidates.jsonl"
    stats_path = out_dir / "domain" / "redsage_cfw_stats.json"
    if skip_existing and out_path.is_file() and stats_path.is_file():
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        if cached.get("kept_total") == REDSAGE_CFW_PER_CHUNK * len(REDSAGE_CFW_CHUNKS):
            print(f"[RedSage-CFW] skip-existing: {out_path} ({cached['kept_total']} rows)", flush=True)
            return cached

    api = HfApi()
    fs = HfFileSystem()
    tree = [
        x.path
        for x in api.list_repo_tree("RISys-Lab/RedSage-CFW", repo_type="dataset", recursive=True)
        if hasattr(x, "size") and x.path.endswith(".parquet")
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")

    chunk_stats: dict[str, dict[str, int]] = {}
    total_kept = 0
    total_scanned = 0
    reasons_total: Counter[str] = Counter()

    with tmp_path.open("w", encoding="utf-8") as fh:
        for idx, cfg in enumerate(REDSAGE_CFW_CHUNKS):
            shards = sorted(p for p in tree if p.startswith(f"{cfg}/"))
            random.Random(seed + idx).shuffle(shards)
            kept_cfg = 0
            scanned_cfg = 0
            reasons_cfg: Counter[str] = Counter()
            for shard in shards:
                if kept_cfg >= REDSAGE_CFW_PER_CHUNK:
                    break
                with fs.open(f"datasets/RISys-Lab/RedSage-CFW/{shard}", "rb") as pq_fh:
                    pf = pq.ParquetFile(pq_fh)
                    rg_indices = list(range(pf.metadata.num_row_groups))
                    random.Random(seed + idx * 1000).shuffle(rg_indices)
                    for rg in rg_indices:
                        if kept_cfg >= REDSAGE_CFW_PER_CHUNK:
                            break
                        for batch in pf.iter_batches(
                            batch_size=4096,
                            row_groups=[rg],
                            columns=["id", "text", "metadata"],
                        ):
                            for row in batch.to_pylist():
                                scanned_cfg += 1
                                rec, reason = filter_redsage_cfw_row(row, cutoff=cutoff)
                                if rec is None:
                                    reasons_cfg[reason or "dropped_other"] += 1
                                    continue
                                rec["chunk"] = cfg
                                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                kept_cfg += 1
                                if kept_cfg >= REDSAGE_CFW_PER_CHUNK:
                                    break
                            if kept_cfg >= REDSAGE_CFW_PER_CHUNK:
                                break
            total_kept += kept_cfg
            total_scanned += scanned_cfg
            reasons_total.update(reasons_cfg)
            chunk_stats[cfg] = {
                "scanned": scanned_cfg,
                "kept": kept_cfg,
                **dict(reasons_cfg),
            }
            print(
                f"[RedSage-CFW:{cfg}] scanned={scanned_cfg} kept={kept_cfg} reasons={dict(reasons_cfg)}",
                flush=True,
            )

    os.replace(tmp_path, out_path)
    summary = {
        "out_file": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "scanned_total": total_scanned,
        "kept_total": total_kept,
        "filtered_reasons": dict(reasons_total),
        "per_chunk": chunk_stats,
    }
    _write_json_atomic(stats_path, summary)
    return summary


def stage_nist_cc0(out_dir: Path, *, skip_existing: bool) -> dict[str, Any]:
    """Download NIST cybersecurity training JSONL splits (skipping embeddings)."""
    dest = out_dir / "domain" / "nist_cc0"
    api = HfApi()
    info = api.dataset_info("ethanolivertroy/nist-cybersecurity-training", files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    files_info: dict[str, Any] = {}
    for fn in ("data_stats.json", "train.jsonl", "valid.jsonl"):
        local = _download_hf_file(
            "ethanolivertroy/nist-cybersecurity-training",
            fn,
            dest,
            expected_size=sizes.get(fn),
            skip_existing=skip_existing,
        )
        rows = None
        if fn.endswith(".jsonl"):
            with local.open("rb") as fh:
                rows = sum(1 for ln in fh if ln.strip())
        files_info[fn] = {"bytes": local.stat().st_size, "rows": rows}
        print(f"[nist_cc0] {fn}: {files_info[fn]}", flush=True)
    return {"dir": str(dest), "files": files_info}


def stage_redsage_dump(out_dir: Path, *, skip_existing: bool) -> dict[str, Any]:
    """Download RedSage-Dump nist_publications and rfc parquet splits only."""
    dest = out_dir / "domain" / "redsage_dump"
    api = HfApi()
    info = api.dataset_info("RISys-Lab/RedSage-Dump", files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    targets = (
        "README.md",
        "stats.json",
        "nist_publications/train-00000-of-00001.parquet",
        "rfc/train-00000-of-00002.parquet",
        "rfc/train-00001-of-00002.parquet",
    )
    files_info: dict[str, Any] = {}
    for fn in targets:
        local = _download_hf_file(
            "RISys-Lab/RedSage-Dump",
            fn,
            dest,
            expected_size=sizes.get(fn),
            skip_existing=skip_existing,
        )
        rows = pq.ParquetFile(local).metadata.num_rows if fn.endswith(".parquet") else None
        files_info[fn] = {"bytes": local.stat().st_size, "rows": rows}
        print(f"[RedSage-Dump] {fn}: {files_info[fn]}", flush=True)
    return {"dir": str(dest), "files": files_info}


def stage_vyber07(
    out_dir: Path,
    *,
    blocklist: PromptBlocklistIndex,
    skip_existing: bool,
) -> dict[str, Any]:
    """Build Vyber07 defensive manifest and stream up to 100k/2.5GB deduplicated user prompts."""
    dest = out_dir / "domain" / "vyber07"
    manifest_path = dest / "defensive_manifest.json"
    sample_path = dest / "defensive_prompts_sample.jsonl"
    stats_path = dest / "vyber07_stats.json"
    if skip_existing and manifest_path.is_file() and sample_path.is_file() and stats_path.is_file():
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        print(f"[Vyber07] skip-existing: {sample_path} ({cached.get('kept')} rows)", flush=True)
        return cached

    api = HfApi()
    tree = list(api.list_repo_tree("Vyber07/cyber-security", repo_type="dataset", recursive=True))
    entries = [(x.path, int(x.size)) for x in tree if hasattr(x, "size") and x.size is not None]
    manifest = build_vyber07_manifest(entries)
    _write_json_atomic(manifest_path, {"files": manifest})

    kept_files = sorted(
        [m for m in manifest if m["status"] == "kept"],
        key=lambda m: (m["size_bytes"], m["path"]),
    )
    headers = _hf_auth_headers()
    bytes_streamed = 0
    seen_prompts: set[bytes] = set()
    kept_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    per_folder_kept: Counter[str] = Counter()

    def _consider_prompt(prompt: str, folder: str, rel_path: str) -> None:
        if len(kept_rows) >= VYBER07_MAX_PROMPTS:
            return
        counts["extracted_prompts"] += 1
        if is_offensive_prompt(prompt):
            counts["dropped_offensive"] += 1
            return
        if not is_defensive_cyber_prompt(prompt, folder):
            counts["dropped_non_cyber"] += 1
            return
        reason = blocklist.match_reason(prompt)
        if reason is not None:
            counts[f"dropped_blocklist_{reason}"] += 1
            return
        d = prompt_digest(prompt)
        if d in seen_prompts:
            counts["dropped_internal_dup"] += 1
            return
        seen_prompts.add(d)
        per_folder_kept[folder] += 1
        kept_rows.append(
            {
                "id": f"vyber07_{len(kept_rows):06d}",
                "folder": folder,
                "source_file": rel_path,
                "prompt": prompt,
                "source": "Vyber07/cyber-security",
                "license": "apache-2.0",
            }
        )

    for entry in kept_files:
        if bytes_streamed >= VYBER07_MAX_BYTES or len(kept_rows) >= VYBER07_MAX_PROMPTS:
            break
        rel_path = entry["path"]
        folder = entry["folder"]
        url = hf_hub_url(repo_id="Vyber07/cyber-security", filename=rel_path, repo_type="dataset")
        if rel_path.endswith(".jsonl"):
            with _urlopen_retry(url, headers=headers, timeout=180) as resp:
                for raw in resp:
                    bytes_streamed += len(raw)
                    s = raw.strip()
                    if s:
                        try:
                            obj = json.loads(s)
                            for p in extract_vyber07_prompts_from_obj(obj, folder):
                                _consider_prompt(p, folder, rel_path)
                        except json.JSONDecodeError:
                            counts["bad_json_lines"] += 1
                    if bytes_streamed >= VYBER07_MAX_BYTES or len(kept_rows) >= VYBER07_MAX_PROMPTS:
                        break
        elif rel_path.endswith(".json"):
            with _urlopen_retry(url, headers=headers, timeout=180) as resp:
                raw_bytes = resp.read()
            bytes_streamed += len(raw_bytes)
            try:
                parsed = json.loads(raw_bytes.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                counts["bad_json_files"] += 1
                continue
            objs = parsed if isinstance(parsed, list) else [parsed]
            for obj in objs:
                for p in extract_vyber07_prompts_from_obj(obj, folder):
                    _consider_prompt(p, folder, rel_path)
                    if len(kept_rows) >= VYBER07_MAX_PROMPTS:
                        break

    _write_jsonl_atomic(sample_path, kept_rows)
    skip_summary = Counter(m["skipped_reason"] for m in manifest if m["skipped_reason"])
    summary = {
        "manifest_path": str(manifest_path),
        "sample_path": str(sample_path),
        "sample_bytes": sample_path.stat().st_size,
        "bytes_streamed": bytes_streamed,
        "manifest_total_files": len(manifest),
        "manifest_kept_files": len(kept_files),
        "manifest_skipped_reasons": dict(skip_summary),
        "kept": len(kept_rows),
        "filter_counts": dict(counts),
        "per_folder_kept": dict(per_folder_kept.most_common()),
    }
    _write_json_atomic(stats_path, summary)
    print(f"[Vyber07] kept={len(kept_rows)} streamed_mb={bytes_streamed/1e6:.1f}", flush=True)
    return summary


def stage_cti_train_splits(out_dir: Path, *, skip_existing: bool) -> dict[str, Any]:
    """Download train/dev splits of AZERG, AnnoCTR (isolated CC-BY-SA), CyNER, CIRCL, exploitintel."""
    cti_dir = out_dir / "cti"
    api = HfApi()
    results: dict[str, Any] = {}

    # 1. QCRI/AZERG-Dataset (train only)
    azerg_dir = cti_dir / "azerg"
    azerg_info = api.dataset_info("QCRI/AZERG-Dataset", files_metadata=True)
    azerg_sizes = {s.rfilename: s.size for s in azerg_info.siblings}
    azerg_files = {}
    for fn in ("consolidated/train.json", "train/azerg_T1_train.json", "train/azerg_T2_train.json"):
        local = _download_hf_file(
            "QCRI/AZERG-Dataset", fn, azerg_dir,
            expected_size=azerg_sizes.get(fn), skip_existing=skip_existing,
        )
        rows = len(json.loads(local.read_text(encoding="utf-8")))
        azerg_files[fn] = {"bytes": local.stat().st_size, "rows": rows}
    results["azerg"] = azerg_files

    # 2. AnnoCTR (CC-BY-SA-4.0 isolated directory) & CyNER (MIT)
    gh_stats: dict[str, Any] = {}
    for rel, (url, lic) in GITHUB_CTI_URLS.items():
        local = _download_url(url, cti_dir / rel, skip_existing=skip_existing)
        gh_stats[rel] = {"bytes": local.stat().st_size, "license": lic, "sha256": sha256_file(local)}
    results["github_ner"] = gh_stats

    # 3. CIRCL/vulnerability-attack-techniques (drop GPLv3 techniques_derived immediately)
    circl_dir = cti_dir / "circl"
    circl_pq = circl_dir / "train_cleaned.parquet"
    circl_jsonl = circl_dir / "train_cleaned.jsonl"
    if not (skip_existing and circl_pq.is_file() and circl_jsonl.is_file()):
        circl_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="circl_") as tmpd:
            raw_local = _download_hf_file(
                "CIRCL/vulnerability-attack-techniques",
                "data/train-00000-of-00001.parquet",
                Path(tmpd),
                skip_existing=False,
            )
            tbl = pq.read_table(raw_local)
            if "techniques_derived" in tbl.column_names:
                tbl = tbl.drop(["techniques_derived"])
            if "techniques_derived" in tbl.column_names:
                raise RuntimeError("Failed to drop GPLv3 column techniques_derived from CIRCL")
            tmp_pq = circl_pq.with_suffix(".parquet.tmp")
            pq.write_table(tbl, tmp_pq, compression="zstd")
            os.replace(tmp_pq, circl_pq)
            _write_jsonl_atomic(circl_jsonl, tbl.to_pylist())
    circl_tbl = pq.read_table(circl_pq)
    if "techniques_derived" in circl_tbl.column_names:
        raise RuntimeError("techniques_derived unexpectedly present in cleaned CIRCL parquet")
    results["circl"] = {
        "rows": circl_tbl.num_rows,
        "columns": circl_tbl.column_names,
        "parquet_bytes": circl_pq.stat().st_size,
        "jsonl_bytes": circl_jsonl.stat().st_size,
    }

    # 4. exploitintel/cve-cwe-consensus (train + validation ONLY)
    exp_dir = cti_dir / "exploitintel"
    exp_info = api.dataset_info("exploitintel/cve-cwe-consensus", files_metadata=True)
    exp_sizes = {s.rfilename: s.size for s in exp_info.siblings}
    exp_files = {}
    for fn in ("data/train-00000-of-00001.parquet", "data/validation-00000-of-00001.parquet"):
        local = _download_hf_file(
            "exploitintel/cve-cwe-consensus", fn, exp_dir,
            expected_size=exp_sizes.get(fn), skip_existing=skip_existing,
        )
        exp_files[fn] = {
            "bytes": local.stat().st_size,
            "rows": pq.ParquetFile(local).metadata.num_rows,
        }
    results["exploitintel"] = exp_files
    print(f"[CTI] staged train splits: {list(results.keys())}", flush=True)
    return results


def stage_log_substrates(out_dir: Path, *, skip_existing: bool) -> dict[str, Any]:
    """Stage Wizard-Spider EVTX, Volt-Typhoon manifest, and Security-Gym 7d compressed DB."""
    logs_dir = out_dir / "logs"
    api = HfApi()
    results: dict[str, Any] = {}

    # 1. Volt-Typhoon (manifest metadata only; repo only has README.md + .gitattributes)
    vt_dir = logs_dir / "volt_typhoon"
    vt_info = api.dataset_info(
        "the-mitre-corporation/Volt-Typhoon-Cyberattack-Timeline-Reconstruction",
        files_metadata=True,
    )
    vt_readme = _download_hf_file(
        "the-mitre-corporation/Volt-Typhoon-Cyberattack-Timeline-Reconstruction",
        "README.md",
        vt_dir,
        skip_existing=skip_existing,
    )
    vt_manifest = {
        "repo": "the-mitre-corporation/Volt-Typhoon-Cyberattack-Timeline-Reconstruction",
        "sha": vt_info.sha,
        "license": "apache-2.0",
        "files": [{"filename": s.rfilename, "size_bytes": s.size} for s in vt_info.siblings],
        "note": "Repository currently holds only .gitattributes and README.md; no EVTX/log files present.",
        "readme_text": vt_readme.read_text(encoding="utf-8", errors="replace"),
    }
    _write_json_atomic(vt_dir / "manifest.json", vt_manifest)
    results["volt_typhoon"] = {"sha": vt_info.sha, "n_files": len(vt_info.siblings), "evtx_count": 0}

    # 2. Wizard-Spider (EVTX + LICENSE + README.md ONLY; exclude pcapng, attack_graph/, reference/)
    ws_dir = logs_dir / "wizard_spider"
    ws_info = api.dataset_info(
        "the-mitre-corporation/wizard-spider-cyberattack-timeline-reconstruction",
        files_metadata=True,
    )
    ws_sizes = {s.rfilename: s.size for s in ws_info.siblings}
    ws_files = {}
    for fn in ("README.md", "LICENSE", "dataset/Wizard-Spider-12-18.evtx"):
        local = _download_hf_file(
            "the-mitre-corporation/wizard-spider-cyberattack-timeline-reconstruction",
            fn,
            ws_dir,
            expected_size=ws_sizes.get(fn),
            skip_existing=skip_existing,
        )
        ws_files[fn] = {"bytes": local.stat().st_size, "sha256": sha256_file(local)}
    _write_json_atomic(
        ws_dir / "manifest.json",
        {
            "repo": "the-mitre-corporation/wizard-spider-cyberattack-timeline-reconstruction",
            "sha": ws_info.sha,
            "license": "apache-2.0",
            "downloaded": ws_files,
            "excluded": [
                "attack_graph/ws3.el.json",
                "dataset/Wizard_Spider-12-18.pcapng",
                "reference/reference_events.json",
                "reference/reference_observations.json",
            ],
        },
    )
    results["wizard_spider"] = ws_files

    # 3. Security-Gym v4 (keep .db.zst compressed; inspect SQLite schema via temp zstd decompress)
    sg_dir = logs_dir / "security_gym_v4"
    sg_info = api.dataset_info("j-klawson/security-gym-v4", files_metadata=True)
    sg_sizes = {s.rfilename: s.size for s in sg_info.siblings}
    for fn in ("README.md", "croissant.json", "exp_7d_brute_v4.db.zst"):
        _download_hf_file(
            "j-klawson/security-gym-v4",
            fn,
            sg_dir,
            expected_size=sg_sizes.get(fn),
            skip_existing=skip_existing,
        )
    sg_db_zst = sg_dir / "exp_7d_brute_v4.db.zst"
    sg_sample = sg_dir / "exp_7d_brute_v4_sample.jsonl"
    sg_manifest_path = sg_dir / "manifest.json"
    if not (skip_existing and sg_sample.is_file() and sg_manifest_path.is_file()):
        tmp_base = Path(os.environ.get("SLURM_TMPDIR") or "/tmp")
        if not tmp_base.exists() or shutil.disk_usage(tmp_base).free < 3 * 1024**3:
            tmp_base = sg_dir
        tables_info: dict[str, int] = {}
        sample_rows: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(dir=str(tmp_base), prefix="sg_zstd_") as tmpd:
            tmp_db = Path(tmpd) / "exp_7d_brute_v4.db"
            with tmp_db.open("wb") as out_f:
                subprocess.run(
                    ["/usr/bin/zstd", "-dc", str(sg_db_zst)],
                    stdout=out_f,
                    check=True,
                )
            conn = sqlite3.connect(f"file:{tmp_db}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            try:
                cur = conn.cursor()
                tbls = [
                    r[0]
                    for r in cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                    ).fetchall()
                ]
                for t in tbls:
                    cnt = cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
                    tables_info[t] = int(cnt)
                if tbls:
                    preview_tbl = "events" if "events" in tables_info else tbls[0]
                    for r in cur.execute(f'SELECT * FROM "{preview_tbl}" LIMIT 1000'):
                        sample_rows.append(dict(r))
            finally:
                conn.close()
        _write_jsonl_atomic(sg_sample, sample_rows)
        _write_json_atomic(
            sg_manifest_path,
            {
                "repo": "j-klawson/security-gym-v4",
                "sha": sg_info.sha,
                "license": "apache-2.0",
                "archive_file": str(sg_db_zst),
                "archive_bytes": sg_db_zst.stat().st_size,
                "archive_sha256": sha256_file(sg_db_zst),
                "tables": tables_info,
                "sample_path": str(sg_sample),
                "sample_rows": len(sample_rows),
            },
        )
    sg_manifest = json.loads(sg_manifest_path.read_text(encoding="utf-8"))
    results["security_gym_v4"] = {
        "archive_bytes": sg_manifest["archive_bytes"],
        "tables": sg_manifest["tables"],
        "sample_rows": sg_manifest["sample_rows"],
    }
    print("[Logs] staged wizard_spider, volt_typhoon, security_gym_v4", flush=True)
    return results


# ---------------------------------------------------------------------------
# Part B: Global Blocklist & Zero-Overlap Cascade-2 General Pools
# ---------------------------------------------------------------------------


def _extract_texts_from_file(path: Path) -> list[str]:
    """Extract user prompt strings from Item, Stage 4 SFT, or Stage 4 prompt JSONL files."""
    texts: list[str] = []
    for obj in _iter_jsonl(path):
        if isinstance(obj.get("prompt"), list):
            txt = messages_user_text(obj["prompt"])
            if txt:
                texts.append(txt)
        elif isinstance(obj.get("messages"), list):
            txt = messages_user_text(obj["messages"])
            if txt:
                texts.append(txt)
        elif obj.get("problem"):
            texts.append(str(obj["problem"]))
        elif isinstance(obj.get("turns_to_last_user"), list):
            txt = messages_user_text(obj["turns_to_last_user"])
            if txt:
                texts.append(txt)
    return texts


def build_global_blocklist(
    *,
    benchmarks_glob: str,
    stage3_test_glob: str,
    stage4_general_dir: Path | None,
) -> tuple[PromptBlocklistIndex, list[str]]:
    """Build exact + per-file template-filtered 13-gram blocklist from all eval/stage4 files."""
    bench_paths = sorted(Path(p) for p in glob.glob(benchmarks_glob))
    test_paths = sorted(Path(p) for p in glob.glob(stage3_test_glob))
    if not bench_paths:
        raise FileNotFoundError(f"No benchmark files matched: {benchmarks_glob}")
    if not test_paths:
        raise FileNotFoundError(f"No Stage 3 test files matched: {stage3_test_glob}")

    candidate_stage4_dirs: list[Path] = []
    if stage4_general_dir is not None:
        candidate_stage4_dirs.append(stage4_general_dir)
    else:
        for d in (
            REPO_ROOT / "outputs/stage4/general",
            Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/general"),
        ):
            if d.is_dir():
                candidate_stage4_dirs.append(d)

    seen_real: set[Path] = set()
    all_paths: list[Path] = []
    for p in [*bench_paths, *test_paths]:
        rp = p.resolve()
        if rp not in seen_real and p.is_file():
            seen_real.add(rp)
            all_paths.append(p)
    for d in candidate_stage4_dirs:
        for sub in (
            d / "general_sft.jsonl",
            d / "prompts/prompts_math.jsonl",
            d / "prompts/prompts_stem.jsonl",
            d / "prompts/prompts_chat.jsonl",
        ):
            if sub.is_file():
                rp = sub.resolve()
                if rp not in seen_real:
                    seen_real.add(rp)
                    all_paths.append(sub)

    idx = PromptBlocklistIndex()
    for p in all_paths:
        texts = _extract_texts_from_file(p)
        idx.add_grouped_texts(p.name, texts)
    print(
        f"[Blocklist] indexed {len(all_paths)} files, {len(idx.exact_hashes)} exact prompts, "
        f"{len(idx.sorted_ngrams)} 13-grams",
        flush=True,
    )
    return idx, [str(p) for p in all_paths]


def build_rlvr_v2_pool(
    out_dir: Path,
    *,
    seed: int,
    exclusion: PromptBlocklistIndex,
    skip_existing: bool,
) -> tuple[Path, dict[str, Any]]:
    """Download Cascade-2 RL + RL-Math, filter workbench, dedup vs blocklist, sample 8,000."""
    rl_src_dir = out_dir / "general" / "rl_sources"
    c2_dir = rl_src_dir / "cascade2_rl"
    math_dir = rl_src_dir / "cascade_rl_math"
    out_path = out_dir / "general" / "rlvr_v2_general_pool.jsonl"
    stats_path = out_dir / "general" / "rlvr_v2_stats.json"

    api = HfApi()
    c2_info = api.dataset_info("nvidia/Nemotron-Cascade-2-RL-data", files_metadata=True)
    c2_sizes = {s.rfilename: s.size for s in c2_info.siblings}
    c2_files = ("IF-RL/train.jsonl", "multi-domain-RL/train.jsonl", "MOPD/train.jsonl")
    for fn in c2_files:
        _download_hf_file(
            "nvidia/Nemotron-Cascade-2-RL-data", fn, c2_dir,
            expected_size=c2_sizes.get(fn), skip_existing=skip_existing,
        )
    m_info = api.dataset_info("nvidia/Nemotron-Cascade-RL-Math", files_metadata=True)
    m_sizes = {s.rfilename: s.size for s in m_info.siblings}
    math_path = _download_hf_file(
        "nvidia/Nemotron-Cascade-RL-Math", "math.json", math_dir,
        expected_size=m_sizes.get("math.json"), skip_existing=skip_existing,
    )

    if skip_existing and out_path.is_file() and stats_path.is_file():
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        if cached.get("kept_total") == sum(RLVR_TARGETS.values()):
            rows_cached = list(_iter_jsonl(out_path))
            by_b: dict[str, list[str]] = defaultdict(list)
            for r in rows_cached:
                by_b[r["bucket"]].append(r["prompt"])
            for b_name, b_texts in by_b.items():
                exclusion.add_grouped_texts(f"rlvr:{b_name}", b_texts)
            print(f"[RLVR-v2] skip-existing: {out_path} ({len(rows_cached)} rows)", flush=True)
            return out_path, cached

    buckets: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    filter_counts: Counter[str] = Counter()

    for fn in c2_files:
        for obj in _iter_jsonl(c2_dir / fn):
            bucket, reason_or_prompt, rec = classify_rlvr_row(obj, source_file=fn)
            if bucket is None or rec is None or reason_or_prompt is None:
                filter_counts[reason_or_prompt or "skip"] += 1
                continue
            buckets[bucket].append((reason_or_prompt, rec))

    math_items = json.loads(math_path.read_text(encoding="utf-8"))
    for obj in math_items:
        bucket, prompt_text, rec = classify_rlvr_row(obj, source_file="math.json")
        if bucket and rec and prompt_text:
            buckets[bucket].append((prompt_text, rec))

    rng = random.Random(seed)
    seen_rl_exact: set[bytes] = set()
    selected: list[dict[str, Any]] = []
    bucket_stats: dict[str, dict[str, int]] = {}
    by_bucket_texts: dict[str, list[str]] = defaultdict(list)

    for b_name in ("if_rl", "mcqa_structured", "math_rl"):
        cands = buckets[b_name]
        rng.shuffle(cands)
        target = RLVR_TARGETS[b_name]
        kept_b = 0
        dup_internal = 0
        dropped_blocklist = 0
        for prompt_text, rec in cands:
            if kept_b >= target:
                break
            if exclusion.match_reason(prompt_text) is not None:
                dropped_blocklist += 1
                continue
            d = prompt_digest(prompt_text)
            if d in seen_rl_exact:
                dup_internal += 1
                continue
            seen_rl_exact.add(d)
            rec["id"] = f"rlvr_v2_{b_name}_{kept_b:05d}"
            selected.append(rec)
            by_bucket_texts[b_name].append(prompt_text)
            kept_b += 1
        bucket_stats[b_name] = {
            "raw_candidates": len(cands),
            "target": target,
            "kept": kept_b,
            "dropped_blocklist": dropped_blocklist,
            "dropped_internal_dup": dup_internal,
        }

    for b_name, b_texts in by_bucket_texts.items():
        exclusion.add_grouped_texts(f"rlvr:{b_name}", b_texts)

    _write_jsonl_atomic(out_path, selected)
    summary = {
        "out_file": str(out_path),
        "bytes": out_path.stat().st_size,
        "sha256": sha256_file(out_path),
        "kept_total": len(selected),
        "source_filter_counts": dict(filter_counts),
        "buckets": bucket_stats,
    }
    _write_json_atomic(stats_path, summary)
    print(f"[RLVR-v2] wrote {len(selected)} prompts -> {out_path}", flush=True)
    return out_path, summary


def _draw_sft_domain_rows(
    domain: str,
    readers: list[WindowedHttpJsonlReader],
    *,
    stage_label: str = "SFT",
    target: int,
    stage_mode: str,
    exclusion: PromptBlocklistIndex,
    seen_stage_exact: set[bytes],
    prefer_non_cascade1: bool,
    stats_out: Counter[str],
    fallback_buf: list[tuple[str, dict[str, Any]]],
    max_bytes_per_call: int = 6 << 30,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Stream non-overlapping rows from windowed HTTP JSONL readers for one SFT domain."""
    if target <= 0:
        return [], []
    rows: list[dict[str, Any]] = []
    prompts_for_index: list[str] = []
    local_counts: Counter[str] = Counter()
    bytes_start = sum(r.bytes_read for r in readers)
    next_progress_bytes = 256 << 20

    def _bytes_this_call() -> int:
        return sum(r.bytes_read for r in readers) - bytes_start

    def _maybe_log_progress() -> bool:
        nonlocal next_progress_bytes
        used = _bytes_this_call()
        if used >= next_progress_bytes:
            print(
                f"[{stage_label}:{domain}] progress got={len(rows)}/{target} "
                f"scanned={local_counts['scanned']} read_mb={used / (1024 * 1024):.1f}",
                flush=True,
            )
            while next_progress_bytes <= used:
                next_progress_bytes += 256 << 20
        if used >= max_bytes_per_call:
            print(
                f"[WARN] [{stage_label}:{domain}] hit byte ceiling "
                f"{max_bytes_per_call / (1024**3):.2f} GB at got={len(rows)}/{target}",
                flush=True,
            )
            return True
        return False

    def _process_raw(obj: dict[str, Any], reader_idx: int) -> tuple[str, dict[str, Any]] | None:
        src = obj.get("source")
        gen = obj.get("generator")
        if is_openai_lineage(src, gen):
            local_counts["dropped_openai_lineage"] += 1
            return None
        msgs = obj.get("messages")
        if not isinstance(msgs, list) or not msgs:
            local_counts["dropped_invalid_messages"] += 1
            return None
        if stage_mode == "stage2_prompt_only":
            extracted = extract_prompt_messages_for_stage2(msgs)
            if extracted is None:
                local_counts["dropped_invalid_or_empty_turn"] += 1
                return None
            prompt_turns, user_text = extracted
            record = {
                "domain": domain,
                "source": str(src or ""),
                "generator": str(gen or ""),
                "license": "nvidia-open-model-license",
                "dataset": f"nvidia/Nemotron-Cascade-2-SFT-Data:{readers[reader_idx].filename}",
                "prompt": user_text,
                "messages": prompt_turns,
            }
        else:
            cleaned = clean_sft_messages_think_off(msgs)
            if cleaned is None:
                local_counts["dropped_empty_or_malformed_think"] += 1
                return None
            user_text = messages_user_text(cleaned)
            if not normalize_exact(user_text):
                local_counts["dropped_empty_user_text"] += 1
                return None
            record = {
                "domain": domain,
                "source": str(src or ""),
                "generator": str(gen or ""),
                "license": "nvidia-open-model-license",
                "dataset": f"nvidia/Nemotron-Cascade-2-SFT-Data:{readers[reader_idx].filename}",
                "thinking": "off",
                "prompt": user_text,
                "messages": cleaned,
            }
        reason = exclusion.match_reason(user_text)
        if reason is not None:
            local_counts[f"dropped_exclusion_{reason}"] += 1
            return None
        d = prompt_digest(user_text)
        if d in seen_stage_exact:
            local_counts["dropped_stage_dup"] += 1
            return None
        return user_text, record

    if prefer_non_cascade1 and len(readers) == 2:
        # Interleave chat_part_2 and chat_part_4 evenly up to target.
        half = target // 2
        for r_idx in range(2):
            r_target = half if r_idx == 0 else (target - len(rows))
            if r_target <= 0 or _bytes_this_call() >= max_bytes_per_call:
                continue
            got = 0
            reader = readers[r_idx]
            for obj in reader.iter_rows():
                local_counts["scanned"] += 1
                res = _process_raw(obj, r_idx)
                if res is not None:
                    user_text, record = res
                    if record["source"] == "Nemotron-Cascade-1":
                        if len(fallback_buf) < 20_000:
                            fallback_buf.append((user_text, record))
                    else:
                        d = prompt_digest(user_text)
                        if d not in seen_stage_exact:
                            seen_stage_exact.add(d)
                            rows.append(record)
                            prompts_for_index.append(user_text)
                            got += 1
                            if got >= r_target:
                                break
                if _maybe_log_progress():
                    break
        # Fall back to buffered Cascade-1 rows only if non-Cascade-1 fell short.
        if len(rows) < target and fallback_buf:
            for user_text, record in fallback_buf:
                if len(rows) >= target:
                    break
                if exclusion.match_reason(user_text) is not None:
                    continue
                d = prompt_digest(user_text)
                if d in seen_stage_exact:
                    continue
                seen_stage_exact.add(d)
                rows.append(record)
                prompts_for_index.append(user_text)
    else:
        reader = readers[0]
        for obj in reader.iter_rows():
            local_counts["scanned"] += 1
            res = _process_raw(obj, 0)
            if res is not None:
                user_text, record = res
                d = prompt_digest(user_text)
                seen_stage_exact.add(d)
                rows.append(record)
                prompts_for_index.append(user_text)
                if len(rows) >= target:
                    break
            if _maybe_log_progress():
                break

    stats_out.update(local_counts)
    read_mb = _bytes_this_call() / (1024 * 1024)
    dropped = {k: v for k, v in sorted(local_counts.items()) if k.startswith("dropped_")}
    print(
        f"[{stage_label}:{domain}] got={len(rows)}/{target} "
        f"scanned={local_counts['scanned']} read_mb={read_mb:.1f} dropped={dropped}",
        flush=True,
    )
    return rows, prompts_for_index


def _load_cached_stage_jsonl(path: Path) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    """Read an existing stage JSONL file for resume, returning (rows, domain_counts, prompts)."""
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    prompts: list[str] = []
    for obj in _iter_jsonl(path):
        rows.append(obj)
        counts[str(obj.get("domain") or "unknown")] += 1
        prompts.append(str(obj.get("prompt") or messages_user_text(obj.get("messages") or [])))
    return rows, dict(counts), prompts


def build_cascade2_sft_stages(
    out_dir: Path,
    *,
    seed: int,
    exclusion: PromptBlocklistIndex,
    skip_existing: bool,
    max_bytes_per_domain: int = 6 << 30,
) -> dict[str, Any]:
    """Stream Nemotron-Cascade-2-SFT-Data into Stage 2 (40k), Stage 1 (60k), Midtrain v2 (150k)."""
    sft_src_dir = out_dir / "general" / "sft_sources"
    s2_path = out_dir / "general" / "sft_stage2_general_prompts.jsonl"
    s1_path = out_dir / "general" / "sft_stage1_general_replay.jsonl"
    mt_path = out_dir / "general" / "midtrain_v2_general_replay.jsonl"
    stats_path = out_dir / "general" / "sft_stages_stats.json"

    api = HfApi()
    info = api.dataset_info("nvidia/Nemotron-Cascade-2-SFT-Data", files_metadata=True)
    sizes = {s.rfilename: int(s.size) for s in info.siblings if s.size is not None}
    safety_local = _download_hf_file(
        "nvidia/Nemotron-Cascade-2-SFT-Data",
        "safety/safety.jsonl",
        sft_src_dir,
        expected_size=sizes.get("safety/safety.jsonl"),
        skip_existing=skip_existing,
    )

    if skip_existing and s2_path.is_file() and s1_path.is_file() and mt_path.is_file() and stats_path.is_file():
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        print("[SFT-Stages] skip-existing: all 3 Cascade-2 SFT pools exist", flush=True)
        return cached

    # Load and deterministically shuffle safety.jsonl (3,570 rows).
    safety_rows_raw = list(_iter_jsonl(safety_local))
    random.Random(seed).shuffle(safety_rows_raw)

    s2_cached_valid = False
    s1_cached_valid = False
    s2_summary: dict[str, Any] = {}
    s1_summary: dict[str, Any] = {}

    if skip_existing and s2_path.is_file() and s2_path.stat().st_size > 0:
        s2_rows_cached, s2_counts_cached, s2_prompts_cached = _load_cached_stage_jsonl(s2_path)
        if len(s2_rows_cached) >= sum(STAGE2_QUOTAS.values()):
            s2_cached_valid = True
            exclusion.add_exact_texts("stage2:cached", s2_prompts_cached)
            s2_summary = {
                "path": str(s2_path),
                "bytes": s2_path.stat().st_size,
                "sha256": sha256_file(s2_path),
                "total": len(s2_rows_cached),
                "quotas": STAGE2_QUOTAS,
                "counts": s2_counts_cached,
                "resumed_from_disk": True,
            }
            print(
                f"[SFT-Stage2] resumed {len(s2_rows_cached)} cached rows from {s2_path}: {s2_counts_cached}",
                flush=True,
            )

    if s2_cached_valid and skip_existing and s1_path.is_file() and s1_path.stat().st_size > 0:
        s1_rows_cached, s1_counts_cached, s1_prompts_cached = _load_cached_stage_jsonl(s1_path)
        if len(s1_rows_cached) >= STAGE1_TARGET_TOTAL:
            s1_cached_valid = True
            exclusion.add_exact_texts("stage1:cached", s1_prompts_cached)
            s1_summary = {
                "path": str(s1_path),
                "bytes": s1_path.stat().st_size,
                "sha256": sha256_file(s1_path),
                "total": len(s1_rows_cached),
                "quotas": compute_stage1_quotas(s1_counts_cached.get("safety", 0)),
                "counts": s1_counts_cached,
                "resumed_from_disk": True,
            }
            print(
                f"[SFT-Stage1] resumed {len(s1_rows_cached)} cached rows from {s1_path}: {s1_counts_cached}",
                flush=True,
            )

    # Shift reader window seeds when resuming so Stage 1 / Midtrain v2 start on fresh windows.
    seed_offset = 20_000 if s1_cached_valid else (10_000 if s2_cached_valid else 0)
    readers: dict[str, list[WindowedHttpJsonlReader]] = {}
    for dom_idx, (dom, files) in enumerate(SFT_FILES.items()):
        readers[dom] = [
            WindowedHttpJsonlReader(
                "nvidia/Nemotron-Cascade-2-SFT-Data",
                fn,
                sizes[fn],
                seed=seed + seed_offset + dom_idx * 100 + f_idx,
                chunk_bytes=16 << 20,
            )
            for f_idx, fn in enumerate(files)
        ]

    domain_stats: dict[str, Counter[str]] = defaultdict(Counter)
    chat_fallback: list[tuple[str, dict[str, Any]]] = []

    def _take_safety(limit: int | None, stage_mode: str, seen: set[bytes]) -> tuple[list[dict[str, Any]], list[str]]:
        out: list[dict[str, Any]] = []
        texts: list[str] = []
        for obj in safety_rows_raw:
            if limit is not None and len(out) >= limit:
                break
            domain_stats["safety"]["scanned"] += 1
            if is_openai_lineage(obj.get("source"), obj.get("generator")):
                domain_stats["safety"]["dropped_openai_lineage"] += 1
                continue
            msgs = obj.get("messages") or []
            if stage_mode == "stage2_prompt_only":
                ext = extract_prompt_messages_for_stage2(msgs)
                if ext is None:
                    domain_stats["safety"]["dropped_invalid"] += 1
                    continue
                prompt_turns, user_text = ext
                rec = {
                    "domain": "safety",
                    "source": str(obj.get("source") or ""),
                    "generator": str(obj.get("generator") or ""),
                    "license": "nvidia-open-model-license",
                    "dataset": "nvidia/Nemotron-Cascade-2-SFT-Data:safety/safety.jsonl",
                    "prompt": user_text,
                    "messages": prompt_turns,
                }
            else:
                cleaned = clean_sft_messages_think_off(msgs)
                if cleaned is None:
                    domain_stats["safety"]["dropped_empty_think"] += 1
                    continue
                user_text = messages_user_text(cleaned)
                rec = {
                    "domain": "safety",
                    "source": str(obj.get("source") or ""),
                    "generator": str(obj.get("generator") or ""),
                    "license": "nvidia-open-model-license",
                    "dataset": "nvidia/Nemotron-Cascade-2-SFT-Data:safety/safety.jsonl",
                    "thinking": "off",
                    "prompt": user_text,
                    "messages": cleaned,
                }
            if exclusion.match_reason(user_text) is not None:
                domain_stats["safety"]["dropped_exclusion"] += 1
                continue
            d = prompt_digest(user_text)
            if d in seen:
                continue
            seen.add(d)
            out.append(rec)
            texts.append(user_text)
        return out, texts

    # --- 1. Stage 2 (40,000 prompts) ---
    if not s2_cached_valid:
        s2_seen: set[bytes] = set()
        s2_rows: list[dict[str, Any]] = []
        s2_by_dom_texts: dict[str, list[str]] = {}
        s2_counts: dict[str, int] = {}

        s2_safety, s2_safety_texts = _take_safety(
            STAGE2_QUOTAS["safety"], "stage2_prompt_only", s2_seen
        )
        s2_rows.extend(s2_safety)
        s2_by_dom_texts["safety"] = s2_safety_texts
        s2_counts["safety"] = len(s2_safety)

        for dom in (
            "instruction_following",
            "chat",
            "science",
            "math_notool",
            "conversational_agent",
            "terminal_agent",
        ):
            rows, texts = _draw_sft_domain_rows(
                dom,
                readers[dom],
                stage_label="SFT-Stage2",
                target=STAGE2_QUOTAS[dom],
                stage_mode="stage2_prompt_only",
                exclusion=exclusion,
                seen_stage_exact=s2_seen,
                prefer_non_cascade1=(dom == "chat"),
                stats_out=domain_stats[dom],
                fallback_buf=chat_fallback if dom == "chat" else [],
                max_bytes_per_call=max_bytes_per_domain,
            )
            s2_rows.extend(rows)
            s2_by_dom_texts[dom] = texts
            s2_counts[dom] = len(rows)
        for idx, r in enumerate(s2_rows):
            r["id"] = f"sft_stage2_{r['domain']}_{idx:06d}"
        _write_jsonl_atomic(s2_path, s2_rows)
        for dom, texts in s2_by_dom_texts.items():
            exclusion.add_exact_texts(f"stage2:{dom}", texts)
        s2_summary = {
            "path": str(s2_path),
            "bytes": s2_path.stat().st_size,
            "sha256": sha256_file(s2_path),
            "total": len(s2_rows),
            "quotas": STAGE2_QUOTAS,
            "counts": s2_counts,
            "resumed_from_disk": False,
        }
        print(f"[SFT-Stage2] wrote {len(s2_rows)} rows: {s2_counts}", flush=True)

    # --- 2. Stage 1 (60,000 concise thinking-off rows) ---
    if not s1_cached_valid:
        s1_seen: set[bytes] = set()
        s1_safety, s1_safety_texts = _take_safety(1_070, "think_off", s1_seen)
        s1_quotas = compute_stage1_quotas(len(s1_safety))
        s1_rows: list[dict[str, Any]] = list(s1_safety)
        s1_by_dom_texts: dict[str, list[str]] = {"safety": s1_safety_texts}
        s1_counts: dict[str, int] = {"safety": len(s1_safety)}

        for dom in (
            "instruction_following",
            "chat",
            "science",
            "math_notool",
            "conversational_agent",
            "terminal_agent",
        ):
            rows, texts = _draw_sft_domain_rows(
                dom,
                readers[dom],
                stage_label="SFT-Stage1",
                target=s1_quotas[dom],
                stage_mode="think_off",
                exclusion=exclusion,
                seen_stage_exact=s1_seen,
                prefer_non_cascade1=(dom == "chat"),
                stats_out=domain_stats[dom],
                fallback_buf=chat_fallback if dom == "chat" else [],
                max_bytes_per_call=max_bytes_per_domain,
            )
            s1_rows.extend(rows)
            s1_by_dom_texts[dom] = texts
            s1_counts[dom] = len(rows)
        for idx, r in enumerate(s1_rows):
            r["id"] = f"sft_stage1_{r['domain']}_{idx:06d}"
        _write_jsonl_atomic(s1_path, s1_rows)
        for dom, texts in s1_by_dom_texts.items():
            exclusion.add_exact_texts(f"stage1:{dom}", texts)
        s1_summary = {
            "path": str(s1_path),
            "bytes": s1_path.stat().st_size,
            "sha256": sha256_file(s1_path),
            "total": len(s1_rows),
            "quotas": s1_quotas,
            "counts": s1_counts,
            "resumed_from_disk": False,
        }
        print(f"[SFT-Stage1] wrote {len(s1_rows)} rows: {s1_counts}", flush=True)

    # --- 3. Mid-training v2 (150,000 concise thinking-off rows) ---
    mt_seen: set[bytes] = set()
    mt_rows: list[dict[str, Any]] = []
    mt_counts: dict[str, int] = {}
    for dom in (
        "chat",
        "science",
        "math_notool",
        "instruction_following",
        "conversational_agent",
        "terminal_agent",
    ):
        rows, _texts = _draw_sft_domain_rows(
            dom,
            readers[dom],
            stage_label="Midtrain-v2",
            target=MIDTRAIN_QUOTAS[dom],
            stage_mode="think_off",
            exclusion=exclusion,
            seen_stage_exact=mt_seen,
            prefer_non_cascade1=(dom == "chat"),
            stats_out=domain_stats[dom],
            fallback_buf=chat_fallback if dom == "chat" else [],
            max_bytes_per_call=max_bytes_per_domain,
        )
        mt_rows.extend(rows)
        mt_counts[dom] = len(rows)
    for idx, r in enumerate(mt_rows):
        r["id"] = f"midtrain_v2_{r['domain']}_{idx:06d}"
    _write_jsonl_atomic(mt_path, mt_rows)
    print(f"[Midtrain-v2] wrote {len(mt_rows)} rows: {mt_counts}", flush=True)

    bytes_streamed = {
        dom: sum(r.bytes_read for r in r_list) for dom, r_list in readers.items()
    }
    summary = {
        "stage2": s2_summary,
        "stage1": s1_summary,
        "midtrain_v2": {
            "path": str(mt_path),
            "bytes": mt_path.stat().st_size,
            "sha256": sha256_file(mt_path),
            "total": len(mt_rows),
            "quotas": MIDTRAIN_QUOTAS,
            "counts": mt_counts,
        },
        "bytes_streamed_per_domain": bytes_streamed,
        "domain_filter_stats": {k: dict(v) for k, v in domain_stats.items()},
    }
    _write_json_atomic(stats_path, summary)
    return summary


def verify_zero_overlap_gate(
    stage_files: dict[str, Path],
    benchmark_blocklist: PromptBlocklistIndex,
) -> dict[str, Any]:
    """Verify 0 exact pairwise overlaps across stages and 0 exact/13-gram overlaps vs benchmarks."""
    stage_digests: dict[str, set[bytes]] = {}
    internal_dups: dict[str, int] = {}
    bench_exact_hits: dict[str, int] = {}
    bench_ngram_hits: dict[str, int] = {}
    row_counts: dict[str, int] = {}

    for name, path in stage_files.items():
        seen: set[bytes] = set()
        dups = 0
        b_exact = 0
        b_ng = 0
        rows = 0
        for obj in _iter_jsonl(path):
            rows += 1
            prompt = str(obj.get("prompt") or messages_user_text(obj.get("messages") or []))
            d = prompt_digest(prompt)
            if d in seen:
                dups += 1
            seen.add(d)
            if d in benchmark_blocklist.exact_hashes:
                b_exact += 1
            elif len(benchmark_blocklist.sorted_ngrams) > 0:
                h = text_13gram_hashes(prompt)
                if len(h) > 0:
                    pos = np.searchsorted(benchmark_blocklist.sorted_ngrams, h)
                    pos[pos >= len(benchmark_blocklist.sorted_ngrams)] = (
                        len(benchmark_blocklist.sorted_ngrams) - 1
                    )
                    if bool((benchmark_blocklist.sorted_ngrams[pos] == h).any()):
                        b_ng += 1
        stage_digests[name] = seen
        internal_dups[name] = dups
        bench_exact_hits[name] = b_exact
        bench_ngram_hits[name] = b_ng
        row_counts[name] = rows

    pairwise_exact: dict[str, int] = {}
    names = list(stage_files.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            pairwise_exact[f"{a}__vs__{b}"] = len(stage_digests[a] & stage_digests[b])

    failures = (
        [f"internal_dup:{k}={v}" for k, v in internal_dups.items() if v > 0]
        + [f"pairwise:{k}={v}" for k, v in pairwise_exact.items() if v > 0]
        + [f"bench_exact:{k}={v}" for k, v in bench_exact_hits.items() if v > 0]
        + [f"bench_ngram13:{k}={v}" for k, v in bench_ngram_hits.items() if v > 0]
    )
    report = {
        "passed": len(failures) == 0,
        "row_counts": row_counts,
        "internal_dups": internal_dups,
        "pairwise_exact_overlaps": pairwise_exact,
        "benchmark_exact_overlaps": bench_exact_hits,
        "benchmark_ngram13_overlaps": bench_ngram_hits,
        "failures": failures,
    }
    if failures:
        raise RuntimeError(f"Zero-Overlap Verification Gate FAILED: {failures}")
    print("[Zero-Overlap Gate] PASSED: 0 pairwise exact, 0 benchmark exact/13-gram overlaps", flush=True)
    return report


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            if fp.is_file() and not fp.is_symlink():
                total += fp.stat().st_size
    return total


def _render_markdown_report(report: dict[str, Any]) -> str:
    src = report["sources"]
    blk = report["blocklist"]
    gate = report["general_zero_overlap_gate"]
    cfw = src["redsage_cfw"]
    nist = src["nist_cc0"]["files"]
    dump = src["redsage_dump"]["files"]
    vyb = src["vyber07"]
    circl = src["cti"]["circl"]
    exp = src["cti"]["exploitintel"]
    logs = src["logs"]
    ws_evtx = logs["wizard_spider"]["dataset/Wizard-Spider-12-18.evtx"]
    sg = logs["security_gym_v4"]
    rlvr = src["rlvr_v2"]
    sfts = src["sft_stages"]
    lines = [
        "# Phase 1b HF Staging and Zero-Overlap Report",
        "",
        f"- Created UTC: `{report['created_utc']}`",
        f"- Git commit: `{report['git_commit']}` (dirty={report['git_dirty']})",
        f"- Seed: `{report['seed']}`, Cutoff: `{report['cutoff_date']}`",
        f"- Total staged footprint: `{report['total_disk_gb']:.3f} GB` ({report['total_disk_bytes']} bytes)",
        f"- Zero-Overlap Gate: `{'PASSED' if gate['passed'] else 'FAILED'}`",
        "",
        "## Part A: Domain, CTI, and Log Substrates",
        "",
        (
            f"- `RISys-Lab/RedSage-CFW`: scanned `{cfw['scanned_total']}`, "
            f"kept `{cfw['kept_total']}`, filtered={cfw['filtered_reasons']}, "
            f"size=`{cfw['bytes'] / 1e6:.1f} MB`"
        ),
        (
            f"- `ethanolivertroy/nist-cybersecurity-training`: "
            f"train=`{nist['train.jsonl']['rows']}` rows, "
            f"valid=`{nist['valid.jsonl']['rows']}` rows"
        ),
        (
            f"- `RISys-Lab/RedSage-Dump`: "
            f"nist=`{dump['nist_publications/train-00000-of-00001.parquet']['rows']}` rows, "
            f"rfc_0=`{dump['rfc/train-00000-of-00002.parquet']['rows']}` rows, "
            f"rfc_1=`{dump['rfc/train-00001-of-00002.parquet']['rows']}` rows"
        ),
        (
            f"- `Vyber07/cyber-security`: kept `{vyb['kept']}` defensive prompts "
            f"from `{vyb['manifest_kept_files']}`/`{vyb['manifest_total_files']}` "
            f"whitelisted files (`{vyb['bytes_streamed'] / 1e6:.1f} MB` streamed), "
            f"filters={vyb['filter_counts']}"
        ),
        f"- `CIRCL/vulnerability-attack-techniques`: `{circl['rows']}` rows (columns={circl['columns']})",
        (
            f"- `exploitintel/cve-cwe-consensus`: "
            f"train=`{exp['data/train-00000-of-00001.parquet']['rows']}` rows, "
            f"val=`{exp['data/validation-00000-of-00001.parquet']['rows']}` rows"
        ),
        (
            f"- `Logs`: wizard_spider EVTX=`{ws_evtx['bytes'] / 1e6:.1f} MB`, "
            f"security_gym_v4 archive=`{sg['archive_bytes'] / 1e6:.1f} MB` "
            f"(tables={sg['tables']}), volt_typhoon evtx_count=`{logs['volt_typhoon']['evtx_count']}`"
        ),
        "",
        "## Part B: Zero-Overlap General Replay and RL Pools",
        "",
        (
            f"- Global Blocklist: `{blk['exact_prompts']}` exact prompts, "
            f"`{blk['ngram13_count']}` template-filtered 13-grams from `{blk['n_files']}` files"
        ),
        (
            f"- `RLVR v2` (`rlvr_v2_general_pool.jsonl`): `{rlvr['kept_total']}` rows "
            f"(buckets={ {k: v['kept'] for k, v in rlvr['buckets'].items()} })"
        ),
        (
            f"- `SFT Stage 2` (`sft_stage2_general_prompts.jsonl`): `{sfts['stage2']['total']}` rows "
            f"(counts={sfts['stage2']['counts']})"
        ),
        (
            f"- `SFT Stage 1` (`sft_stage1_general_replay.jsonl`): `{sfts['stage1']['total']}` rows "
            f"(counts={sfts['stage1']['counts']})"
        ),
        (
            f"- `Mid-training v2` (`midtrain_v2_general_replay.jsonl`): `{sfts['midtrain_v2']['total']}` rows "
            f"(counts={sfts['midtrain_v2']['counts']})"
        ),
        "",
        "## Zero-Overlap Verification Gate",
        "",
        f"- Pairwise exact overlaps: `{gate['pairwise_exact_overlaps']}`",
        f"- Benchmark exact overlaps: `{gate['benchmark_exact_overlaps']}`",
        f"- Benchmark 13-gram overlaps: `{gate['benchmark_ngram13_overlaps']}`",
        "",
        "## HF Repository Provenance",
        "",
    ]
    for repo, info in sorted(report["hf_datasets"].items()):
        lines.append(
            f"- `{repo}`: sha=`{info['sha']}` license=`{info['license']}` "
            f"gated=`{info['gated']}` private=`{info['private']}`"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/scaleup"))
    parser.add_argument("--report-md", type=Path, default=Path("outputs/scaleup/phase1b_report.md"))
    parser.add_argument("--benchmarks-glob", default="data/processed/benchmarks/*.jsonl")
    parser.add_argument(
        "--stage3-test-glob", default="data/processed/stage3/2025-07-01/tasks/*_test.jsonl"
    )
    parser.add_argument("--stage4-general-dir", type=Path, default=None)
    parser.add_argument("--cutoff", default="2025-07-01")
    parser.add_argument(
        "--skip-existing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_info()

    api = HfApi()
    hf_repos = [
        "RISys-Lab/RedSage-CFW",
        "ethanolivertroy/nist-cybersecurity-training",
        "RISys-Lab/RedSage-Dump",
        "Vyber07/cyber-security",
        "QCRI/AZERG-Dataset",
        "CIRCL/vulnerability-attack-techniques",
        "exploitintel/cve-cwe-consensus",
        "the-mitre-corporation/wizard-spider-cyberattack-timeline-reconstruction",
        "the-mitre-corporation/Volt-Typhoon-Cyberattack-Timeline-Reconstruction",
        "j-klawson/security-gym-v4",
        "nvidia/Nemotron-Cascade-2-RL-data",
        "nvidia/Nemotron-Cascade-RL-Math",
        "nvidia/Nemotron-Cascade-2-SFT-Data",
    ]
    hf_meta: dict[str, Any] = {}
    for repo in hf_repos:
        info = api.dataset_info(repo, files_metadata=False)
        lic = getattr(info.card_data, "license", None) if info.card_data else None
        hf_meta[repo] = {
            "sha": info.sha,
            "license": str(lic),
            "gated": info.gated,
            "private": info.private,
        }

    # Build Global Contamination Blocklist first (needed by Vyber07 and all Part B stages).
    bench_blocklist, blocklist_files = build_global_blocklist(
        benchmarks_glob=args.benchmarks_glob,
        stage3_test_glob=args.stage3_test_glob,
        stage4_general_dir=args.stage4_general_dir,
    )

    # Mutable sequential exclusion index starting with benchmark/test/stage4 blocklist.
    stage_exclusion = PromptBlocklistIndex()
    stage_exclusion.exact_hashes = set(bench_blocklist.exact_hashes)
    stage_exclusion.sorted_ngrams = bench_blocklist.sorted_ngrams.copy()

    # Part A
    sources_report: dict[str, Any] = {}
    sources_report["redsage_cfw"] = stage_redsage_cfw(
        args.out_dir, seed=args.seed, cutoff=args.cutoff, skip_existing=args.skip_existing
    )
    sources_report["nist_cc0"] = stage_nist_cc0(args.out_dir, skip_existing=args.skip_existing)
    sources_report["redsage_dump"] = stage_redsage_dump(args.out_dir, skip_existing=args.skip_existing)
    sources_report["vyber07"] = stage_vyber07(
        args.out_dir, blocklist=bench_blocklist, skip_existing=args.skip_existing
    )
    sources_report["cti"] = stage_cti_train_splits(args.out_dir, skip_existing=args.skip_existing)
    sources_report["logs"] = stage_log_substrates(args.out_dir, skip_existing=args.skip_existing)

    # Part B: RLVR v2 -> SFT Stage 2 -> SFT Stage 1 -> Mid-training v2
    rlvr_path, rlvr_stats = build_rlvr_v2_pool(
        args.out_dir, seed=args.seed, exclusion=stage_exclusion, skip_existing=args.skip_existing
    )
    sources_report["rlvr_v2"] = rlvr_stats
    sft_stats = build_cascade2_sft_stages(
        args.out_dir, seed=args.seed, exclusion=stage_exclusion, skip_existing=args.skip_existing
    )
    sources_report["sft_stages"] = sft_stats

    gate_report = verify_zero_overlap_gate(
        {
            "rlvr_v2_general_pool": rlvr_path,
            "sft_stage2_general_prompts": Path(sft_stats["stage2"]["path"]),
            "sft_stage1_general_replay": Path(sft_stats["stage1"]["path"]),
            "midtrain_v2_general_replay": Path(sft_stats["midtrain_v2"]["path"]),
        },
        bench_blocklist,
    )

    total_bytes = _dir_size_bytes(args.out_dir)
    report = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "seed": args.seed,
        "cutoff_date": args.cutoff,
        "hf_datasets": hf_meta,
        "blocklist": {
            "n_files": len(blocklist_files),
            "files": blocklist_files,
            "exact_prompts": len(bench_blocklist.exact_hashes),
            "ngram13_count": len(bench_blocklist.sorted_ngrams),
        },
        "sources": sources_report,
        "general_zero_overlap_gate": gate_report,
        "total_disk_bytes": total_bytes,
        "total_disk_gb": round(total_bytes / (1024**3), 4),
    }
    _write_json_atomic(args.out_dir / "phase1b_report.json", report)
    args.report_md.parent.mkdir(parents=True, exist_ok=True)
    args.report_md.write_text(_render_markdown_report(report), encoding="utf-8")
    print(f"[Done] disk={report['total_disk_gb']:.3f} GB, report={args.report_md}", flush=True)


if __name__ == "__main__":
    main()
