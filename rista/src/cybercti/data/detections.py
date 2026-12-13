"""Loaders, leakage masking, and git date caching for detection rule tasks (t07-t09)."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cybercti.catalogs import AttackCatalog, normalize_technique_id, parent_technique_id
from cybercti.data.config import REPO_ROOT, GenContext

DEFAULT_INTERIM_DIR = REPO_ROOT / "data" / "interim"
CACHE_DIR_ENV = "CYBERCTI_DETECTIONS_CACHE_DIR"

MAX_PROMPT_CHARS = 6000
MAX_DESC_CHARS = 1500
MAX_TECHNIQUES_PER_RULE = 3

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GUID_RE = re.compile(r"auto_generated_guid:\s*['\"]?([0-9a-fA-F-]{36})['\"]?")

# Use alphanumeric boundaries instead of \b so underscore-joined tokens such as
# T1059_001 or test_T1059.ps1 are also masked.
_TECH_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])T\d{4}(?:[._]\d{3})?(?![A-Za-z0-9])", re.IGNORECASE
)
# IDs glued to letters (AtomicTestT1105.js, \Services\T1205PacketCapture) are masked
# only when the token is a real ATT&CK technique ID, so query tokens such as
# Time_Event4722 stay. The sub-technique may follow with ".", "_", "-" or nothing
# (T1137005_hidden_rule.ps1). A capital T may follow a letter; a lowercase t must not,
# so words like "host1021" or "boot1003" stay while "/tmp/t1547007_x" is masked.
_GLUED_TECH_ID_RE = re.compile(
    r"(?:(?<!\d)T|(?<![A-Za-z0-9])t)\d{4}(?:[._-]?\d{3})?(?!\d)"
)
_TECH_TOKEN_RE = re.compile(r"T(\d{4})(?:[._-]?(\d{3}))?", re.IGNORECASE)
_TACTIC_ID_RE = re.compile(r"(?<![A-Za-z0-9])TA\d{4}(?![A-Za-z0-9])", re.IGNORECASE)
# Sigma-style ATT&CK tags only (attack.t1059.001, attack.ta0002, attack.g0007,
# attack.s0002, attack.initial_access). Field names such as
# All_Risk.annotations.mitre_attack.mitre_tactic_id are not tags.
_TACTIC_SHORTNAMES = (
    "reconnaissance",
    "resource_development",
    "initial_access",
    "execution",
    "persistence",
    "privilege_escalation",
    "defense_evasion",
    "defense_impairment",
    "stealth",
    "credential_access",
    "discovery",
    "lateral_movement",
    "collection",
    "command_and_control",
    "exfiltration",
    "impact",
)
_MITRE_TAG_RE = re.compile(
    r"(?<![\w])attack\.(?:t\d{4}(?:\.\d{3})?|ta\d{4}|g\d{4}|s\d{4}|"
    + "|".join(name.replace("_", "[_-]") for name in _TACTIC_SHORTNAMES)
    + r")(?![\w-])",
    re.IGNORECASE,
)
# Every attack.mitre.org link (groups and software too), with or without a scheme.
_MITRE_URL_RE = re.compile(
    r"(?:https?://)?attack\.mitre\.org(?:/[^\s)\]'\"<>]*)?",
    re.IGNORECASE,
)
_ATOMIC_TECH_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9])T\d{4}(?:\.\d{3})?\.ya?ml(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# Short common English words that are ATT&CK technique names (T1053.002 "At",
# T1588.002 "Tool") and would corrupt ordinary prose if replaced.
_PROSE_SKIP_TECHNIQUE_NAMES = frozenset({"at", "tool"})

_KQL_COMMENT_RE = re.compile(r"(?<!:)//[^\r\n]*")
_SPLUNK_COMMENT_RE = re.compile(
    r'`comment\((?P<q>["\'])(?P<body>.*?)(?P=q)\)`', re.DOTALL
)
SPLUNK_FILTER_MACRO_RE = re.compile(r"(?:\|\s*)?`[a-zA-Z0-9_]+_filter`")
_SPLUNK_MACRO_CALL_RE = re.compile(r"`([a-zA-Z0-9_]+)`")


@dataclass(frozen=True)
class SentinelRule:
    """Normalized Azure Sentinel analytic rule ready for prompt construction."""

    rule_id: str
    rel_path: str
    name: str
    description: str
    query: str
    date: str
    techniques: tuple[str, ...]
    remapped_techniques: dict[str, str]


@dataclass(frozen=True)
class SplunkDetection:
    """Normalized Splunk Security Content detection ready for prompt construction."""

    detection_id: str
    rel_path: str
    name: str
    description: str
    search: str
    date: str
    techniques: tuple[str, ...]
    remapped_techniques: dict[str, str]
    filter_stripped: bool
    macros_expanded: bool


@dataclass(frozen=True)
class AtomicTest:
    """Normalized Atomic Red Team test ready for prompt construction."""

    guid: str
    rel_path: str
    technique_id: str
    display_name: str
    name: str
    description: str
    executor_name: str
    command: str
    date: str


def resolve_cache_dir(ctx: GenContext) -> Path:
    """Return the interim directory used for git date caches."""
    explicit = ctx.extra.get("detections_cache_dir")
    if explicit:
        return Path(explicit)
    env_override = os.environ.get(CACHE_DIR_ENV)
    if env_override:
        return Path(env_override)
    return DEFAULT_INTERIM_DIR


def read_repo_commit(repo_dir: Path) -> str:
    """Read upstream commit SHA from sibling FETCH.txt or local git HEAD (no network)."""
    fetch_txt = repo_dir.parent / "FETCH.txt"
    if fetch_txt.is_file():
        for line in fetch_txt.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("commit:"):
                val = line.split(":", 1)[1].strip()
                if val:
                    return val
    return subprocess.check_output(
        ["git", "-c", "gc.auto=0", "-C", str(repo_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()


def load_revoked_technique_info(
    catalog_dir: Path,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(revoked_to_replacement, inactive_id_to_name)`` from ATT&CK STIX."""
    stix_path = catalog_dir / "attack" / "enterprise-attack.json"
    if not stix_path.is_file():
        return {}, {}

    bundle = json.loads(stix_path.read_text(encoding="utf-8"))
    stix_to_tid: dict[str, str] = {}
    inactive_names: dict[str, str] = {}
    for obj in bundle.get("objects", []):
        if obj.get("type") != "attack-pattern":
            continue
        tid: str | None = None
        for ref in obj.get("external_references", []) or []:
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                tid = str(ref["external_id"]).upper()
                break
        if not tid:
            continue
        stix_to_tid[str(obj["id"])] = tid
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            name = str(obj.get("name", "")).strip()
            if name:
                inactive_names[tid] = name

    direct_revoked: dict[str, str] = {}
    for obj in bundle.get("objects", []):
        if (
            obj.get("type") != "relationship"
            or obj.get("relationship_type") != "revoked-by"
        ):
            continue
        src = stix_to_tid.get(str(obj.get("source_ref", "")))
        tgt = stix_to_tid.get(str(obj.get("target_ref", "")))
        if src and tgt and src != tgt:
            direct_revoked[src] = tgt

    resolved: dict[str, str] = {}
    for src, tgt in direct_revoked.items():
        cur = tgt
        for _ in range(5):
            nxt = direct_revoked.get(cur)
            if not nxt or nxt == cur:
                break
            cur = nxt
        resolved[src] = cur
    return resolved, inactive_names


def load_revoked_technique_map(catalog_dir: Path) -> dict[str, str]:
    """Return ``revoked_technique_id -> replacement_technique_id`` from ATT&CK STIX."""
    revoked_map, _ = load_revoked_technique_info(catalog_dir)
    return revoked_map


def resolve_techniques(
    raw_ids: Iterable[Any],
    attack: AttackCatalog,
    revoked_map: dict[str, str],
) -> tuple[list[str], dict[str, str], list[str], int]:
    """Normalize, remap revoked IDs, and collapse redundant bare parent techniques.

    Returns ``(resolved_active_ids, remapped_dict, dropped_unknown_ids, raw_unique_count)``.
    """
    raw_unique: list[str] = []
    for raw in raw_ids:
        norm = normalize_technique_id(str(raw))
        if norm and norm not in raw_unique:
            raw_unique.append(norm)

    resolved: list[str] = []
    remapped: dict[str, str] = {}
    dropped_unknown: list[str] = []
    for tid in raw_unique:
        if tid in attack.techniques:
            resolved.append(tid)
        elif tid in revoked_map and revoked_map[tid] in attack.techniques:
            target = revoked_map[tid]
            resolved.append(target)
            remapped[tid] = target
        else:
            dropped_unknown.append(tid)

    deduped = list(dict.fromkeys(resolved))
    # Drop a bare parent (e.g. T1059) when a sub-technique (e.g. T1059.001) is also
    # listed, so a parent-only answer cannot score 1.0 by hedging.
    sub_parents = {parent_technique_id(t) for t in deduped if "." in t}
    collapsed = [t for t in deduped if "." in t or t not in sub_parents]
    return collapsed, remapped, dropped_unknown, len(raw_unique)


def collect_technique_names(
    tech_ids: Iterable[str],
    attack: AttackCatalog,
    *,
    extra_names: Iterable[str] = (),
    inactive_names: dict[str, str] | None = None,
) -> list[str]:
    """Collect normalized ATT&CK technique names (exact, parent, revoked, extra) for masking."""
    candidates: set[str] = set()

    def _add_name(raw_name: str) -> None:
        cleaned = raw_name.strip()
        if not cleaned:
            return
        candidates.add(cleaned)
        if " / " in cleaned:
            for part in cleaned.split(" / "):
                p = part.strip()
                if len(p) >= 4:
                    candidates.add(p)

    for tid in tech_ids:
        tech = attack.techniques.get(tid)
        if tech is not None:
            _add_name(tech.name)
        parent = attack.techniques.get(parent_technique_id(tid))
        if parent is not None:
            _add_name(parent.name)
        if inactive_names and tid in inactive_names:
            _add_name(inactive_names[tid])

    for extra in extra_names:
        _add_name(extra)

    filtered = [
        name
        for name in candidates
        if len(name) >= 3 and name.lower() not in _PROSE_SKIP_TECHNIQUE_NAMES
    ]
    return sorted(filtered, key=lambda s: (-len(s), s.lower()))


def all_technique_ids(
    attack: AttackCatalog,
    revoked_map: dict[str, str],
    inactive_names: dict[str, str],
) -> frozenset[str]:
    """Every ATT&CK technique ID: active, revoked and deprecated.

    ``revoked_map`` and ``inactive_names`` come from ``load_revoked_technique_info``.
    """
    return (
        frozenset(attack.techniques)
        | frozenset(revoked_map)
        | frozenset(inactive_names)
    )


def is_known_technique_token(token: str, known_technique_ids: Iterable[str]) -> bool:
    """True when ``T1036_003``/``T1137005``/``T1105`` (or its parent) is a real technique ID."""
    m = _TECH_TOKEN_RE.fullmatch(token)
    if not m:
        return False
    parent = f"T{m.group(1)}"
    full = f"{parent}.{m.group(2)}" if m.group(2) else parent
    return full in known_technique_ids or parent in known_technique_ids


def mask_ids_and_urls(
    text: str, known_technique_ids: frozenset[str] = frozenset()
) -> tuple[str, bool]:
    """Mask ATT&CK URLs, technique YAML filenames, attack.* tags, and T/TA IDs.

    IDs with no letter or digit around them are always masked. IDs glued to letters
    are masked only when they are in ``known_technique_ids``.
    """
    out = _MITRE_URL_RE.sub("[MITRE_URL]", text)
    out = _ATOMIC_TECH_FILE_RE.sub("[TECHNIQUE_FILE]", out)
    out = _MITRE_TAG_RE.sub("[MITRE_TAG]", out)
    # Glued IDs first: the bounded pattern would mask only "T1059" in "T1059_001out"
    # and leave the sub-technique number.
    if known_technique_ids:
        out = _GLUED_TECH_ID_RE.sub(
            lambda m: (
                "[TECHNIQUE_ID]"
                if is_known_technique_token(m.group(0), known_technique_ids)
                else m.group(0)
            ),
            out,
        )
    out = _TECH_ID_RE.sub("[TECHNIQUE_ID]", out)
    out = _TACTIC_ID_RE.sub("[TACTIC_ID]", out)
    return out, out != text


def _compile_name_pattern(
    name: str, *, allow_backslash_adjacent: bool = True
) -> re.Pattern[str]:
    left = r"(?<![A-Za-z0-9])" if allow_backslash_adjacent else r"(?<![A-Za-z0-9\\])"
    right = r"(?![A-Za-z0-9])" if allow_backslash_adjacent else r"(?![A-Za-z0-9\\])"
    return re.compile(left + re.escape(name) + right, re.IGNORECASE)


# Technique names stay in the text (decision of Dec 5, option B, same as t12 to t14):
# IDs, ATT&CK tags and URLs are always removed, names are evidence an analyst would
# also see. Items record ``gold_name_in_text`` so eval can report both subsets.
MASK_TECHNIQUE_NAMES = False


def names_in_text(text: str, technique_names: list[str]) -> bool:
    """Return True when any of the technique names occurs in ``text`` as a whole word."""
    return any(_compile_name_pattern(name).search(text) for name in technique_names)


def mask_prose(
    text: str,
    technique_names: list[str],
    known_technique_ids: frozenset[str] = frozenset(),
) -> tuple[str, bool]:
    """Mask ATT&CK IDs, tags and URLs in prose fields (names too if MASK_TECHNIQUE_NAMES)."""
    out, changed = mask_ids_and_urls(text, known_technique_ids)
    if MASK_TECHNIQUE_NAMES:
        for name in technique_names:
            pat = _compile_name_pattern(name)
            out = pat.sub("[REDACTED]", out)
    return out, changed or (out != text)


def mask_code(
    text: str,
    technique_names: list[str],
    *,
    mask_comments: bool = False,
    comment_prefix: str | None = None,
    mask_multiword_names: bool = False,
    known_technique_ids: frozenset[str] = frozenset(),
) -> tuple[str, bool]:
    """Mask ATT&CK IDs/tags/URLs in queries/commands while preserving executable logic."""
    out, changed = mask_ids_and_urls(text, known_technique_ids)
    if not MASK_TECHNIQUE_NAMES:
        return out, changed

    if mask_comments and comment_prefix == "//" and technique_names:

        def _mask_kql_comment(match: re.Match[str]) -> str:
            masked, _ = mask_prose(match.group(0), technique_names)
            return masked

        out = _KQL_COMMENT_RE.sub(_mask_kql_comment, out)

    if mask_comments and comment_prefix == "splunk" and technique_names:

        def _mask_splunk_comment(match: re.Match[str]) -> str:
            q = match.group("q")
            masked, _ = mask_prose(match.group("body"), technique_names)
            return f"`comment({q}{masked}{q})`"

        out = _SPLUNK_COMMENT_RE.sub(_mask_splunk_comment, out)

    if mask_multiword_names and technique_names:
        for name in technique_names:
            if " " not in name:
                continue
            pat = _compile_name_pattern(name, allow_backslash_adjacent=False)
            out = pat.sub("[REDACTED]", out)

    return out, changed or (out != text)


def clean_sentinel_description(raw: Any) -> str:
    """Normalize Sentinel YAML description strings (strip whitespace and outer single quotes)."""
    text = str(raw or "").strip()
    if len(text) >= 2 and text.startswith("'") and text.endswith("'"):
        text = text[1:-1].strip()
    return text


def truncate_prompt_parts(
    name: str,
    desc: str,
    body: str,
    template_overhead: int,
    max_chars: int = MAX_PROMPT_CHARS,
) -> tuple[str, str, bool]:
    """Truncate description and query/command deterministically to fit ``max_chars``."""
    if template_overhead + len(name) + len(desc) + len(body) <= max_chars:
        return desc, body, False

    truncated_body = False
    new_desc = desc
    if len(new_desc) > MAX_DESC_CHARS:
        new_desc = new_desc[: MAX_DESC_CHARS - 16].rstrip() + "... [truncated]"

    body_budget = max(200, max_chars - template_overhead - len(name) - len(new_desc))
    new_body = body
    if len(new_body) > body_budget:
        suffix = "\n... [truncated]"
        cut = max(1, body_budget - len(suffix))
        new_body = new_body[:cut].rstrip() + suffix
        truncated_body = True

    return new_desc, new_body, truncated_body


def load_splunk_macros(repo_dir: Path) -> dict[str, str]:
    """Load zero-argument SPL macros from ``repo_dir/macros/``."""
    macros_dir = repo_dir / "macros"
    if not macros_dir.is_dir():
        return {}
    macros: dict[str, str] = {}
    for path in sorted(macros_dir.rglob("*.yml")):
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        except yaml.YAMLError:
            continue
        if not isinstance(doc, dict):
            continue
        name = str(doc.get("name", "")).strip()
        if not name or name == "security_content_summariesonly":
            continue
        if doc.get("arguments"):
            continue
        defn = str(doc.get("definition", "")).strip()
        if not defn or len(defn) > 500:
            continue
        macros[name] = defn
    return macros


def process_splunk_search(
    search: str, macros: dict[str, str]
) -> tuple[str, bool, bool]:
    """Strip ``*_filter`` placeholder macros and expand zero-argument SPL macros."""
    cleaned = SPLUNK_FILTER_MACRO_RE.sub("", search)
    filter_stripped = cleaned != search
    if filter_stripped:
        # Clean up any dangling pipe or excessive blank lines created by stripping the filter.
        lines = [ln.rstrip() for ln in cleaned.splitlines()]
        normalized_lines: list[str] = []
        for ln in lines:
            stripped = ln.strip()
            if stripped == "|":
                continue
            normalized_lines.append(ln)
        cleaned = "\n".join(normalized_lines).strip()
        cleaned = re.sub(r"\|\s*$", "", cleaned).strip()

    expanded = cleaned
    macros_expanded = False
    if macros:
        for _ in range(2):
            changed_pass = False

            def _replace_macro(match: re.Match[str]) -> str:
                nonlocal changed_pass
                mname = match.group(1)
                defn = macros.get(mname)
                if defn is not None:
                    changed_pass = True
                    return defn
                return match.group(0)

            next_text = _SPLUNK_MACRO_CALL_RE.sub(_replace_macro, expanded)
            expanded = next_text
            if changed_pass:
                macros_expanded = True
            else:
                break

    return expanded, filter_stripped, macros_expanded


def _is_sentinel_rule_relpath(rel_path: str) -> bool:
    if not rel_path.endswith((".yaml", ".yml")):
        return False
    parts = Path(rel_path).parts
    return "Detections" in parts or "Analytic Rules" in parts


def precompute_sentinel_dates(repo_dir: Path) -> dict[str, str]:
    """Compute first-added dates for all current Azure Sentinel rule files offline."""
    rename_cmd = [
        "git",
        "-c",
        "gc.auto=0",
        "-c",
        "core.quotePath=false",
        "-C",
        str(repo_dir),
        "log",
        "--reverse",
        "--format=COMMIT %as",
        "--name-status",
        "-M100%",
        "--",
        "Detections",
        "Solutions",
    ]
    rename_out = subprocess.check_output(rename_cmd, text=True, errors="replace")

    first_seen: dict[str, str] = {}
    cur_date: str | None = None
    commit_events: list[tuple[str, ...]] = []

    def _flush_commit(cdate: str | None, events: list[tuple[str, ...]]) -> None:
        if not cdate or not events:
            return
        deleted_by_base: dict[str, list[str]] = defaultdict(list)
        added_paths: list[str] = []
        for ev in events:
            status = ev[0]
            if status.startswith(("R", "C")) and len(ev) == 3:
                old_p, new_p = ev[1], ev[2]
                inherited = first_seen.get(old_p, cdate)
                prev = first_seen.get(new_p)
                first_seen[new_p] = min(prev, inherited) if prev else inherited
            elif status == "D" and len(ev) == 2:
                deleted_by_base[Path(ev[1]).name.lower()].append(ev[1])
            elif status == "A" and len(ev) == 2:
                added_paths.append(ev[1])

        for new_p in added_paths:
            bn = Path(new_p).name.lower()
            dels = deleted_by_base.get(bn, [])
            if len(dels) == 1 and dels[0] in first_seen:
                inherited = first_seen[dels[0]]
            else:
                inherited = cdate
            prev = first_seen.get(new_p)
            first_seen[new_p] = min(prev, inherited) if prev else inherited

    for line in rename_out.splitlines():
        if line.startswith("COMMIT "):
            _flush_commit(cur_date, commit_events)
            cur_date = line.split(" ", 1)[1].strip()
            commit_events = []
        elif line and "\t" in line:
            parts = line.split("\t")
            commit_events.append(tuple(parts))
    _flush_commit(cur_date, commit_events)

    raw_cmd = [
        "git",
        "-c",
        "gc.auto=0",
        "-c",
        "core.quotePath=false",
        "-C",
        str(repo_dir),
        "log",
        "--format=COMMIT %as",
        "--raw",
        "--no-abbrev",
        "--no-renames",
        "--",
        "Detections",
        "Solutions",
    ]
    raw_out = subprocess.check_output(raw_cmd, text=True, errors="replace")
    blob_oldest: dict[str, str] = {}
    cur_raw_date: str | None = None
    for line in raw_out.splitlines():
        if line.startswith("COMMIT "):
            cur_raw_date = line.split(" ", 1)[1].strip()
        elif line.startswith(":") and cur_raw_date:
            meta = line.split("\t", 1)[0].split()
            dst_sha = meta[3]
            status = meta[4]
            if status in ("A", "M") and dst_sha != "0" * 40:
                prev = blob_oldest.get(dst_sha)
                if prev is None or cur_raw_date < prev:
                    blob_oldest[dst_sha] = cur_raw_date

    ls_out = subprocess.check_output(
        [
            "git",
            "-c",
            "gc.auto=0",
            "-c",
            "core.quotePath=false",
            "-C",
            str(repo_dir),
            "ls-tree",
            "-r",
            "HEAD",
            "--",
            "Detections",
            "Solutions",
        ],
        text=True,
        errors="replace",
    )
    dates: dict[str, str] = {}
    for line in ls_out.splitlines():
        meta, rel_path = line.split("\t", 1)
        if not _is_sentinel_rule_relpath(rel_path):
            continue
        blob_sha = meta.split()[2]
        candidates = [
            d for d in (first_seen.get(rel_path), blob_oldest.get(blob_sha)) if d
        ]
        if candidates:
            dates[rel_path] = min(candidates)

    return dict(sorted(dates.items()))


def _extract_guids_from_text(text: str) -> set[str]:
    return {m.lower() for m in _GUID_RE.findall(text)}


def precompute_atomic_dates(repo_dir: Path, max_workers: int = 8) -> dict[str, str]:
    """Compute per-test first-added dates (by ``auto_generated_guid``) for Atomic Red Team."""
    raw_cmd = [
        "git",
        "-c",
        "gc.auto=0",
        "-c",
        "core.quotePath=false",
        "-C",
        str(repo_dir),
        "log",
        "--reverse",
        "--format=COMMIT %as",
        "--raw",
        "--no-abbrev",
        "--no-renames",
        "--",
        "atomics/T*/T*.yaml",
    ]
    raw_out = subprocess.check_output(raw_cmd, text=True, errors="replace")

    file_versions: dict[str, list[tuple[str, str]]] = defaultdict(list)
    cur_date: str | None = None
    for line in raw_out.splitlines():
        if line.startswith("COMMIT "):
            cur_date = line.split(" ", 1)[1].strip()
        elif line.startswith(":") and cur_date:
            meta, rel_path = line.split("\t", 1)
            parts = meta.split()
            dst_sha = parts[3]
            status = parts[4]
            if status in ("A", "M") and dst_sha != "0" * 40:
                vers = file_versions[rel_path]
                if not vers or vers[-1][1] != dst_sha:
                    vers.append((cur_date, dst_sha))

    # Map current GUIDs on disk per file.
    current_files: list[tuple[str, set[str]]] = []
    for path in sorted((repo_dir / "atomics").glob("T*/T*.yaml")):
        rel_path = str(path.relative_to(repo_dir))
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        except yaml.YAMLError:
            continue
        if not isinstance(doc, dict):
            continue
        guids: set[str] = set()
        for test in doc.get("atomic_tests") or []:
            if isinstance(test, dict) and test.get("auto_generated_guid"):
                guids.add(str(test["auto_generated_guid"]).strip().lower())
        if guids:
            current_files.append((rel_path, guids))

    blob_cache: dict[str, set[str]] = {}
    blob_lock = threading.Lock()

    def _get_blob_guids(blob_sha: str) -> set[str]:
        with blob_lock:
            cached = blob_cache.get(blob_sha)
        if cached is not None:
            return cached
        content = subprocess.check_output(
            [
                "git",
                "-c",
                "gc.auto=0",
                "-C",
                str(repo_dir),
                "cat-file",
                "blob",
                blob_sha,
            ],
            text=True,
            errors="replace",
        )
        extracted = _extract_guids_from_text(content)
        with blob_lock:
            blob_cache[blob_sha] = extracted
        return extracted

    def _solve_file(rel_path: str, target_guids: set[str]) -> dict[str, str]:
        vers = file_versions.get(rel_path, [])
        if not vers:
            return {}
        if len(vers) == 1:
            return dict.fromkeys(target_guids, vers[0][0])

        result: dict[str, str] = {}
        in_v0 = target_guids & _get_blob_guids(vers[0][1])
        for guid in in_v0:
            result[guid] = vers[0][0]
        remaining = target_guids - in_v0
        if not remaining:
            return result
        if len(vers) == 2:
            for guid in remaining:
                result[guid] = vers[1][0]
            return result

        stack: list[tuple[set[str], int, int]] = [(remaining, 1, len(vers) - 1)]
        while stack:
            subset, lo, hi = stack.pop()
            if not subset:
                continue
            if lo >= hi:
                d = vers[lo][0]
                for guid in subset:
                    result[guid] = d
                continue
            mid = (lo + hi) // 2
            mid_guids = _get_blob_guids(vers[mid][1])
            in_mid = subset & mid_guids
            not_in_mid = subset - in_mid
            if in_mid:
                stack.append((in_mid, lo, mid))
            if not_in_mid:
                stack.append((not_in_mid, mid + 1, hi))
        return result

    guid_dates: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [
            pool.submit(_solve_file, rel_path, guids)
            for rel_path, guids in current_files
        ]
        for fut in as_completed(futures):
            guid_dates.update(fut.result())

    return dict(sorted(guid_dates.items()))


def save_date_cache(
    cache_path: Path,
    repo_name: str,
    commit: str,
    method: str,
    dates: dict[str, str],
) -> None:
    """Persist precomputed git date mappings atomically under ``cache_path``."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": repo_name,
        "commit": commit,
        "method": method,
        "count": len(dates),
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
        "dates": dict(sorted(dates.items())),
    }
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    tmp.replace(cache_path)


def load_date_cache(cache_path: Path, expected_commit: str) -> dict[str, str] | None:
    """Load cached date map if it exists and matches ``expected_commit``."""
    if not cache_path.is_file():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or data.get("commit") != expected_commit:
        return None
    dates = data.get("dates")
    if not isinstance(dates, dict):
        return None
    return {str(k): str(v) for k, v in dates.items()}


def get_sentinel_dates(ctx: GenContext, repo_dir: Path) -> dict[str, str]:
    """Return cached or freshly computed offline first-added dates for Azure Sentinel."""
    commit = read_repo_commit(repo_dir)
    cache_path = resolve_cache_dir(ctx) / "azure_sentinel_dates.json"
    cached = load_date_cache(cache_path, commit)
    if cached is not None:
        return cached
    dates = precompute_sentinel_dates(repo_dir)
    try:
        save_date_cache(
            cache_path,
            "azure_sentinel",
            commit,
            "git_reverse_rename_m100_plus_blob_oldest",
            dates,
        )
    except OSError:
        pass
    return dates


def get_atomic_dates(ctx: GenContext, repo_dir: Path) -> dict[str, str]:
    """Return precomputed per-GUID dates for Atomic Red Team (never touches network)."""
    commit = read_repo_commit(repo_dir)
    cache_path = resolve_cache_dir(ctx) / "atomic_red_team_dates.json"
    cached = load_date_cache(cache_path, commit)
    if cached is not None:
        return cached
    raise FileNotFoundError(
        f"Atomic Red Team date cache missing or commit mismatch at {cache_path} "
        f"(expected commit {commit}). Run: python -m cybercti.data.detections "
        "--precompute atomic_red_team"
    )


def load_sentinel_rules(
    repo_dir: Path,
    dates: dict[str, str],
    attack: AttackCatalog,
    revoked_map: dict[str, str],
) -> tuple[list[SentinelRule], dict[str, int]]:
    """Load, validate, resolve techniques, and deduplicate Azure Sentinel KQL rules."""
    stats: dict[str, int] = {
        "files_scanned": 0,
        "parse_errors_or_non_dict": 0,
        "dropped_no_query": 0,
        "dropped_no_id_or_name": 0,
        "dropped_no_techniques": 0,
        "dropped_gt3_techniques": 0,
        "dropped_unknown_techniques": 0,
        "dropped_no_date": 0,
        "duplicate_id_entries_merged": 0,
        "revoked_techniques_remapped": 0,
        "kept_rules": 0,
    }

    yaml_paths: list[Path] = []
    for root_name in ("Detections", "Solutions"):
        root = repo_dir / root_name
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = str(path.relative_to(repo_dir))
            if _is_sentinel_rule_relpath(rel):
                yaml_paths.append(path)

    by_id: dict[str, list[tuple[SentinelRule, str]]] = defaultdict(list)

    for path in yaml_paths:
        stats["files_scanned"] += 1
        rel_path = str(path.relative_to(repo_dir))
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        except yaml.YAMLError:
            stats["parse_errors_or_non_dict"] += 1
            continue
        if not isinstance(doc, dict):
            stats["parse_errors_or_non_dict"] += 1
            continue

        query = str(doc.get("query") or "").strip()
        if not query:
            stats["dropped_no_query"] += 1
            continue

        rule_id = str(doc.get("id") or "").strip().lower()
        name = str(doc.get("name") or "").strip()
        if not rule_id or not name:
            stats["dropped_no_id_or_name"] += 1
            continue

        raw_techs = doc.get("relevantTechniques") or []
        if isinstance(raw_techs, str):
            raw_techs = [raw_techs]
        if not isinstance(raw_techs, list):
            raw_techs = []

        resolved, remapped, _, raw_count = resolve_techniques(
            raw_techs, attack, revoked_map
        )
        if raw_count == 0:
            stats["dropped_no_techniques"] += 1
            continue
        if (
            raw_count > MAX_TECHNIQUES_PER_RULE
            or len(resolved) > MAX_TECHNIQUES_PER_RULE
        ):
            stats["dropped_gt3_techniques"] += 1
            continue
        if not resolved:
            stats["dropped_unknown_techniques"] += 1
            continue

        rule_date = dates.get(rel_path)
        if not rule_date or not _ISO_DATE_RE.match(rule_date):
            stats["dropped_no_date"] += 1
            continue

        desc = clean_sentinel_description(doc.get("description"))
        candidate = SentinelRule(
            rule_id=rule_id,
            rel_path=rel_path,
            name=name,
            description=desc,
            query=query,
            date=rule_date,
            techniques=tuple(resolved),
            remapped_techniques=remapped,
        )
        by_id[rule_id].append((candidate, rel_path))

    deduped: list[SentinelRule] = []
    for rule_id in sorted(by_id):
        entries = by_id[rule_id]
        if len(entries) > 1:
            stats["duplicate_id_entries_merged"] += len(entries) - 1
        oldest_date = min(r.date for r, _ in entries)
        # Prefer Solutions/ over Detections/ for the canonical rule body, then sorted path.
        entries_sorted = sorted(
            entries,
            key=lambda pair: (0 if pair[1].startswith("Solutions/") else 1, pair[1]),
        )
        chosen = entries_sorted[0][0]
        if chosen.date != oldest_date:
            chosen = SentinelRule(
                rule_id=chosen.rule_id,
                rel_path=chosen.rel_path,
                name=chosen.name,
                description=chosen.description,
                query=chosen.query,
                date=oldest_date,
                techniques=chosen.techniques,
                remapped_techniques=chosen.remapped_techniques,
            )
        stats["revoked_techniques_remapped"] += len(chosen.remapped_techniques)
        deduped.append(chosen)

    stats["kept_rules"] = len(deduped)
    return deduped, stats


def load_splunk_detections(
    repo_dir: Path,
    attack: AttackCatalog,
    revoked_map: dict[str, str],
) -> tuple[list[SplunkDetection], dict[str, int]]:
    """Load, validate, strip filters, and expand macros for Splunk detections."""
    stats: dict[str, int] = {
        "files_scanned": 0,
        "skipped_deprecated_dir": 0,
        "parse_errors_or_non_dict": 0,
        "dropped_no_id_or_name_or_search": 0,
        "dropped_no_or_bad_date": 0,
        "dropped_no_techniques": 0,
        "dropped_gt3_techniques": 0,
        "dropped_unknown_techniques": 0,
        "duplicate_ids_skipped": 0,
        "filter_macro_stripped": 0,
        "macros_expanded": 0,
        "revoked_techniques_remapped": 0,
        "kept_detections": 0,
    }

    macros = load_splunk_macros(repo_dir)
    det_root = repo_dir / "detections"
    if not det_root.is_dir():
        return [], stats

    detections: list[SplunkDetection] = []
    seen_ids: set[str] = set()

    for path in sorted(det_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in (".yml", ".yaml"):
            continue
        rel_from_det = path.relative_to(det_root)
        if "deprecated" in rel_from_det.parts:
            stats["skipped_deprecated_dir"] += 1
            continue
        stats["files_scanned"] += 1
        rel_path = str(path.relative_to(repo_dir))

        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        except yaml.YAMLError:
            stats["parse_errors_or_non_dict"] += 1
            continue
        if not isinstance(doc, dict):
            stats["parse_errors_or_non_dict"] += 1
            continue

        det_id = str(doc.get("id") or "").strip().lower()
        name = str(doc.get("name") or "").strip()
        raw_search = str(doc.get("search") or "").strip()
        if not det_id or not name or not raw_search:
            stats["dropped_no_id_or_name_or_search"] += 1
            continue

        raw_date = (
            doc.get("creation_date")
            if doc.get("creation_date") is not None
            else doc.get("date")
        )
        det_date = (
            raw_date.isoformat()
            if isinstance(raw_date, datetime.date)
            else str(raw_date or "").strip()
        )
        if not _ISO_DATE_RE.match(det_date):
            stats["dropped_no_or_bad_date"] += 1
            continue
        try:
            datetime.date.fromisoformat(det_date)
        except ValueError:
            stats["dropped_no_or_bad_date"] += 1
            continue

        raw_mids = doc.get("mitre_attack_id")
        if raw_mids is None and isinstance(doc.get("tags"), dict):
            raw_mids = doc["tags"].get("mitre_attack_id")
        if isinstance(raw_mids, str):
            raw_mids = [raw_mids]
        if not isinstance(raw_mids, list):
            raw_mids = []

        resolved, remapped, _, raw_count = resolve_techniques(
            raw_mids, attack, revoked_map
        )
        if raw_count == 0:
            stats["dropped_no_techniques"] += 1
            continue
        if (
            raw_count > MAX_TECHNIQUES_PER_RULE
            or len(resolved) > MAX_TECHNIQUES_PER_RULE
        ):
            stats["dropped_gt3_techniques"] += 1
            continue
        if not resolved:
            stats["dropped_unknown_techniques"] += 1
            continue

        if det_id in seen_ids:
            stats["duplicate_ids_skipped"] += 1
            continue
        seen_ids.add(det_id)

        search, filter_stripped, macros_expanded = process_splunk_search(
            raw_search, macros
        )
        if filter_stripped:
            stats["filter_macro_stripped"] += 1
        if macros_expanded:
            stats["macros_expanded"] += 1
        stats["revoked_techniques_remapped"] += len(remapped)

        detections.append(
            SplunkDetection(
                detection_id=det_id,
                rel_path=rel_path,
                name=name,
                description=str(doc.get("description") or "").strip(),
                search=search,
                date=det_date,
                techniques=tuple(resolved),
                remapped_techniques=remapped,
                filter_stripped=filter_stripped,
                macros_expanded=macros_expanded,
            )
        )

    stats["kept_detections"] = len(detections)
    return detections, stats


def load_atomic_tests(
    repo_dir: Path,
    dates: dict[str, str],
    attack: AttackCatalog,
) -> tuple[list[AtomicTest], dict[str, int]]:
    """Load Atomic Red Team tests keyed by ``auto_generated_guid``."""
    stats: dict[str, int] = {
        "files_scanned": 0,
        "parse_errors_or_non_dict": 0,
        "dropped_unknown_file_technique": 0,
        "tests_scanned": 0,
        "dropped_no_guid_or_name": 0,
        "dropped_no_executor_or_command": 0,
        "dropped_no_date": 0,
        "duplicate_guids_skipped": 0,
        "kept_tests": 0,
    }

    atomics_dir = repo_dir / "atomics"
    if not atomics_dir.is_dir():
        return [], stats

    tests: list[AtomicTest] = []
    seen_guids: set[str] = set()

    for path in sorted(atomics_dir.glob("T*/T*.yaml")):
        stats["files_scanned"] += 1
        rel_path = str(path.relative_to(repo_dir))
        technique_id = normalize_technique_id(path.stem)
        if not technique_id or technique_id not in attack.techniques:
            stats["dropped_unknown_file_technique"] += 1
            continue

        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
        except yaml.YAMLError:
            stats["parse_errors_or_non_dict"] += 1
            continue
        if not isinstance(doc, dict):
            stats["parse_errors_or_non_dict"] += 1
            continue

        display_name = str(doc.get("display_name") or "").strip()
        for raw_test in doc.get("atomic_tests") or []:
            if not isinstance(raw_test, dict):
                continue
            stats["tests_scanned"] += 1
            guid = str(raw_test.get("auto_generated_guid") or "").strip().lower()
            name = str(raw_test.get("name") or "").strip()
            if not guid or not name:
                stats["dropped_no_guid_or_name"] += 1
                continue

            executor = raw_test.get("executor")
            if not isinstance(executor, dict):
                stats["dropped_no_executor_or_command"] += 1
                continue
            exec_name = str(executor.get("name") or "").strip()
            command = str(
                executor.get("command") or executor.get("steps") or ""
            ).strip()
            if not exec_name or not command:
                stats["dropped_no_executor_or_command"] += 1
                continue

            test_date = dates.get(guid)
            if not test_date or not _ISO_DATE_RE.match(test_date):
                stats["dropped_no_date"] += 1
                continue

            if guid in seen_guids:
                stats["duplicate_guids_skipped"] += 1
                continue
            seen_guids.add(guid)

            tests.append(
                AtomicTest(
                    guid=guid,
                    rel_path=rel_path,
                    technique_id=technique_id,
                    display_name=display_name,
                    name=name,
                    description=str(raw_test.get("description") or "").strip(),
                    executor_name=exec_name,
                    command=command,
                    date=test_date,
                )
            )

    stats["kept_tests"] = len(tests)
    return tests, stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Precompute git date caches for detection repos."
    )
    parser.add_argument(
        "--precompute",
        default="azure_sentinel,atomic_red_team",
        help="Comma-separated sources: azure_sentinel, atomic_red_team",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--raw-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    ctx = GenContext.from_config(raw_dir=args.raw_dir)
    cache_dir = args.cache_dir or resolve_cache_dir(ctx)
    targets = [t.strip() for t in args.precompute.split(",") if t.strip()]

    for target in targets:
        t0 = time.monotonic()
        if target == "azure_sentinel":
            repo_dir = ctx.source_dir("azure_sentinel") / "repo"
            commit = read_repo_commit(repo_dir)
            dates = precompute_sentinel_dates(repo_dir)
            out_path = cache_dir / "azure_sentinel_dates.json"
            save_date_cache(
                out_path,
                "azure_sentinel",
                commit,
                "git_reverse_rename_m100_plus_blob_oldest",
                dates,
            )
        elif target == "atomic_red_team":
            repo_dir = ctx.source_dir("atomic_red_team") / "repo"
            commit = read_repo_commit(repo_dir)
            dates = precompute_atomic_dates(repo_dir, max_workers=args.workers)
            out_path = cache_dir / "atomic_red_team_dates.json"
            save_date_cache(
                out_path,
                "atomic_red_team",
                commit,
                "git_per_guid_binary_search",
                dates,
            )
        else:
            raise ValueError(f"Unknown precompute target: {target!r}")

        elapsed = time.monotonic() - t0
        vals = sorted(dates.values())
        post = sum(1 for d in vals if d >= ctx.cutoff_date)
        print(
            f"{target}: count={len(dates)}, min={vals[0] if vals else None}, "
            f"max={vals[-1] if vals else None}, post_{ctx.cutoff_date}={post}, "
            f"time={elapsed:.2f}s -> {out_path}"
        )


if __name__ == "__main__":
    main()
