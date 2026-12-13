"""splunk/attack_data: dataset descriptors, LFS pointers and Windows event conversion.

The repository (Apache-2.0, https://github.com/splunk/attack_data) holds one YAML
descriptor per dataset folder and the logs themselves as Git LFS objects. This module
reads the descriptors, the LFS pointers, and converts downloaded Windows event logs
(Splunk ``XmlWinEventLog``, one ``<Event>`` element per event) into the flat field
dictionaries the t19 Sigma executor matches (``cybercti.scoring.scorers``).
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SOURCE_NAME = "splunk_attack_data"

# Windows channels we convert, by the descriptor's ``source`` (lower case, without the
# ``XmlWinEventLog:`` prefix).
SYSMON_CHANNEL = "microsoft-windows-sysmon/operational"
SECURITY_CHANNEL = "security"
POWERSHELL_CHANNEL = "microsoft-windows-powershell/operational"
WINDOWS_CHANNELS = (SYSMON_CHANNEL, SECURITY_CHANNEL, POWERSHELL_CHANNEL)


@dataclass(frozen=True)
class DatasetRef:
    """One log file listed in a descriptor."""

    descriptor: (
        str  # repo-relative descriptor path, e.g. datasets/attack_techniques/...yml
    )
    descriptor_id: str
    date: str | None  # YYYY-MM-DD
    techniques: tuple[str, ...]
    description: str
    environment: str
    path: str  # repo-relative log path, e.g. datasets/attack_techniques/T1001/x/x.log
    sourcetype: str
    source: str

    @property
    def channel(self) -> str:
        """Windows channel in lower case, or '' for non Windows sources."""
        src = self.source.strip().lower()
        if src.startswith("xmlwineventlog:"):
            return src.split(":", 1)[1]
        return ""

    @property
    def folder(self) -> str:
        return str(Path(self.descriptor).parent)


def _norm_date(value: Any) -> str | None:
    if isinstance(value, datetime.datetime):
        return value.date().isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, str):
        text = value.strip()[:10]
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return None
        return text
    return None


_TECH_RE = re.compile(r"^T\d{4}(?:\.\d{3})?$")
_MEDIA_PREFIX_RE = re.compile(
    r"^https?://media\.githubusercontent\.com/media/splunk/attack_data/[^/]+/"
)


def _repo_path(raw: str) -> str:
    text = _MEDIA_PREFIX_RE.sub("", raw.strip())
    return text.lstrip("/")


def parse_descriptor(repo_dir: Path, yml_path: Path) -> list[DatasetRef]:
    """Return the log files a descriptor lists (both the current and the old format)."""
    data = yaml.safe_load(yml_path.read_text(encoding="utf-8", errors="replace"))
    if not isinstance(data, dict):
        return []
    rel = yml_path.relative_to(repo_dir).as_posix()
    techniques = tuple(
        sorted(
            {
                str(t).strip().upper()
                for t in (data.get("mitre_technique") or [])
                if _TECH_RE.match(str(t).strip().upper())
            }
        )
    )
    common = {
        "descriptor": rel,
        "descriptor_id": str(data.get("id") or ""),
        "date": _norm_date(data.get("date")),
        "techniques": techniques,
        "description": str(data.get("description") or "").strip(),
        "environment": str(data.get("environment") or ""),
    }
    refs: list[DatasetRef] = []
    for entry in data.get("datasets") or []:
        if not isinstance(entry, dict) or not entry.get("path"):
            continue
        refs.append(
            DatasetRef(
                path=_repo_path(str(entry["path"])),
                sourcetype=str(entry.get("sourcetype") or "").strip(),
                source=str(entry.get("source") or "").strip(),
                **common,
            )
        )
    if not refs and data.get("dataset"):
        # Old format: a URL list and one sourcetype list for the whole folder.
        sourcetypes = [str(s).strip() for s in (data.get("sourcetypes") or [])]
        sourcetype = sourcetypes[0] if len(sourcetypes) == 1 else ""
        for url in data.get("dataset") or []:
            refs.append(
                DatasetRef(
                    path=_repo_path(str(url)),
                    sourcetype=sourcetype,
                    source="",
                    **common,
                )
            )
    return refs


def load_dataset_refs(repo_dir: Path) -> list[DatasetRef]:
    """All dataset references in the checkout, sorted by (path, descriptor).

    A log path listed by both a current descriptor and an ``*_old.yml`` one keeps only
    the current descriptor's entry.
    """
    refs: list[DatasetRef] = []
    for yml in sorted((repo_dir / "datasets").rglob("*.yml")):
        if yml.name == "TEMPLATE.yml":
            continue
        refs.extend(parse_descriptor(repo_dir, yml))
    best: dict[str, DatasetRef] = {}
    for ref in sorted(
        refs, key=lambda r: (r.path, r.descriptor.endswith("_old.yml"), r.descriptor)
    ):
        best.setdefault(ref.path, ref)
    return [best[p] for p in sorted(best)]


# LFS pointers ----------------------------------------------------------------------

_LFS_OID_RE = re.compile(r"^oid sha256:([0-9a-f]{64})$", re.MULTILINE)
_LFS_SIZE_RE = re.compile(r"^size (\d+)$", re.MULTILINE)


def parse_lfs_pointer(text: str) -> tuple[str, int] | None:
    """Return (sha256, size) of a Git LFS pointer file, or None if it is not one."""
    if not text.startswith("version https://git-lfs.github.com/spec/v1"):
        return None
    oid = _LFS_OID_RE.search(text)
    size = _LFS_SIZE_RE.search(text)
    if not oid or not size:
        return None
    return oid.group(1), int(size.group(1))


# Windows event conversion -------------------------------------------------------------

# Sysmon EventID -> (Sigma category, fields kept). Fields follow Sysmon's EventData
# names, which are also the field names Sigma rules for these categories use.
_PROC_FIELDS = (
    "Image",
    "CommandLine",
    "ParentImage",
    "ParentCommandLine",
    "OriginalFileName",
    "CurrentDirectory",
    "User",
    "IntegrityLevel",
    "Description",
    "Product",
    "Company",
)
_REG_FIELDS = ("EventType", "Image", "TargetObject", "Details", "NewName", "User")
_FILE_FIELDS = ("Image", "TargetFilename", "User")
SYSMON_CATEGORIES: dict[int, tuple[str, tuple[str, ...]]] = {
    1: ("process_creation", _PROC_FIELDS),
    11: ("file_event", _FILE_FIELDS),
    12: ("registry_event", _REG_FIELDS),
    13: ("registry_event", _REG_FIELDS),
    14: ("registry_event", _REG_FIELDS),
}
# Longest field value kept. Longer values (mostly encoded PowerShell command lines) are
# cut before any matching, so attack labels, gold rules and scoring all see one text.
MAX_VALUE_CHARS = 2048

_EVENT_RE = re.compile(r"<Event[\s>].*?</Event>", re.DOTALL)
_EVENT_ID_RE = re.compile(r"<EventID(?:\s[^>]*)?>\s*(\d+)\s*</EventID>")
_CHANNEL_RE = re.compile(r"<Channel>([^<]*)</Channel>")
_DATA_RE = re.compile(
    r"<Data Name=['\"]([^'\"]+)['\"]\s*(?:/>|>(.*?)</Data>)", re.DOTALL
)
_ENTITY_RE = re.compile(r"&(#x[0-9a-fA-F]+|#\d+|lt|gt|amp|quot|apos);")
_ENTITIES = {"lt": "<", "gt": ">", "amp": "&", "quot": '"', "apos": "'"}


def _unescape(text: str) -> str:
    def repl(m: re.Match[str]) -> str:
        ent = m.group(1)
        if ent.startswith("#x"):
            return chr(int("0" + ent[1:], 16))
        if ent.startswith("#"):
            return chr(int(ent[1:]))
        return _ENTITIES[ent]

    return _ENTITY_RE.sub(repl, text)


def parse_windows_event(xml: str) -> dict[str, Any] | None:
    """Flatten one ``<Event>`` element into {EventID, Channel, <EventData fields>}.

    Parsed with regular expressions, not an XML parser: the files are untrusted and
    a regex cannot expand entities or follow a DTD.
    """
    m = _EVENT_ID_RE.search(xml)
    if not m:
        return None
    event: dict[str, Any] = {"EventID": int(m.group(1))}
    ch = _CHANNEL_RE.search(xml)
    if ch:
        event["Channel"] = _unescape(ch.group(1))
    for name, value in _DATA_RE.findall(xml):
        event[name] = _unescape(value or "")
    return event


def iter_windows_events(text: str) -> Iterator[dict[str, Any]]:
    """Yield flattened events from a Splunk XmlWinEventLog export."""
    for m in _EVENT_RE.finditer(text):
        event = parse_windows_event(m.group(0))
        if event is not None:
            yield event


def sysmon_category(event: dict[str, Any]) -> str | None:
    spec = SYSMON_CATEGORIES.get(event.get("EventID"))  # type: ignore[arg-type]
    return spec[0] if spec else None


def trim_sysmon_event(event: dict[str, Any]) -> dict[str, Any] | None:
    """Keep EventID and the category's fields; None for EventIDs we do not use."""
    spec = SYSMON_CATEGORIES.get(event.get("EventID"))  # type: ignore[arg-type]
    if spec is None:
        return None
    out: dict[str, Any] = {"EventID": event["EventID"]}
    for name in spec[1]:
        value = event.get(name)
        if value is None or value == "":
            continue
        out[name] = str(value)[:MAX_VALUE_CHARS]
    return out


def load_sysmon_events(log_path: Path) -> list[dict[str, Any]]:
    """Trimmed Sysmon events of the supported categories, in file order."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    events = []
    for event in iter_windows_events(text):
        channel = str(event.get("Channel", "")).lower()
        if channel and channel != SYSMON_CHANNEL:
            continue
        trimmed = trim_sysmon_event(event)
        if trimmed is not None:
            events.append(trimmed)
    return events
