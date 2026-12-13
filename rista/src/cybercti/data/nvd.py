"""NVD CVE, CTID CVE-to-ATT&CK and CISA KEV loaders shared by tasks t01 to t06.

Sources (under ``ctx.source_dir(name)``, fetched by the Stage 3 fetch job):

* ``nvd``: NVD CVE JSON 2.0 yearly feeds ``nvdcve-2.0-<year>.json.gz``. Each feed is
  checked against the sha256 in its ``.meta`` file, which NVD computes over the
  decompressed JSON.
* ``ctid_mappings_explorer``: ``repo/mappings/kev/attack-<ver>/kev-<date>/enterprise``.
  The newest ATT&CK version gives the labels; older sets only date them.
* ``ctid_attack_to_cve``: ``repo/Att&ckToCveMappings.csv`` (older mappings).
* ``cisa_kev``: ``known_exploited_vulnerabilities.json`` (``dateAdded`` per CVE).

Dates. A label's date here is a lower bound on the day it became public. A test item
needs input and label both public on or after the cutoff, so a lower bound at or after
the cutoff is enough; a lower bound before the cutoff sends the item to train or dev,
which is harmless. NVD labels (CWE, CVSS) come with or after the CVE record, so their
bound is the published day. A Mappings Explorer label's bound is the latest of the CVE
published day, its KEV ``dateAdded`` and the ``creation_date`` of the oldest mapping set
that lists at least one of the label's techniques for that CVE and mapping type. The
scorer accepts every listed technique, so one of them public in an older set (even when
the set has since grown or shrunk) makes the item answerable from that set.
attack_to_cve has no per-file date (shallow clone), but a CVE cannot be mapped before
it is published, so its bound is the published day as well.

One date per CVE. ``cve_date`` is the latest bound over every label the CVE has. All
six tasks pass it to ``ctx.split_for``, so a CVE lands in one split across t01 to t06.
When a CVE is test only because of a later label (for example an old CVE first mapped
in a 2025 set), its other tasks' labels were public before the cutoff: those items are
dropped, not emitted as test (``plan_split``).
"""

from __future__ import annotations

import csv
import datetime
import glob
import gzip
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from cybercti.catalogs import parse_cvss31, parse_cvss40
from cybercti.catalogs.cvss import _CVSS31_BASE_REQUIRED, _CVSS40_BASE_REQUIRED
from cybercti.data.config import GenContext
from cybercti.schema import ChatMessage, Item, ItemMeta, Split, canonical_answer_json

NVD_SOURCE = "nvd"
ME_SOURCE = "ctid_mappings_explorer"
A2C_SOURCE = "ctid_attack_to_cve"
KEV_SOURCE = "cisa_kev"

NVD_LICENSE = "CVE Terms of Use (CVE text); NVD data (US government, public)"
CTID_LICENSE = "Apache-2.0 (CTID labels); CVE Terms of Use (CVE text)"

NVD_ANALYST = "nvd@nist.gov"
MIN_WORDS = 10
MAPPING_TYPES = ("exploitation_technique", "primary_impact", "secondary_impact")
_A2C_COLUMNS = {
    "exploitation_technique": "Exploitation Technique",
    "primary_impact": "Primary Impact",
    "secondary_impact": "Secondary Impact",
}

_CVE_ID_RE = re.compile(r"^CVE-\d{4}-\d{4,}$")
_CWE_VALUE_RE = re.compile(r"^CWE-(\d+)$")
_WS_RE = re.compile(r"\s+")

# --------------------------------------------------------------------------------------
# Text cleaning
# --------------------------------------------------------------------------------------

# Any CVSS vector, with or without the CVSS:x.y/ prefix (v2, v3.x and v4.0 forms).
# Some CNAs put spaces around a slash ("AV:N/AC:L/AT:N/PR:N/UI:N / VC:H/VI:H").
_CVSS_VECTOR_RE = re.compile(
    r"\(?\s*(?:CVSS:\d\.\d\s*/\s*)?\bAV:[NALP]"
    r"(?:\s*/\s*[A-Za-z]{1,3}:[A-Za-z]{1,2})+\s*\)?"
)
_CVSS_PREFIX_RE = re.compile(r"\bCVSS:\d\.\d/\S*")
# "CVSS v3.0 Base Score 9.8 (Confidentiality, Integrity and Availability impacts)",
# "a CVSS score of 7.5", "CVSSv3 Score: 9.8", "CVSS 4.0 base score 8.7".
_CVSS_VER = r"(?:v(?:ersion)?\.?\s*)?(?:\d(?:\.\d)?)?"
_CVSS_SCORE_RE = re.compile(
    r"(?:\b(?:a|an|estimated|the)\s+)*\bCVSS\s*"
    + _CVSS_VER
    + r"\s*(?:base\s+)?(?:score\s*)?"
    r"(?:of|is|:|=)?\s*\(?\s*\d{1,2}(?:\.\d)?(?:\s*/\s*10(?:\.0)?)?"
    r"(?:\s*(?:critical|high|medium|low|none))?\s*\)?(?:\s*\([^()]*\))?",
    re.IGNORECASE,
)
# Leftover labels such as "CVSS Vector:" once the vector itself is gone.
_CVSS_LABEL_RE = re.compile(
    r"\bCVSS\s*" + _CVSS_VER + r"\s*(?:base\s+)?vector(?:\s*string)?\s*[:=]?",
    re.IGNORECASE,
)
# Metric fragments some CNAs quote in prose, such as "(SC:N/SI:N/SA:N)" or "(AU:Y)".
_CVSS_METRIC = r"(?:AV|AC|AT|PR|UI|S|C|I|A|VC|VI|VA|SC|SI|SA|E|AU|R|V|RE|U|RL|RC|Au)"
_CVSS_FRAGMENT_RE = re.compile(
    r"\(\s*" + _CVSS_METRIC + r":[A-Z](?:\s*/\s*" + _CVSS_METRIC + r":[A-Z])*\s*\)"
)
# Metrics outside parentheses: in backticks ("`AC:H`"), two-letter metrics on their own
# ("as AT:P"), and slash chains even with a typo ("VVC:N/VI:H/VA:H").
_CVSS_LOOSE_METRIC_RE = re.compile(
    r"`\s*" + _CVSS_METRIC + r":[A-Z]\s*`"
    r"|(?<![\w/:])(?:AV|AC|AT|PR|UI|VC|VI|VA|SC|SI|SA|AU|RE|RL|RC):[A-Z](?![\w:])"
    r"|(?<![\w/:])[A-Z]{1,3}:[A-Z](?:\s*/\s*[A-Z]{1,3}:[A-Z])+(?![\w:])"
)
# Scores without the word CVSS: "Concrete CMS security team ranked this 5.8 with
# vector", "gave this a rank of 5.9", and "Severity: medium (5.8)".
_RANKED_SCORE_RE = re.compile(
    r"\b(?:has\s+)?(?:ranked|rated|scored|gave)\s+this\s+(?:vulnerability\s+|issue\s+)?"
    r"(?:an?\s+)?(?:(?:rank|score|rating)\s+of\s+)?\d{1,2}(?:\.\d)?(?!\d)"
    r"(?:\s*with\b(?:\s*(?:CVSS\s*)?vector\b\s*[:.]?)?)?",
    re.IGNORECASE,
)
_SEVERITY_NUMBER_RE = re.compile(
    r"\b((?:critical|high|medium|moderate|low))\s*\(\s*\d{1,2}\.\d\s*\)", re.IGNORECASE
)
# A score with its severity, as in "vector: (4.6, Medium)", wherever it is left.
_CVSS_SEVERITY_PAIR_RE = re.compile(
    r"\(\s*\d{1,2}\.\d\s*,\s*(?:critical|high|medium|low|none)\s*\)", re.IGNORECASE
)
_TECHNIQUE_ID_RE = re.compile(r"\(?\s*\bT1\d{3}(?:\.\d{3})?\b\s*\)?")
_ATTACK_CONTEXT_RE = re.compile(r"ATT&CK|MITRE ATT|\bTA00\d\d\b")
# Old CWE names carried an alias, as in "... Generation ('Cross-site Scripting')" or
# "Server-Side Request Forgery (SSRF)"; current names do not, so the alias is removed
# together with the name.
_CWE_NAME_ALIAS = r"(?:\s*\((?:'[^'()]{1,60}'|\"[^\"()]{1,60}\"|[A-Z]{2,6})\))?"
# No \b around the ID: NVD has text such as "version 3.0.10-95.51.1CWE-312:" and file
# names such as "Patch_CWE502_20260316.zip".
# Separators seen in NVD text: "-", "_", a space, Unicode hyphens and dashes
# ("CWE‑502"), and spaces around a hyphen ("CWE - 401").
_CWE_ID_TEXT_RE = re.compile(
    r"(?<![A-Za-z])CWE\s*[-_\u2010\u2011\u2012\u2013\u2014 ]?\s*\d+(?!\d)\s*:?",
    re.IGNORECASE,
)
# CWE definition pages name the ID: "https://cwe.mitre.org/data/definitions/416.html".
_CWE_URL_RE = re.compile(
    r"(?:https?://)?cwe\.mitre\.org/data/definitions/\d+(?:\.html?)?", re.IGNORECASE
)
# A sentence that still names a CVSS score after the patterns above, such as "The
# CVSS score is adjusted to 9.8 in single-tenant deployments", is dropped whole.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_SCORE_NUMBER_RE = re.compile(r"(?<![\d./#])(?:10(?:\.0)?|\d\.\d)(?!\d|\.\d)")
_CVSS_SCORE_WORDS_RE = re.compile(
    r"\bcvss\b.*\bscor(?:e|es|ing)\b|\bscor(?:e|es|ing)\b.*\bcvss\b", re.IGNORECASE
)
_EMPTY_BRACKETS_RE = re.compile(r"\(\s*[,;:]?\s*\)|\[\s*[,;:]?\s*\]")
_SPACE_PUNCT_RE = re.compile(r"\s+([.,;:)\]])")
_OPEN_SPACE_RE = re.compile(r"([(\[])\s+")
_PAREN_COMMA_RE = re.compile(r"\(\s*[,;]\s*|\s*[,;]\s*\)")
_DOUBLE_PUNCT_RE = re.compile(r"([.,;:])(?:\s*[.,;:])+")
# Punctuation that can sit right before or after a CWE name in a description.
_NAME_EDGE_PUNCT = "\"'“”‘’()[]{}<>*`/"
_NAME_MARK = "\x00"
_QUOTED_MARK_RE = re.compile(
    "|".join(
        re.escape(a) + r"\s*\x00\s*" + re.escape(b)
        for a, b in (
            ('"', '"'),
            ("“", "”"),
            ("‘", "’"),
            ("'", "'"),
            ("`", "`"),
            ("**", "**"),
        )
    )
)


def _tidy(text: str) -> str:
    text = _WS_RE.sub(" ", text).strip()
    for _ in range(2):
        text = _PAREN_COMMA_RE.sub(lambda m: "(" if "(" in m.group(0) else ")", text)
        text = _EMPTY_BRACKETS_RE.sub("", text)
        text = _OPEN_SPACE_RE.sub(r"\1", text)
        text = _SPACE_PUNCT_RE.sub(r"\1", text)
        text = _DOUBLE_PUNCT_RE.sub(r"\1", text)
        text = _WS_RE.sub(" ", text).strip()
    return text.lstrip(".,;: ")


def strip_cvss(text: str) -> str:
    """Remove CVSS vectors, scores and vector labels (they give t05/t06 away)."""
    text = _CVSS_VECTOR_RE.sub(" ", text)
    text = _CVSS_PREFIX_RE.sub(" ", text)
    # Labels before scores: in "CVSS v3.1 vector:" the score pattern would read "3.1" as
    # a score and leave "vector:" behind.
    text = _CVSS_LABEL_RE.sub(" ", text)
    text = _CVSS_SCORE_RE.sub(" ", text)
    text = _CVSS_FRAGMENT_RE.sub(" ", text)
    text = _CVSS_SEVERITY_PAIR_RE.sub(" ", text)
    text = _CVSS_LOOSE_METRIC_RE.sub(" ", text)
    text = _RANKED_SCORE_RE.sub(" ", text)
    text = _SEVERITY_NUMBER_RE.sub(r"\1", text)
    text = _tidy(text)
    if "cvss" in text.lower():
        sentences = _SENTENCE_SPLIT_RE.split(text)
        kept = [
            s
            for s in sentences
            if not (_CVSS_SCORE_WORDS_RE.search(s) and _SCORE_NUMBER_RE.search(s))
        ]
        if len(kept) != len(sentences):
            text = _tidy(" ".join(kept))
    return text


def strip_technique_ids(text: str) -> str:
    """Remove ATT&CK technique IDs (for t01 to t03) when the text refers to ATT&CK.

    Without an ATT&CK reference, strings like "T1387" in NVD text are kernel log
    thread IDs or product models, so the text is left alone.
    """
    if not _ATTACK_CONTEXT_RE.search(text):
        return text
    return _tidy(_TECHNIQUE_ID_RE.sub(" ", text))


def clean_description(text: str) -> str:
    """Base cleaning used by every CVE task: whitespace and CVSS strings."""
    return strip_cvss(text)


def word_count(text: str) -> int:
    return len(text.split())


class CweNameStripper:
    """Remove CWE IDs and verbatim CWE names from text (for t04).

    Names match case-sensitively and as whole words, longest first. Case-sensitive
    matching removes template labels such as "Improper Neutralization of Input During
    Web Page Generation ('Cross-site Scripting') vulnerability in ..." or "Missing
    Authorization vulnerability in ..." but keeps ordinary prose such as "a use after
    free in Blink". Names of one word are kept.
    """

    def __init__(self, names: list[str], *, min_words: int = 2) -> None:
        kept = sorted(
            {n.strip() for n in names if len(n.split()) >= min_words},
            key=lambda n: (-len(n), n),
        )
        self.names = tuple(kept)
        by_first: dict[str, list[str]] = defaultdict(list)
        for name in kept:
            by_first[name.split()[0]].append(name)
        self._by_first = {k: tuple(v) for k, v in by_first.items()}
        self._patterns: dict[str, re.Pattern[str]] = {}

    def _pattern(self, name: str) -> re.Pattern[str]:
        pat = self._patterns.get(name)
        if pat is None:
            if len(name.split()) >= 3:
                # Long names are specific enough to match glued to other words, as in
                # "aServer-Side Request Forgery" or "Heap-based Buffer Overflowvulnerability".
                pat = re.compile(re.escape(name) + r"(?:es|s)?" + _CWE_NAME_ALIAS)
            else:
                pat = re.compile(
                    r"(?<![\w-])"
                    + re.escape(name)
                    + r"(?:s|es)?(?![\w-])"
                    + _CWE_NAME_ALIAS
                )
            self._patterns[name] = pat
        return pat

    def find_names(self, text: str) -> list[str]:
        # Raw tokens keep first words such as "Permissions,"; stripped tokens find
        # names right after a quote, bracket or slash, as in "(Cross-Site Request
        # Forgery)" or "XSS/Cross-Site Request Forgery". Extra words cost nothing:
        # the name pattern below decides.
        raw = text.split()
        words = set(raw)
        for w in raw:
            for part in (w, *re.split(r"[/(]", w)):
                part = part.strip(_NAME_EDGE_PUNCT)
                words.add(part)
                # "aServer-Side": a first word glued after lowercase letters.
                words.add(re.sub(r"^[a-z]+(?=[A-Z])", "", part))
        out: list[str] = []
        for first in sorted(words & self._by_first.keys()):
            for name in self._by_first[first]:
                if name in text and self._pattern(name).search(text):
                    out.append(name)
        return sorted(set(out), key=lambda n: (-len(n), n))

    def clean(self, text: str) -> str:
        text = _CWE_URL_RE.sub(" ", text)
        text = _tidy(_CWE_ID_TEXT_RE.sub(" ", text))
        names = self.find_names(text)
        if names:
            # Mark each removed name, then drop quotes that only wrapped it, so
            # '“Name” vulnerability' does not become '“ ” vulnerability'.
            for name in names:
                text = self._pattern(name).sub(_NAME_MARK, text)
            text = _QUOTED_MARK_RE.sub(" ", text).replace(_NAME_MARK, " ")
        return _tidy(text)


@lru_cache(maxsize=4)
def load_cwe_names(cwe_xml: str) -> tuple[str, ...]:
    """Names of every non-deprecated CWE weakness, category and grouping in the XML.

    CWE 4.x has ``Category`` elements; CWE 5.0 replaced them with ``Grouping``.
    """
    names: set[str] = set()
    for _, elem in ET.iterparse(cwe_xml, events=("end",)):
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag in ("Weakness", "Category", "Grouping"):
            name = elem.attrib.get("Name", "").strip()
            status = elem.attrib.get("Status", "")
            if (
                name
                and status != "Deprecated"
                and not name.upper().startswith("DEPRECATED")
            ):
                names.add(name)
            elem.clear()
    return tuple(sorted(names))


# --------------------------------------------------------------------------------------
# NVD
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SourcedValue:
    """One label value from NVD with who supplied it.

    ``kind`` is ``nvd`` (NVD analyst), ``cna`` (the record's CNA) or ``adp`` (another
    provider such as CISA-ADP). ``type`` is NVD's Primary or Secondary flag.
    """

    source: str
    kind: str
    type: str
    value: str


@dataclass(frozen=True)
class CveRecord:
    cve_id: str
    published: str
    status: str
    source_identifier: str
    description: str
    cwes: tuple[SourcedValue, ...]
    cvss31: tuple[SourcedValue, ...]
    cvss40: tuple[SourcedValue, ...]
    has_cvss30: bool


@dataclass
class NvdLoad:
    records: dict[str, CveRecord]
    stats: dict[str, Any] = field(default_factory=dict)


def _kind(source: str, cna: str) -> str:
    if source == NVD_ANALYST:
        return "nvd"
    if source == cna:
        return "cna"
    return "adp"


def base_vector(vector: str, version: str) -> str | None:
    """Return ``vector`` reduced to its base metrics in canonical order, or None."""
    vec = parse_cvss31(vector) if version == "3.1" else parse_cvss40(vector)
    if vec is None:
        return None
    required = _CVSS31_BASE_REQUIRED if version == "3.1" else _CVSS40_BASE_REQUIRED
    out = f"CVSS:{version}/" + "/".join(f"{k}:{vec.metrics[k]}" for k in required)
    check = parse_cvss31(out) if version == "3.1" else parse_cvss40(out)
    return out if check is not None else None


def _drop_reason(cve: dict[str, Any], text: str) -> str | None:
    status = str(cve.get("vulnStatus", ""))
    if status == "Rejected" or text.startswith("** REJECT"):
        return "rejected"
    if "** RESERVED" in text:
        return "reserved"
    tags = {
        t for tag in cve.get("cveTags", []) or [] for t in tag.get("tags", []) or []
    }
    if "disputed" in tags or "** DISPUTED" in text:
        return "disputed"
    return None


def parse_nvd_cve(cve: dict[str, Any]) -> tuple[CveRecord | None, str | None]:
    """Turn one NVD ``cve`` object into a CveRecord, or return a drop reason."""
    cve_id = str(cve.get("id", ""))
    if not _CVE_ID_RE.match(cve_id):
        return None, "bad_id"
    en = [
        d.get("value", "")
        for d in cve.get("descriptions", []) or []
        if d.get("lang") == "en"
    ]
    raw = _WS_RE.sub(" ", en[0]).strip() if en else ""
    if not raw:
        return None, "no_english_description"
    reason = _drop_reason(cve, raw)
    if reason:
        return None, reason
    text = clean_description(raw)
    if word_count(text) < MIN_WORDS:
        return None, "short_description"
    cna = str(cve.get("sourceIdentifier", ""))
    cwes: list[SourcedValue] = []
    for weak in cve.get("weaknesses", []) or []:
        src = str(weak.get("source", ""))
        for desc in weak.get("description", []) or []:
            val = str(desc.get("value", "")).strip()
            if _CWE_VALUE_RE.match(val):
                cwes.append(
                    SourcedValue(src, _kind(src, cna), str(weak.get("type", "")), val)
                )
    metrics = cve.get("metrics", {}) or {}
    v31: list[SourcedValue] = []
    for m in metrics.get("cvssMetricV31", []) or []:
        src = str(m.get("source", ""))
        vec = base_vector(str(m.get("cvssData", {}).get("vectorString", "")), "3.1")
        if vec:
            v31.append(SourcedValue(src, _kind(src, cna), str(m.get("type", "")), vec))
    v40: list[SourcedValue] = []
    for m in metrics.get("cvssMetricV40", []) or []:
        src = str(m.get("source", ""))
        vec = base_vector(str(m.get("cvssData", {}).get("vectorString", "")), "4.0")
        if vec:
            v40.append(SourcedValue(src, _kind(src, cna), str(m.get("type", "")), vec))
    rec = CveRecord(
        cve_id=cve_id,
        published=str(cve.get("published", ""))[:10],
        status=str(cve.get("vulnStatus", "")),
        source_identifier=cna,
        description=text,
        cwes=tuple(cwes),
        cvss31=tuple(v31),
        cvss40=tuple(v40),
        has_cvss30=bool(metrics.get("cvssMetricV30")),
    )
    datetime.date.fromisoformat(rec.published)
    return rec, None


def _meta_sha256(meta_path: Path) -> str:
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("sha256:"):
            return line.split(":", 1)[1].strip().lower()
    raise ValueError(f"no sha256 in {meta_path}")


def nvd_feed_paths(nvd_dir: Path) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(str(nvd_dir / "nvdcve-2.0-*.json.gz")))


@lru_cache(maxsize=2)
def _load_nvd_cached(nvd_dir: str) -> NvdLoad:
    root = Path(nvd_dir)
    if not (root / "FETCH.txt").exists():
        raise FileNotFoundError(
            f"{root}/FETCH.txt missing: the NVD fetch has not finished"
        )
    paths = nvd_feed_paths(root)
    if not paths:
        raise FileNotFoundError(f"no NVD feeds under {root}")
    records: dict[str, CveRecord] = {}
    drops: Counter[str] = Counter()
    total = 0
    feeds: dict[str, str] = {}
    for path in paths:
        raw = gzip.decompress(path.read_bytes())
        digest = hashlib.sha256(raw).hexdigest()
        meta = path.with_name(path.name.replace(".json.gz", ".meta"))
        want = _meta_sha256(meta)
        if digest != want:
            raise ValueError(f"sha256 mismatch for {path.name}: {digest} != {want}")
        feeds[path.name] = digest
        data = json.loads(raw)
        del raw
        for vuln in data.get("vulnerabilities", []):
            total += 1
            rec, reason = parse_nvd_cve(vuln.get("cve", {}))
            if rec is None:
                drops[reason or "unknown"] += 1
                continue
            if rec.cve_id in records:
                drops["duplicate_id"] += 1
                continue
            records[rec.cve_id] = rec
        del data
        print(f"nvd: {path.name} -> {len(records)} kept", file=sys.stderr, flush=True)
    stats = {
        "total": total,
        "kept": len(records),
        "dropped": dict(sorted(drops.items())),
    }
    print(f"nvd: {stats}", file=sys.stderr, flush=True)
    return NvdLoad(records=records, stats={**stats, "feeds_sha256": feeds})


def load_nvd(ctx: GenContext) -> NvdLoad:
    """Load every eligible NVD record (cached per process and source directory)."""
    return _load_nvd_cached(str(ctx.source_dir(NVD_SOURCE)))


# --------------------------------------------------------------------------------------
# ATT&CK technique resolution
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TechniqueResolver:
    """Map technique IDs from older ATT&CK versions to the catalog in use.

    Active IDs map to themselves; revoked IDs follow ``revoked-by`` to an active
    technique; deprecated, unknown (mobile, ICS) and malformed IDs map to None.
    """

    status: dict[str, str]
    revoked_to: dict[str, str]
    names: dict[str, str]

    def resolve(self, raw: str) -> tuple[str | None, str]:
        tid = raw.strip().rstrip(".").upper()
        if not re.fullmatch(r"T\d{4}(?:\.\d{3})?", tid):
            return None, "malformed"
        state = self.status.get(tid)
        if state == "active":
            return tid, "active"
        if state == "revoked":
            seen = {tid}
            cur = tid
            while cur in self.revoked_to:
                cur = self.revoked_to[cur]
                if cur in seen:
                    break
                seen.add(cur)
                if self.status.get(cur) == "active":
                    return cur, "revoked_remapped"
            return None, "revoked_unresolved"
        if state == "deprecated":
            return None, "deprecated"
        return None, "not_in_enterprise"


@lru_cache(maxsize=2)
def _resolver_cached(stix_path: str) -> TechniqueResolver:
    bundle = json.loads(Path(stix_path).read_text(encoding="utf-8"))
    stix_to_tid: dict[str, str] = {}
    status: dict[str, str] = {}
    names: dict[str, str] = {}
    for obj in bundle.get("objects", []):
        if obj.get("type") != "attack-pattern":
            continue
        tid = next(
            (
                str(r["external_id"]).upper()
                for r in obj.get("external_references", []) or []
                if r.get("source_name") == "mitre-attack" and r.get("external_id")
            ),
            None,
        )
        if not tid:
            continue
        stix_to_tid[str(obj["id"])] = tid
        if obj.get("revoked"):
            state = "revoked"
        elif obj.get("x_mitre_deprecated"):
            state = "deprecated"
        else:
            state = "active"
            names[tid] = str(obj.get("name", tid))
        # Several STIX objects can share an ID across versions; active wins.
        if status.get(tid) != "active":
            status[tid] = state
    revoked_to: dict[str, str] = {}
    for obj in bundle.get("objects", []):
        if (
            obj.get("type") == "relationship"
            and obj.get("relationship_type") == "revoked-by"
        ):
            src = stix_to_tid.get(str(obj.get("source_ref", "")))
            dst = stix_to_tid.get(str(obj.get("target_ref", "")))
            if src and dst and src != dst:
                revoked_to[src] = dst
    return TechniqueResolver(status=status, revoked_to=revoked_to, names=names)


def load_technique_resolver(ctx: GenContext) -> TechniqueResolver:
    return _resolver_cached(str(ctx.catalog_dir / "attack" / "enterprise-attack.json"))


# --------------------------------------------------------------------------------------
# CTID labels and KEV
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CtidLabel:
    """Techniques of one mapping type for one CVE, in source order."""

    techniques: tuple[str, ...]
    date_floor: str | None  # lower bound on the public day, besides published and KEV
    raw: tuple[str, ...]


@dataclass
class CtidLoad:
    labels: dict[str, dict[str, CtidLabel]]  # cve -> mapping type -> label
    source: dict[str, str]  # cve -> source name
    info: dict[str, Any] = field(default_factory=dict)


def _version_key(name: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", name))


def _us_date(value: str) -> str:
    return datetime.datetime.strptime(value.strip(), "%m/%d/%Y").date().isoformat()


def _kev_dir_date(name: str) -> str:
    """``kev-MM.DD.YYYY`` as an ISO date, or "" when the name has another form."""
    m = re.fullmatch(r"kev-(\d{2})\.(\d{2})\.(\d{4})", name)
    if not m:
        return ""
    month, day, year = m.groups()
    return datetime.date(int(year), int(month), int(day)).isoformat()


def mapping_explorer_sets(repo: Path) -> list[tuple[str, Path]]:
    """Enterprise KEV mapping files as ``(creation_date, path)``, newest last.

    Sorted by ATT&CK version, then by the date in the ``kev-MM.DD.YYYY`` directory
    name (string order puts 12.01.2024 after 02.13.2025), then by path.
    """
    out = []
    for path in glob.glob(
        str(repo / "mappings" / "kev" / "attack-*" / "*" / "enterprise" / "*.json")
    ):
        p = Path(path)
        attack_dir = p.parents[2].name
        out.append((_version_key(attack_dir), _kev_dir_date(p.parents[1].name), p))
    out.sort(key=lambda t: (t[0], t[1], str(t[2])))
    result = []
    for _, _, p in out:
        meta = json.loads(p.read_text(encoding="utf-8"))["metadata"]
        result.append((_us_date(meta["creation_date"]), p))
    return result


def _read_me_file(path: Path, resolver: TechniqueResolver, counts: Counter[str]):
    data = json.loads(path.read_text(encoding="utf-8"))
    per: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    raw: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for obj in data["mapping_objects"]:
        cve = str(obj.get("capability_id", ""))
        mtype = str(obj.get("mapping_type", ""))
        if mtype not in MAPPING_TYPES or not _CVE_ID_RE.match(cve):
            counts[f"skip_type_{mtype}"] += 1
            continue
        tid_raw = str(obj.get("attack_object_id") or "")
        raw[cve][mtype].append(tid_raw)
        tid, how = resolver.resolve(tid_raw)
        counts[how] += 1
        if tid and tid not in per[cve][mtype]:
            per[cve][mtype].append(tid)
    return data["metadata"], per, raw


def load_ctid(ctx: GenContext) -> CtidLoad:
    """Labels from Mappings Explorer (newest set) plus attack_to_cve for other CVEs."""
    resolver = load_technique_resolver(ctx)
    repo = ctx.source_dir(ME_SOURCE) / "repo"
    sets = mapping_explorer_sets(repo)
    if not sets:
        raise FileNotFoundError(f"no Mappings Explorer KEV files under {repo}")
    me_counts: Counter[str] = Counter()
    parsed = []
    for created, path in sets:
        counts: Counter[str] = Counter()
        meta, per, raw = _read_me_file(path, resolver, counts)
        parsed.append((created, path, meta, per, raw))
        if path == sets[-1][1]:
            me_counts = counts
    newest_created, newest_path, newest_meta, newest, newest_raw = parsed[-1]
    labels: dict[str, dict[str, CtidLabel]] = {}
    source: dict[str, str] = {}
    for cve in sorted(newest):
        out: dict[str, CtidLabel] = {}
        for mtype in MAPPING_TYPES:
            techs = newest[cve].get(mtype, [])
            if not techs:
                continue
            # Any older set that already listed one of these techniques for this CVE
            # and type made an accepted answer public, whatever else it listed.
            floor = newest_created
            for created, _, _, per, _ in parsed[:-1]:
                if set(per.get(cve, {}).get(mtype, [])) & set(techs):
                    floor = min(floor, created)
            out[mtype] = CtidLabel(tuple(techs), floor, tuple(newest_raw[cve][mtype]))
        if out:
            labels[cve] = out
            source[cve] = ME_SOURCE

    a2c_path = ctx.source_dir(A2C_SOURCE) / "repo" / "Att&ckToCveMappings.csv"
    a2c_counts: Counter[str] = Counter()
    if a2c_path.exists():
        with a2c_path.open(encoding="utf-8-sig", newline="") as fh:
            rows = sorted(
                csv.DictReader(fh), key=lambda r: (r["CVE ID"].strip(), r["Phase"])
            )
        for row in rows:
            cve = row["CVE ID"].strip()
            if not _CVE_ID_RE.match(cve):
                a2c_counts["bad_cve_id"] += 1
                continue
            if source.get(cve) == ME_SOURCE:
                a2c_counts["cve_in_mappings_explorer"] += 1
                continue
            out = labels.setdefault(cve, {})
            for mtype, col in _A2C_COLUMNS.items():
                raws = [
                    t
                    for t in re.split(r"[;,\s]+", row.get(col, "") or "")
                    if t.strip(" .")
                ]
                techs: list[str] = []
                for t in raws:
                    tid, how = resolver.resolve(t)
                    a2c_counts[how] += 1
                    if tid and tid not in techs:
                        techs.append(tid)
                if techs:
                    prev = out.get(mtype)
                    if prev is not None:
                        a2c_counts["duplicate_row_merged"] += 1
                        techs = list(dict.fromkeys([*prev.techniques, *techs]))
                    out[mtype] = CtidLabel(tuple(techs), None, tuple(raws))
            if out:
                source[cve] = A2C_SOURCE
            else:
                labels.pop(cve, None)
    info = {
        "mappings_explorer_file": str(newest_path.relative_to(repo)),
        "mappings_explorer_attack_version": newest_meta.get("attack_version"),
        "mappings_explorer_creation_date": newest_created,
        "mappings_explorer_last_update": newest_meta.get("last_update"),
        "older_sets": [str(p.relative_to(repo)) for _, p, *_ in parsed[:-1]],
        "mappings_explorer_technique_resolution": dict(sorted(me_counts.items())),
        "attack_to_cve_technique_resolution": dict(sorted(a2c_counts.items())),
        "cves_mappings_explorer": sum(1 for s in source.values() if s == ME_SOURCE),
        "cves_attack_to_cve": sum(1 for s in source.values() if s == A2C_SOURCE),
    }
    return CtidLoad(labels=labels, source=source, info=info)


def load_kev_dates(ctx: GenContext) -> dict[str, str]:
    path = ctx.source_dir(KEV_SOURCE) / "known_exploited_vulnerabilities.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for vuln in data.get("vulnerabilities", []):
        cve = str(vuln.get("cveID", ""))
        added = str(vuln.get("dateAdded", ""))[:10]
        if _CVE_ID_RE.match(cve) and added:
            datetime.date.fromisoformat(added)
            out[cve] = added
    return out


# --------------------------------------------------------------------------------------
# Shared split plan and item builder
# --------------------------------------------------------------------------------------


@dataclass
class CveCorpus:
    """Everything t01 to t06 need, loaded once per process."""

    nvd: NvdLoad
    ctid: CtidLoad
    kev: dict[str, str]
    resolver: TechniqueResolver

    def ctid_label_date(self, cve_id: str, mtype: str) -> str:
        """Lower bound on the public day of one CTID label (with published and KEV)."""
        rec = self.nvd.records[cve_id]
        label = self.ctid.labels[cve_id][mtype]
        dates = [rec.published]
        if label.date_floor:
            dates.append(label.date_floor)
            if cve_id in self.kev:
                dates.append(self.kev[cve_id])
        return max(dates)

    def cve_date(self, cve_id: str) -> str:
        """The latest label date over every label of the CVE (one split per CVE)."""
        rec = self.nvd.records[cve_id]
        dates = [rec.published]
        for mtype in self.ctid.labels.get(cve_id, {}):
            dates.append(self.ctid_label_date(cve_id, mtype))
        return max(dates)


_CORPUS_CACHE: dict[tuple[str, str], CveCorpus] = {}


def load_corpus(ctx: GenContext) -> CveCorpus:
    key = (str(ctx.raw_dir), str(ctx.catalog_dir))
    corpus = _CORPUS_CACHE.get(key)
    if corpus is None:
        corpus = CveCorpus(
            nvd=load_nvd(ctx),
            ctid=load_ctid(ctx),
            kev=load_kev_dates(ctx),
            resolver=load_technique_resolver(ctx),
        )
        _CORPUS_CACHE.clear()
        _CORPUS_CACHE[key] = corpus
    return corpus


def plan_split(
    ctx: GenContext, corpus: CveCorpus, cve_id: str, task_date: str
) -> tuple[Split, str] | None:
    """Return ``(split, meta_date)`` for one item, or None to drop it.

    The split comes from the CVE-level date. A test CVE's item whose own label was
    public before the cutoff is dropped, since the base model may have seen it.
    """
    cve_date = corpus.cve_date(cve_id)
    split = ctx.split_for(cve_id, cve_date)
    if split == "test" and not ctx.is_post_cutoff(task_date):
        return None
    return split, cve_date


def user_prompt(
    cve_id: str, description: str, question: str, reply_format: str, extra: str = ""
) -> str:
    parts = [f"CVE ID: {cve_id}", f"Description: {description}"]
    if extra:
        parts.append(extra)
    parts.append("")
    parts.append(question)
    parts.append(f"Output JSON format: {reply_format}")
    return "\n".join(parts)


def make_item(
    *,
    task: str,
    split: Split,
    cve_id: str,
    system: str,
    user: str,
    answer: dict[str, Any],
    source: str,
    license: str,
    date: str,
    generator_version: str,
    extra: dict[str, Any],
) -> Item:
    return Item(
        id=f"{task}_{split}_{cve_id}",
        task=task,
        split=split,
        prompt=[
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user),
        ],
        answer=canonical_answer_json(answer),
        meta=ItemMeta(
            source=source,
            source_id=cve_id,
            date=date,
            license=license,
            generator_version=generator_version,
            train_ok=split != "test",
            extra=extra,
        ),
    )


def sorted_cve_ids(ids) -> list[str]:
    """CVE IDs in (year, number) order, so output order is stable and readable."""

    def key(c: str) -> tuple[int, int, str]:
        _, year, num = c.split("-", 2)
        return int(year), int(num), c

    return sorted(ids, key=key)


def log_stats(task: str, counts: Counter[str] | dict[str, Any]) -> None:
    print(f"{task}: {dict(sorted(dict(counts).items()))}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------
# t01 to t03: CVE to ATT&CK technique (CTID labels)
# --------------------------------------------------------------------------------------

TECHNIQUE_SYSTEM_BASE = (
    "You are a cyber threat intelligence analyst. You map vulnerabilities to MITRE "
    "ATT&CK Enterprise techniques following the CTID CVE-to-ATT&CK methodology. "
)
TECHNIQUE_REPLY = '{"technique": "Txxxx.xxx"}'


def technique_items(
    ctx: GenContext,
    *,
    task: str,
    mapping_type: str,
    system: str,
    question: str,
    generator_version: str,
    with_primary: bool = False,
) -> list[Item]:
    """Items for one CTID mapping type; the first listed technique is the gold answer.

    Every other technique CTID lists for the same CVE and mapping type goes to
    ``meta.extra.valid_techniques``, which the technique scorer accepts as equally
    correct. With ``with_primary`` (t03) the prompt shows the primary impact
    techniques, and any of them listed again as secondary impact is removed from gold.
    """
    corpus = load_corpus(ctx)
    names = corpus.resolver.names
    counts: Counter[str] = Counter()
    items: list[Item] = []
    for cve_id in sorted_cve_ids(corpus.ctid.labels):
        labels = corpus.ctid.labels[cve_id]
        if mapping_type not in labels:
            counts["no_label_of_this_type"] += 1
            continue
        rec = corpus.nvd.records.get(cve_id)
        if rec is None:
            counts["cve_not_eligible_in_nvd"] += 1
            continue
        gold = list(labels[mapping_type].techniques)
        task_date = corpus.ctid_label_date(cve_id, mapping_type)
        extra_line = ""
        primary: list[str] = []
        if with_primary:
            if "primary_impact" not in labels:
                counts["no_primary_impact"] += 1
                continue
            primary = list(labels["primary_impact"].techniques)
            # A secondary equal to a primary, or the parent of one (secondary T1059
            # with primary T1059.007), would be a copy of the prompt.
            shown = set(primary) | {t.split(".", 1)[0] for t in primary}
            removed = [t for t in gold if t in shown]
            if removed:
                counts["secondary_equal_or_parent_of_primary_removed"] += len(removed)
                gold = [t for t in gold if t not in shown]
            if not gold:
                counts["no_secondary_left"] += 1
                continue
            task_date = max(task_date, corpus.ctid_label_date(cve_id, "primary_impact"))
            extra_line = "Primary impact technique(s): " + "; ".join(
                f"{t} ({names.get(t, t)})" for t in primary
            )
        plan = plan_split(ctx, corpus, cve_id, task_date)
        if plan is None:
            counts["dropped_test_cve_label_public_before_cutoff"] += 1
            continue
        split, date = plan
        description = strip_technique_ids(rec.description)
        source = corpus.ctid.source[cve_id]
        extra = ctx.meta_extra(
            cve_id=cve_id,
            published=rec.published,
            label_date=task_date,
            label_source=source,
            input_source=NVD_SOURCE,
            mapping_type=mapping_type,
            valid_techniques=gold[1:],
            kev_date_added=corpus.kev.get(cve_id),
        )
        if with_primary:
            extra["primary_impact"] = primary
        items.append(
            make_item(
                task=task,
                split=split,
                cve_id=cve_id,
                system=system,
                user=user_prompt(
                    cve_id, description, question, TECHNIQUE_REPLY, extra_line
                ),
                answer={"technique": gold[0]},
                source=source,
                license=CTID_LICENSE,
                date=date,
                generator_version=generator_version,
                extra=extra,
            )
        )
        counts[f"{split}"] += 1
        counts[f"source_{source}"] += 1
        if gold[1:]:
            counts["with_alternatives"] += 1
    log_stats(task, counts)
    return items


# --------------------------------------------------------------------------------------
# t05, t06: CVSS vectors
# --------------------------------------------------------------------------------------


def choose_vectors(
    values: tuple[SourcedValue, ...],
) -> tuple[SourcedValue, list[str]] | None:
    """Gold vector and alternatives.

    Gold is the NVD analyst vector when present, else the CNA vector, else another
    provider's (ADP). Alternatives are the other distinct NVD or CNA vectors, which
    the CVSS scorer accepts (docs/03: accept either the NVD or the CNA vector).
    """
    if not values:
        return None
    rank = {"nvd": 0, "cna": 1, "adp": 2}
    ordered = sorted(
        enumerate(values),
        key=lambda iv: (rank.get(iv[1].kind, 3), iv[1].type != "Primary", iv[0]),
    )
    gold = ordered[0][1]
    alts: list[str] = []
    for _, v in ordered[1:]:
        if v.kind in ("nvd", "cna") and v.value != gold.value and v.value not in alts:
            alts.append(v.value)
    return gold, alts


CVSS_SYSTEM = (
    "You are a vulnerability analyst. You score vulnerabilities with CVSS from their "
    "description. Reply with a single JSON object."
)


def cvss_items(
    ctx: GenContext,
    *,
    task: str,
    version: str,
    generator_version: str,
) -> list[Item]:
    corpus = load_corpus(ctx)
    counts: Counter[str] = Counter()
    items: list[Item] = []
    if version == "3.1":
        metrics = "AV, AC, PR, UI, S, C, I, A"
        reply = '{"vector": "CVSS:3.1/AV:_/AC:_/PR:_/UI:_/S:_/C:_/I:_/A:_"}'
    else:
        metrics = "AV, AC, AT, PR, UI, VC, VI, VA, SC, SI, SA"
        reply = '{"vector": "CVSS:4.0/AV:_/AC:_/AT:_/PR:_/UI:_/VC:_/VI:_/VA:_/SC:_/SI:_/SA:_"}'
    question = (
        f"Give the CVSS v{version} base vector for this vulnerability, with the base "
        f"metrics only, in this order: {metrics}."
    )
    for cve_id in sorted_cve_ids(corpus.nvd.records):
        rec = corpus.nvd.records[cve_id]
        values = rec.cvss31 if version == "3.1" else rec.cvss40
        chosen = choose_vectors(values)
        if chosen is None:
            v30_only = version == "3.1" and rec.has_cvss30
            counts["v30_only_dropped" if v30_only else "no_vector"] += 1
            continue
        gold, alts = chosen
        plan = plan_split(ctx, corpus, cve_id, rec.published)
        if plan is None:
            counts["dropped_test_cve_label_public_before_cutoff"] += 1
            continue
        split, date = plan
        extra = ctx.meta_extra(
            cve_id=cve_id,
            published=rec.published,
            label_date=rec.published,
            input_source=NVD_SOURCE,
            gold_provider=gold.kind,
            gold_source=gold.source,
            valid_vectors=alts,
            vectors_by_provider=[
                {"source": v.source, "kind": v.kind, "type": v.type, "vector": v.value}
                for v in values
            ],
        )
        items.append(
            make_item(
                task=task,
                split=split,
                cve_id=cve_id,
                system=CVSS_SYSTEM,
                user=user_prompt(cve_id, rec.description, question, reply),
                answer={"vector": gold.value},
                source=NVD_SOURCE,
                license=NVD_LICENSE,
                date=date,
                generator_version=generator_version,
                extra=extra,
            )
        )
        counts[split] += 1
        counts[f"gold_{gold.kind}"] += 1
        if alts:
            counts["with_alternatives"] += 1
    log_stats(task, counts)
    return items
