"""Scale-up v2, Track 2: seed records for mid-training v2 from curated open CTI and domain text.

Builds ``seeds.jsonl`` for GPU Job C (``configs/scaleup_midtrain_v2_domain.yaml``) from
sources that are already on disk or cloned by ``scripts/slurm/scaleup_fetch_open_cti.sbatch``
at their last commit before the cutoff:

* ``ghsa``: GitHub Advisory Database, ``advisories/github-reviewed`` (CC-BY-4.0), published
  before the cutoff, no held-out or post-cutoff CVE, code blocks and PoC sections removed.
* ``misp``: MISP galaxy clusters threat-actor, ransomware, tool, exploit-kit (CC0-1.0 or
  BSD-2-Clause). The malpedia cluster is skipped: Malpedia text is CC BY-NC-SA.
* ``atlas``: MITRE ATLAS techniques, mitigations and case studies (Apache-2.0).
* ``ossem``: OSSEM data dictionaries (license read from the clone; skipped unless allowed).
* ``nist_cc0``: ethanolivertroy/nist-cybersecurity-training source chunks (CC0-1.0).
* ``nist_pub``: RedSage-Dump ``nist_publications`` (approved in decisions.md), chunked.
* ``cfw``: RedSage-CFW (ODC-By) web pages with a strict CTI filter.
* ``cisa``: CISA advisories with ``license_note == us_gov`` released before the cutoff.

Not used: RedSage-Dump ``rfc`` (IETF Trust terms are not on the approved license list),
Vyber07 (prompt-only rows; answers of unknown teacher provenance) and Primus-Seed (left
for a later run).

Decontamination, per seed: sentences naming a held-out or post-cutoff CVE are removed;
sentences naming the post-cutoff tactic TA0112, "Defense Impairment" or the Stealth rename
of TA0005 are removed; the 13-gram index over every benchmark and CTI test item (same as
``stage4_midtrain_seeds.py``) drops a whole document for web and report sources and
removes matching sentences for standards text, dropping the seed if any overlap remains.
Exact duplicates (normalised text) are dropped. Run only through Slurm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

CUTOFF = "2025-07-01"
MIN_CHARS = 250
MAX_CHARS = 10000
CHUNK_TARGET = 6000

ALLOWED_LICENSES = {"apache-2.0", "mit", "cc0-1.0", "cc-by-4.0", "bsd-2-clause", "bsd-3-clause"}

CFW_MIN_PROB = 0.92
CFW_CAP = 40000
NIST_CC0_CAP = 100000
NIST_PUB_CAP = 15000

CFW_ANCHORS = [
    r"\bCVE-\d{4}-\d{4,7}\b", r"\bCWE-\d+\b", r"\bCAPEC-\d+\b", r"\bT1\d{3}(?:\.\d{3})?\b",
    r"\bCVSS\b", r"\bATT&CK\b", r"\bransomware\b", r"\bthreat actors?\b", r"\bAPT\s?\d*\b",
    r"\bmalware\b", r"\bYARA\b", r"\bSysmon\b", r"\bSIEM\b", r"\bdigital forensics\b",
    r"\bincident response\b", r"\bzero-day\b", r"\blateral movement\b", r"\bcommand and control\b",
    r"\bindicators? of compromise\b", r"\bIOCs?\b", r"\bphishing\b", r"\bbackdoor\b",
    r"\bprivilege escalation\b", r"\bexfiltrat\w*\b", r"\bpersistence\b", r"\bthreat intelligence\b",
    r"\bvulnerabilit(?:y|ies)\b", r"\bEDR\b", r"\bSOC\b", r"\bbotnet\b", r"\btrojan\b",
]
CFW_ANCHOR_RES = [re.compile(p, re.IGNORECASE) for p in CFW_ANCHORS]
CFW_DENY = re.compile(
    r"\b(camera|cctv|doorbell|insurance|crypto(?:currency)?|bitcoin|ethereum|token sale|airdrop|nft|"
    r"forex|casino|betting|coupon|discount|promo code|buy now|free trial|dating|weight loss|"
    r"home security system|alarm system|locksmith|security guard|bodyguard|real estate|mortgage)\b",
    re.IGNORECASE,
)

POST_TACTIC_RE = re.compile(
    r"TA0112|Defense Impairment|Stealth\s*\(TA0005\)|TA0005\s*\(?Stealth|TA0005[^.\n]{0,40}Stealth",
    re.IGNORECASE,
)
LATE_YEAR_RE = re.compile(r"\b20(?:2[5-9]|[3-9]\d)\b")
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
HEADING_RE = re.compile(r"^\s*(#{1,6}\s+.*|\*\*[^*]{2,80}\*\*:?\s*)$")
POC_HEAD_RE = re.compile(r"poc|proof[- ]of[- ]concept|exploit|reproduc|payload|attack script", re.IGNORECASE)
WS_RE = re.compile(r"[ \t]+")

DOC_DROP_SOURCES = {"ghsa", "misp", "cfw", "cisa", "atlas", "ossem"}


# ---------------------------------------------------------------------------
# Pure helpers (unit tested)
# ---------------------------------------------------------------------------


def stable_int(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], 16)


def norm_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def clean_ws(text: str) -> str:
    lines = [WS_RE.sub(" ", ln).strip() for ln in text.replace("\r\n", "\n").split("\n")]
    out: list[str] = []
    blank = False
    for ln in lines:
        if not ln:
            if not blank and out:
                out.append("")
            blank = True
            continue
        out.append(ln)
        blank = False
    return "\n".join(out).strip()


def strip_code_and_poc(md: str) -> str:
    """Remove fenced code blocks and any section whose heading names a PoC or exploit."""
    md = FENCE_RE.sub("", md)
    out: list[str] = []
    skipping = False
    for ln in md.split("\n"):
        if HEADING_RE.match(ln):
            skipping = bool(POC_HEAD_RE.search(ln))
            if skipping:
                continue
        if not skipping:
            out.append(ln)
    return clean_ws("\n".join(out))


def drop_sentences(text: str, pattern: re.Pattern[str]) -> tuple[str, int]:
    """Remove every sentence (or short line) that matches ``pattern``."""
    removed = 0
    out_lines: list[str] = []
    for line in text.split("\n"):
        if not pattern.search(line):
            out_lines.append(line)
            continue
        kept = []
        for sent in SENT_SPLIT.split(line):
            if pattern.search(sent):
                removed += 1
            else:
                kept.append(sent)
        if kept:
            out_lines.append(" ".join(kept))
    return "\n".join(out_lines), removed


def chunk_text(text: str, target: int = CHUNK_TARGET, max_chars: int = MAX_CHARS) -> list[str]:
    """Split on blank lines into chunks of about ``target`` chars, never above ``max_chars``."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for p in paras:
        while len(p) > max_chars:
            cut = p.rfind(". ", 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            if cur:
                chunks.append("\n\n".join(cur))
                cur, size = [], 0
            chunks.append(p[:cut].strip())
            p = p[cut:].strip()
        if size + len(p) > target and cur:
            chunks.append("\n\n".join(cur))
            cur, size = [], 0
        cur.append(p)
        size += len(p) + 2
    if cur:
        chunks.append("\n\n".join(cur))
    return [c for c in chunks if c]


def cfw_anchor_count(text: str) -> int:
    return sum(1 for r in CFW_ANCHOR_RES if r.search(text))


HARD_ANCHOR_RES = [re.compile(p, re.IGNORECASE) for p in (
    r"\bCVE-\d{4}-\d{4,7}\b", r"\bCWE-\d+\b", r"\bCAPEC-\d+\b", r"\bT1\d{3}(?:\.\d{3})?\b", r"\bATT&CK\b",
    r"\bransomware\b", r"\bAPT\s?\d+\b", r"\bmalware\b", r"\bYARA\b", r"\bSysmon\b", r"\blateral movement\b",
    r"\bcommand and control\b", r"\bC2\b", r"\bindicators? of compromise\b", r"\bIOCs?\b", r"\bbackdoor\b",
    r"\btrojan\b", r"\bbotnet\b", r"\bexfiltrat\w*\b", r"\bthreat actors?\b", r"\bzero-day\b",
    r"\bdigital forensics\b", r"\bincident response\b",
)]
CFW_DENY_STRICT = re.compile(
    r"\b(job title|salary|apply now|years of experience|resume|dear [a-z ]{0,30}team|thanks in advance|"
    r"forum|webinar|register now|sponsored|press release|subscribe|giveaway|review of the|best \d+|top \d+|"
    r"antivirus deal|vpn deal|how to remove .{0,40} virus)\b",
    re.IGNORECASE,
)


def cfw_keep(row: dict[str, Any], cutoff: str = CUTOFF, strict: bool = False) -> tuple[bool, str]:
    if float(row.get("probability") or 0) < CFW_MIN_PROB:
        return False, "probability_below_0.92"
    date = str(row.get("date") or "")
    if not date or date >= cutoff:
        return False, "undated_or_after_cutoff"
    text = row.get("text") or ""
    if CFW_DENY.search(text[:4000]) or CFW_DENY.search(str(row.get("url") or "")):
        return False, "deny_keyword"
    if cfw_anchor_count(text) < 2:
        return False, "fewer_than_2_cti_anchors"
    if strict:
        if CFW_DENY_STRICT.search(text[:3000]) or CFW_DENY_STRICT.search(str(row.get("url") or "")):
            return False, "strict_deny"
        if cfw_anchor_count(text) < 3:
            return False, "strict_fewer_than_3_anchors"
        if sum(1 for r in HARD_ANCHOR_RES if r.search(text)) < 2:
            return False, "strict_fewer_than_2_hard_anchors"
    return True, "kept"


def ghsa_text(adv: dict[str, Any]) -> str:
    cves = [a for a in adv.get("aliases") or [] if a.upper().startswith("CVE-")]
    pkgs = []
    for aff in adv.get("affected") or []:
        p = aff.get("package") or {}
        if p.get("name"):
            rng = []
            for r in aff.get("ranges") or []:
                for ev in r.get("events") or []:
                    for k, v in ev.items():
                        rng.append(f"{k} {v}")
            pkgs.append(f"{p.get('ecosystem', '')}/{p['name']}" + (f" ({', '.join(rng[:6])})" if rng else ""))
    ds = adv.get("database_specific") or {}
    sev = [s.get("score", "") for s in adv.get("severity") or [] if s.get("score")]
    parts = [f"GitHub security advisory {adv['id']}: {(adv.get('summary') or '').strip()}"]
    if cves:
        parts.append("CVE IDs: " + ", ".join(cves))
    if pkgs:
        parts.append("Affected packages: " + "; ".join(pkgs[:8]))
    if ds.get("severity"):
        parts.append(f"Severity: {ds['severity']}")
    if sev:
        parts.append("CVSS: " + "; ".join(sev))
    if ds.get("cwe_ids"):
        parts.append("Weaknesses: " + ", ".join(ds["cwe_ids"]))
    parts.append(f"Published: {str(adv.get('published', ''))[:10]}")
    details = strip_code_and_poc(adv.get("details") or "")
    if details:
        parts.append("Details:\n" + details)
    return clean_ws("\n".join(parts))[:MAX_CHARS]


# ---------------------------------------------------------------------------
# Source readers (each yields seed dicts before decontamination)
# ---------------------------------------------------------------------------


def seed(kind: str, source: str, source_id: str, title: str, text: str, date: str, license_: str,
         tier: str = "tier1") -> dict[str, Any]:
    return {
        "seed_id": f"{kind}:{source_id}",
        "kind": kind,
        "source": source,
        "source_id": source_id,
        "title": title[:300],
        "text": text,
        "own_ids": [],
        "related_ids": [],
        "date": date,
        "license": license_,
        "source_tier": tier,
    }


def read_license(repo: Path) -> str:
    for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "LICENSE-CC0", "LICENSE.CC0"):
        p = repo / name
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")[:3000]
    return ""


def classify_license(text: str) -> str:
    t = text.lower()
    if "creative commons attribution 4.0" in t or "cc-by-4.0" in t or "attribution 4.0 international" in t:
        return "cc-by-4.0"
    if "apache license" in t and "2.0" in t:
        return "apache-2.0"
    if "cc0" in t or "creative commons zero" in t or "public domain dedication" in t:
        return "cc0-1.0"
    if "permission is hereby granted, free of charge" in t:
        return "mit"
    if "redistribution and use in source and binary forms" in t:
        return "bsd-2-clause" if "3." not in t else "bsd-3-clause"
    return "unknown"


def iter_ghsa(root: Path, stats: Counter) -> Iterator[dict[str, Any]]:
    base = root / "advisory-database" / "advisories" / "github-reviewed"
    for f in sorted(base.rglob("*.json")):
        stats["ghsa_files"] += 1
        try:
            adv = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stats["ghsa_unreadable"] += 1
            continue
        pub = str(adv.get("published") or "")[:10]
        if not pub or pub >= CUTOFF:
            stats["ghsa_after_cutoff"] += 1
            continue
        if adv.get("withdrawn"):
            stats["ghsa_withdrawn"] += 1
            continue
        text = ghsa_text(adv)
        cves = [a.upper() for a in adv.get("aliases") or [] if a.upper().startswith("CVE-")]
        s = seed("ghsa_advisory", "github_advisory_database", adv["id"], adv.get("summary") or adv["id"],
                 text, pub, "cc-by-4.0")
        s["_cves"] = cves
        yield s


MISP_CLUSTERS = ("threat-actor", "ransomware", "tool", "exploit-kit")


def iter_misp(root: Path, stats: Counter) -> Iterator[dict[str, Any]]:
    repo = root / "misp-galaxy"
    for name in MISP_CLUSTERS:
        p = repo / "clusters" / f"{name}.json"
        if not p.is_file():
            stats[f"misp_missing_{name}"] += 1
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        src = str(obj.get("source") or "")
        if "malpedia" in src.lower():
            stats[f"misp_skipped_malpedia_source_{name}"] += 1
            continue
        for v in obj.get("values") or []:
            desc = (v.get("description") or "").strip()
            if len(desc) < 150:
                stats["misp_short_description"] += 1
                continue
            meta = v.get("meta") or {}
            parts = [f"MISP galaxy {name} entry: {v.get('value', '')}"]
            syn = meta.get("synonyms") or []
            if syn:
                parts.append("Also known as: " + ", ".join(map(str, syn[:15])))
            for k in ("country", "cfr-type-of-incident", "cfr-target-category", "cfr-suspected-victims"):
                if meta.get(k):
                    val = meta[k]
                    parts.append(f"{k.replace('cfr-', '').replace('-', ' ').capitalize()}: "
                                 + (", ".join(map(str, val[:12])) if isinstance(val, list) else str(val)))
            parts.append("Description: " + desc)
            text = clean_ws("\n".join(parts))[:MAX_CHARS]
            uid = str(v.get("uuid") or norm_key(text)[:16])
            yield seed(f"misp_{name.replace('-', '_')}", "misp_galaxy", uid, str(v.get("value", "")), text, "",
                       "cc0-1.0")


def _atlas_objs(data: Any) -> Iterator[dict[str, Any]]:
    if isinstance(data, dict):
        if "id" in data and "name" in data and ("description" in data or "summary" in data):
            yield data
        for v in data.values():
            yield from _atlas_objs(v)
    elif isinstance(data, list):
        for v in data:
            yield from _atlas_objs(v)


def iter_atlas(root: Path, stats: Counter, lic: str) -> Iterator[dict[str, Any]]:
    p = root / "atlas-data" / "dist" / "ATLAS.yaml"
    if not p.is_file():
        stats["atlas_missing"] += 1
        return
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    seen: set[str] = set()
    for o in _atlas_objs(data):
        oid = str(o["id"])
        if oid in seen:
            continue
        seen.add(oid)
        kind = "atlas_case_study" if oid.startswith("AML.CS") else (
            "atlas_mitigation" if oid.startswith("AML.M") else "atlas_technique" if oid.startswith("AML.T")
            else "atlas_other")
        if kind == "atlas_other":
            continue
        date = str(o.get("incident-date") or o.get("created_date") or "")[:10]
        if date and date >= CUTOFF:
            stats["atlas_after_cutoff"] += 1
            continue
        parts = [f"MITRE ATLAS {oid}: {o['name']}"]
        if o.get("description"):
            parts.append(str(o["description"]))
        if o.get("summary"):
            parts.append("Summary: " + str(o["summary"]))
        if o.get("procedure"):
            steps = [str(s.get("description", "")) for s in o["procedure"] if isinstance(s, dict)]
            parts.append("Procedure:\n" + "\n".join(f"- {s}" for s in steps if s))
        text = clean_ws("\n\n".join(parts))[:MAX_CHARS]
        yield seed(kind, "mitre_atlas", oid, str(o["name"]), text, date, lic)


def ossem_field_line(fld: Any) -> str:
    """One field line: the source field name, its OSSEM standard name when set, type and description."""
    if not isinstance(fld, dict):
        return ""

    def ok(v: Any) -> str:
        s = str(v or "").strip()
        return "" if s.upper() in ("", "TBD", "NONE", "N/A") else s

    name, std, typ, desc = ok(fld.get("name")), ok(fld.get("standard_name")), ok(fld.get("type")), ok(
        fld.get("description"))
    label = name or std
    if not label:
        return ""
    if std and name and std != name:
        label = f"{name} (standard name {std})"
    if typ:
        label += f" [{typ}]"
    return f"- {label}: {desc}" if desc else f"- {label}"


def iter_ossem(root: Path, stats: Counter, lic: str) -> Iterator[dict[str, Any]]:
    repo = root / "OSSEM-DD"
    for f in sorted(repo.rglob("*.yml")) + sorted(repo.rglob("*.yaml")):
        try:
            d = yaml.safe_load(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - malformed community YAML is skipped and counted
            stats["ossem_unreadable"] += 1
            continue
        if not isinstance(d, dict) or not d.get("description"):
            continue
        title = str(d.get("title") or d.get("name") or f.stem)
        parts = [f"OSSEM data dictionary: {title}", str(d["description"])]
        for k in ("platform", "log_source", "event_id", "event_code", "event_version"):
            if d.get(k):
                parts.append(f"{k.replace('_', ' ').capitalize()}: {d[k]}")
        fields = d.get("event_fields") or d.get("fields") or []
        lines = [ossem_field_line(f) for f in (fields[:60] if isinstance(fields, list) else [])]
        lines = [ln for ln in lines if ln]
        if lines:
            parts.append("Fields:\n" + "\n".join(lines))
        text = clean_ws("\n".join(parts))[:MAX_CHARS]
        rel = str(f.relative_to(repo))
        yield seed("ossem_event", "ossem_dd", rel, title, text, "", lic)


def iter_nist_cc0(raw: Path, stats: Counter) -> Iterator[dict[str, Any]]:
    p = raw / "scaleup" / "domain" / "nist_cc0" / "train.jsonl"
    with p.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            obj = json.loads(line)
            msgs = obj.get("messages") or []
            user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            asst = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
            text = clean_ws(asst)
            if len(text) < MIN_CHARS:
                stats["nist_cc0_short"] += 1
                continue
            title = re.sub(r"\s*\(Section [^)]*\)\s*$", "", user.strip())
            yield seed("nist_text", "nist_cybersecurity_training", f"train-{i}", title,
                       f"From the NIST publication topic: {title}\n\n{text[:MAX_CHARS]}", "", "cc0-1.0")


def iter_nist_pub(raw: Path, stats: Counter) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    for p in sorted((raw / "scaleup" / "domain" / "redsage_dump" / "nist_publications").glob("*.parquet")):
        tbl = pq.read_table(p)
        cols = tbl.column_names
        stats["nist_pub_columns:" + ",".join(cols)] += 1
        tcol = next((c for c in ("text", "content", "markdown", "body") if c in cols), None)
        if tcol is None:
            stats["nist_pub_no_text_column"] += 1
            return
        title_col = next((c for c in ("title", "name", "doc_id", "id") if c in cols), None)
        rows = tbl.to_pylist()
        for di, r in enumerate(rows):
            title = str(r.get(title_col) or f"doc{di}") if title_col else f"doc{di}"
            for ci, ch in enumerate(chunk_text(clean_ws(str(r.get(tcol) or "")))):
                if len(ch) < MIN_CHARS:
                    continue
                yield seed("nist_publication", "redsage_dump_nist_publications", f"{di}-{ci}", title,
                           f"From the NIST publication: {title}\n\n{ch}", "", "us_gov")


def iter_cfw(raw: Path, stats: Counter, strict: bool = False) -> Iterator[dict[str, Any]]:
    p = raw / "scaleup" / "domain" / "redsage_cfw_candidates.jsonl"
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            ok, why = cfw_keep(row, strict=strict)
            stats[f"cfw_{why}"] += 1
            if not ok:
                continue
            text = clean_ws(row["text"])
            if len(text) > MAX_CHARS:
                text = chunk_text(text)[0]
            if len(text) < MIN_CHARS:
                stats["cfw_short_after_clean"] += 1
                continue
            uid = str(row["id"]).strip("<>").replace("urn:uuid:", "")
            s = seed("web_cti", "redsage_cfw", uid, str(row.get("url") or ""), text, str(row["date"]), "odc-by",
                     tier="tier2_synthesized")
            s["url"] = row.get("url")
            yield s


def iter_cisa(raw: Path, stats: Counter) -> Iterator[dict[str, Any]]:
    d = raw / "sources" / "cisa_advisories"
    with (d / "advisories.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            a = json.loads(line)
            if a.get("license_note") != "us_gov":
                stats["cisa_not_us_gov"] += 1
                continue
            date = str(a.get("release_date") or "")
            if not date or date >= CUTOFF:
                stats["cisa_after_cutoff"] += 1
                continue
            md = (d / a["markdown_file"]).read_text(encoding="utf-8")
            md = strip_code_and_poc(md)
            for ci, ch in enumerate(chunk_text(md)):
                if len(ch) < MIN_CHARS:
                    continue
                yield seed("cisa_advisory", "cisa_advisories", f"{a['id']}-{ci}", a.get("title") or a["id"],
                           f"CISA advisory {a['id']}: {a.get('title', '')}\n\n{ch}", date, "us_gov")


def stable_cap(rows: list[dict[str, Any]], cap: int, salt: str) -> list[dict[str, Any]]:
    if len(rows) <= cap:
        return rows
    return sorted(rows, key=lambda r: stable_int(f"{salt}:{r['seed_id']}"))[:cap]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--open-cti-dir", type=Path,
                    default=Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/scaleup/open_cti"))
    ap.add_argument("--raw-dir", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI/data/raw"))
    ap.add_argument("--tasks-dir", type=Path,
                    default=Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks"))
    ap.add_argument("--benchmarks-dir", type=Path,
                    default=Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--samples", type=int, default=10, help="sample rows per kind written to the report")
    ap.add_argument("--only", default="", help="comma list of sources to build (default: all)")
    ap.add_argument("--cfw-strict", action="store_true",
                    help="CFW pages need 3 anchors, 2 of them hard, and pass a stricter deny list")
    args = ap.parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from stage4_midtrain_lib import (
        NgramIndex,
        against_paths,
        catalog_label_ngrams,
        expand_allowed,
        extract_ids,
        git_state,
        now_utc,
        sha256_path,
        write_json,
    )
    from stage4_midtrain_seeds import CveFilter, scan_frozen, scrub_overlap

    from cybercti.data.config import GenContext, load_data_config
    from cybercti.data.nvd import load_corpus

    stats: Counter = Counter()
    report: dict[str, Any] = {"cutoff": CUTOFF, "seed": args.seed, "started_utc": now_utc()}

    # Licenses of the cloned repos, read from the clone itself.
    lic: dict[str, str] = {}
    for repo in ("advisory-database", "misp-galaxy", "atlas-data", "OSSEM-DD"):
        rp = args.open_cti_dir / repo
        lic[repo] = classify_license(read_license(rp)) if rp.is_dir() else "missing"
    commits = {}
    for repo in ("advisory-database", "misp-galaxy", "atlas-data", "OSSEM-DD"):
        f = args.open_cti_dir / f"{repo}.commit"
        commits[repo] = f.read_text().strip() if f.is_file() else None
    report["repo_licenses"] = lic
    report["repo_commits"] = commits
    print(f"[{time.time() - t0:.0f}s] repo licenses {lic}", flush=True)

    cfg = load_data_config()
    ctx = GenContext.from_config(cfg, cutoff_date=CUTOFF, seed=args.seed)
    print(f"[{time.time() - t0:.0f}s] scanning frozen Stage 3 files", flush=True)
    frozen = scan_frozen(args.tasks_dir, args.benchmarks_dir)
    corpus = load_corpus(ctx)
    deny_cves = {k[4:] for k in frozen["deny"] if k.startswith("cve:")}
    held_out = deny_cves | frozen["named_cves_test"] | frozen["named_cves_bench"]
    report["held_out_cves"] = len(held_out)

    def cve_ok(cve: str) -> bool:
        cve = re.sub(r"[‐‑ ]", "-", cve.upper())
        parts = cve.split("-")
        if len(parts) != 3 or not parts[1].isdigit():
            return False
        if cve in held_out:
            return False
        rec = corpus.nvd.records.get(cve)
        if rec is not None:
            return rec.published < CUTOFF
        return int(parts[1]) < int(CUTOFF[:4])

    cve_filter = CveFilter(cve_ok)

    bundle = json.loads((ctx.catalog_dir / "attack" / "enterprise-attack-17.1.json").read_text(encoding="utf-8"))
    pre_tactics = {
        ref["external_id"]
        for o in bundle["objects"]
        if o.get("type") == "x-mitre-tactic"
        for ref in o.get("external_references", []) or []
        if ref.get("source_name") == "mitre-attack"
    }
    del bundle

    print(f"[{time.time() - t0:.0f}s] 13-gram index over benchmarks and CTI test items", flush=True)
    index = NgramIndex(against_paths(args.benchmarks_dir, args.tasks_dir), workers=args.workers,
                       exclude=catalog_label_ngrams(ctx.catalog_dir))
    report["against_files"] = len(index.files)

    # Collect raw seeds per source.
    sources: dict[str, list[dict[str, Any]]] = {}
    only = set(args.only.split(",")) if args.only else None
    want = (lambda s: only is None or s in only)
    report["only"] = sorted(only) if only else None
    report["cfw_strict"] = args.cfw_strict
    if want("ghsa") and lic.get("advisory-database") in ALLOWED_LICENSES:
        sources["ghsa"] = list(iter_ghsa(args.open_cti_dir, stats))
    if want("misp") and lic.get("misp-galaxy") in ALLOWED_LICENSES:
        sources["misp"] = list(iter_misp(args.open_cti_dir, stats))
    if want("atlas") and lic.get("atlas-data") in ALLOWED_LICENSES:
        sources["atlas"] = list(iter_atlas(args.open_cti_dir, stats, lic["atlas-data"]))
    if want("ossem") and lic.get("OSSEM-DD") in ALLOWED_LICENSES:
        sources["ossem"] = list(iter_ossem(args.open_cti_dir, stats, lic["OSSEM-DD"]))
    if want("nist_cc0"):
        sources["nist_cc0"] = list(iter_nist_cc0(args.raw_dir, stats))
    if want("nist_pub"):
        try:
            sources["nist_pub"] = list(iter_nist_pub(args.raw_dir, stats))
        except Exception as exc:  # noqa: BLE001 - a reader failure is reported, other sources go on
            stats[f"nist_pub_error:{type(exc).__name__}"] += 1
    if want("cfw"):
        sources["cfw"] = list(iter_cfw(args.raw_dir, stats, strict=args.cfw_strict))
    if want("cisa"):
        sources["cisa"] = list(iter_cisa(args.raw_dir, stats))
    report["raw_counts"] = {k: len(v) for k, v in sources.items()}
    print(f"[{time.time() - t0:.0f}s] raw seeds {report['raw_counts']}", flush=True)
    # Pre-cap large sources at 1.3 x their final cap (same stable order) so the 13-gram pass
    # stays inside the wall time; the final cap is applied after decontamination.
    caps = {"nist_cc0": NIST_CC0_CAP, "nist_pub": NIST_PUB_CAP, "cfw": CFW_CAP}
    for src, cap in caps.items():
        if src in sources:
            sources[src] = stable_cap(sources[src], int(cap * 1.3), f"{args.seed}:{src}")
    report["precap_counts"] = {k: len(v) for k, v in sources.items()}

    # Decontaminate, then dedup and cap per source.
    seen: set[str] = set()
    per_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    drops: dict[str, Counter] = defaultdict(Counter)
    for src, rows in sources.items():
        for row in rows:
            cves = row.pop("_cves", [])
            if cves and not all(cve_ok(c) for c in cves):
                drops[src]["held_out_or_post_cutoff_cve_subject"] += 1
                continue
            text = cve_filter(row["text"])
            text, n_tac = drop_sentences(text, POST_TACTIC_RE)
            if n_tac:
                drops[src]["post_cutoff_tactic_sentences"] += n_tac
            if not row["date"] or src in ("misp", "cfw", "nist_cc0", "nist_pub"):
                text, n_late = drop_sentences(text, LATE_YEAR_RE)
                if n_late:
                    drops[src]["sentences_naming_2025_or_later"] += n_late
            hits = index.matches(text)
            if hits:
                drops[src]["docs_with_13gram_overlap"] += 1
                if src in DOC_DROP_SOURCES:
                    drops[src]["dropped_13gram_overlap_doc"] += 1
                    continue
                text, n_rm, residual = scrub_overlap(text, index)
                drops[src]["sentences_removed_13gram"] += n_rm
                if residual:
                    drops[src]["dropped_residual_overlap"] += 1
                    continue
            text = clean_ws(text)
            if len(text) < MIN_CHARS:
                drops[src]["short_after_scrub"] += 1
                continue
            key = norm_key(text)
            if key in seen:
                drops[src]["exact_duplicate"] += 1
                continue
            seen.add(key)
            row["text"] = text
            row["record_ids"] = sorted(extract_ids(text))
            allowed = expand_allowed(set(row["record_ids"]))
            row["allowed_ids"] = sorted(i for i in allowed if not (re.fullmatch(r"TA\d{4}", i) and i not in pre_tactics))
            row["n_words"] = len(text.split())
            per_source[src].append(row)
    final: list[dict[str, Any]] = []
    for src in sorted(per_source):
        rows = per_source[src]
        if src in caps:
            before = len(rows)
            rows = stable_cap(rows, caps[src], f"{args.seed}:{src}")
            if before > len(rows):
                drops[src]["capped"] += before - len(rows)
        final.extend(rows)
    final.sort(key=lambda r: r["seed_id"])

    out = args.out_dir / "seeds.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in final:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds = Counter(r["kind"] for r in final)
    words = Counter()
    for r in final:
        words[r["kind"]] += r["n_words"]
    report.update({
        "reader_stats": dict(sorted(stats.items())),
        "drops": {k: dict(v) for k, v in sorted(drops.items())},
        "cve_sentences_removed": cve_filter.sentences_removed,
        "kept_by_source": {k: len(v) for k, v in sorted(per_source.items())},
        "kept_by_kind": dict(sorted(kinds.items())),
        "kept_words_by_kind": dict(sorted(words.items())),
        "total_seeds": len(final),
        "seeds_sha256": sha256_path(out),
        "git": git_state(Path(__file__).resolve().parent.parent),
        "finished_utc": now_utc(),
        "seconds": round(time.time() - t0, 1),
    })
    write_json(args.out_dir / "report.json", report)

    # Human-readable report with sample rows per kind.
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in final:
        by_kind[r["kind"]].append(r)
    md = ["# Open CTI and domain seeds (scale-up v2, Track 2)", "",
          f"Total seeds: {len(final)}. Cutoff {CUTOFF}. Repo licenses: {lic}. Repo commits: {commits}.", "",
          "| Kind | Seeds | Words |", "| --- | --- | --- |"]
    md += [f"| {k} | {kinds[k]} | {words[k]} |" for k in sorted(kinds)]
    md += ["", "## Drops", "", "```", json.dumps(report["drops"], indent=1), "```", "", "## Samples", ""]
    for k in sorted(by_kind):
        rows = sorted(by_kind[k], key=lambda r: stable_int(f"sample:{r['seed_id']}"))[: args.samples]
        md.append(f"### {k}")
        for r in rows:
            snippet = r["text"][:600].replace("\n", " ")
            md.append(f"- `{r['seed_id']}` ({r['n_words']} words): {snippet}")
        md.append("")
    (args.out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[{time.time() - t0:.0f}s] wrote {len(final)} seeds; kinds {dict(kinds)}", flush=True)


if __name__ == "__main__":
    main()
