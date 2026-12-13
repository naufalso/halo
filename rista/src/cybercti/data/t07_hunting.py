"""t07 growth from KQL hunting queries (benchmark scale-up, Phase 2 and 3, Track E).

Builds ``t07`` test items from post-cutoff hunting queries with the exact prompt and answer
format of ``cybercti.tasks.t07``. The gold is the query's own ATT&CK tag
(``label_source: source_original``). Three voters check the tag; their votes only route the
human review. Benchmark test data, never training data.

Tag metadata (``// MITRE ATT&CK: ...``, ``// Technique: ...``, ATT&CK sections and tables)
states the label, so it is removed from the non-Azure sources, as the Azure YAML field
``relevantTechniques`` never enters the prompt. Remaining technique IDs are masked as in t07.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cybercti.benchlabel.votes import extract_json_object
from cybercti.catalogs.attack import AttackCatalog
from cybercti.data.detections import (
    clean_sentinel_description,
    collect_technique_names,
    mask_code,
    mask_prose,
    names_in_text,
    resolve_techniques,
    truncate_prompt_parts,
)
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json
from cybercti.tasks.t07 import _TEMPLATE_OVERHEAD, SYSTEM_PROMPT, _format_user_content

GENERATOR_VERSION = "t07-hunting-0.1"
PROMPT_VERSION = "trackE-t07-tagcheck-v1"
SUBSET_AZURE = "new_azure_hunting"
SUBSET_OTHER = "new_other_kql"
AZURE_SOURCE = "azure_sentinel_hunting"
MAX_TECHNIQUES = 3

TID_RE = re.compile(r"(?<![A-Za-z0-9])T1\d{3}(?:\.\d{3})?(?![A-Za-z0-9])")
CVE_RE = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)
KQL_OP_RE = re.compile(
    r"\|\s*(where|summarize|project|extend|join|take|count|distinct|invoke|mv-expand|parse|top)\b"
)
# A line that carries the tag itself: "MITRE ATT&CK: ...", "Technique : ...", "Tags: ...".
_TAG_LABEL_RE = re.compile(
    r"^[\s/*#|>_-]*(?:\*\*)?\s*(?:mitre|att&ck|attck|ttps?|techniques?|tactics?|tags?)\b[^:\n]{0,40}:",
    re.IGNORECASE,
)
# The same without a colon: "MITRE ATT&CK T1129 - Shared Modules".
_TAG_MITRE_RE = re.compile(
    r"^[\s/*#|>_-]*(?:\*\*)?\s*(?:mitre|att&ck|attck)\b[^\n]{0,40}?(?<![A-Za-z0-9])TA?\d{4}", re.IGNORECASE
)
# A line that begins with a technique or tactic ID (continuation of a tag list).
_TAG_ID_LINE_RE = re.compile(r"^[\s/*#|>_\[(-]*(?:\*\*)?\s*TA?\d{4}(?:\.\d{3})?(?![A-Za-z0-9])")

_HEADER_LABELS = {
    "title": "title", "hunt": "title", "name": "title", "detection name": "title",
    "query name": "title", "rationale": "desc", "description": "desc", "purpose": "desc",
    "mitre": "drop", "mitre att&ck": "drop", "att&ck": "drop", "technique": "drop",
    "techniques": "drop", "tactic": "drop", "tactics": "drop", "tags": "drop", "ttp": "drop",
    "ref": "drop", "refs": "drop", "reference": "drop", "references": "drop",
    "threat intel": "drop", "threat intel reference": "drop", "severity": "drop",
    "author": "drop", "actor": "drop", "platform": "drop", "data source": "drop",
    "data sources": "drop", "tuning": "drop", "false positives": "drop", "logic": "drop",
    "note": "drop", "notes": "drop", "baseline": "drop", "optional": "drop", "date": "drop",
    "version": "drop", "created": "drop", "source": "drop", "table": "drop", "tables": "drop",
}
_HEADER_LABEL_RE = re.compile(
    r"^\s*(" + "|".join(sorted((re.escape(k) for k in _HEADER_LABELS), key=len, reverse=True))
    + r")\s*:\s*(.*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Extracted:
    """Name, description, query and raw tags of one source file."""

    name: str
    description: str
    query: str
    raw_tags: tuple[str, ...]
    tag_basis: str
    rule_id: str = ""


def is_tag_line(line: str) -> bool:
    return bool(_TAG_LABEL_RE.match(line) or _TAG_MITRE_RE.match(line) or _TAG_ID_LINE_RE.match(line))


def strip_tag_comments(query: str) -> tuple[str, int]:
    """Drop KQL comment lines (and trailing comments) that carry the tag."""
    out, dropped = [], 0
    for line in query.splitlines():
        stripped = line.strip()
        if stripped.startswith("//"):
            if is_tag_line(stripped):
                dropped += 1
                continue
        elif (m := re.search(r"(?<!:)//.*$", line)) and is_tag_line(m.group(0)):
            line = line[: m.start()].rstrip()
            dropped += 1
        out.append(line)
    return "\n".join(out).strip(), dropped


def _unique(ids: list[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(ids))


def extract_azure(text: str) -> Extracted | None:
    """The same YAML fields as the t07 loader."""
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    if not isinstance(doc, dict):
        return None
    tags = doc.get("relevantTechniques") or []
    tags = [tags] if isinstance(tags, str) else list(tags)
    return Extracted(
        name=str(doc.get("name") or "").strip(),
        description=clean_sentinel_description(doc.get("description")),
        query=str(doc.get("query") or "").strip(),
        raw_tags=tuple(str(t) for t in tags),
        tag_basis="relevantTechniques",
        rule_id=str(doc.get("id") or "").strip().lower(),
    )


def kql_blocks(text: str) -> list[str]:
    blocks = re.findall(r"```([\w+-]*)[^\n]*\n(.*?)```", text, re.DOTALL)
    langs = ("", "kql", "kusto", "sql", "csharp", "cs", "javascript")
    return [b for lang, b in blocks if lang.lower() in langs and KQL_OP_RE.search(b)]


def md_tags(text: str) -> tuple[list[str], str]:
    """Technique IDs from front matter, the ATT&CK section, a table or a labelled line."""
    front = re.match(r"---\n(.*?)\n---", text, re.DOTALL)
    if front:
        try:
            doc = yaml.safe_load(front.group(1)) or {}
        except yaml.YAMLError:
            doc = {}
        for key in ("mitre", "mitreTechniques", "mitre_attack", "techniques", "tactics"):
            ids = TID_RE.findall(json.dumps(doc.get(key), default=str)) if isinstance(doc, dict) else []
            if ids:
                return ids, "frontmatter"
    prose = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    section = re.search(
        r"^#+[^\n]*(?:MITRE|ATT&CK)[^\n]*\n(.*?)(?=^#+ |\Z)", prose, re.DOTALL | re.MULTILINE | re.IGNORECASE
    )
    if section and TID_RE.findall(section.group(1)):
        return TID_RE.findall(section.group(1)), "attack_section"
    rows = [r for r in prose.splitlines() if r.lstrip().startswith("|")]
    if ids := TID_RE.findall("\n".join(rows)):
        return ids, "table"
    lines = [ln for ln in prose.splitlines() if re.search(r"mitre|att&ck|technique", ln, re.IGNORECASE)]
    ids = TID_RE.findall("\n".join(lines))
    return ids, "labelled_line" if ids else "none"


def md_description(text: str) -> str:
    """The Description section, else the prose between the title and the next heading."""
    body = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)
    body = re.sub(r"```.*?```", "\n", body, flags=re.DOTALL)
    m = re.search(r"^#+\s*Description[^\n]*\n(.*?)(?=^#+\s|\Z)", body, re.DOTALL | re.MULTILINE | re.IGNORECASE)
    if m:
        part = m.group(1)
    else:
        m = re.search(r"^#\s+[^\n]*\n(.*?)(?=^#+\s|\Z)", body, re.DOTALL | re.MULTILINE)
        part = m.group(1) if m else ""
    lines = [
        ln for ln in part.splitlines()
        if not ln.lstrip().startswith("|") and not is_tag_line(ln) and ln.strip() not in ("---", "***")
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _file_title(path: str) -> str:
    stem = Path(path).stem
    stem = re.sub(r"(?<![A-Za-z0-9])T1\d{3}(?:\.\d{3})?(?![A-Za-z0-9])", " ", stem)
    stem = stem.replace("_", " ")
    if " " not in stem.strip():
        stem = stem.replace("-", " ")
    return re.sub(r"\s+", " ", stem).strip(" -")


def extract_markdown(text: str, path: str) -> Extracted:
    blocks = kql_blocks(text)
    query, _ = strip_tag_comments(max(blocks, key=len) if blocks else "")
    title = re.search(r"^#\s+(.+)$", re.sub(r"```.*?```", " ", text, flags=re.DOTALL), re.MULTILINE)
    ids, basis = md_tags(text)
    return Extracted(
        name=title.group(1).strip() if title else _file_title(path),
        description=md_description(text),
        query=query,
        raw_tags=_unique(ids),
        tag_basis=basis,
    )


def split_header(text: str) -> tuple[list[str], str]:
    """Leading comment lines (without the markers) and the rest of the file."""
    lines = text.replace("\r\n", "\n").lstrip("﻿").split("\n")
    header: list[str] = []
    i, in_block = 0, False
    while i < len(lines):
        s = lines[i].strip()
        if in_block:
            header.append(re.sub(r"^\*+\s?", "", s.replace("*/", "")))
            in_block = "*/" not in s
        elif s.startswith("//"):
            header.append(re.sub(r"^\s*//+", "", lines[i]))
        elif s.startswith("/*"):
            header.append(s[2:].replace("*/", ""))
            in_block = "*/" not in s
        elif s:
            break
        i += 1
    return header, "\n".join(lines[i:])


def parse_header(header: list[str]) -> tuple[str, str]:
    """(title, description) from a labelled header comment block."""
    title: list[str] = []
    desc: list[str] = []
    section = None
    for raw in header:
        line = raw.strip()
        if not line or re.fullmatch(r"[-=*_#~/ ]{3,}", line):
            continue
        m = _HEADER_LABEL_RE.match(line)
        if m:
            section = _HEADER_LABELS[m.group(1).lower()]
            line = m.group(2).strip()
            if not line:
                continue
        elif is_tag_line(line):
            section = "drop"
            continue
        elif section is None:
            if not title:
                title.append(line)
                continue
            section = "desc"
        elif section == "title":
            section = "desc"
        if section == "title" and not title:
            title.append(line)
        elif section == "desc" and not is_tag_line(line) and not re.match(r"https?://", line):
            desc.append(line)
    name = re.sub(r"\.(?:kql|kusto|csl)$", "", title[0], flags=re.IGNORECASE) if title else ""
    return name, " ".join(desc).strip()


def extract_header_file(text: str, path: str) -> Extracted:
    header, body = split_header(text)
    title, desc = parse_header(header)
    labelled = [ln for ln in header if is_tag_line(ln) or re.search(r"mitre|att&ck|technique", ln, re.IGNORECASE)]
    ids, basis = TID_RE.findall("\n".join(labelled)), "header_comment"
    if not ids:
        comments = "\n".join(re.findall(r"//[^\n]*|/\*.*?\*/", text, re.DOTALL))
        ids = TID_RE.findall("\n".join(
            ln for ln in comments.splitlines()
            if re.search(r"mitre|att&ck|technique|^\W*T1\d{3}", ln, re.IGNORECASE)))
    if not ids:
        ids, basis = TID_RE.findall(Path(path).name), "filename"
    query, _ = strip_tag_comments(body)
    return Extracted(
        name=title or _file_title(path),
        description=desc,
        query=query,
        raw_tags=_unique(ids),
        tag_basis=basis if ids else "none",
    )


def extract_other(text: str, path: str) -> Extracted:
    if path.lower().endswith(".md"):
        return extract_markdown(text, path)
    return extract_header_file(text, path)


def resolve_tags(
    raw_tags: tuple[str, ...], attack: AttackCatalog, revoked: dict[str, str]
) -> tuple[list[str], dict[str, str], str | None]:
    """(techniques, remapped, drop reason): 1 to 3 tags that resolve in ATT&CK 20.1."""
    resolved, remapped, _, raw_count = resolve_techniques(raw_tags, attack, revoked)
    if raw_count == 0:
        return [], {}, "no_tag"
    if raw_count > MAX_TECHNIQUES or len(resolved) > MAX_TECHNIQUES:
        return [], {}, "more_than_3_tags"
    if not resolved:
        return [], {}, "unknown_technique"
    return resolved, remapped, None


def item_id_for(source: str, rule_id: str, rel_path: str) -> str:
    """Opaque ID: file names of some sources carry technique IDs."""
    if source == AZURE_SOURCE and re.fullmatch(r"[0-9a-f-]{36}", rule_id):
        return f"v2p-t07_test_{rule_id}"
    digest = hashlib.sha1(f"{source}:{rel_path}".encode()).hexdigest()[:12]
    slug = re.sub(r"[^a-z0-9]+", "-", source.lower()).strip("-")
    return f"v2p-t07_test_{slug}-{digest}"


def build_item(
    ex: Extracted,
    *,
    source: str,
    source_id: str,
    rel_path: str,
    date: str,
    license_id: str,
    techniques: list[str],
    remapped: dict[str, str],
    attack: AttackCatalog,
    inactive_names: dict[str, str],
    known_ids: frozenset[str],
    extra: dict[str, Any] | None = None,
) -> Item:
    """One pre-gate Item with the same masking, truncation and template as the t07 generator."""
    tech_names = collect_technique_names(
        [*techniques, *remapped], attack, inactive_names=inactive_names
    )
    name, ch_name = mask_prose(ex.name, tech_names, known_ids)
    desc, ch_desc = mask_prose(ex.description, tech_names, known_ids)
    query, ch_query = mask_code(
        ex.query, tech_names, mask_comments=True, known_technique_ids=known_ids, comment_prefix="//"
    )
    desc_final, query_final, truncated = truncate_prompt_parts(
        name, desc or "None provided.", query, _TEMPLATE_OVERHEAD
    )
    subset = SUBSET_AZURE if source == AZURE_SOURCE else SUBSET_OTHER
    text = f"{ex.name}\n{ex.description}\n{ex.query}"
    strings = [s for s in (ex.rule_id, rel_path, ex.name) if s]
    return Item(
        id=item_id_for(source, ex.rule_id, rel_path),
        task="t07",
        split="test",
        prompt=[
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=_format_user_content(name, desc_final, query_final)),
        ],
        answer=canonical_answer_json({"technique": techniques[0]}),
        meta=ItemMeta(
            source=source,
            source_id=source_id,
            date=date,
            license=license_id,
            generator_version=GENERATOR_VERSION,
            train_ok=False,
            extra={
                "subset": subset,
                "valid_techniques": list(techniques),
                "rel_path": rel_path,
                "query_truncated": truncated,
                "masked": ch_name or ch_desc or ch_query,
                "gold_name_in_text": names_in_text(
                    f"{name}\n{desc_final}\n{query_final}", tech_names
                ),
                "remapped_techniques": remapped,
                "subject": {
                    "cve": sorted({c.upper() for c in CVE_RE.findall(text)}),
                    "ghsa": [], "advisory": [], "attack_id": [], "capec": [], "names": [],
                    "strings": strings,
                },
                **(extra or {}),
            },
        ),
    )


# ------------------------------------------------------------------ copies of older queries


def tokens(query: str) -> list[str]:
    query = re.sub(r"(?<!:)//[^\n]*", " ", query)
    return re.findall(r"\w+|[^\w\s]", query.lower())


def grams(query: str, n: int = 13) -> set[tuple[str, ...]]:
    t = tokens(query)
    if len(t) < n:
        return {tuple(t)} if t else set()
    return {tuple(t[i : i + n]) for i in range(len(t) - n + 1)}


class TwinIndex:
    """Best containment of a query's 13-token grams in one indexed document."""

    def __init__(self) -> None:
        self.index: dict[tuple[str, ...], set[int]] = defaultdict(set)
        self.exact: dict[str, str] = {}
        self.labels: list[str] = []

    def add(self, label: str, query: str) -> None:
        n = len(self.labels)
        self.labels.append(label)
        self.exact.setdefault(" ".join(tokens(query)), label)
        for g in grams(query):
            self.index[g].add(n)

    def best(self, query: str) -> tuple[float, str | None]:
        hit = self.exact.get(" ".join(tokens(query)))
        if hit:
            return 1.0, hit
        g = grams(query)
        counts = Counter(j for x in g for j in self.index.get(x, ()))
        if not counts:
            return 0.0, None
        j, n = counts.most_common(1)[0]
        return n / len(g), self.labels[j]


# ------------------------------------------------------------------ pilot draw


def stratum(item: Item) -> str:
    """Source folder: the Azure product folder, Azure Solutions, or the other repository."""
    if item.meta.source != AZURE_SOURCE:
        return item.meta.source
    parts = Path(item.meta.extra["rel_path"]).parts
    if parts[0] == "Hunting Queries":
        return f"azure:{parts[1]}" if len(parts) > 2 else "azure:Hunting Queries"
    return "azure:Solutions"


def stratified_draw(rows: list[tuple[str, str]], n: int, seed: int) -> list[str]:
    """IDs drawn proportionally (largest remainder) from ``(item_id, stratum)`` rows."""
    groups: dict[str, list[str]] = defaultdict(list)
    for item_id, s in rows:
        groups[s].append(item_id)
    n = min(n, len(rows))
    quota = {s: n * len(v) / len(rows) for s, v in groups.items()}
    take = {s: int(q) for s, q in quota.items()}
    for s in sorted(quota, key=lambda s: (-(quota[s] - int(quota[s])), s)):
        if sum(take.values()) >= n:
            break
        take[s] += 1
    rng = random.Random(seed)
    return sorted(i for s in sorted(groups) for i in rng.sample(sorted(groups[s]), take[s]))


# ------------------------------------------------------------------ tag check

VOTER_SYSTEM = (
    "You are a cyber threat intelligence analyst who checks MITRE ATT&CK technique tags on "
    "Microsoft Sentinel and Defender KQL queries. Reply with one JSON object and nothing else."
)


def technique_label(tid: str, attack: AttackCatalog) -> str:
    tech = attack.techniques[tid]
    name = tech.name
    if "." in tid:
        parent = attack.techniques.get(tid.split(".")[0])
        if parent is not None and not name.startswith(parent.name):
            name = f"{parent.name}: {name}"
    return f"{tid} {name}"


def excerpt_of(item: Item) -> str:
    """The prompt text of the item without the output format line. Holds no tag."""
    content = item.prompt[-1].content
    return content[content.index("Rule name: ") :]


def query_of(item: Item) -> str:
    m = re.search(r"KQL query:\n```kql\n(.*)\n```\Z", item.prompt[-1].content, re.DOTALL)
    if not m:
        raise ValueError(f"{item.id}: no KQL block in the prompt")
    return m.group(1)


def voter_request(item: Item, attack: AttackCatalog) -> dict[str, Any]:
    tags = item.meta.extra["valid_techniques"]
    tag_lines = "\n".join(f"{i}. {technique_label(t, attack)}" for i, t in enumerate(tags, 1))
    example = ", ".join(f'"{t}": "yes or no"' for t in tags)
    user = (
        f"{excerpt_of(item)}\n\n"
        f"Tagged ATT&CK Enterprise 20.1 techniques (number 1 is the primary tag):\n{tag_lines}\n\n"
        "1. For each tagged technique answer \"yes\" if the query, read with its name and "
        "description, detects or hunts behaviour that is an instance of that technique, and "
        "\"no\" if it does not.\n"
        "2. Name the one ATT&CK Enterprise technique or sub-technique you would assign to this "
        "query.\n"
        "3. Quote 1 to 3 whole lines of the KQL query that your answer rests on. Copy each "
        "complete line exactly as written, one line per quote, without ellipsis or changes.\n\n"
        f'Reply as JSON: {{"verdicts": {{{example}}}, "technique": "Txxxx or Txxxx.xxx", '
        '"reason": "one sentence", "evidence": [{"kind": "quote", "text": "a whole line copied from '
        'the query"}]}'
    )
    return {
        "item_id": item.id,
        "task": "t07",
        "prompt_version": PROMPT_VERSION,
        "messages": [{"role": "system", "content": VOTER_SYSTEM}, {"role": "user", "content": user}],
        "query_text": query_of(item),
        "tags": list(tags),
    }


def yes_no(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    s = str(value).strip().strip(".").lower()
    if s in ("yes", "no"):
        return s
    raise ValueError(f"verdict is not yes or no: {value!r}")


def parse_vote(content: str, request: dict) -> tuple[dict, list[dict]]:
    obj = extract_json_object(content)
    verdicts = obj.get("verdicts")
    if not isinstance(verdicts, dict):
        raise ValueError("no verdicts object")  # noqa: TRY004
    given = {str(k).strip().split()[0].upper(): v for k, v in verdicts.items() if str(k).strip()}
    missing = [t for t in request["tags"] if t not in given]
    if missing:
        raise ValueError(f"no verdict for {missing}")
    norm = {t: yes_no(given[t]) for t in request["tags"]}
    technique = str(obj.get("technique") or "").strip()
    if not technique:
        raise ValueError("no technique")
    evidence = []
    raw_ev = obj.get("evidence") or []
    if not isinstance(raw_ev, list):
        raise ValueError("evidence is not a list")  # noqa: TRY004
    for e in raw_ev:
        if isinstance(e, str):
            evidence.append({"kind": "quote", "text": e})
        elif isinstance(e, dict) and isinstance(e.get("text"), str):
            evidence.append({"kind": str(e.get("kind") or "quote"), "text": e["text"]})
    answer = {
        "supported": norm[request["tags"][0]],
        "verdicts": norm,
        "technique": technique.split()[0].rstrip(",;:").upper(),
        "reason": str(obj.get("reason") or "")[:600],
    }
    return answer, evidence


def match_level(
    technique: str | None, tags: list[str], attack: AttackCatalog, revoked: dict[str, str]
) -> str:
    """How a voter's own technique relates to the tag, after the same ID resolver."""
    if not technique:
        return "none"
    resolved, _, _, _ = resolve_techniques([technique], attack, revoked)
    if not resolved:
        return "invalid_id"
    tid = resolved[0]
    if tid == tags[0]:
        return "primary"
    if tid in tags:
        return "other_tag"
    if tid.split(".")[0] in {t.split(".")[0] for t in tags}:
        return "same_parent"
    return "different"


def route_of(majority_row: dict | None) -> str:
    """quick_accept only on a yes majority of three votes."""
    if (
        majority_row
        and majority_row["agreement"] in ("unanimous", "2_of_3")
        and majority_row["majority_label"] == "YES"
    ):
        return "quick_accept"
    return "full_review"


def verdict_of(majority_row: dict | None) -> str:
    if not majority_row or not majority_row["has_majority"] or not majority_row["majority_label"]:
        return "split"
    return str(majority_row["majority_label"]).lower()


# ------------------------------------------------------------------ review


def review_row(
    item: Item, majority_row: dict, votes: list[dict], anchor: bool, attack: AttackCatalog
) -> dict[str, Any]:
    """Common review row. ``majority_label`` is the tag (the gold), which the importer compares
    with a blind label; the yes/no majority and the route are in the question, which for an
    anchor says nothing about the tag."""
    tags = item.meta.extra["valid_techniques"]
    if anchor:
        question = (
            "Which one MITRE ATT&CK Enterprise 20.1 technique or sub-technique does this query "
            "detect or hunt? Give the ID in blind_label."
        )
    else:
        labels = "; ".join(technique_label(t, attack) for t in tags)
        question = (
            f"Tagged: {labels}. The first tag is the gold; the others are also accepted by the "
            f"scorer. Is the first tag supported by the query? Votes on it: "
            f"{verdict_of(majority_row)} ({majority_row['agreement']}), route {route_of(majority_row)}. "
            "accept keeps the tags; correct takes one technique ID in corrected_label; reject "
            "removes the item."
        )
    return {
        "item_id": item.id,
        "task": "t07",
        "subset": item.meta.extra["subset"],
        "source_excerpt": excerpt_of(item),
        "question": question,
        "votes": [
            {
                "voter": v["voter"],
                "model_id": v.get("model_id"),
                "answer": v.get("answer") if v.get("parse_ok") else v.get("refused") or "unparsed",
                "evidence": v.get("evidence") or [],
            }
            for v in sorted(votes, key=lambda v: v["voter"])
        ],
        "majority_label": tags[0],
        "agreement": majority_row["agreement"],
        "label_source": "source_original",
        "anchor": anchor,
        "valid_techniques": list(tags),
        "route": route_of(majority_row),
    }


def track_decisions(
    decisions: list[dict], review_rows: list[dict], attack: AttackCatalog, revoked: dict[str, str]
) -> list[dict]:
    """Kit importer decisions as Track E decisions: a blind label that is one of the tags is an
    accept; any other label is a correction to its ATT&CK 20.1 ID and stays listed for a second
    look. An ID that does not resolve raises."""
    rows = {r["item_id"]: r for r in review_rows}
    out = []
    for d in decisions:
        d = dict(d)
        raw = (d.get("corrected_label") or "").strip()
        if d["decision"] == "correct":
            resolved, _, _, _ = resolve_techniques([raw], attack, revoked)
            if len(resolved) != 1:
                raise ValueError(f"{d['item_id']}: {raw!r} is not one ATT&CK 20.1 technique ID")
            d["corrected_label"] = resolved[0]
        if d.get("anchor"):
            tags = rows[d["item_id"]]["valid_techniques"]
            label = d["corrected_label"] if d["decision"] == "correct" else tags[0]
            d["kit_anchor_decision"] = d["decision"]
            d["anchor_match"] = label == tags[0]
            if label in tags:
                d["decision"], d["corrected_label"] = "accept", None
        out.append(d)
    return out


def apply_decisions(test: list[Item], held: list[Item], decisions: list[dict]) -> list[Item]:
    """The test file after human review: rejects leave, corrections replace the answer and the
    accepted tags, and a held item enters only with an accept or a correction."""
    by_id = {d["item_id"]: d for d in decisions}
    out = []
    for item, is_held in [(i, False) for i in test] + [(i, True) for i in held]:
        d = by_id.get(item.id)
        if d is None:
            if not is_held:
                out.append(item)
            continue
        if d["decision"] == "reject":
            continue
        extra = dict(item.meta.extra)
        answer = item.answer
        if d["decision"] == "correct":
            extra["source_tag_answer"] = item.answer
            extra["source_valid_techniques"] = extra["valid_techniques"]
            extra["valid_techniques"] = [d["corrected_label"]]
            answer = canonical_answer_json({"technique": d["corrected_label"]})
            extra["human_review"] = "corrected"
        elif d["decision"] == "accept":
            extra["human_review"] = "accepted"
        else:
            raise ValueError(f"{item.id}: unknown decision {d['decision']!r}")
        extra["reviewer"] = d.get("reviewer")
        extra["review_anchor"] = bool(d.get("anchor"))
        out.append(item.model_copy(
            update={"answer": answer, "meta": item.meta.model_copy(update={"extra": extra})}, deep=True))
    return out
