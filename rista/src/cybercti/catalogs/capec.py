"""MITRE CAPEC catalog loader with parent/child attack pattern lookup."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

_CAPEC_NUM_RE = re.compile(r"^(?:CAPEC-)?(\d+)$", re.IGNORECASE)


def normalize_capec_id(value: str) -> str | None:
    """Normalize a CAPEC identifier to ``CAPEC-<num>``."""
    match = _CAPEC_NUM_RE.match(value.strip())
    if not match:
        return None
    return f"CAPEC-{int(match.group(1))}"


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


_BLOCK_TAGS = frozenset({"p", "div", "br", "li", "ul", "ol", "table", "tr", "pre"})
_INLINE_WS_RE = re.compile(r"[ \t\r\f\v]+")


def _block_text(elem: ET.Element) -> str:
    """Flatten XHTML-in-XML text, keeping one line per block element."""
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        tag = _local_tag(node.tag)
        if tag in _BLOCK_TAGS:
            parts.append("\n")
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child)
            if child.tail:
                parts.append(child.tail)
        if tag in _BLOCK_TAGS:
            parts.append("\n")

    walk(elem)
    lines = [_INLINE_WS_RE.sub(" ", line).strip() for line in "".join(parts).split("\n")]
    return "\n".join(line for line in lines if line)


@dataclass(frozen=True)
class CapecPattern:
    """One CAPEC attack pattern with the fields the t16/t17 generators need."""

    id: str
    name: str
    status: str
    examples: tuple[str, ...]
    related_weaknesses: tuple[str, ...]


class CapecCatalog:
    """CAPEC hierarchy lookup for parent/child attack pattern credit."""

    def __init__(
        self,
        *,
        known_capecs: frozenset[str],
        adjacency: dict[str, frozenset[str]],
        patterns: dict[str, CapecPattern] | None = None,
    ) -> None:
        self.known_capecs = known_capecs
        self.adjacency = adjacency
        # Added for the t16/t17 generators: CAPEC ID -> pattern details.
        self.patterns = patterns or {}

    @classmethod
    def from_xml(cls, path: str | Path) -> CapecCatalog:
        """Load CAPEC attack patterns and parent/child edges from MITRE CAPEC XML."""
        tree = ET.parse(path)
        root = tree.getroot()

        known: set[str] = set()
        adj: dict[str, set[str]] = defaultdict(set)
        patterns: dict[str, CapecPattern] = {}

        for elem in root.iter():
            if _local_tag(elem.tag) != "Attack_Pattern":
                continue
            raw_id = elem.attrib.get("ID")
            if not raw_id:
                continue
            capec_id = normalize_capec_id(raw_id)
            if not capec_id:
                continue
            known.add(capec_id)

            examples: list[str] = []
            weaknesses: list[str] = []
            for child in elem:
                ctag = _local_tag(child.tag)
                if ctag == "Example_Instances":
                    for ex in child:
                        if _local_tag(ex.tag) == "Example":
                            text = _block_text(ex)
                            if text:
                                examples.append(text)
                elif ctag == "Related_Weaknesses":
                    for rw in child:
                        cwe_raw = rw.attrib.get("CWE_ID", "")
                        cwe = f"CWE-{int(cwe_raw)}" if cwe_raw.isdigit() else None
                        if cwe and cwe not in weaknesses:
                            weaknesses.append(cwe)
            patterns[capec_id] = CapecPattern(
                id=capec_id,
                name=str(elem.attrib.get("Name", "")).strip(),
                status=str(elem.attrib.get("Status", "")).strip(),
                examples=tuple(examples),
                related_weaknesses=tuple(weaknesses),
            )

            for child in elem.iter():
                if _local_tag(child.tag) != "Related_Attack_Pattern":
                    continue
                nature = child.attrib.get("Nature")
                if nature not in ("ChildOf", "ParentOf"):
                    continue
                other_raw = child.attrib.get("CAPEC_ID")
                other_id = normalize_capec_id(other_raw) if other_raw else None
                if not other_id or other_id == capec_id:
                    continue
                adj[capec_id].add(other_id)
                adj[other_id].add(capec_id)

        return cls(
            known_capecs=frozenset(known),
            adjacency={k: frozenset(v) for k, v in adj.items()},
            patterns=patterns,
        )

    def is_parent_or_child(self, capec_a: str, capec_b: str) -> bool:
        """Return True when ``capec_a`` and ``capec_b`` have a direct parent/child edge."""
        norm_a = normalize_capec_id(capec_a)
        norm_b = normalize_capec_id(capec_b)
        if not norm_a or not norm_b or norm_a == norm_b:
            return False
        return norm_b in self.adjacency.get(norm_a, ())
