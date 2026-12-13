"""MITRE CWE catalog loader with CWE-1000 research view distance lookup."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict, deque
from pathlib import Path

_CWE_NUM_RE = re.compile(r"^(?:CWE-)?(\d+)$", re.IGNORECASE)
# CWE entries with these statuses are not used as t04 gold labels.
SKIPPED_GOLD_STATUSES = frozenset({"Deprecated", "Obsolete"})


def normalize_cwe_id(value: str) -> str | None:
    """Normalize a CWE identifier to ``CWE-<num>``."""
    match = _CWE_NUM_RE.match(value.strip())
    if not match:
        return None
    return f"CWE-{int(match.group(1))}"


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class CweCatalog:
    """CWE-1000 research view graph for computing hierarchical CWE distances."""

    def __init__(
        self,
        *,
        known_cwes: frozenset[str],
        adjacency: dict[str, frozenset[str]],
        statuses: dict[str, str] | None = None,
        names: dict[str, str] | None = None,
        entry_statuses: dict[str, str] | None = None,
    ) -> None:
        self.known_cwes = known_cwes
        self.adjacency = adjacency
        # Added for the t17 generator: CWE ID -> Status attribute and Name.
        self.statuses = statuses or {}
        self.names = names or {}
        # Added for the t04 generator: CWE ID -> Status for every Weakness, Category
        # and Grouping. ``known_cwes`` and ``statuses`` stay Weakness-only.
        self.entry_statuses = entry_statuses or {}

    def is_usable_label(self, cwe_id: str) -> bool:
        """True when a normalized CWE ID can be a t04 gold label.

        The catalog must list it as a Weakness, Category (CWE 4.x) or Grouping
        (CWE 5.0), with a status other than Deprecated or Obsolete. t17 keeps its own
        Weakness-only rule.
        """
        status = self.entry_statuses.get(cwe_id)
        return status is not None and status not in SKIPPED_GOLD_STATUSES

    @classmethod
    def from_xml(cls, path: str | Path, *, view_id: str = "1000") -> CweCatalog:
        """Load CWE-1000 parent/child edges from a MITRE CWE XML file."""
        tree = ET.parse(path)
        root = tree.getroot()

        known: set[str] = set()
        adj: dict[str, set[str]] = defaultdict(set)
        statuses: dict[str, str] = {}
        names: dict[str, str] = {}
        entry_statuses: dict[str, str] = {}

        for elem in root.iter():
            tag = _local_tag(elem.tag)
            if tag in ("Weakness", "Category", "Grouping"):
                entry_id = normalize_cwe_id(elem.attrib.get("ID", ""))
                if entry_id:
                    entry_statuses[entry_id] = str(
                        elem.attrib.get("Status", "")
                    ).strip()
            if tag != "Weakness":
                continue
            raw_id = elem.attrib.get("ID")
            if not raw_id:
                continue
            cwe_id = normalize_cwe_id(raw_id)
            if not cwe_id:
                continue
            known.add(cwe_id)
            statuses[cwe_id] = str(elem.attrib.get("Status", "")).strip()
            names[cwe_id] = str(elem.attrib.get("Name", "")).strip()

            for child in elem.iter():
                if _local_tag(child.tag) != "Related_Weakness":
                    continue
                if child.attrib.get("View_ID") != view_id:
                    continue
                nature = child.attrib.get("Nature")
                if nature not in ("ChildOf", "ParentOf"):
                    continue
                other_raw = child.attrib.get("CWE_ID")
                other_id = normalize_cwe_id(other_raw) if other_raw else None
                if not other_id or other_id == cwe_id:
                    continue
                adj[cwe_id].add(other_id)
                adj[other_id].add(cwe_id)

        return cls(
            known_cwes=frozenset(known),
            adjacency={k: frozenset(v) for k, v in adj.items()},
            statuses=statuses,
            names=names,
            entry_statuses=entry_statuses,
        )

    def distance(self, cwe_a: str, cwe_b: str, *, max_dist: int = 3) -> int | None:
        """Return shortest undirected distance in CWE-1000 up to ``max_dist``, else None."""
        norm_a = normalize_cwe_id(cwe_a)
        norm_b = normalize_cwe_id(cwe_b)
        if not norm_a or not norm_b:
            return None
        if norm_a == norm_b:
            return 0
        if max_dist <= 0:
            return None

        visited = {norm_a}
        queue: deque[tuple[str, int]] = deque([(norm_a, 0)])
        while queue:
            node, dist = queue.popleft()
            if dist >= max_dist:
                continue
            next_dist = dist + 1
            for neighbor in self.adjacency.get(node, ()):
                if neighbor == norm_b:
                    return next_dist
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, next_dist))
        return None
