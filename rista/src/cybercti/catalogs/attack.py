"""MITRE ATT&CK Enterprise STIX catalog loader and lookup helpers."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_TECHNIQUE_RE = re.compile(r"\b(T\d{4}(?:\.\d{3})?)\b", re.IGNORECASE)
_TACTIC_RE = re.compile(r"\b(TA\d{4})\b", re.IGNORECASE)
_MITIGATION_RE = re.compile(r"\b(M\d{4})\b", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_GROUP_SUFFIX_RE = re.compile(r"[\s_-]+(?:group|team)$")


def normalize_technique_id(value: str) -> str | None:
    """Normalize an ATT&CK technique or sub-technique ID (e.g. ``T1059.001``)."""
    match = _TECHNIQUE_RE.search(value.strip())
    return match.group(1).upper() if match else None


def parent_technique_id(technique_id: str) -> str:
    """Return the parent technique ID (``T1059`` for ``T1059.001`` or ``T1059``)."""
    norm = normalize_technique_id(technique_id) or technique_id.strip().upper()
    return norm.split(".", 1)[0]


def normalize_tactic_id(value: str) -> str | None:
    """Normalize an ATT&CK tactic ID (e.g. ``TA0002``)."""
    match = _TACTIC_RE.search(value.strip())
    return match.group(1).upper() if match else None


def normalize_mitigation_id(value: str) -> str | None:
    """Normalize an ATT&CK mitigation ID (e.g. ``M1042``)."""
    match = _MITIGATION_RE.search(value.strip())
    return match.group(1).upper() if match else None


def normalize_group_key(name: str) -> str:
    """Normalize a threat group name or alias for alias-aware matching.

    A trailing " group" or " team" is dropped, so "Lazarus" matches "Lazarus Group" and
    "Sandworm" matches "Sandworm Team".
    """
    text = _GROUP_SUFFIX_RE.sub("", name.strip().lower())
    return _NON_ALNUM_RE.sub("", text)


def _extract_mitre_id(stix_obj: dict[str, Any]) -> str | None:
    for ref in stix_obj.get("external_references", []) or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return str(ref["external_id"]).upper()
    return None


def _is_inactive(stix_obj: dict[str, Any]) -> bool:
    return bool(stix_obj.get("revoked") or stix_obj.get("x_mitre_deprecated"))


def _iso_day(timestamp: Any) -> str:
    text = str(timestamp or "")
    return text[:10] if len(text) >= 10 else ""


@dataclass(frozen=True)
class AttackTactic:
    """Single ATT&CK tactic entry."""

    id: str
    name: str
    shortname: str


@dataclass(frozen=True)
class AttackTechnique:
    """Single ATT&CK technique or sub-technique entry."""

    id: str
    name: str
    parent_id: str | None
    tactics: tuple[str, ...]
    is_subtechnique: bool


@dataclass(frozen=True)
class AttackMitigation:
    """Single ATT&CK mitigation entry."""

    id: str
    name: str


@dataclass(frozen=True)
class AttackGroup:
    """Single ATT&CK intrusion set (threat group) with aliases."""

    id: str
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class GroupTechniqueRel:
    """Dated group-to-technique ``uses`` relationship with procedure text."""

    rel_id: str
    group_id: str
    group_name: str
    technique_id: str
    description: str
    created: str
    modified: str


@dataclass(frozen=True)
class ProcedureRel:
    """Dated ``uses`` relationship from a group, software or campaign to a technique.

    ``description`` is the raw STIX text (markdown links and citations included).
    """

    rel_id: str
    source_stix_id: str
    source_type: str
    source_id: str
    source_name: str
    technique_id: str
    description: str
    created: str
    modified: str


@dataclass(frozen=True)
class AttackEntity:
    """Group, software or campaign with its STIX metadata (for generators)."""

    id: str
    stix_id: str
    type: str
    name: str
    aliases: tuple[str, ...]
    description: str
    created: str
    modified: str


_ENTITY_TYPES = ("intrusion-set", "malware", "tool", "campaign")


def _load_procedure_index(
    objects: list[dict[str, Any]],
    stix_to_technique: dict[str, str],
) -> tuple[
    dict[str, AttackEntity],
    tuple[ProcedureRel, ...],
    dict[str, frozenset[str]],
    dict[str, frozenset[str]],
]:
    """Index groups, software and campaigns plus their procedure relationships."""
    entities: dict[str, AttackEntity] = {}
    stix_to_entity: dict[str, AttackEntity] = {}
    for obj in objects:
        if obj.get("type") not in _ENTITY_TYPES or _is_inactive(obj):
            continue
        ent_id = _extract_mitre_id(obj)
        if not ent_id:
            continue
        name = str(obj.get("name", ent_id)).strip()
        aliases: list[str] = [name]
        for field in ("aliases", "x_mitre_aliases"):
            for alias in obj.get(field, []) or []:
                alias_str = str(alias).strip()
                if alias_str and alias_str not in aliases:
                    aliases.append(alias_str)
        entity = AttackEntity(
            id=ent_id,
            stix_id=str(obj["id"]),
            type=str(obj["type"]),
            name=name,
            aliases=tuple(aliases),
            description=str(obj.get("description", "") or "").strip(),
            created=_iso_day(obj.get("created")),
            modified=_iso_day(obj.get("modified")),
        )
        entities[ent_id] = entity
        stix_to_entity[entity.stix_id] = entity

    procedure_rels: list[ProcedureRel] = []
    group_software: dict[str, set[str]] = defaultdict(set)
    campaign_groups: dict[str, set[str]] = defaultdict(set)
    for obj in objects:
        if obj.get("type") != "relationship" or _is_inactive(obj):
            continue
        rel_type = obj.get("relationship_type")
        source = stix_to_entity.get(str(obj.get("source_ref", "")))
        target_ref = str(obj.get("target_ref", ""))
        if source is None:
            continue
        if rel_type == "attributed-to":
            target = stix_to_entity.get(target_ref)
            if source.type == "campaign" and target is not None and target.type == "intrusion-set":
                campaign_groups[source.id].add(target.id)
            continue
        if rel_type != "uses":
            continue
        target_ent = stix_to_entity.get(target_ref)
        if source.type == "intrusion-set" and target_ent is not None and target_ent.type in (
            "malware",
            "tool",
        ):
            group_software[source.id].add(target_ent.id)
            continue
        tid = stix_to_technique.get(target_ref)
        desc = str(obj.get("description", "") or "").strip()
        created = _iso_day(obj.get("created"))
        if not (tid and desc and created):
            continue
        procedure_rels.append(
            ProcedureRel(
                rel_id=str(obj.get("id", "")),
                source_stix_id=source.stix_id,
                source_type=source.type,
                source_id=source.id,
                source_name=source.name,
                technique_id=tid,
                description=desc,
                created=created,
                modified=_iso_day(obj.get("modified")),
            )
        )
    procedure_rels.sort(key=lambda r: (r.created, r.rel_id))
    return (
        entities,
        tuple(procedure_rels),
        {k: frozenset(v) for k, v in sorted(group_software.items())},
        {k: frozenset(v) for k, v in sorted(campaign_groups.items())},
    )


class AttackCatalog:
    """In-memory index over MITRE ATT&CK Enterprise STIX data."""

    def __init__(
        self,
        *,
        tactics: dict[str, AttackTactic],
        tactic_shortname_to_id: dict[str, str],
        techniques: dict[str, AttackTechnique],
        mitigations: dict[str, AttackMitigation],
        technique_mitigations: dict[str, frozenset[str]],
        groups: dict[str, AttackGroup],
        alias_to_group_ids: dict[str, frozenset[str]],
        group_technique_rels: tuple[GroupTechniqueRel, ...],
        procedure_rels: tuple[ProcedureRel, ...] = (),
        entities: dict[str, AttackEntity] | None = None,
        group_software_ids: dict[str, frozenset[str]] | None = None,
        campaign_group_ids: dict[str, frozenset[str]] | None = None,
    ) -> None:
        self.tactics = tactics
        self.tactic_shortname_to_id = tactic_shortname_to_id
        self.techniques = techniques
        self.mitigations = mitigations
        self.technique_mitigations = technique_mitigations
        self.groups = groups
        self.alias_to_group_ids = alias_to_group_ids
        self.group_technique_rels = group_technique_rels
        # Added for the Stage 3 generators (t12 to t15); empty when not loaded.
        # ``procedure_rels``: every active uses relationship to a technique from an
        # intrusion set, malware, tool or campaign, sorted by (created, rel_id).
        # ``entities``: ATT&CK ID (G/S/C) -> AttackEntity.
        # ``group_software_ids``: group ID -> software IDs the group uses.
        # ``campaign_group_ids``: campaign ID -> group IDs it is attributed to.
        self.procedure_rels = procedure_rels
        self.entities = entities or {}
        self.group_software_ids = group_software_ids or {}
        self.campaign_group_ids = campaign_group_ids or {}

    @classmethod
    def from_stix_file(cls, path: str | Path) -> AttackCatalog:
        """Load an AttackCatalog from a STIX 2.x bundle JSON file."""
        bundle = json.loads(Path(path).read_text(encoding="utf-8"))
        objects: list[dict[str, Any]] = bundle.get("objects", [])

        tactics: dict[str, AttackTactic] = {}
        tactic_shortname_to_id: dict[str, str] = {}
        for obj in objects:
            if obj.get("type") != "x-mitre-tactic" or _is_inactive(obj):
                continue
            ta_id = _extract_mitre_id(obj)
            shortname = str(obj.get("x_mitre_shortname", "")).strip()
            if not ta_id or not shortname:
                continue
            tactics[ta_id] = AttackTactic(
                id=ta_id,
                name=str(obj.get("name", ta_id)),
                shortname=shortname,
            )
            tactic_shortname_to_id[shortname] = ta_id

        techniques: dict[str, AttackTechnique] = {}
        stix_to_technique: dict[str, str] = {}
        for obj in objects:
            if obj.get("type") != "attack-pattern" or _is_inactive(obj):
                continue
            tid = _extract_mitre_id(obj)
            if not tid:
                continue
            stix_to_technique[str(obj["id"])] = tid
            phase_tactics: list[str] = []
            for phase in obj.get("kill_chain_phases", []) or []:
                if phase.get("kill_chain_name") != "mitre-attack":
                    continue
                ta_id = tactic_shortname_to_id.get(str(phase.get("phase_name", "")))
                if ta_id and ta_id not in phase_tactics:
                    phase_tactics.append(ta_id)
            is_sub = bool(obj.get("x_mitre_is_subtechnique")) or ("." in tid)
            parent = parent_technique_id(tid) if is_sub else None
            techniques[tid] = AttackTechnique(
                id=tid,
                name=str(obj.get("name", tid)),
                parent_id=parent,
                tactics=tuple(phase_tactics),
                is_subtechnique=is_sub,
            )

        mitigations: dict[str, AttackMitigation] = {}
        stix_to_mitigation: dict[str, str] = {}
        for obj in objects:
            if obj.get("type") != "course-of-action" or _is_inactive(obj):
                continue
            mid = _extract_mitre_id(obj)
            if not mid:
                continue
            stix_to_mitigation[str(obj["id"])] = mid
            mitigations[mid] = AttackMitigation(id=mid, name=str(obj.get("name", mid)))

        tech_mit_sets: dict[str, set[str]] = defaultdict(set)
        for obj in objects:
            if obj.get("type") != "relationship" or _is_inactive(obj):
                continue
            if obj.get("relationship_type") != "mitigates":
                continue
            mid = stix_to_mitigation.get(str(obj.get("source_ref", "")))
            tid = stix_to_technique.get(str(obj.get("target_ref", "")))
            if mid and tid:
                tech_mit_sets[tid].add(mid)
        technique_mitigations = {tid: frozenset(mids) for tid, mids in tech_mit_sets.items()}

        groups: dict[str, AttackGroup] = {}
        stix_to_group: dict[str, AttackGroup] = {}
        alias_sets: dict[str, set[str]] = defaultdict(set)
        for obj in objects:
            if obj.get("type") != "intrusion-set" or _is_inactive(obj):
                continue
            gid = _extract_mitre_id(obj)
            if not gid:
                continue
            name = str(obj.get("name", gid)).strip()
            raw_aliases = [name, gid]
            for field in ("aliases", "x_mitre_aliases"):
                for alias in obj.get(field, []) or []:
                    alias_str = str(alias).strip()
                    if alias_str and alias_str not in raw_aliases:
                        raw_aliases.append(alias_str)
            group = AttackGroup(id=gid, name=name, aliases=tuple(raw_aliases))
            groups[gid] = group
            stix_to_group[str(obj["id"])] = group
            for alias in raw_aliases:
                key = normalize_group_key(alias)
                if key:
                    alias_sets[key].add(gid)

        alias_to_group_ids = {k: frozenset(v) for k, v in alias_sets.items()}

        rels: list[GroupTechniqueRel] = []
        for obj in objects:
            if obj.get("type") != "relationship" or _is_inactive(obj):
                continue
            if obj.get("relationship_type") != "uses":
                continue
            group = stix_to_group.get(str(obj.get("source_ref", "")))
            tid = stix_to_technique.get(str(obj.get("target_ref", "")))
            desc = str(obj.get("description", "")).strip()
            created = _iso_day(obj.get("created"))
            modified = _iso_day(obj.get("modified"))
            if not (group and tid and desc and created):
                continue
            rels.append(
                GroupTechniqueRel(
                    rel_id=str(obj.get("id", "")),
                    group_id=group.id,
                    group_name=group.name,
                    technique_id=tid,
                    description=desc,
                    created=created,
                    modified=modified,
                )
            )

        rels.sort(key=lambda r: (r.created, r.group_id, r.technique_id, r.rel_id))

        entities, procedure_rels, group_software_ids, campaign_group_ids = (
            _load_procedure_index(objects, stix_to_technique)
        )
        return cls(
            tactics=tactics,
            tactic_shortname_to_id=tactic_shortname_to_id,
            techniques=techniques,
            mitigations=mitigations,
            technique_mitigations=technique_mitigations,
            groups=groups,
            alias_to_group_ids=alias_to_group_ids,
            group_technique_rels=tuple(rels),
            procedure_rels=procedure_rels,
            entities=entities,
            group_software_ids=group_software_ids,
            campaign_group_ids=campaign_group_ids,
        )

    def tactics_for_technique(self, technique_id: str) -> frozenset[str]:
        """Return tactic IDs (``TAxxxx``) for a technique or its parent."""
        norm = normalize_technique_id(technique_id)
        if not norm:
            return frozenset()
        tech = self.techniques.get(norm)
        if tech is not None and tech.tactics:
            return frozenset(tech.tactics)
        parent = self.techniques.get(parent_technique_id(norm))
        if parent is not None:
            return frozenset(parent.tactics)
        return frozenset()

    def mitigations_for_technique(
        self,
        technique_id: str,
    ) -> tuple[frozenset[str], frozenset[str]]:
        """Return ``(exact_mitigations, parent_only_mitigations)`` for a technique."""
        norm = normalize_technique_id(technique_id)
        if not norm:
            return frozenset(), frozenset()
        exact = self.technique_mitigations.get(norm, frozenset())
        parent = parent_technique_id(norm)
        if parent == norm:
            return exact, frozenset()
        parent_all = self.technique_mitigations.get(parent, frozenset())
        return exact, parent_all - exact

    def resolve_group_ids(self, name: str) -> frozenset[str]:
        """Return matching ATT&CK group IDs for a group name or alias."""
        key = normalize_group_key(name)
        return self.alias_to_group_ids.get(key, frozenset()) if key else frozenset()

    def aliases_for_group_name(self, name: str) -> frozenset[str]:
        """Return all known aliases for any group matching ``name``."""
        out: set[str] = {name}
        for gid in self.resolve_group_ids(name):
            group = self.groups.get(gid)
            if group is not None:
                out.update(group.aliases)
        return frozenset(out)

    def same_group(
        self,
        pred_name: str,
        gold_names: list[str] | tuple[str, ...],
        *,
        extra_aliases: tuple[str, ...] | list[str] = (),
    ) -> bool:
        """Check whether ``pred_name`` matches any gold group via exact key or ATT&CK aliases."""
        pred_key = normalize_group_key(pred_name)
        if not pred_key:
            return False

        gold_keys: set[str] = set()
        gold_gids: set[str] = set()
        for raw_name in [*gold_names, *extra_aliases]:
            key = normalize_group_key(raw_name)
            if key:
                gold_keys.add(key)
            gold_gids.update(self.resolve_group_ids(raw_name))

        if pred_key in gold_keys:
            return True
        pred_gids = self.resolve_group_ids(pred_name)
        return bool(pred_gids and gold_gids and (pred_gids & gold_gids))
