"""t15: attribution. Text about one group with its names hidden -> ranked groups.

Two item kinds:

* ``description``: the group's ATT&CK intrusion-set description. Key = group STIX
  ID, date = group ``modified`` (the day the description was last public in this
  form; it can carry facts up to then), falling back to ``created``.
* ``procedure_bundle``: 5 to 10 of the group's procedure sentences. The group's
  sentences are first split with the same rule t12 to t14 use for each sentence
  (``ctx.split_for(record key, record date)``), then bundled within one split, so a
  sentence never sits in a different split here than in t12 to t14. Test bundles
  therefore hold post-cutoff sentences only. Date = latest sentence date.

Masking: names, aliases and ATT&CK IDs of the group and of every group that shares
an alias with it become ``[GROUP]``; names of campaigns ATT&CK attributes to those
groups become ``[CAMPAIGN]``. Markdown links are resolved first, so a linked name
is masked by its ATT&CK ID, then plain-text names are matched, longest first.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from cybercti.catalogs.attack import AttackCatalog, AttackEntity
from cybercti.data.config import GenContext
from cybercti.schema import Item, Split
from cybercti.tasks._attack_items import (
    ATTACK_LICENSE,
    ATTACK_LINK_RE,
    ATTACK_SOURCE,
    CAMPAIGN_ID_RE,
    GROUP_ID_RE,
    ProcedureRecord,
    clean_text,
    make_item,
    mask_ids,
    mask_term_map,
    procedure_blocklist,
    procedure_records,
    require_attack,
)

GENERATOR_VERSION = "0.5.0"
TASK = "t15"
GROUP_MASK = "[GROUP]"
CAMPAIGN_MASK = "[CAMPAIGN]"
MIN_BUNDLE = 5
MAX_BUNDLE = 10

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Attribute the activity to the MITRE "
    "ATT&CK threat group it describes. The group's names and aliases are replaced with "
    f"{GROUP_MASK}, and campaigns attributed to it with {CAMPAIGN_MASK}. Give at most "
    "3 group names, most likely first. Reply with a single JSON object."
)
REPLY_FORMAT = '{"groups": ["<group name>", "..."]}'

_GROUP_SUFFIX_RE = re.compile(r"[\s_-]+(?:group|team)$", re.IGNORECASE)


@dataclass(frozen=True)
class GroupMask:
    """What to hide for one target group."""

    group_id: str
    group_ids: frozenset[str]
    campaign_ids: frozenset[str]
    terms: dict[str, str | None]
    gold_aliases: tuple[str, ...]
    unique_software: dict[str, str]


def _name_variants(name: str) -> list[str]:
    out = [name]
    stem = _GROUP_SUFFIX_RE.sub("", name).strip()
    if stem and stem != name and len(stem) >= 3:
        out.append(stem)
    return out


def associated_group_ids(attack: AttackCatalog, gid: str) -> frozenset[str]:
    """The group plus every group that shares a normalized alias with it."""
    out = {gid}
    group = attack.groups.get(gid)
    if group is not None:
        for alias in group.aliases:
            out |= attack.resolve_group_ids(alias)
    return frozenset(out)


def software_users(attack: AttackCatalog) -> dict[str, frozenset[str]]:
    """Software ID -> IDs of the groups that ATT&CK says use it."""
    users: dict[str, set[str]] = {}
    for gid, sids in attack.group_software_ids.items():
        for sid in sids:
            users.setdefault(sid, set()).add(gid)
    return {sid: frozenset(g) for sid, g in sorted(users.items())}


def build_group_mask(
    attack: AttackCatalog, gid: str, users: dict[str, frozenset[str]]
) -> GroupMask:
    group_ids = associated_group_ids(attack, gid)
    campaign_ids = frozenset(
        cid for cid, gids in attack.campaign_group_ids.items() if gids & group_ids
    )
    terms: dict[str, str | None] = {}
    for cid in sorted(campaign_ids):
        ent = attack.entities.get(cid)
        if ent is None:
            continue
        for alias in ent.aliases:
            terms[alias] = CAMPAIGN_MASK
        terms[cid] = CAMPAIGN_MASK
    for g in sorted(group_ids):
        group = attack.groups.get(g)
        if group is None:
            continue
        for alias in group.aliases:
            for variant in _name_variants(alias):
                terms[variant] = GROUP_MASK
    # Software that other groups also use keeps its name when it contains a masked
    # term ("Cobalt Strike" for Cobalt Group). Software used only by these groups is
    # masked like the group ("Winnti for Windows" for Winnti Group).
    lowered = {t.lower() for t in terms}
    inside = re.compile(
        r"(?<![\w])(?:" + "|".join(re.escape(t) for t in sorted(lowered)) + r")(?![\w])"
    )
    for sid, gids in users.items():
        ent = attack.entities.get(sid)
        if ent is None or not (gids - group_ids):
            continue
        for alias in ent.aliases:
            low = alias.lower()
            if low not in lowered and inside.search(low):
                terms[alias] = None
    group = attack.groups[gid]
    gold: list[str] = []
    for alias in group.aliases:
        for variant in _name_variants(alias):
            if variant not in gold:
                gold.append(variant)
    soft = {
        attack.entities[sid].name: sid
        for sid, gids in users.items()
        if gids == frozenset({gid}) and sid in attack.entities
    }
    return GroupMask(
        group_id=gid,
        group_ids=group_ids,
        campaign_ids=campaign_ids,
        terms=terms,
        gold_aliases=tuple(gold),
        unique_software=soft,
    )


def mask_group_text(raw: str, mask: GroupMask) -> tuple[str, dict[str, Any]]:
    """Hide the group (and associated groups and campaigns) in a raw ATT&CK description."""
    link_masks = 0

    def link_repl(match: re.Match[str]) -> str:
        nonlocal link_masks
        text, kind, path = match.group(1), match.group(2), match.group(3)
        ent_id = path.strip("/").split("/")[0].upper()
        if kind == "groups" and ent_id in mask.group_ids:
            link_masks += 1
            return GROUP_MASK
        if kind == "campaigns" and ent_id in mask.campaign_ids:
            link_masks += 1
            return CAMPAIGN_MASK
        return text

    text = ATTACK_LINK_RE.sub(link_repl, raw)
    text = clean_text(text)
    # Letter and digit boundaries, so "_" does not hide a name (READ_ME_MEDUSA).
    text, found = mask_term_map(text, mask.terms, alnum_boundaries=True)
    text, n_gid = mask_ids(
        text, GROUP_ID_RE, GROUP_MASK, keep=lambda m: m.upper() not in mask.group_ids
    )
    text, n_cid = mask_ids(
        text,
        CAMPAIGN_ID_RE,
        CAMPAIGN_MASK,
        keep=lambda m: m.upper() not in mask.campaign_ids,
    )
    soft_found = sorted(
        name
        for name in mask.unique_software
        if re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", text, re.IGNORECASE)
    )
    return text, {
        "masked_link_count": link_masks,
        "masked_terms": found,
        "masked_id_count": n_gid + n_cid,
        "unique_software_mentioned": soft_found,
    }


def _bundle_sizes(n: int) -> list[int]:
    if n < MIN_BUNDLE:
        return []
    count = -(-n // MAX_BUNDLE)
    base, rem = divmod(n, count)
    return [base + (1 if i < rem else 0) for i in range(count)]


def _base_extra(attack: AttackCatalog, mask: GroupMask, kind: str) -> dict[str, Any]:
    group = attack.groups[mask.group_id]
    return {
        "kind": kind,
        "group_id": group.id,
        "group_name": group.name,
        "gold_aliases": list(mask.gold_aliases),
        "masked_group_ids": sorted(mask.group_ids),
        "masked_campaign_ids": sorted(mask.campaign_ids),
    }


def description_item(
    ctx: GenContext, attack: AttackCatalog, ent: AttackEntity, mask: GroupMask
) -> Item | None:
    text, stats = mask_group_text(ent.description, mask)
    date = ent.modified or ent.created
    if not text or not date:
        return None
    split = ctx.split_for(ent.stix_id, date)
    user = f"Threat group profile:\n{text}\n\nReply format: {REPLY_FORMAT}"
    return make_item(
        ctx,
        task=TASK,
        split=split,
        item_key=f"{ent.id}_desc",
        system=SYSTEM_PROMPT,
        user=user,
        answer={"groups": [attack.groups[ent.id].name]},
        source=ATTACK_SOURCE,
        source_id=ent.stix_id,
        date=date,
        license_name=ATTACK_LICENSE,
        generator_version=GENERATOR_VERSION,
        extra={
            **_base_extra(attack, mask, "description"),
            "group_created": ent.created,
            "group_modified": ent.modified,
            **stats,
        },
    )


def bundle_items(
    ctx: GenContext,
    attack: AttackCatalog,
    ent: AttackEntity,
    mask: GroupMask,
    records: list[ProcedureRecord],
) -> list[Item]:
    by_split: dict[Split, list[ProcedureRecord]] = {"train": [], "dev": [], "test": []}
    blocked = procedure_blocklist(ctx.cutoff_date)
    for rec in records:
        split = ctx.split_for(rec.key, rec.date)
        if split != "test" and blocked.intersection(rec.rel_ids):
            continue
        by_split[split].append(rec)
    items: list[Item] = []
    for split in ("train", "dev", "test"):
        pool = sorted(by_split[split], key=lambda r: r.key)
        sizes = _bundle_sizes(len(pool))
        if not sizes:
            continue
        rng = random.Random(f"{ctx.seed}:{TASK}:{ent.id}:{split}")
        rng.shuffle(pool)
        start = 0
        for idx, size in enumerate(sizes):
            chunk = pool[start : start + size]
            start += size
            lines: list[str] = []
            agg: dict[str, Any] = {
                "masked_link_count": 0,
                "masked_terms": set(),
                "masked_id_count": 0,
                "unique_software_mentioned": set(),
            }
            for n, rec in enumerate(chunk, start=1):
                text, stats = mask_group_text(rec.raw, mask)
                lines.append(f"{n}. {text}")
                agg["masked_link_count"] += stats["masked_link_count"]
                agg["masked_id_count"] += stats["masked_id_count"]
                agg["masked_terms"].update(stats["masked_terms"])
                agg["unique_software_mentioned"].update(
                    stats["unique_software_mentioned"]
                )
            date = max(r.date for r in chunk)
            user = (
                "Procedure examples attributed to one threat group:\n"
                + "\n".join(lines)
                + f"\n\nReply format: {REPLY_FORMAT}"
            )
            items.append(
                make_item(
                    ctx,
                    task=TASK,
                    split=split,
                    item_key=f"{ent.id}_b{idx}",
                    system=SYSTEM_PROMPT,
                    user=user,
                    answer={"groups": [attack.groups[ent.id].name]},
                    source=ATTACK_SOURCE,
                    source_id=f"{ent.stix_id}#{split}-b{idx}",
                    date=date,
                    license_name=ATTACK_LICENSE,
                    generator_version=GENERATOR_VERSION,
                    extra={
                        **_base_extra(attack, mask, "procedure_bundle"),
                        "record_keys": [r.key for r in chunk],
                        "masked_link_count": agg["masked_link_count"],
                        "masked_id_count": agg["masked_id_count"],
                        "masked_terms": sorted(agg["masked_terms"]),
                        "unique_software_mentioned": sorted(
                            agg["unique_software_mentioned"]
                        ),
                    },
                )
            )
    return items


def generate(ctx: GenContext) -> list[Item]:
    attack = require_attack(ctx)
    users = software_users(attack)
    records_by_group: dict[str, list[ProcedureRecord]] = {}
    for rec in procedure_records(attack):
        if rec.source_type == "intrusion-set":
            records_by_group.setdefault(rec.source_id, []).append(rec)
    items: list[Item] = []
    for gid in sorted(attack.groups):
        ent = attack.entities.get(gid)
        if ent is None or ent.type != "intrusion-set":
            continue
        mask = build_group_mask(attack, gid, users)
        item = description_item(ctx, attack, ent, mask)
        if item is not None:
            items.append(item)
        items.extend(
            bundle_items(ctx, attack, ent, mask, records_by_group.get(gid, []))
        )
    return items
