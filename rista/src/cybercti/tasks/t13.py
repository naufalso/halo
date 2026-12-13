"""t13: ATT&CK procedure example -> tactic set of the technique it describes.

IDs are removed from the prompt; tactic words stay in the prose.
``meta.extra.gold_name_in_text`` records whether a gold tactic name occurs.
"""

from __future__ import annotations

from cybercti.catalogs.attack import AttackCatalog
from cybercti.data.config import GenContext
from cybercti.schema import Item
from cybercti.tasks._attack_items import (
    ATTACK_LICENSE,
    ATTACK_SOURCE,
    ID_PLACEHOLDER,
    ProcedureRecord,
    make_item,
    names_in_text,
    procedure_meta_extra,
    procedure_records_for,
    remove_attack_ids,
    require_attack,
)

GENERATOR_VERSION = "0.4.0"
TASK = "t13"

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Give every MITRE ATT&CK Enterprise "
    "tactic that the technique described by the procedure example belongs to, as tactic "
    f"IDs. Identifiers in the text may be replaced with {ID_PLACEHOLDER}. Reply with a "
    "single JSON object."
)
REPLY_FORMAT = '{"tactics": ["TAxxxx"]}'


def tactic_set(attack: AttackCatalog, rec: ProcedureRecord) -> frozenset[str] | None:
    """Tactics of the record's technique; None when merged techniques disagree."""
    sets = {attack.tactics_for_technique(tid) for tid in rec.technique_ids}
    if len(sets) != 1:
        return None
    (tactics,) = sets
    return tactics or None


def build_item(
    ctx: GenContext,
    attack: AttackCatalog,
    rec: ProcedureRecord,
    tactics: frozenset[str],
) -> Item:
    split = ctx.split_for(rec.key, rec.date)
    text, n_ids = remove_attack_ids(rec.text, attack)
    names = [attack.tactics[t].name for t in sorted(tactics) if t in attack.tactics]
    found = names_in_text(text, names)
    user = f"Procedure example:\n{text}\n\nReply format: {REPLY_FORMAT}"
    return make_item(
        ctx,
        task=TASK,
        split=split,
        item_key=rec.key,
        system=SYSTEM_PROMPT,
        user=user,
        answer={"tactics": sorted(tactics)},
        source=ATTACK_SOURCE,
        source_id=rec.key,
        date=rec.date,
        license_name=ATTACK_LICENSE,
        generator_version=GENERATOR_VERSION,
        extra={
            **procedure_meta_extra(rec),
            "technique": rec.primary_technique,
            "gold_name_in_text": bool(found),
            "gold_names_found": found,
            "removed_id_count": n_ids,
        },
    )


def generate(ctx: GenContext) -> list[Item]:
    attack = require_attack(ctx)
    items: list[Item] = []
    for rec in procedure_records_for(ctx, attack):
        tactics = tactic_set(attack, rec)
        if tactics is None:
            continue
        items.append(build_item(ctx, attack, rec, tactics))
    return items
