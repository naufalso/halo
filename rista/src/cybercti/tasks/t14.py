"""t14: ATT&CK procedure example -> mitigations of the technique it describes.

Gold is the set of mitigations linked to the exact technique. Mitigations linked
only to its parent go in ``meta.extra.parent_mitigations`` (half credit in
precision). Techniques with no exact mitigations are skipped, since that gold
would score 0 against itself. IDs are removed from the prompt; mitigation names stay,
and ``meta.extra.gold_name_in_text`` records whether one occurs.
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
TASK = "t14"

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Give the MITRE ATT&CK Enterprise "
    "mitigations that address the technique described by the procedure example, as "
    f"mitigation IDs. Identifiers in the text may be replaced with {ID_PLACEHOLDER}. "
    "Reply with a single JSON object."
)
REPLY_FORMAT = '{"mitigations": ["Mxxxx"]}'


def mitigation_sets(
    attack: AttackCatalog, rec: ProcedureRecord
) -> tuple[frozenset[str], frozenset[str]] | None:
    """(exact, parent-only) mitigations; None when merged techniques disagree or exact is empty."""
    sets = {attack.mitigations_for_technique(tid) for tid in rec.technique_ids}
    if len(sets) != 1:
        return None
    (pair,) = sets
    if not pair[0]:
        return None
    return pair


def build_item(
    ctx: GenContext,
    attack: AttackCatalog,
    rec: ProcedureRecord,
    exact: frozenset[str],
    parent_only: frozenset[str],
) -> Item:
    split = ctx.split_for(rec.key, rec.date)
    names = [
        attack.mitigations[m].name for m in sorted(exact) if m in attack.mitigations
    ]
    text, n_ids = remove_attack_ids(rec.text, attack)
    found = names_in_text(text, names)
    user = f"Procedure example:\n{text}\n\nReply format: {REPLY_FORMAT}"
    return make_item(
        ctx,
        task=TASK,
        split=split,
        item_key=rec.key,
        system=SYSTEM_PROMPT,
        user=user,
        answer={"mitigations": sorted(exact)},
        source=ATTACK_SOURCE,
        source_id=rec.key,
        date=rec.date,
        license_name=ATTACK_LICENSE,
        generator_version=GENERATOR_VERSION,
        extra={
            **procedure_meta_extra(rec),
            "technique": rec.primary_technique,
            "parent_mitigations": sorted(parent_only),
            "gold_name_in_text": bool(found),
            "gold_names_found": found,
            "removed_id_count": n_ids,
        },
    )


def generate(ctx: GenContext) -> list[Item]:
    attack = require_attack(ctx)
    items: list[Item] = []
    for rec in procedure_records_for(ctx, attack):
        sets = mitigation_sets(attack, rec)
        if sets is None:
            continue
        items.append(build_item(ctx, attack, rec, *sets))
    return items
