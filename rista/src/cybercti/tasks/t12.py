"""t12: ATT&CK procedure example -> technique (sub-technique when the target is one).

IDs (technique, tactic, mitigation, CAPEC, CWE, ATT&CK URLs) are removed from the
prompt. Technique names stay in the prose, since a sentence that names PowerShell is
legitimate evidence; ``meta.extra.gold_name_in_text`` records whether the gold
technique's name or its parent's name occurs, so eval can score both subsets.
"""

from __future__ import annotations

from cybercti.catalogs.attack import AttackCatalog, parent_technique_id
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

GENERATOR_VERSION = "0.5.0"
TASK = "t12"

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Map the procedure example to the "
    "MITRE ATT&CK Enterprise technique it describes. Give the sub-technique ID when a "
    "sub-technique applies, otherwise the technique ID. Identifiers in the text may be "
    f"replaced with {ID_PLACEHOLDER}. Reply with a single JSON object."
)
REPLY_FORMAT = '{"technique": "Txxxx or Txxxx.xxx"}'


def technique_names(
    attack: AttackCatalog, technique_ids: list[str] | tuple[str, ...]
) -> list[str]:
    """Names of the given techniques and of their parents."""
    names: list[str] = []
    for tid in technique_ids:
        for cand in (tid, parent_technique_id(tid)):
            tech = attack.techniques.get(cand)
            if tech is not None and tech.name not in names:
                names.append(tech.name)
    return names


def build_item(ctx: GenContext, attack: AttackCatalog, rec: ProcedureRecord) -> Item:
    split = ctx.split_for(rec.key, rec.date)
    text, n_ids = remove_attack_ids(rec.text, attack)
    found = names_in_text(text, technique_names(attack, rec.technique_ids))
    user = f"Procedure example:\n{text}\n\nReply format: {REPLY_FORMAT}"
    return make_item(
        ctx,
        task=TASK,
        split=split,
        item_key=rec.key,
        system=SYSTEM_PROMPT,
        user=user,
        answer={"technique": rec.primary_technique},
        source=ATTACK_SOURCE,
        source_id=rec.key,
        date=rec.date,
        license_name=ATTACK_LICENSE,
        generator_version=GENERATOR_VERSION,
        extra={
            **procedure_meta_extra(rec),
            "valid_techniques": list(rec.technique_ids[1:]),
            "gold_name_in_text": bool(found),
            "gold_names_found": found,
            "removed_id_count": n_ids,
        },
    )


def generate(ctx: GenContext) -> list[Item]:
    attack = require_attack(ctx)
    return [build_item(ctx, attack, rec) for rec in procedure_records_for(ctx, attack)]
