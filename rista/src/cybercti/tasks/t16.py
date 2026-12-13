"""t16: CAPEC example instance -> CAPEC attack pattern ID.

CAPEC has no dates, so splits use the undated rule (``date=None``) keyed by CAPEC
ID; t17 uses the same key. Deprecated and obsolete patterns are skipped. An example
text shared by two patterns is one item, with the other IDs in ``valid_capecs``.
"""

from __future__ import annotations

from cybercti.data.config import GenContext
from cybercti.schema import Item
from cybercti.tasks._attack_items import (
    CAPEC_ID_RE,
    CAPEC_LICENSE,
    CAPEC_SOURCE,
    CapecRecord,
    capec_records,
    make_item,
    mask_ids,
    mask_terms,
    name_variants,
    require_capec,
)

GENERATOR_VERSION = "0.2.0"
TASK = "t16"
NAME_MASK = "[ATTACK PATTERN]"
ID_MASK = "[CAPEC]"

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE CAPEC attack "
    "pattern that the example describes. Words that name the pattern may be replaced "
    f"with {NAME_MASK}. Reply with a single JSON object."
)
REPLY_FORMAT = '{"capec": "CAPEC-<number>"}'


def pattern_names(capec, capec_ids: tuple[str, ...]) -> list[str]:
    names: list[str] = []
    for cid in capec_ids:
        pattern = capec.patterns.get(cid)
        if pattern is None or not pattern.name:
            continue
        for variant in name_variants(pattern.name):
            if variant not in names:
                names.append(variant)
    return names


def mask_capec_text(capec, rec: CapecRecord) -> tuple[str, list[str], int]:
    text, found = mask_terms(rec.text, pattern_names(capec, rec.capec_ids), NAME_MASK)
    text, n_ids = mask_ids(text, CAPEC_ID_RE, ID_MASK)
    return text, found, n_ids


def build_item(ctx: GenContext, capec, rec: CapecRecord) -> Item:
    split = ctx.split_for(rec.key, None)
    text, masked, n_ids = mask_capec_text(capec, rec)
    user = f"Attack example:\n{text}\n\nReply format: {REPLY_FORMAT}"
    return make_item(
        ctx,
        task=TASK,
        split=split,
        item_key=f"{rec.key}_ex{rec.example_index}",
        system=SYSTEM_PROMPT,
        user=user,
        answer={"capec": rec.primary},
        source=CAPEC_SOURCE,
        source_id=rec.key,
        date=None,
        license_name=CAPEC_LICENSE,
        generator_version=GENERATOR_VERSION,
        extra={
            "capec_name": capec.patterns[rec.primary].name,
            "example_index": rec.example_index,
            "valid_capecs": list(rec.capec_ids[1:]),
            "masked_terms": masked,
            "masked_id_count": n_ids,
        },
    )


def generate(ctx: GenContext) -> list[Item]:
    capec = require_capec(ctx)
    return [build_item(ctx, capec, rec) for rec in capec_records(capec, ctx.split_for)]
