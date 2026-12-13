"""t17: CAPEC example instance -> CWE set from the pattern's Related_Weaknesses.

Same records and keys as t16, so both tasks put an example in the same split. CWE
IDs that are unknown to the CWE catalog or deprecated or obsolete there are dropped;
patterns left with no CWE are skipped, as are texts shared by patterns whose CWE
sets differ.
"""

from __future__ import annotations

from cybercti.catalogs.cwe import normalize_cwe_id
from cybercti.data.config import GenContext
from cybercti.schema import Item
from cybercti.tasks._attack_items import (
    CAPEC_ID_RE,
    CAPEC_LICENSE,
    CAPEC_SOURCE,
    CWE_ID_RE,
    CapecRecord,
    capec_records,
    make_item,
    mask_ids,
    mask_term_map,
    require_capec,
)
from cybercti.tasks.t16 import NAME_MASK, pattern_names

GENERATOR_VERSION = "0.1.0"
TASK = "t17"
CAPEC_ID_MASK = "[CAPEC]"
CWE_ID_MASK = "[CWE]"
CWE_NAME_MASK = "[WEAKNESS]"
SKIPPED_CWE_STATUSES = frozenset({"Deprecated", "Obsolete"})

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Give the CWE weaknesses that the "
    "attack in the example exploits, as CWE IDs. CAPEC and CWE identifiers and the "
    f"attack pattern name may be replaced with {CAPEC_ID_MASK}, {CWE_ID_MASK} and "
    f"{NAME_MASK}. Reply with a single JSON object."
)
REPLY_FORMAT = '{"cwe": ["CWE-<number>"]}'


def _cwe_num(cwe_id: str) -> int:
    return int(cwe_id.split("-", 1)[1])


def cwe_set(ctx: GenContext, capec, capec_id: str) -> tuple[str, ...]:
    cwe_cat = ctx.catalogs.cwe
    out: set[str] = set()
    for raw in capec.patterns[capec_id].related_weaknesses:
        cwe = normalize_cwe_id(raw)
        if cwe is None:
            continue
        if cwe_cat is not None:
            if cwe not in cwe_cat.known_cwes:
                continue
            if cwe_cat.statuses.get(cwe, "") in SKIPPED_CWE_STATUSES:
                continue
        out.add(cwe)
    return tuple(sorted(out, key=_cwe_num))


def build_item(ctx: GenContext, capec, rec: CapecRecord, cwes: tuple[str, ...]) -> Item:
    split = ctx.split_for(rec.key, None)
    terms = {name: NAME_MASK for name in pattern_names(capec, rec.capec_ids)}
    cwe_cat = ctx.catalogs.cwe
    if cwe_cat is not None:
        for cwe in cwes:
            name = cwe_cat.names.get(cwe, "")
            if name:
                terms[name] = CWE_NAME_MASK
    text, masked = mask_term_map(rec.text, terms)
    text, n_capec = mask_ids(text, CAPEC_ID_RE, CAPEC_ID_MASK)
    text, n_cwe = mask_ids(text, CWE_ID_RE, CWE_ID_MASK)
    user = f"Attack example:\n{text}\n\nReply format: {REPLY_FORMAT}"
    return make_item(
        ctx,
        task=TASK,
        split=split,
        item_key=f"{rec.key}_ex{rec.example_index}",
        system=SYSTEM_PROMPT,
        user=user,
        answer={"cwe": list(cwes)},
        source=CAPEC_SOURCE,
        source_id=rec.key,
        date=None,
        license_name=CAPEC_LICENSE,
        generator_version=GENERATOR_VERSION,
        extra={
            "capec_ids": list(rec.capec_ids),
            "example_index": rec.example_index,
            "masked_terms": masked,
            "masked_id_count": n_capec + n_cwe,
        },
    )


def generate(ctx: GenContext) -> list[Item]:
    capec = require_capec(ctx)
    items: list[Item] = []
    for rec in capec_records(capec, ctx.split_for):
        sets = {cwe_set(ctx, capec, cid) for cid in rec.capec_ids}
        if len(sets) != 1:
            continue
        (cwes,) = sets
        if not cwes:
            continue
        items.append(build_item(ctx, capec, rec, cwes))
    return items
