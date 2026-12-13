"""t03: CVE description + primary impact -> ATT&CK secondary impact technique (CTID)."""

from __future__ import annotations

from cybercti.data.config import GenContext
from cybercti.data.nvd import TECHNIQUE_SYSTEM_BASE, technique_items
from cybercti.schema import Item

GENERATOR_VERSION = "0.4.0"

SYSTEM_PROMPT = TECHNIQUE_SYSTEM_BASE + (
    "The primary impact is the technique the adversary gains directly by exploiting "
    "the vulnerability. The secondary impact is a technique the adversary can carry "
    "out next because of that primary impact. Reply with a single JSON object."
)
QUESTION = (
    "Given the primary impact above, which ATT&CK technique is a secondary impact of "
    "exploiting this vulnerability? Give one technique or sub-technique ID that is "
    "not one of the primary impact techniques."
)


def generate(ctx: GenContext) -> list[Item]:
    return technique_items(
        ctx,
        task="t03",
        mapping_type="secondary_impact",
        system=SYSTEM_PROMPT,
        question=QUESTION,
        generator_version=GENERATOR_VERSION,
        with_primary=True,
    )
