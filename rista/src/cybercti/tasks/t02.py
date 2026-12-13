"""t02: CVE description -> ATT&CK primary impact technique (CTID labels)."""

from __future__ import annotations

from cybercti.data.config import GenContext
from cybercti.data.nvd import TECHNIQUE_SYSTEM_BASE, technique_items
from cybercti.schema import Item

GENERATOR_VERSION = "0.4.0"

SYSTEM_PROMPT = TECHNIQUE_SYSTEM_BASE + (
    "The primary impact is the technique the adversary gains directly by exploiting "
    "the vulnerability, for example running commands or escalating privileges. "
    "Reply with a single JSON object."
)
QUESTION = (
    "Which ATT&CK technique is the primary impact of exploiting this vulnerability? "
    "Give one technique or sub-technique ID."
)


def generate(ctx: GenContext) -> list[Item]:
    return technique_items(
        ctx,
        task="t02",
        mapping_type="primary_impact",
        system=SYSTEM_PROMPT,
        question=QUESTION,
        generator_version=GENERATOR_VERSION,
    )
