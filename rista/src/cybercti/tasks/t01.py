"""t01: CVE description -> ATT&CK exploitation technique (CTID labels)."""

from __future__ import annotations

from cybercti.data.config import GenContext
from cybercti.data.nvd import TECHNIQUE_SYSTEM_BASE, technique_items
from cybercti.schema import Item

GENERATOR_VERSION = "0.4.0"

SYSTEM_PROMPT = TECHNIQUE_SYSTEM_BASE + (
    "The exploitation technique is the technique an adversary uses to exploit the "
    "vulnerability, for example exploiting a public-facing application or getting a "
    "user to open a malicious file. Reply with a single JSON object."
)
QUESTION = (
    "Which ATT&CK technique does an adversary use to exploit this vulnerability? "
    "Give one technique or sub-technique ID."
)


def generate(ctx: GenContext) -> list[Item]:
    return technique_items(
        ctx,
        task="t01",
        mapping_type="exploitation_technique",
        system=SYSTEM_PROMPT,
        question=QUESTION,
        generator_version=GENERATOR_VERSION,
    )
