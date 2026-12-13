"""t06: CVE description -> CVSS v4.0 base vector (NVD, CNA as alternative)."""

from __future__ import annotations

from cybercti.data.config import GenContext
from cybercti.data.nvd import cvss_items
from cybercti.schema import Item

GENERATOR_VERSION = "0.4.0"


def generate(ctx: GenContext) -> list[Item]:
    return cvss_items(
        ctx, task="t06", version="4.0", generator_version=GENERATOR_VERSION
    )
