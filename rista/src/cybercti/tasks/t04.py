"""t04: CVE description -> CWE set (NVD weaknesses from every provider).

Gold is the sorted union of the CWE IDs that NVD, the CNA and any ADP list for the
CVE, without NVD-CWE-Other and NVD-CWE-noinfo. An ID is kept only when the pinned
CWE catalog lists it as a Weakness, Category or Grouping whose status is not
Deprecated or Obsolete (t17 keeps Weaknesses only). A CVE with no ID left gives no
item; the unfiltered IDs are kept in ``meta.extra.nvd_cwes_raw``. CWE IDs and
verbatim CWE names (two words or more, case-sensitive) are removed from the
description.
"""

from __future__ import annotations

from collections import Counter

from cybercti.data.config import GenContext
from cybercti.data.nvd import (
    MIN_WORDS,
    NVD_LICENSE,
    NVD_SOURCE,
    CweNameStripper,
    load_corpus,
    load_cwe_names,
    log_stats,
    make_item,
    plan_split,
    sorted_cve_ids,
    user_prompt,
    word_count,
)
from cybercti.schema import Item

GENERATOR_VERSION = "0.4.0"

SYSTEM_PROMPT = (
    "You are a vulnerability analyst. You classify vulnerabilities with MITRE CWE "
    "weakness IDs from their description. Reply with a single JSON object."
)
QUESTION = (
    "Which CWE weaknesses does this vulnerability have? List every CWE ID that applies."
)
REPLY = '{"cwe": ["CWE-xxx"]}'


def _cwe_num(cwe: str) -> int:
    return int(cwe.split("-", 1)[1])


def usable_cwes(ctx: GenContext, cwes: list[str]) -> list[str]:
    """``cwes`` without IDs the pinned catalog does not know as a Weakness, Category
    or Grouping, or marks Deprecated or Obsolete."""
    cwe_cat = ctx.catalogs.cwe
    if cwe_cat is None:
        return list(cwes)
    return [c for c in cwes if cwe_cat.is_usable_label(c)]


def cwe_stripper(ctx: GenContext) -> CweNameStripper:
    return CweNameStripper(
        list(load_cwe_names(str(ctx.catalog_dir / "cwe" / "cwec_latest.xml")))
    )


def generate(ctx: GenContext) -> list[Item]:
    corpus = load_corpus(ctx)
    stripper = cwe_stripper(ctx)
    counts: Counter[str] = Counter()
    items: list[Item] = []
    for cve_id in sorted_cve_ids(corpus.nvd.records):
        rec = corpus.nvd.records[cve_id]
        if not rec.cwes:
            counts["no_cwe"] += 1
            continue
        raw_gold = sorted({v.value for v in rec.cwes}, key=_cwe_num)
        gold = usable_cwes(ctx, raw_gold)
        if len(gold) < len(raw_gold):
            counts["cwe_ids_dropped_not_usable"] += len(raw_gold) - len(gold)
        if not gold:
            counts["no_usable_cwe"] += 1
            continue
        description = stripper.clean(rec.description)
        if word_count(description) < MIN_WORDS:
            counts["short_after_cwe_strip"] += 1
            continue
        plan = plan_split(ctx, corpus, cve_id, rec.published)
        if plan is None:
            counts["dropped_test_cve_label_public_before_cutoff"] += 1
            continue
        split, date = plan
        by_kind: dict[str, list[str]] = {}
        for v in rec.cwes:
            lst = by_kind.setdefault(v.kind, [])
            if v.value not in lst:
                lst.append(v.value)
        if description != rec.description:
            counts["description_changed_by_cwe_strip"] += 1
        extra = ctx.meta_extra(
            cve_id=cve_id,
            published=rec.published,
            label_date=rec.published,
            input_source=NVD_SOURCE,
            cwe_by_provider={k: by_kind[k] for k in sorted(by_kind)},
            nvd_cwes_raw=raw_gold,
        )
        items.append(
            make_item(
                task="t04",
                split=split,
                cve_id=cve_id,
                system=SYSTEM_PROMPT,
                user=user_prompt(cve_id, description, QUESTION, REPLY),
                answer={"cwe": gold},
                source=NVD_SOURCE,
                license=NVD_LICENSE,
                date=date,
                generator_version=GENERATOR_VERSION,
                extra=extra,
            )
        )
        counts[split] += 1
        counts[f"gold_size_{min(len(gold), 4)}"] += 1
        if len(by_kind) > 1 and len({tuple(sorted(v)) for v in by_kind.values()}) > 1:
            counts["providers_disagree"] += 1
    log_stats("t04", counts)
    return items
