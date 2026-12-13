"""Deterministic generator for t07 (Azure Sentinel KQL rule -> ATT&CK technique)."""

from __future__ import annotations

from typing import Any

from cybercti.data.config import GenContext
from cybercti.data.detections import (
    all_technique_ids,
    collect_technique_names,
    get_sentinel_dates,
    load_revoked_technique_info,
    load_sentinel_rules,
    mask_code,
    mask_prose,
    names_in_text,
    truncate_prompt_parts,
)
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json

GENERATOR_VERSION = "0.4.0"

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique "
    "detected by the Microsoft Sentinel KQL analytic rule below. Reply with a single "
    'JSON object in the format {"technique": "Txxxx.xxx"}.'
)

_USER_TEMPLATE = (
    'Output JSON format: {{"technique": "Txxxx.xxx"}}\n\n'
    "Rule name: {name}\n"
    "Description: {description}\n\n"
    "KQL query:\n```kql\n{query}\n```"
)
_TEMPLATE_OVERHEAD = len(_USER_TEMPLATE.format(name="", description="", query=""))


def _format_user_content(name: str, description: str, query: str) -> str:
    return _USER_TEMPLATE.format(
        name=name,
        description=description or "None provided.",
        query=query,
    )


def generate_with_stats(ctx: GenContext) -> tuple[list[Item], dict[str, Any]]:
    """Build ``t07`` items and return masking/drop/truncation statistics."""
    attack = ctx.catalogs.attack
    if attack is None:
        raise FileNotFoundError(f"ATT&CK catalog missing under {ctx.catalog_dir}")

    repo_dir = ctx.source_dir("azure_sentinel") / "repo"
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Azure Sentinel repo missing at {repo_dir}")

    revoked_map, inactive_names = load_revoked_technique_info(ctx.catalog_dir)
    known_ids = all_technique_ids(attack, revoked_map, inactive_names)
    dates = get_sentinel_dates(ctx, repo_dir)
    rules, load_stats = load_sentinel_rules(repo_dir, dates, attack, revoked_map)

    masked_items = 0
    truncated_items = 0
    masked_examples: list[dict[str, str]] = []
    items: list[Item] = []

    for rule in rules:
        all_tids = list(rule.techniques) + list(rule.remapped_techniques.keys())
        tech_names = collect_technique_names(
            all_tids,
            attack,
            inactive_names=inactive_names,
        )

        masked_name, ch_name = mask_prose(rule.name, tech_names, known_ids)
        masked_desc, ch_desc = mask_prose(rule.description, tech_names, known_ids)
        masked_query, ch_query = mask_code(
            rule.query,
            tech_names,
            mask_comments=True,
            known_technique_ids=known_ids,
            comment_prefix="//",
        )
        was_masked = ch_name or ch_desc or ch_query
        if was_masked:
            masked_items += 1
            if len(masked_examples) < 5:
                masked_examples.append(
                    {
                        "id": rule.rule_id,
                        "before_name": rule.name[:200],
                        "after_name": masked_name[:200],
                        "before_desc": rule.description[:300],
                        "after_desc": masked_desc[:300],
                        "before_query": rule.query[:300],
                        "after_query": masked_query[:300],
                    }
                )

        desc_final, query_final, query_truncated = truncate_prompt_parts(
            masked_name,
            masked_desc or "None provided.",
            masked_query,
            _TEMPLATE_OVERHEAD,
        )
        if query_truncated:
            truncated_items += 1

        split = ctx.split_for(rule.rule_id, rule.date)
        item = Item(
            id=f"t07_{split}_{rule.rule_id}",
            task="t07",
            split=split,
            prompt=[
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=_format_user_content(masked_name, desc_final, query_final),
                ),
            ],
            answer=canonical_answer_json({"technique": rule.techniques[0]}),
            meta=ItemMeta(
                source="azure_sentinel",
                source_id=rule.rule_id,
                date=rule.date,
                license="MIT",
                generator_version=GENERATOR_VERSION,
                train_ok=split != "test",
                extra=ctx.meta_extra(
                    valid_techniques=list(rule.techniques),
                    rel_path=rule.rel_path,
                    query_truncated=query_truncated,
                    masked=was_masked,
                    gold_name_in_text=names_in_text(
                        f"{rule.name} {rule.description} {rule.query}", tech_names
                    ),
                    remapped_techniques=rule.remapped_techniques,
                ),
            ),
        )
        items.append(item)

    items.sort(key=lambda it: (it.split, it.meta.date or "", it.id))
    stats: dict[str, Any] = {
        **load_stats,
        "masked_items": masked_items,
        "truncated_items": truncated_items,
        "masked_examples": masked_examples,
    }
    return items, stats


def generate(ctx: GenContext) -> list[Item]:
    """Generate deterministic time-split items for ``t07``."""
    items, _ = generate_with_stats(ctx)
    return items
