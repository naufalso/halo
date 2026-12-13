"""Deterministic generator for t08 (Splunk SPL detection -> ATT&CK technique)."""

from __future__ import annotations

from typing import Any

from cybercti.data.config import GenContext
from cybercti.data.detections import (
    all_technique_ids,
    collect_technique_names,
    load_revoked_technique_info,
    load_splunk_detections,
    mask_code,
    mask_prose,
    names_in_text,
    truncate_prompt_parts,
)
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json

GENERATOR_VERSION = "0.4.0"

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique "
    "detected by the Splunk SPL detection rule below. Reply with a single JSON object "
    'in the format {"technique": "Txxxx.xxx"}.'
)

_USER_TEMPLATE = (
    'Output JSON format: {{"technique": "Txxxx.xxx"}}\n\n'
    "Detection name: {name}\n"
    "Description: {description}\n\n"
    "SPL query:\n```spl\n{search}\n```"
)
_TEMPLATE_OVERHEAD = len(_USER_TEMPLATE.format(name="", description="", search=""))


def _format_user_content(name: str, description: str, search: str) -> str:
    return _USER_TEMPLATE.format(
        name=name,
        description=description or "None provided.",
        search=search,
    )


def generate_with_stats(ctx: GenContext) -> tuple[list[Item], dict[str, Any]]:
    """Build ``t08`` items and return masking/drop/macro/truncation statistics."""
    attack = ctx.catalogs.attack
    if attack is None:
        raise FileNotFoundError(f"ATT&CK catalog missing under {ctx.catalog_dir}")

    repo_dir = ctx.source_dir("splunk_security_content") / "repo"
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Splunk Security Content repo missing at {repo_dir}")

    revoked_map, inactive_names = load_revoked_technique_info(ctx.catalog_dir)
    known_ids = all_technique_ids(attack, revoked_map, inactive_names)
    detections, load_stats = load_splunk_detections(repo_dir, attack, revoked_map)

    masked_items = 0
    truncated_items = 0
    masked_examples: list[dict[str, str]] = []
    items: list[Item] = []

    for det in detections:
        all_tids = list(det.techniques) + list(det.remapped_techniques.keys())
        tech_names = collect_technique_names(
            all_tids,
            attack,
            inactive_names=inactive_names,
        )

        masked_name, ch_name = mask_prose(det.name, tech_names, known_ids)
        masked_desc, ch_desc = mask_prose(det.description, tech_names, known_ids)
        masked_search, ch_search = mask_code(
            det.search,
            tech_names,
            mask_comments=True,
            known_technique_ids=known_ids,
            comment_prefix="splunk",
            mask_multiword_names=True,
        )
        was_masked = ch_name or ch_desc or ch_search or det.filter_stripped
        if was_masked:
            masked_items += 1
            if len(masked_examples) < 5:
                masked_examples.append(
                    {
                        "id": det.detection_id,
                        "before_name": det.name[:200],
                        "after_name": masked_name[:200],
                        "before_desc": det.description[:300],
                        "after_desc": masked_desc[:300],
                        "before_search": det.search[:300],
                        "after_search": masked_search[:300],
                    }
                )

        desc_final, search_final, query_truncated = truncate_prompt_parts(
            masked_name,
            masked_desc or "None provided.",
            masked_search,
            _TEMPLATE_OVERHEAD,
        )
        if query_truncated:
            truncated_items += 1

        split = ctx.split_for(det.detection_id, det.date)
        item = Item(
            id=f"t08_{split}_{det.detection_id}",
            task="t08",
            split=split,
            prompt=[
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(
                    role="user",
                    content=_format_user_content(masked_name, desc_final, search_final),
                ),
            ],
            answer=canonical_answer_json({"technique": det.techniques[0]}),
            meta=ItemMeta(
                source="splunk_security_content",
                source_id=det.detection_id,
                date=det.date,
                license="Apache-2.0",
                generator_version=GENERATOR_VERSION,
                train_ok=split != "test",
                extra=ctx.meta_extra(
                    valid_techniques=list(det.techniques),
                    rel_path=det.rel_path,
                    query_truncated=query_truncated,
                    masked=was_masked,
                    gold_name_in_text=names_in_text(
                        f"{det.name} {det.description} {det.search}", tech_names
                    ),
                    filter_stripped=det.filter_stripped,
                    macros_expanded=det.macros_expanded,
                    remapped_techniques=det.remapped_techniques,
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
    """Generate deterministic time-split items for ``t08``."""
    items, _ = generate_with_stats(ctx)
    return items
