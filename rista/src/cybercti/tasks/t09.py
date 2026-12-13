"""Deterministic generator for t09 (Atomic Red Team procedure -> ATT&CK technique)."""

from __future__ import annotations

from typing import Any

from cybercti.data.config import GenContext
from cybercti.data.detections import (
    all_technique_ids,
    collect_technique_names,
    get_atomic_dates,
    load_atomic_tests,
    load_revoked_technique_info,
    mask_code,
    mask_prose,
    names_in_text,
    truncate_prompt_parts,
)
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json

GENERATOR_VERSION = "0.4.0"

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique "
    "simulated by the adversary emulation test procedure below. Reply with a single "
    'JSON object in the format {"technique": "Txxxx.xxx"}.'
)

_USER_TEMPLATE = (
    'Output JSON format: {{"technique": "Txxxx.xxx"}}\n\n'
    "Test name: {name}\n"
    "Description: {description}\n"
    "Executor: {executor}\n\n"
    "Command:\n```text\n{command}\n```"
)
_TEMPLATE_OVERHEAD = len(
    _USER_TEMPLATE.format(name="", description="", executor="", command="")
)


def _format_user_content(
    name: str,
    description: str,
    executor: str,
    command: str,
) -> str:
    return _USER_TEMPLATE.format(
        name=name,
        description=description or "None provided.",
        executor=executor,
        command=command,
    )


def generate_with_stats(ctx: GenContext) -> tuple[list[Item], dict[str, Any]]:
    """Build ``t09`` items and return masking/drop/truncation statistics."""
    attack = ctx.catalogs.attack
    if attack is None:
        raise FileNotFoundError(f"ATT&CK catalog missing under {ctx.catalog_dir}")

    repo_dir = ctx.source_dir("atomic_red_team") / "repo"
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Atomic Red Team repo missing at {repo_dir}")

    revoked_map, inactive_names = load_revoked_technique_info(ctx.catalog_dir)
    known_ids = all_technique_ids(attack, revoked_map, inactive_names)
    dates = get_atomic_dates(ctx, repo_dir)
    tests, load_stats = load_atomic_tests(repo_dir, dates, attack)

    masked_items = 0
    truncated_items = 0
    masked_examples: list[dict[str, str]] = []
    items: list[Item] = []

    for test in tests:
        extra_names = [
            part.strip() for part in test.display_name.split(":") if part.strip()
        ]
        if test.display_name:
            extra_names.append(test.display_name)
        tech_names = collect_technique_names(
            [test.technique_id],
            attack,
            extra_names=extra_names,
        )

        masked_name, ch_name = mask_prose(test.name, tech_names, known_ids)
        masked_desc, ch_desc = mask_prose(test.description, tech_names, known_ids)
        masked_cmd, ch_cmd = mask_code(
            test.command, tech_names, known_technique_ids=known_ids
        )
        was_masked = ch_name or ch_desc or ch_cmd
        if was_masked:
            masked_items += 1
            if len(masked_examples) < 5:
                masked_examples.append(
                    {
                        "id": test.guid,
                        "before_name": test.name[:200],
                        "after_name": masked_name[:200],
                        "before_desc": test.description[:300],
                        "after_desc": masked_desc[:300],
                        "before_cmd": test.command[:300],
                        "after_cmd": masked_cmd[:300],
                    }
                )

        desc_final, cmd_final, query_truncated = truncate_prompt_parts(
            masked_name,
            masked_desc or "None provided.",
            masked_cmd,
            _TEMPLATE_OVERHEAD + len(test.executor_name),
        )
        if query_truncated:
            truncated_items += 1

        user_content = _format_user_content(
            masked_name, desc_final, test.executor_name, cmd_final
        )
        split = ctx.split_for(test.guid, test.date)
        item = Item(
            id=f"t09_{split}_{test.guid}",
            task="t09",
            split=split,
            prompt=[
                ChatMessage(role="system", content=SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_content),
            ],
            answer=canonical_answer_json({"technique": test.technique_id}),
            meta=ItemMeta(
                source="atomic_red_team",
                source_id=test.guid,
                date=test.date,
                license="MIT",
                generator_version=GENERATOR_VERSION,
                train_ok=split != "test",
                extra=ctx.meta_extra(
                    valid_techniques=[test.technique_id],
                    rel_path=test.rel_path,
                    executor=test.executor_name,
                    query_truncated=query_truncated,
                    masked=was_masked,
                    # On the final prompt, so the Executor line counts too.
                    gold_name_in_text=names_in_text(user_content, tech_names),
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
    """Generate deterministic time-split items for ``t09``."""
    items, _ = generate_with_stats(ctx)
    return items
