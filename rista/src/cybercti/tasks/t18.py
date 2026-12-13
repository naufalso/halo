"""Deterministic generator for t18 (cited actor profile) from ATT&CK STIX."""

from __future__ import annotations

import random
import re
from collections import defaultdict

from cybercti.catalogs.attack import AttackCatalog, GroupTechniqueRel
from cybercti.data.config import GenContext
from cybercti.schema import ChatMessage, Item, ItemMeta, Split, canonical_answer_json

GENERATOR_VERSION = "0.4.0"

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CITATION_RE = re.compile(r"\(Citation:[^)]+\)")
_WS_RE = re.compile(r"\s+")

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Extract ATT&CK techniques for the "
    "named threat group from the numbered dossier. Every claimed technique must cite "
    "only the sentence IDs that describe that group using that technique. Ignore "
    "distractor sentences about other threat groups. Reply with a single JSON object."
)


def clean_procedure_text(text: str) -> str:
    """Strip ATT&CK markdown links and inline citation tags into plain prose."""
    cleaned = _MD_LINK_RE.sub(r"\1", text)
    cleaned = _CITATION_RE.sub("", cleaned)
    return _WS_RE.sub(" ", cleaned).strip()


def generate_t18_items(
    attack: AttackCatalog,
    *,
    split: Split,
    cutoff_date: str,
    seed: int,
    dossier_size: int = 30,
    min_target_sentences: int = 3,
    max_target_sentences: int = 15,
    max_items: int | None = None,
    exclude_rel_ids: frozenset[str] = frozenset(),
    generator_version: str = "0.1.0",
    license_name: str = "Apache-2.0",
) -> list[Item]:
    """Deterministically build time-split ``t18`` cited actor profile items.

    ``exclude_rel_ids`` drops those relationships from train and dev dossiers (targets
    and distractors); test dossiers are never filtered. The defaults reproduce the
    frozen Stage 1 ``t18_test`` benchmark byte for byte. That benchmark was
    labelled Apache-2.0 by mistake; Stage 3 passes the ATT&CK Terms of Use.
    """
    rng = random.Random(seed)

    pre_rels = [
        r
        for r in attack.group_technique_rels
        if r.created < cutoff_date
        and (split == "test" or r.rel_id not in exclude_rel_ids)
    ]
    post_rels = [r for r in attack.group_technique_rels if r.created >= cutoff_date]
    split_rels = post_rels if split == "test" else pre_rels

    by_group: dict[str, list[GroupTechniqueRel]] = defaultdict(list)
    for rel in split_rels:
        if clean_procedure_text(rel.description):
            by_group[rel.group_id].append(rel)

    qualifying_groups = sorted(
        gid for gid, rels in by_group.items() if len(rels) >= min_target_sentences
    )
    if max_items is not None:
        qualifying_groups = qualifying_groups[:max_items]

    # For train/dev, never sample distractors from post-cutoff test records.
    distractor_source = post_rels if split == "test" else pre_rels
    fallback_source = pre_rels if split == "test" else []

    items: list[Item] = []
    for gid in qualifying_groups:
        group = attack.groups[gid]
        target_pool = sorted(
            by_group[gid],
            key=lambda r: (r.created, r.technique_id, r.rel_id),
        )
        if len(target_pool) > max_target_sentences:
            chosen_targets = rng.sample(target_pool, max_target_sentences)
        else:
            chosen_targets = list(target_pool)

        need_distractors = max(0, dossier_size - len(chosen_targets))
        same_split_distractors = [
            r
            for r in distractor_source
            if r.group_id != gid and clean_procedure_text(r.description)
        ]
        if len(same_split_distractors) >= need_distractors:
            chosen_distractors = rng.sample(same_split_distractors, need_distractors)
        else:
            chosen_distractors = list(same_split_distractors)
            remaining = need_distractors - len(chosen_distractors)
            if remaining > 0 and fallback_source:
                extra_pool = [
                    r
                    for r in fallback_source
                    if r.group_id != gid and clean_procedure_text(r.description)
                ]
                chosen_distractors.extend(
                    rng.sample(extra_pool, min(remaining, len(extra_pool)))
                )

        tagged: list[tuple[bool, GroupTechniqueRel]] = [
            *((True, r) for r in chosen_targets),
            *((False, r) for r in chosen_distractors),
        ]
        rng.shuffle(tagged)

        dossier_lines: list[str] = []
        sentence_techniques: dict[str, list[str]] = {}
        distractor_sids: list[str] = []
        tech_to_sids: dict[str, list[str]] = defaultdict(list)

        for idx, (is_target, rel) in enumerate(tagged, start=1):
            sid = f"s{idx}"
            sentence = clean_procedure_text(rel.description)
            dossier_lines.append(f"{sid}: {sentence}")
            if is_target:
                sentence_techniques[sid] = [rel.technique_id]
                tech_to_sids[rel.technique_id].append(sid)
            else:
                sentence_techniques[sid] = []
                distractor_sids.append(sid)

        claims = [
            {"technique": tid, "evidence": tech_to_sids[tid]}
            for tid in sorted(tech_to_sids)
        ]
        user_content = (
            f"Target group: {group.name}\n"
            'Output JSON format: {"claims": [{"technique": "Txxxx.xxx", "evidence": ["s1"]}]}\n\n'
            "Dossier:\n" + "\n".join(dossier_lines)
        )
        max_date = max(r.created for r in chosen_targets)
        items.append(
            Item(
                id=f"t18_{split}_{gid}_seed{seed}",
                task="t18",
                split=split,
                prompt=[
                    ChatMessage(role="system", content=SYSTEM_PROMPT),
                    ChatMessage(role="user", content=user_content),
                ],
                answer=canonical_answer_json({"claims": claims}),
                meta=ItemMeta(
                    source="mitre_attack_enterprise_stix",
                    source_id=gid,
                    date=max_date,
                    license=license_name,
                    generator_version=generator_version,
                    train_ok=split != "test",
                    extra={
                        "target_group_id": gid,
                        "target_group_name": group.name,
                        "cutoff_date": cutoff_date,
                        "seed": seed,
                        "sentence_techniques": sentence_techniques,
                        "distractor_sentence_ids": distractor_sids,
                    },
                ),
            )
        )
    return items


def generate(ctx: GenContext) -> list[Item]:
    """Stage 3 entry point: test from post-cutoff relationships, train/dev from the rest.

    Train and dev dossiers use the per-sentence split of t12 to t15: a relationship
    goes in a dossier of split S only when its procedure record has
    ``ctx.split_for(record key, record date) == S`` (targets and distractors alike),
    so a group can have both a train and a dev dossier. Relationships with no
    procedure record are left out of both. Train and dev dossiers also skip the
    sentences in the procedure blocklist. Test dossiers are built as in Stage 1.
    """
    from cybercti.tasks._attack_items import (  # avoids an import cycle
        ATTACK_LICENSE,
        procedure_blocklist,
        procedure_records,
    )

    attack = ctx.catalogs.attack
    if attack is None:
        raise FileNotFoundError(f"ATT&CK catalog missing under {ctx.catalog_dir}")
    items = generate_t18_items(
        attack,
        split="test",
        cutoff_date=ctx.cutoff_date,
        seed=ctx.seed,
        generator_version=GENERATOR_VERSION,
        license_name=ATTACK_LICENSE,
    )
    record_split: dict[str, Split] = {}
    for rec in procedure_records(attack):
        rec_split = ctx.split_for(rec.key, rec.date)
        for rel_id in rec.rel_ids:
            record_split[rel_id] = rec_split
    blocked = procedure_blocklist(ctx.cutoff_date)
    dossier_splits: tuple[Split, ...] = ("train", "dev")
    for split in dossier_splits:
        other_split = frozenset(
            r.rel_id
            for r in attack.group_technique_rels
            if record_split.get(r.rel_id) != split
        )
        items.extend(
            generate_t18_items(
                attack,
                split=split,
                cutoff_date=ctx.cutoff_date,
                seed=ctx.seed,
                exclude_rel_ids=blocked | other_split,
                generator_version=GENERATOR_VERSION,
                license_name=ATTACK_LICENSE,
            )
        )
    return items
