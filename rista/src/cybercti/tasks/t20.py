"""t20: CTI named entity recognition (train and dev only).

Items follow the shape of the NER benchmarks built by
``scripts/build_cti_extraction_benchmarks.py`` (same system prompt, same user layout,
same BIO decoder, one fixed entity type list per source), so the existing ``ner_f1``
scorer reads them unchanged.

Sources, all staged under ``<raw_dir>/scaleup/cti/`` and only from splits that no
benchmark draws on (the benchmarks use the upstream test files):

* ``cyner/train.txt`` (MIT) gives train items, ``cyner/valid.txt`` gives dev items.
* ``azerg/consolidated/train.json`` rows with ``source_dataset == "AZERG Data"``
  (Apache-2.0); dev is a stable 5% of passages.
* ``annoctr_cc_by_sa/{train,dev}.json`` (CC-BY-SA-4.0) and the AZERG rows tagged
  ``AnnoCTRPlus``. AZERG's card names AnnoCTR as their corpus, so they are treated as
  AnnoCTR-derived. These come only from ``generate_annoctr`` and go to their own file
  and config; ``generate`` never returns them.

Within one source a repeated text is kept once, and a text that is also in the dev
file of its source is dropped from train. Sentences with no entity are capped at
``EMPTY_SHARE_MAX`` of a source split, chosen by stable hash, so the benchmarks'
empty answers are still taught without dominating the data.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from cybercti.data.config import GenContext, stable_unit
from cybercti.schema import ChatMessage, Item, ItemMeta, Split, canonical_answer_json

TASK = "t20"
TASK_ID = TASK
GENERATOR_VERSION = "1.0.0"

# Same text as NER_SYSTEM_PROMPT in scripts/build_cti_extraction_benchmarks.py.
SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Extract all named entities from the text "
    'and classify each with its exact entity type. Return JSON: {"entities": [{"text": "...", "type": "..."}]}.'
)
REPLY_FORMAT = '{"entities": [{"text": "...", "type": "..."}]}'

# Entity type lists of the matching benchmarks (data/processed/benchmarks/*_ner.jsonl).
CYNER_TYPES = ("Indicator", "Malware", "Organization", "System", "Vulnerability")
AZERG_TYPES = (
    "ATTACK_PATTERN",
    "CAMPAIGN",
    "COURSE_OF_ACTION",
    "IDENTITY",
    "INDICATOR",
    "INFRASTRUCTURE",
    "LOCATION",
    "MALWARE",
    "THREAT_ACTOR",
    "TOOL",
    "VULNERABILITY",
)
ANNOCTR_TYPES = (
    "CLICommand/CodeSnippet",
    "CON",
    "DATE",
    "GROUP",
    "LOC",
    "MALWARE",
    "ORG",
    "SECTOR",
    "TACTIC",
    "TECHNIQUE",
    "TOOL",
)

CYNER_LICENSE = "MIT"
AZERG_LICENSE = "Apache-2.0"
ANNOCTR_LICENSE = "CC-BY-SA-4.0"
CC_BY_SA_LICENSES = frozenset({ANNOCTR_LICENSE})
AZERG_NATIVE = "AZERG Data"
AZERG_ANNOCTR = "AnnoCTRPlus"

MIN_TOKENS = 3  # the benchmark builders skip shorter sentences
DEV_CAP = 500  # per source; the upstream dev files are larger than a dev check needs
EMPTY_SHARE_MAX = 0.25

_WS_RE = re.compile(r"\s+")


def cti_dir(ctx: GenContext) -> Path:
    return ctx.raw_dir / "scaleup" / "cti"


# Decoding, kept identical to scripts/build_cti_extraction_benchmarks.py ------------


def decode_bio_entities(tokens: list[str], tags: list[str]) -> list[dict[str, str]]:
    """Decode BIO/BMES token tags into deduplicated ``{"text", "type"}`` dicts."""
    entities: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    cur_type: str | None = None
    cur_tokens: list[str] = []

    def flush() -> None:
        nonlocal cur_type, cur_tokens
        if cur_type and cur_tokens:
            text = " ".join(cur_tokens).strip()
            key = (text.lower(), cur_type.upper())
            if text and key not in seen:
                seen.add(key)
                entities.append({"text": text, "type": cur_type})
        cur_type = None
        cur_tokens = []

    for tok, tag in zip(tokens, tags, strict=True):
        clean_tag = tag.strip()
        if not clean_tag or clean_tag == "O" or "-" not in clean_tag:
            flush()
            continue
        prefix, ent_type = clean_tag.split("-", 1)
        prefix = prefix.upper()
        if prefix == "S":
            flush()
            cur_type = ent_type
            cur_tokens = [tok]
            flush()
        elif prefix == "B":
            flush()
            cur_type = ent_type
            cur_tokens = [tok]
        elif prefix in ("I", "M"):
            if cur_type == ent_type:
                cur_tokens.append(tok)
            else:
                flush()
                cur_type = ent_type
                cur_tokens = [tok]
        elif prefix == "E":
            if cur_type == ent_type:
                cur_tokens.append(tok)
                flush()
            else:
                flush()
                cur_type = ent_type
                cur_tokens = [tok]
                flush()
        else:
            flush()
    flush()
    return entities


def parse_conll_sentences(text: str) -> list[tuple[list[str], list[str]]]:
    """Token and tag lists per blank-line separated sentence (last column is the tag)."""
    sentences: list[tuple[list[str], list[str]]] = []
    tokens: list[str] = []
    tags: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if tokens:
                sentences.append((tokens, tags))
                tokens, tags = [], []
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        tokens.append(parts[0])
        tags.append(parts[-1])
    if tokens:
        sentences.append((tokens, tags))
    return sentences


def azerg_entities(row: dict) -> list[dict[str, str]]:
    """Entities of one AZERG record, deduplicated as the benchmark builder does."""
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for ent in row.get("entities", []):
        name = str(ent.get("name", "")).strip()
        etype = str(ent.get("type", "")).strip()
        key = (name.lower(), etype.upper())
        if name and etype and key not in seen:
            seen.add(key)
            out.append({"text": name, "type": etype})
    return out


# Records ------------------------------------------------------------------------


@dataclass(frozen=True)
class NerRecord:
    """One sentence or passage with its gold entities, before split and caps."""

    source: str
    key: str
    group: str  # document or passage key; dev caps take whole groups
    text: str
    entities: tuple[tuple[str, str], ...]
    types: tuple[str, ...]
    license: str
    upstream_split: str
    extra: tuple[tuple[str, str], ...] = ()


def norm_text(text: str) -> str:
    return _WS_RE.sub(" ", text.strip()).lower()


def _check_types(rec_source: str, entities: Iterable[tuple[str, str]], types: tuple[str, ...]) -> None:
    allowed = set(types)
    for _, etype in entities:
        if etype not in allowed:
            raise ValueError(f"{rec_source}: entity type {etype!r} is not in {types}")


def cyner_records(path: Path, upstream_split: str) -> list[NerRecord]:
    sents = parse_conll_sentences(path.read_text(encoding="utf-8", errors="replace"))
    out: list[NerRecord] = []
    for idx, (tokens, tags) in enumerate(sents):
        if len(tokens) < MIN_TOKENS:
            continue
        ents = tuple((e["text"], e["type"]) for e in decode_bio_entities(tokens, tags))
        _check_types("cyner", ents, CYNER_TYPES)
        key = f"{upstream_split}_s{idx:05d}"
        out.append(
            NerRecord(
                source="cyner",
                key=key,
                group=key,
                text=" ".join(tokens),
                entities=ents,
                types=CYNER_TYPES,
                license=CYNER_LICENSE,
                upstream_split=upstream_split,
            )
        )
    return out


def azerg_records(path: Path, source_dataset: str) -> list[NerRecord]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    out: list[NerRecord] = []
    for row in rows:
        if row.get("source_dataset") != source_dataset:
            continue
        text = str(row["paragraph"]).strip()
        if len(text.split()) < MIN_TOKENS:
            continue
        ents = tuple((e["text"], e["type"]) for e in azerg_entities(row))
        _check_types("azerg", ents, AZERG_TYPES)
        key = str(row["record_id"]).replace(":", "-")
        native = source_dataset == AZERG_NATIVE
        out.append(
            NerRecord(
                source="azerg" if native else "azerg_annoctrplus",
                key=key,
                group=str(row.get("passage_sha256") or key),
                text=text,
                entities=ents,
                types=AZERG_TYPES,
                license=AZERG_LICENSE if native else ANNOCTR_LICENSE,
                upstream_split="train",
                extra=(("source_dataset", source_dataset),),
            )
        )
    return out


def annoctr_records(path: Path, upstream_split: str) -> list[NerRecord]:
    out: list[NerRecord] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        tokens = [str(t) for t in row["tokens"]]
        tags = [str(t) for t in row["all_tags"]]
        if len(tokens) < MIN_TOKENS or len(tokens) != len(tags):
            continue
        ents = tuple((e["text"], e["type"]) for e in decode_bio_entities(tokens, tags))
        _check_types("annoctr", ents, ANNOCTR_TYPES)
        row_id = str(row.get("id") or f"row_{idx:05d}")
        doc = row_id.rsplit("__s", 1)[0]
        out.append(
            NerRecord(
                source="annoctr",
                key=f"{upstream_split}_{row_id}",
                group=doc,
                text=" ".join(tokens).strip(),
                entities=ents,
                types=ANNOCTR_TYPES,
                license=ANNOCTR_LICENSE,
                upstream_split=upstream_split,
            )
        )
    return out


# Split assignment and caps ---------------------------------------------------------


def _unique(records: list[NerRecord], taken: set[str]) -> list[NerRecord]:
    """First record per normalized text, skipping texts already in ``taken``."""
    out: list[NerRecord] = []
    for rec in records:
        norm = norm_text(rec.text)
        if norm in taken:
            continue
        taken.add(norm)
        out.append(rec)
    return out


def cap_dev(records: list[NerRecord], ctx: GenContext, cap: int = DEV_CAP) -> list[NerRecord]:
    """Whole groups (documents), in stable hash order, until ``cap`` records are reached."""
    by_group: dict[str, list[NerRecord]] = {}
    for rec in records:
        by_group.setdefault(rec.group, []).append(rec)
    order = sorted(by_group, key=lambda g: (stable_unit(f"t20:dev:{g}", ctx.split_seed), g))
    out: list[NerRecord] = []
    for group in order:
        if len(out) >= cap:
            break
        out.extend(by_group[group])
    return out


def cap_empty(records: list[NerRecord], ctx: GenContext, share: float = EMPTY_SHARE_MAX) -> list[NerRecord]:
    """Keep every record with entities and at most ``share`` of the result without any."""
    full = [r for r in records if r.entities]
    empty = [r for r in records if not r.entities]
    limit = int(share * len(full) / (1.0 - share)) if share < 1.0 else len(empty)
    keep_empty = {
        r.key
        for r in sorted(
            empty, key=lambda r: (stable_unit(f"t20:empty:{r.source}:{r.key}", ctx.split_seed), r.key)
        )[:limit]
    }
    return [r for r in records if r.entities or r.key in keep_empty]


def split_sources(
    ctx: GenContext, train: list[NerRecord], dev: list[NerRecord]
) -> list[tuple[Split, NerRecord]]:
    """Dev first (deduplicated, capped), then train without any text of the dev source.

    Train drops every text of the upstream dev records, also those the caps left out,
    so a dev sentence never reaches train.
    """
    dev_u = cap_empty(cap_dev(_unique(dev, set()), ctx), ctx)
    dev_texts = {norm_text(r.text) for r in dev}
    train_u = _unique([r for r in train if norm_text(r.text) not in dev_texts], set(dev_texts))
    train_u = cap_empty(train_u, ctx)
    return [("dev", r) for r in dev_u] + [("train", r) for r in train_u]


def azerg_split(ctx: GenContext, records: list[NerRecord]) -> tuple[list[NerRecord], list[NerRecord]]:
    """Stable 5% of AZERG passages as dev (AZERG has no upstream dev file)."""
    train: list[NerRecord] = []
    dev: list[NerRecord] = []
    for rec in records:
        unit = stable_unit(f"t20:{rec.source}:{rec.group}", ctx.split_seed)
        (dev if unit < ctx.dev_fraction else train).append(rec)
    return train, dev


# Items ---------------------------------------------------------------------------


def user_prompt(text: str, types: Iterable[str]) -> str:
    types_str = ", ".join(sorted(types))
    return f"Entity types: {types_str}\nOutput JSON format: {REPLY_FORMAT}\n\nText:\n{text}"


def build_item(ctx: GenContext, split: Split, rec: NerRecord) -> Item:
    entities = [{"text": t, "type": ty} for t, ty in rec.entities]
    return Item(
        id=f"{TASK}_{split}_{rec.source}_{rec.key}",
        task=TASK,
        split=split,
        prompt=[
            ChatMessage(role="system", content=SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_prompt(rec.text, rec.types)),
        ],
        answer=canonical_answer_json({"entities": entities}),
        meta=ItemMeta(
            source=rec.source,
            source_id=rec.key,
            date=None,
            license=rec.license,
            generator_version=GENERATOR_VERSION,
            train_ok=True,
            extra=ctx.meta_extra(
                upstream_split=rec.upstream_split,
                entity_count=len(entities),
                **dict(rec.extra),
            ),
        ),
    )


def _items(ctx: GenContext, pairs: list[tuple[Split, NerRecord]]) -> list[Item]:
    return [build_item(ctx, split, rec) for split, rec in pairs]


def generate(ctx: GenContext) -> list[Item]:
    """Permissive t20 items: CyNER (MIT) and native AZERG passages (Apache-2.0)."""
    root = cti_dir(ctx)
    pairs = split_sources(
        ctx,
        cyner_records(root / "cyner" / "train.txt", "train"),
        cyner_records(root / "cyner" / "valid.txt", "valid"),
    )
    az_train, az_dev = azerg_split(
        ctx, azerg_records(root / "azerg" / "consolidated" / "train.json", AZERG_NATIVE)
    )
    pairs += split_sources(ctx, az_train, az_dev)
    items = _items(ctx, pairs)
    for item in items:
        if item.meta.license in CC_BY_SA_LICENSES:
            raise AssertionError(f"CC-BY-SA item {item.id} in the permissive t20 set")
    return items


def generate_annoctr(ctx: GenContext) -> list[Item]:
    """CC-BY-SA-4.0 t20 items (AnnoCTR and AZERG AnnoCTRPlus), for their own file only."""
    root = cti_dir(ctx)
    pairs = split_sources(
        ctx,
        annoctr_records(root / "annoctr_cc_by_sa" / "train.json", "train"),
        annoctr_records(root / "annoctr_cc_by_sa" / "dev.json", "dev"),
    )
    az_train, az_dev = azerg_split(
        ctx, azerg_records(root / "azerg" / "consolidated" / "train.json", AZERG_ANNOCTR)
    )
    pairs += split_sources(ctx, az_train, az_dev)
    items = _items(ctx, pairs)
    for item in items:
        if item.meta.license != ANNOCTR_LICENSE:
            raise AssertionError(f"non CC-BY-SA item {item.id} in the AnnoCTR t20 set")
    return items
