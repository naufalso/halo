"""Shared helpers for the ATT&CK and CAPEC generators (t12 to t17).

Procedure records: every active ``uses`` relationship from a group, software or
campaign to a technique, cleaned to plain text and merged when two relationships
carry the same text (ATT&CK reuses one sentence for two techniques 89 times).
A merged record takes its key and date from its earliest relationship, so t12, t13,
t14 and t15 put one sentence in one split.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

from cybercti.catalogs.attack import AttackCatalog, ProcedureRel
from cybercti.data.config import REPO_ROOT, GenContext
from cybercti.schema import ChatMessage, Item, ItemMeta, Split, canonical_answer_json
from cybercti.tasks.t18 import clean_procedure_text

ATTACK_SOURCE = "mitre_attack_enterprise_stix"
ATTACK_LICENSE = "MITRE ATT&CK Terms of Use"
CAPEC_SOURCE = "mitre_capec"
CAPEC_LICENSE = "MITRE CAPEC Terms of Use"

_CODE_TAG_RE = re.compile(r"</?code>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(
    r"</?(?:b|i|em|strong|br|p|span|sup|sub|u|ul|ol|li|pre|tt)\b[^<>]*/?>",
    re.IGNORECASE,
)
_HTML_ENTITIES = (
    ("&lt;", "<"),
    ("&gt;", ">"),
    ("&quot;", '"'),
    ("&#39;", "'"),
    ("&amp;", "&"),
)
_CITATION_LEFT_RE = re.compile(r"\(Citation:[^)]*\)?")
_WS_RE = re.compile(r"\s+")
_DOUBLE_PERIOD_RE = re.compile(r"(?<=\w)\.\s?\.(?=\s|$)")
ATTACK_LINK_RE = re.compile(
    r"\[([^\]]+)\]\(https?://attack\.mitre\.org/(groups|software|campaigns|techniques|tactics|mitigations)/([^)\s]+)\)"
)

TECHNIQUE_ID_RE = re.compile(r"(?<![A-Za-z0-9])T\d{4}(?:[./]\d{3})?(?![0-9])")
TACTIC_ID_RE = re.compile(r"(?<![A-Za-z0-9])TA\d{4}(?![0-9])")
MITIGATION_ID_RE = re.compile(r"(?<![A-Za-z0-9])M\d{4}(?![0-9])")
CAPEC_ID_RE = re.compile(r"CAPEC[- ]?\d+", re.IGNORECASE)
CWE_ID_RE = re.compile(r"CWE[- ]?\d+", re.IGNORECASE)
GROUP_ID_RE = re.compile(r"(?<![A-Za-z0-9])G\d{4}(?![0-9])")
CAMPAIGN_ID_RE = re.compile(r"(?<![A-Za-z0-9])C\d{4}(?![0-9])")


def clean_text(raw: str) -> str:
    """Plain text from an ATT&CK description: links to text, no citations or HTML tags."""
    text = _CODE_TAG_RE.sub("`", raw)
    text = _HTML_TAG_RE.sub(" ", text)
    for entity, char in _HTML_ENTITIES:
        text = text.replace(entity, char)
    text = clean_procedure_text(text)
    text = _CITATION_LEFT_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    # "credentials.(Citation: X)." leaves "credentials.." once the citation is gone.
    return _DOUBLE_PERIOD_RE.sub(".", text)


def mask_terms(
    text: str, terms: Iterable[str], placeholder: str
) -> tuple[str, list[str]]:
    """Replace whole-word, case-insensitive occurrences of ``terms`` (plural s/es too).

    Longest terms win. Returns the new text and the sorted terms that were found.
    """
    return mask_term_map(text, {t: placeholder for t in terms})


def mask_term_map(
    text: str,
    term_to_placeholder: dict[str, str | None],
    *,
    alnum_boundaries: bool = False,
) -> tuple[str, list[str]]:
    """Like ``mask_terms`` with a placeholder per term, in one pass.

    A placeholder of None protects the term: it is left as is, so a longer name
    (such as the tool "Cobalt Strike") keeps a shorter masked term inside it intact.
    The first entry wins when two terms differ only in case.

    ``alnum_boundaries`` lets a term touch ``_`` (``!READ_ME_MEDUSA!!!.txt``); by
    default ``_`` counts as part of a word.
    """
    lookup: dict[str, tuple[str, str | None]] = {}
    for term, placeholder in term_to_placeholder.items():
        term = term.strip()
        if len(term) < 2:
            continue
        lookup.setdefault(term.lower(), (term, placeholder))
    if not lookup:
        return text, []
    ordered = sorted(lookup, key=lambda t: (-len(t), t))
    word = "A-Za-z0-9" if alnum_boundaries else r"\w"
    pattern = re.compile(
        rf"(?<![{word}])("
        + "|".join(re.escape(t) for t in ordered)
        + rf")(?:s|es)?(?![{word}])",
        re.IGNORECASE,
    )
    found: set[str] = set()

    def repl(match: re.Match[str]) -> str:
        term, placeholder = lookup[match.group(1).lower()]
        if placeholder is None:
            return match.group(0)
        found.add(term)
        return placeholder

    return pattern.sub(repl, text), sorted(found)


def mask_ids(
    text: str, pattern: re.Pattern[str], placeholder: str, keep: Any = None
) -> tuple[str, int]:
    """Replace ID matches with ``placeholder``; ``keep(match_text)`` True leaves one alone."""
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        if keep is not None and keep(match.group(0)):
            return match.group(0)
        count += 1
        return placeholder

    return pattern.sub(repl, text), count


def make_item(
    ctx: GenContext,
    *,
    task: str,
    split: Split,
    item_key: str,
    system: str,
    user: str,
    answer: dict[str, Any],
    source: str,
    source_id: str,
    date: str | None,
    license_name: str,
    generator_version: str,
    extra: dict[str, Any],
) -> Item:
    return Item(
        id=f"{task}_{split}_{item_key}",
        task=task,
        split=split,
        prompt=[
            ChatMessage(role="system", content=system),
            ChatMessage(role="user", content=user),
        ],
        answer=canonical_answer_json(answer),
        meta=ItemMeta(
            source=source,
            source_id=source_id,
            date=date,
            license=license_name,
            generator_version=generator_version,
            train_ok=split != "test",
            extra=ctx.meta_extra(**extra),
        ),
    )


# ATT&CK procedure records ---------------------------------------------------


@dataclass(frozen=True)
class ProcedureRecord:
    """One cleaned procedure sentence and every relationship that carries it."""

    key: str
    date: str
    text: str
    raw: str
    source_type: str
    source_id: str
    source_name: str
    technique_ids: tuple[str, ...]
    rel_ids: tuple[str, ...]
    rels: tuple[ProcedureRel, ...]

    @property
    def primary_technique(self) -> str:
        return self.technique_ids[0]


@lru_cache(maxsize=4)
def procedure_records(attack: AttackCatalog) -> tuple[ProcedureRecord, ...]:
    """Merge procedure relationships by cleaned text; sorted by key."""
    by_text: dict[str, list[ProcedureRel]] = defaultdict(list)
    for rel in attack.procedure_rels:
        text = clean_text(rel.description)
        if text:
            by_text[text].append(rel)
    records: list[ProcedureRecord] = []
    for text, rels in by_text.items():
        rels_sorted = sorted(rels, key=lambda r: (r.created, r.rel_id))
        first = rels_sorted[0]
        techs: list[str] = []
        for rel in rels_sorted:
            if rel.technique_id not in techs:
                techs.append(rel.technique_id)
        records.append(
            ProcedureRecord(
                key=first.rel_id,
                date=first.created,
                text=text,
                raw=first.description,
                source_type=first.source_type,
                source_id=first.source_id,
                source_name=first.source_name,
                technique_ids=(techs[0], *sorted(techs[1:])),
                rel_ids=tuple(r.rel_id for r in rels_sorted),
                rels=tuple(rels_sorted),
            )
        )
    records.sort(key=lambda r: r.key)
    return tuple(records)


def record_before(rec: ProcedureRecord, cutoff_date: str) -> ProcedureRecord:
    """``rec`` limited to relationships created before the cutoff.

    A merged record is dated by its first relationship but collects techniques from
    all of them, so a train or dev record could carry a technique that was only
    linked to this text after the cutoff. The first relationship is kept, so the key,
    date and primary technique do not change.
    """
    rels = tuple(r for r in rec.rels if r.created and r.created < cutoff_date)
    if not rels or len(rels) == len(rec.rels):
        return rec
    techs: list[str] = []
    for rel in rels:
        if rel.technique_id not in techs:
            techs.append(rel.technique_id)
    return replace(
        rec,
        technique_ids=(techs[0], *sorted(techs[1:])),
        rel_ids=tuple(r.rel_id for r in rels),
        rels=rels,
    )


def procedure_records_for(
    ctx: GenContext, attack: AttackCatalog
) -> list[ProcedureRecord]:
    """Procedure records as t12 to t14 use them: train and dev records drop
    relationships created on or after the cutoff (see ``record_before``)."""
    return [
        rec
        if ctx.split_for(rec.key, rec.date) == "test"
        else record_before(rec, ctx.cutoff_date)
        for rec in procedure_records(attack)
    ]


PROCEDURE_BLOCKLIST_PATH = REPO_ROOT / "configs" / "attack_procedure_blocklist.json"


BLOCKLIST_ENV = "CYBERCTI_PROCEDURE_BLOCKLIST"


@lru_cache(maxsize=4)
def procedure_blocklist(cutoff_date: str) -> frozenset[str]:
    """Relationship IDs whose procedure text matched a benchmark or test item in dedup.

    Made by ``scripts/make_attack_blocklist.py`` from the t12 to t14 dedup removals.
    Multi-sentence train and dev items (t15 bundles, t18 dossiers) skip these
    sentences, so one flagged sentence does not cost a whole item. Test items are not
    filtered: they are the side dedup compares against.

    The list depends on the cutoff (the test sets dedup compared against), so a file
    made at another cutoff is an error. ``CYBERCTI_PROCEDURE_BLOCKLIST=off`` turns the
    list off on purpose; the freeze job's first pass uses it to make a new list.
    """
    if os.environ.get(BLOCKLIST_ENV, "").lower() == "off":
        return frozenset()
    if not PROCEDURE_BLOCKLIST_PATH.exists():
        raise FileNotFoundError(
            f"{PROCEDURE_BLOCKLIST_PATH} missing; run scripts/make_attack_blocklist.py "
            f"or set {BLOCKLIST_ENV}=off"
        )
    data = json.loads(PROCEDURE_BLOCKLIST_PATH.read_text(encoding="utf-8"))
    if data.get("cutoff_date") != cutoff_date:
        raise ValueError(
            f"{PROCEDURE_BLOCKLIST_PATH.name} was made at cutoff {data.get('cutoff_date')}, "
            f"build cutoff is {cutoff_date}; regenerate it (scripts/slurm/stage3_freeze.sbatch) "
            f"or set {BLOCKLIST_ENV}=off"
        )
    return frozenset(data["relationship_ids"])


def require_attack(ctx: GenContext) -> AttackCatalog:
    attack = ctx.catalogs.attack
    if attack is None:
        raise FileNotFoundError(f"ATT&CK catalog missing under {ctx.catalog_dir}")
    if not attack.procedure_rels:
        raise ValueError("ATT&CK catalog has no procedure relationships loaded")
    return attack


def procedure_meta_extra(rec: ProcedureRecord) -> dict[str, Any]:
    return {
        "relationship_ids": list(rec.rel_ids),
        "source_type": rec.source_type,
        "source_object_id": rec.source_id,
        "source_name": rec.source_name,
    }


# CAPEC example records -------------------------------------------------------

_REF_RE = re.compile(r"\s*\[REF-\d+\]")
_PAREN_RE = re.compile(r"\s*\([^()]*\)\s*$")
SKIPPED_CAPEC_STATUSES = frozenset({"Deprecated", "Obsolete"})


def _capec_num(capec_id: str) -> int:
    return int(capec_id.split("-", 1)[1])


def name_variants(name: str) -> list[str]:
    """The name, and the name without a trailing parenthetical note."""
    out = [name]
    short = _PAREN_RE.sub("", name).strip()
    if short and short != name:
        out.append(short)
    return out


@dataclass(frozen=True)
class CapecRecord:
    """One CAPEC Example_Instances text and the patterns that carry it.

    ``owners`` lists ``(capec_id, example_index)`` for every pattern with the text.
    ``key``/``example_index`` name the owner that decides the split (see
    ``capec_records``); ``capec_ids`` keeps the owner order, so gold stays the first.
    """

    key: str
    example_index: int
    text: str
    capec_ids: tuple[str, ...]
    owners: tuple[tuple[str, int], ...] = ()

    @property
    def primary(self) -> str:
        return self.capec_ids[0]


def clean_capec_example(text: str) -> str:
    lines = [
        _WS_RE.sub(" ", _REF_RE.sub("", line)).strip() for line in text.split("\n")
    ]
    return "\n".join(line for line in lines if line)


_SPLIT_RANK: dict[str, int] = {"train": 0, "dev": 1, "test": 2}


def capec_records(
    capec: Any, split_for: Callable[[str, str | None], Split] | None = None
) -> tuple[CapecRecord, ...]:
    """Examples of non-deprecated, non-obsolete CAPEC patterns, merged by identical text.

    The key is the first owner's CAPEC ID. With ``split_for`` (pass
    ``ctx.split_for``), an example shared by patterns in different splits is keyed
    by the owner with the most restrictive split (test, then dev, then train), so a
    text shared with a test pattern never lands in train. Ties keep the first owner.
    """
    records = _capec_records_by_text(capec)
    if split_for is None:
        return records
    out: list[CapecRecord] = []
    for rec in records:
        if len(rec.owners) > 1:
            ranks = [_SPLIT_RANK[split_for(cid, None)] for cid, _ in rec.owners]
            cid, idx = rec.owners[ranks.index(max(ranks))]
            if cid != rec.key:
                rec = replace(rec, key=cid, example_index=idx)
        out.append(rec)
    out.sort(key=lambda r: (_capec_num(r.key), r.example_index))
    return tuple(out)


@lru_cache(maxsize=4)
def _capec_records_by_text(capec: Any) -> tuple[CapecRecord, ...]:
    by_text: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for capec_id in sorted(capec.patterns, key=_capec_num):
        pattern = capec.patterns[capec_id]
        if pattern.status in SKIPPED_CAPEC_STATUSES:
            continue
        for idx, raw in enumerate(pattern.examples, start=1):
            text = clean_capec_example(raw)
            if text and all(c != capec_id for c, _ in by_text[text]):
                by_text[text].append((capec_id, idx))
    records = [
        CapecRecord(
            key=owners[0][0],
            example_index=owners[0][1],
            text=text,
            capec_ids=tuple(c for c, _ in owners),
            owners=tuple(owners),
        )
        for text, owners in by_text.items()
    ]
    records.sort(key=lambda r: (_capec_num(r.key), r.example_index))
    return tuple(records)


def require_capec(ctx: GenContext) -> Any:
    capec = ctx.catalogs.capec
    if capec is None or not capec.patterns:
        raise FileNotFoundError(f"CAPEC catalog missing under {ctx.catalog_dir}")
    return capec


# ID removal and name detection for t12 to t14 ----------------------------------

ATTACK_URL_RE = re.compile(r"https?://attack\.mitre\.org/\S*", re.IGNORECASE)
ID_PLACEHOLDER = "[ID]"


def remove_attack_ids(text: str, attack: AttackCatalog) -> tuple[str, int]:
    """Replace ATT&CK URLs and real technique, tactic, mitigation, CAPEC and CWE IDs.

    Only IDs that exist in the ATT&CK catalog are replaced for T, TA and M numbers, so
    names that look like IDs (the malware T9000, the group TA2541) stay.
    """
    total = 0
    text, n = mask_ids(text, ATTACK_URL_RE, ID_PLACEHOLDER)
    total += n
    text, n = mask_ids(
        text,
        TACTIC_ID_RE,
        ID_PLACEHOLDER,
        keep=lambda m: m.upper() not in attack.tactics,
    )
    total += n
    text, n = mask_ids(
        text,
        TECHNIQUE_ID_RE,
        ID_PLACEHOLDER,
        keep=lambda m: m.replace("/", ".").upper() not in attack.techniques,
    )
    total += n
    text, n = mask_ids(
        text,
        MITIGATION_ID_RE,
        ID_PLACEHOLDER,
        keep=lambda m: m.upper() not in attack.mitigations,
    )
    total += n
    text, n = mask_ids(text, CAPEC_ID_RE, ID_PLACEHOLDER)
    total += n
    text, n = mask_ids(text, CWE_ID_RE, ID_PLACEHOLDER)
    total += n
    return text, total


# Technique names that are common English words (T1588.002 "Tool", T1053.002 "At").
# They do not count as a gold name in the text, as in t07 to t09.
GENERIC_NAME_SKIP = frozenset({"at", "tool"})


def names_in_text(text: str, names: Iterable[str]) -> list[str]:
    """Sorted names that occur whole-word (plural s/es too, any case) in ``text``.

    Names in ``GENERIC_NAME_SKIP`` are ignored.
    """
    kept = [n for n in names if n.strip().lower() not in GENERIC_NAME_SKIP]
    return mask_terms(text, kept, "\0")[1]
