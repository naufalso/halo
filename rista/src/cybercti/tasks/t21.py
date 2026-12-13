"""t21: catalog-grounded cyber multiple-choice questions (train and dev only).

Four-option questions are generated deterministically from the pre-cutoff catalogs:

* ATT&CK Enterprise 17.1 (``<catalogs>/attack/enterprise-attack-17.1.json``, the last
  release before the cutoff, so no post-cutoff tactic such as TA0112 can appear).
  Revoked and deprecated objects are dropped, and so is every object or relationship
  created on or after the cutoff. Group and campaign description text is never used
  (t15 holds every group description in test), and no question is built from ``uses``
  relationships, so no procedure text enters.
* CWE: live weaknesses (not Deprecated or Obsolete) submitted before the cutoff.
* CAPEC: live patterns submitted before the cutoff whose ``split_for(CAPEC-ID)`` is
  train or dev, as t16 and t17 assign it. Patterns in the t16/t17 test split are left
  out of every question, also as wrong options.

Each question has a subject record that decides its split: the technique, group,
software, CWE or CAPEC it is about (questions on one ATT&CK link, such as a tactic or
mitigation of a technique, use the technique; CAPEC to CWE links use the CAPEC). CAPEC
keys follow ``ctx.split_for``; the other keys are dev for a stable ``dev_fraction`` and
train otherwise, never test. Wrong options of a train question never come from a dev
subject.

Wrong options come from the same family as the answer (techniques sharing a tactic,
CWEs of the same abstraction, and so on) and never from the gold set: every tactic or
mitigation of the technique, every alias holder, every related CWE together with its
direct parents and children, and the parents and children of a CAPEC pattern. Option
texts are unique within a question. The correct letter is spread evenly over A to D
within each question type and split.
"""

from __future__ import annotations

import json
import random
import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from cybercti.data.config import GenContext, stable_unit
from cybercti.schema import ChatMessage, Item, ItemMeta, Split, canonical_answer_json
from cybercti.tasks._attack_items import (
    ATTACK_LICENSE,
    CAPEC_ID_RE,
    CAPEC_LICENSE,
    CAPEC_SOURCE,
    CWE_ID_RE,
    GENERIC_NAME_SKIP,
    MITIGATION_ID_RE,
    TACTIC_ID_RE,
    TECHNIQUE_ID_RE,
    clean_text,
    mask_ids,
    mask_terms,
    name_variants,
)

TASK = "t21"
TASK_ID = TASK
GENERATOR_VERSION = "1.0.0"

ATTACK_SOURCE = "mitre_attack_enterprise_stix_17_1"
CWE_SOURCE = "mitre_cwe"
CWE_LICENSE = "MITRE CWE Terms of Use"
ATTACK_BUNDLE = "enterprise-attack-17.1.json"

LETTERS = ("A", "B", "C", "D")
N_OPTIONS = len(LETTERS)
VARIANTS = 2  # templates per relation fact; description questions use up to 2 text windows
TYPE_CAP_TRAIN = 2500

SYSTEM_PROMPT = (
    "You are a cyber threat intelligence analyst. Answer the multiple-choice question "
    "about MITRE ATT&CK, CWE or CAPEC. Exactly one option is correct. Words in a quoted "
    "description that name the answer may be replaced with a placeholder such as "
    "[TECHNIQUE]. Reply with a single JSON object."
)
REPLY_FORMAT = '{"choice": "<LETTER>"}'

_WS_RE = re.compile(r"\s+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"'])")
_REF_RE = re.compile(r"\s*\[REF-\d+\]")


# Catalog records ---------------------------------------------------------------


@dataclass(frozen=True)
class Technique:
    id: str
    name: str
    full_name: str
    parent: str | None
    tactics: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class Software:
    id: str
    name: str
    kind: str
    aliases: tuple[str, ...]
    description: str


@dataclass
class AttackData:
    tactics: dict[str, str] = field(default_factory=dict)  # TA id -> name
    techniques: dict[str, Technique] = field(default_factory=dict)
    mitigations: dict[str, str] = field(default_factory=dict)  # M id -> name
    tech_mits: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    groups: dict[str, tuple[str, tuple[str, ...]]] = field(default_factory=dict)
    software: dict[str, Software] = field(default_factory=dict)
    tech_dcs: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    data_components: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class CweEntry:
    id: str
    name: str
    abstraction: str
    description: str
    extended: str
    parents: tuple[str, ...]


@dataclass(frozen=True)
class CapecEntry:
    id: str
    name: str
    abstraction: str
    description: str
    cwes: tuple[str, ...]
    parents: tuple[str, ...]
    children: tuple[str, ...]


def _day(ts: object) -> str:
    return str(ts or "")[:10]


def _mitre_id(obj: dict) -> str | None:
    for ref in obj.get("external_references", []) or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return str(ref["external_id"]).upper()
    return None


def _active(obj: dict, cutoff: str) -> bool:
    if obj.get("revoked") or obj.get("x_mitre_deprecated"):
        return False
    created = _day(obj.get("created"))
    return bool(created) and created < cutoff


def load_attack(path: Path, cutoff: str) -> AttackData:
    """Active, pre-cutoff ATT&CK objects and the links t21 asks about."""
    objects = json.loads(path.read_text(encoding="utf-8"))["objects"]
    data = AttackData()
    short_to_ta: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "x-mitre-tactic" and _active(o, cutoff):
            ta = _mitre_id(o)
            if ta:
                data.tactics[ta] = str(o.get("name", ta))
                short_to_ta[str(o.get("x_mitre_shortname", ""))] = ta
    stix_to_tech: dict[str, str] = {}
    raw_techs: dict[str, dict] = {}
    for o in objects:
        if o.get("type") != "attack-pattern" or not _active(o, cutoff):
            continue
        tid = _mitre_id(o)
        if tid and re.fullmatch(r"T\d{4}(?:\.\d{3})?", tid):
            raw_techs[tid] = o
            stix_to_tech[o["id"]] = tid
    for tid in sorted(raw_techs):
        o = raw_techs[tid]
        parent = tid.split(".")[0] if "." in tid else None
        if parent is not None and parent not in raw_techs:
            continue
        name = str(o.get("name", tid))
        full = f"{raw_techs[parent].get('name', parent)}: {name}" if parent else name
        tactics = tuple(
            short_to_ta[k["phase_name"]]
            for k in o.get("kill_chain_phases", []) or []
            if k.get("kill_chain_name") == "mitre-attack" and k.get("phase_name") in short_to_ta
        )
        data.techniques[tid] = Technique(
            id=tid,
            name=name,
            full_name=full,
            parent=parent,
            tactics=tuple(dict.fromkeys(tactics)),
            description=clean_text(str(o.get("description", "") or "")),
        )
    stix_to_mit: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "course-of-action" and _active(o, cutoff):
            mid = _mitre_id(o)
            if mid and re.fullmatch(r"M\d{4}", mid):
                data.mitigations[mid] = str(o.get("name", mid))
                stix_to_mit[o["id"]] = mid
    stix_to_group: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "intrusion-set" and _active(o, cutoff):
            gid = _mitre_id(o)
            if gid and re.fullmatch(r"G\d{4}", gid):
                name = str(o.get("name", gid))
                aliases = [str(a).strip() for a in (o.get("aliases") or []) if str(a).strip()]
                data.groups[gid] = (name, tuple(a for a in dict.fromkeys(aliases) if a != name))
                stix_to_group[o["id"]] = gid
    for o in objects:
        if o.get("type") in ("malware", "tool") and _active(o, cutoff):
            sid = _mitre_id(o)
            if sid and re.fullmatch(r"S\d{4}", sid):
                name = str(o.get("name", sid))
                aliases = [str(a).strip() for a in (o.get("x_mitre_aliases") or []) if str(a).strip()]
                data.software[sid] = Software(
                    id=sid,
                    name=name,
                    kind=str(o["type"]),
                    aliases=tuple(a for a in dict.fromkeys(aliases) if a != name),
                    description=clean_text(str(o.get("description", "") or "")),
                )
    sources: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "x-mitre-data-source" and _active(o, cutoff):
            sources[o["id"]] = str(o.get("name", ""))
    dc_name: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "x-mitre-data-component" and _active(o, cutoff):
            src = sources.get(str(o.get("x_mitre_data_source_ref", "")))
            if src:
                dc_name[o["id"]] = f"{src}: {o.get('name', '')}"
    data.data_components = set(dc_name.values())
    for o in objects:
        if o.get("type") != "relationship" or not _active(o, cutoff):
            continue
        rt = o.get("relationship_type")
        src, tgt = str(o.get("source_ref", "")), str(o.get("target_ref", ""))
        if rt == "mitigates" and src in stix_to_mit and tgt in stix_to_tech:
            tid = stix_to_tech[tgt]
            if tid in data.techniques:
                data.tech_mits[tid].add(stix_to_mit[src])
        elif rt == "detects" and src in dc_name and tgt in stix_to_tech:
            tid = stix_to_tech[tgt]
            if tid in data.techniques:
                data.tech_dcs[tid].add(dc_name[src])
    return data


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child(elem: ET.Element | None, tag: str) -> ET.Element | None:
    if elem is None:
        return None
    for c in elem:
        if _local(c.tag) == tag:
            return c
    return None


def _children(elem: ET.Element | None, tag: str) -> list[ET.Element]:
    if elem is None:
        return []
    return [c for c in elem if _local(c.tag) == tag]


def _text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return _WS_RE.sub(" ", _REF_RE.sub("", " ".join(elem.itertext()))).strip()


def _submission_date(elem: ET.Element) -> str:
    sub = _child(_child(elem, "Content_History"), "Submission")
    d = _child(sub, "Submission_Date")
    return (d.text or "").strip()[:10] if d is not None else ""


_DEAD = frozenset({"Deprecated", "Obsolete"})


def load_cwe(path: Path, cutoff: str) -> dict[str, CweEntry]:
    """Live CWE weaknesses submitted before the cutoff, with CWE-1000 ChildOf parents."""
    root = ET.parse(path).getroot()
    out: dict[str, CweEntry] = {}
    for e in root.iter():
        if _local(e.tag) != "Weakness" or not e.attrib.get("ID"):
            continue
        if e.attrib.get("Status", "") in _DEAD:
            continue
        sd = _submission_date(e)
        if not sd or sd >= cutoff:
            continue
        cid = f"CWE-{int(e.attrib['ID'])}"
        parents = [
            f"CWE-{int(rw.attrib['CWE_ID'])}"
            for rw in _children(_child(e, "Related_Weaknesses"), "Related_Weakness")
            if rw.attrib.get("Nature") == "ChildOf" and rw.attrib.get("View_ID") == "1000"
        ]
        out[cid] = CweEntry(
            id=cid,
            name=str(e.attrib.get("Name", "")).strip(),
            abstraction=str(e.attrib.get("Abstraction", "")).strip(),
            description=_text(_child(e, "Description")),
            extended=_text(_child(e, "Extended_Description")),
            parents=tuple(dict.fromkeys(parents)),
        )
    # Parents must be usable entries themselves.
    return {
        cid: CweEntry(**{**ent.__dict__, "parents": tuple(p for p in ent.parents if p in out)})
        for cid, ent in out.items()
    }


def load_capec(path: Path, cutoff: str) -> tuple[dict[str, CapecEntry], dict[str, set[str]]]:
    """Live CAPEC patterns submitted before the cutoff, and every pattern's CWEs.

    The second value maps each CWE to all CAPEC patterns naming it, held-out ones
    included, so a gold set is never smaller than the catalog says.
    """
    root = ET.parse(path).getroot()
    raw: dict[str, ET.Element] = {}
    for e in root.iter():
        if _local(e.tag) == "Attack_Pattern" and e.attrib.get("ID"):
            raw[f"CAPEC-{int(e.attrib['ID'])}"] = e
    all_cwe_capecs: dict[str, set[str]] = defaultdict(set)
    out: dict[str, CapecEntry] = {}
    children: dict[str, set[str]] = defaultdict(set)
    for cid, e in raw.items():
        cwes = [
            f"CWE-{int(rw.attrib['CWE_ID'])}"
            for rw in _children(_child(e, "Related_Weaknesses"), "Related_Weakness")
            if str(rw.attrib.get("CWE_ID", "")).isdigit()
        ]
        for w in cwes:
            all_cwe_capecs[w].add(cid)
        parents = [
            f"CAPEC-{int(r.attrib['CAPEC_ID'])}"
            for r in _children(_child(e, "Related_Attack_Patterns"), "Related_Attack_Pattern")
            if r.attrib.get("Nature") == "ChildOf" and str(r.attrib.get("CAPEC_ID", "")).isdigit()
        ]
        for p in parents:
            children[p].add(cid)
        if e.attrib.get("Status", "") in _DEAD:
            continue
        sd = _submission_date(e)
        if not sd or sd >= cutoff:
            continue
        out[cid] = CapecEntry(
            id=cid,
            name=str(e.attrib.get("Name", "")).strip(),
            abstraction=str(e.attrib.get("Abstraction", "")).strip(),
            description=_text(_child(e, "Description")),
            cwes=tuple(dict.fromkeys(cwes)),
            parents=tuple(dict.fromkeys(parents)),
            children=(),
        )
    return (
        {
            cid: CapecEntry(**{**ent.__dict__, "children": tuple(sorted(children.get(cid, set())))})
            for cid, ent in out.items()
        },
        all_cwe_capecs,
    )


# Text helpers ----------------------------------------------------------------------


def sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_RE.split(text) if s.strip()]


def text_windows(text: str, *, min_words: int = 15, max_windows: int = VARIANTS) -> list[str]:
    """Consecutive sentence groups of at least ``min_words`` words, from the start."""
    out: list[str] = []
    cur: list[str] = []
    for sent in sentences(text):
        cur.append(sent)
        if len(" ".join(cur).split()) >= min_words:
            out.append(" ".join(cur))
            cur = []
            if len(out) == max_windows:
                return out
    if cur and len(" ".join(cur).split()) >= 8 and len(out) < max_windows:
        out.append(" ".join(cur))
    return out


def mask_description(text: str, names: Iterable[str], placeholder: str) -> str:
    """Mask the answer's names (generic one-word names stay) and every catalog ID."""
    kept = [n for n in names if n and n.strip().lower() not in GENERIC_NAME_SKIP]
    text, _ = mask_terms(text, kept, placeholder)
    for pattern in (TECHNIQUE_ID_RE, TACTIC_ID_RE, MITIGATION_ID_RE, CAPEC_ID_RE, CWE_ID_RE):
        text, _ = mask_ids(text, pattern, "[ID]")
    return text


def safe_key(*parts: str) -> str:
    return "_".join(re.sub(r"[^A-Za-z0-9]+", "-", p).strip("-") for p in parts)


# Question candidates -----------------------------------------------------------------


@dataclass(frozen=True)
class Question:
    qtype: str
    split: Split
    key: str  # subject record that decided the split
    subject: str
    answer_id: str
    answer_text: str
    stem: str
    distractors: tuple[tuple[str, str], ...]  # (id, display text)
    variant: int
    source: str
    license: str


class Builder:
    """Collects questions; holds the split rule and the per-split candidate pools."""

    def __init__(self, ctx: GenContext) -> None:
        self.ctx = ctx
        self.questions: list[Question] = []
        self.dropped: dict[str, int] = defaultdict(int)

    def own_split(self, ns: str, ident: str) -> Split:
        unit = stable_unit(f"t21:{ns}:{ident}", self.ctx.split_seed)
        return "dev" if unit < self.ctx.dev_fraction else "train"

    def pick(
        self,
        *,
        qtype: str,
        split: Split,
        key: str,
        variant: int,
        answer: tuple[str, str],
        preferred: list[tuple[str, str]],
        fallback: list[tuple[str, str]],
        exclude_ids: set[str],
    ) -> tuple[tuple[str, str], ...] | None:
        """Three wrong options, preferred family first, never an excluded ID or a repeat text."""
        rng = random.Random(f"{self.ctx.seed}:{qtype}:{key}:{answer[0]}:{variant}")
        seen_text = {answer[1].strip().lower()}
        chosen: list[tuple[str, str]] = []
        for pool in (preferred, fallback):
            cands = sorted({c for c in pool if c[0] not in exclude_ids and c[0] != answer[0]})
            rng.shuffle(cands)
            for cid, text in cands:
                low = text.strip().lower()
                if low in seen_text or not text.strip():
                    continue
                seen_text.add(low)
                chosen.append((cid, text))
                if len(chosen) == N_OPTIONS - 1:
                    return tuple(chosen)
        self.dropped[f"{qtype}:too_few_distractors"] += 1
        return None

    def add(
        self,
        *,
        qtype: str,
        split: Split,
        key: str,
        subject: str,
        answer: tuple[str, str],
        stem: str,
        variant: int,
        preferred: list[tuple[str, str]],
        fallback: list[tuple[str, str]],
        exclude_ids: set[str],
        source: str,
        license_name: str,
    ) -> None:
        distractors = self.pick(
            qtype=qtype,
            split=split,
            key=key,
            variant=variant,
            answer=answer,
            preferred=preferred,
            fallback=fallback,
            exclude_ids=exclude_ids,
        )
        if distractors is None:
            return
        self.questions.append(
            Question(
                qtype=qtype,
                split=split,
                key=key,
                subject=subject,
                answer_id=answer[0],
                answer_text=answer[1],
                stem=stem,
                distractors=distractors,
                variant=variant,
                source=source,
                license=license_name,
            )
        )


def tech_label(t: Technique) -> str:
    return f"{t.full_name} ({t.id})"


def attack_questions(b: Builder, data: AttackData) -> None:
    techs = data.techniques
    tsplit = {tid: b.own_split("attack", tid) for tid in techs}

    def tech_pool(split: Split, pred: Callable[[Technique], bool]) -> list[tuple[str, str]]:
        return [
            (t.id, tech_label(t))
            for t in techs.values()
            if pred(t) and (split == "dev" or tsplit[t.id] == "train")
        ]

    children: dict[str, set[str]] = defaultdict(set)
    for t in techs.values():
        if t.parent:
            children[t.parent].add(t.id)
    tactic_opts = [(ta, f"{name} ({ta})") for ta, name in data.tactics.items()]
    mit_opts = [(m, f"{name} ({m})") for m, name in data.mitigations.items()]
    dc_opts = [(dc, dc) for dc in data.data_components]

    def kin(tid: str) -> set[str]:
        """The technique, its parent and its sub-techniques."""
        p = techs[tid].parent
        return {tid} | children[tid] | ({p} if p else set())

    # Techniques a mitigation is mapped to, with their parents and sub-techniques: a
    # wrong option must not be a relative of a mapped technique.
    mit_family: dict[str, set[str]] = defaultdict(set)
    for tid, mits in data.tech_mits.items():
        for m in mits:
            mit_family[m] |= kin(tid)

    for tid in sorted(techs):
        t = techs[tid]
        split = tsplit[tid]
        family = set(t.tactics)
        same_level = t.parent is not None
        related = kin(tid)
        rel_tactics = {ta for r in related for ta in techs[r].tactics}
        rel_mits = {m for r in related for m in data.tech_mits.get(r, set())}
        rel_dcs = {dc for r in related for dc in data.tech_dcs.get(r, set())}
        # 1. technique from description
        names = [t.name, t.full_name]
        for v, window in enumerate(text_windows(t.description)):
            masked = mask_description(window, names, "[TECHNIQUE]")
            stem = (
                "Which MITRE ATT&CK Enterprise technique does this description match?\n\n"
                f"Description: {masked}"
                if v == 0
                else "A MITRE ATT&CK Enterprise technique is described below.\n\n"
                f"{masked}\n\nWhich technique is it?"
            )
            b.add(
                qtype="technique_from_description", split=split, key=tid, subject=tid,
                answer=(tid, tech_label(t)), stem=stem, variant=v,
                preferred=tech_pool(split, lambda o, f=family, s=same_level: bool(f & set(o.tactics)) and (o.parent is not None) == s),
                fallback=tech_pool(split, lambda o: True),
                exclude_ids=related, source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
            )
        label = tech_label(t)
        # 2. tactic of a technique, 3. technique of a tactic
        for ta in t.tactics:
            for v in range(VARIANTS):
                stem = (
                    f"In MITRE ATT&CK Enterprise, which tactic does the technique {label} serve?"
                    if v == 0
                    else f"An adversary uses the ATT&CK technique {label}. Which tactic does this technique help achieve?"
                )
                b.add(
                    qtype="technique_tactic", split=split, key=tid, subject=tid,
                    answer=(ta, f"{data.tactics[ta]} ({ta})"), stem=stem, variant=v,
                    preferred=tactic_opts, fallback=[], exclude_ids=rel_tactics,
                    source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )
                tac = f"{data.tactics[ta]} ({ta})"
                stem = (
                    f"Which of the following MITRE ATT&CK Enterprise techniques belongs to the tactic {tac}?"
                    if v == 0
                    else f"An adversary is pursuing the ATT&CK tactic {tac}. Which of these techniques serves that tactic?"
                )
                b.add(
                    qtype="tactic_technique", split=split, key=tid, subject=ta,
                    answer=(tid, label), stem=stem, variant=v,
                    preferred=tech_pool(split, lambda o, a=ta, s=same_level: a not in o.tactics and (o.parent is not None) == s),
                    fallback=tech_pool(split, lambda o, a=ta: a not in o.tactics),
                    exclude_ids=related, source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )
        # 4. mitigation of a technique, 5. technique of a mitigation
        mits = data.tech_mits.get(tid, set())
        for m in sorted(mits):
            mlabel = f"{data.mitigations[m]} ({m})"
            for v in range(VARIANTS):
                stem = (
                    f"Which MITRE ATT&CK mitigation is mapped to the technique {label}?"
                    if v == 0
                    else f"A defender wants to reduce the risk of the ATT&CK technique {label}. Which ATT&CK mitigation addresses it?"
                )
                b.add(
                    qtype="technique_mitigation", split=split, key=tid, subject=tid,
                    answer=(m, mlabel), stem=stem, variant=v,
                    preferred=mit_opts, fallback=[], exclude_ids=rel_mits,
                    source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )
                stem = (
                    f"The MITRE ATT&CK mitigation {mlabel} addresses which of the following techniques?"
                    if v == 0
                    else f"Which of these ATT&CK techniques is listed under the mitigation {mlabel}?"
                )
                b.add(
                    qtype="mitigation_technique", split=split, key=tid, subject=m,
                    answer=(tid, label), stem=stem, variant=v,
                    preferred=tech_pool(split, lambda o, m=m, f=family: m not in data.tech_mits.get(o.id, set()) and bool(f & set(o.tactics))),
                    fallback=tech_pool(split, lambda o, m=m: m not in data.tech_mits.get(o.id, set())),
                    exclude_ids=mit_family[m] | related, source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )
        # 6. parent of a sub-technique (no IDs: a sub-technique ID contains its parent's)
        if t.parent:
            p = techs[t.parent]
            parents = [o for o in techs.values() if o.parent is None]
            for v in range(VARIANTS):
                stem = (
                    f"In MITRE ATT&CK Enterprise, the sub-technique \"{t.name}\" belongs to which parent technique?"
                    if v == 0
                    else f"Which ATT&CK technique has \"{t.name}\" as one of its sub-techniques?"
                )
                b.add(
                    qtype="subtechnique_parent", split=split, key=tid, subject=tid,
                    answer=(p.id, p.name), stem=stem, variant=v,
                    preferred=[
                        (o.id, o.name) for o in parents
                        if set(o.tactics) & set(p.tactics) and t.name not in {techs[c].name for c in children[o.id]}
                        and (split == "dev" or tsplit[o.id] == "train")
                    ],
                    fallback=[
                        (o.id, o.name) for o in parents
                        if t.name not in {techs[c].name for c in children[o.id]}
                        and (split == "dev" or tsplit[o.id] == "train")
                    ],
                    exclude_ids={p.id}, source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )
        # 7. data component that detects a technique
        dcs = data.tech_dcs.get(tid, set())
        for dc in sorted(dcs):
            for v in range(VARIANTS):
                stem = (
                    f"Which ATT&CK data component can be monitored to detect the technique {label}?"
                    if v == 0
                    else f"To detect the ATT&CK technique {label}, which data source and data component does ATT&CK list?"
                )
                b.add(
                    qtype="technique_data_component", split=split, key=tid, subject=tid,
                    answer=(dc, dc), stem=stem, variant=v,
                    preferred=dc_opts, fallback=[], exclude_ids=rel_dcs,
                    source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )

    # 8. group by alias
    gsplit = {g: b.own_split("attack", g) for g in data.groups}
    holders: dict[str, set[str]] = defaultdict(set)
    for g, (name, aliases) in data.groups.items():
        for n in (name, *aliases):
            holders[n.lower()].add(g)
    for g in sorted(data.groups):
        name, aliases = data.groups[g]
        for alias in aliases:
            if len(holders[alias.lower()]) > 1:
                b.dropped["group_alias:shared_alias"] += 1
                continue
            split = gsplit[g]
            for v in range(VARIANTS):
                stem = (
                    f"Which MITRE ATT&CK group is also known as {alias}?"
                    if v == 0
                    else f"Threat reports refer to a group as {alias}. Which ATT&CK group entry is it?"
                )
                b.add(
                    qtype="group_alias", split=split, key=g, subject=alias,
                    answer=(g, f"{name} ({g})"), stem=stem, variant=v,
                    preferred=[
                        (o, f"{data.groups[o][0]} ({o})") for o in data.groups
                        if split == "dev" or gsplit[o] == "train"
                    ],
                    fallback=[], exclude_ids=holders[alias.lower()] | {g},
                    source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )

    # 9. software by alias, 10. software from description
    ssplit = {s: b.own_split("attack", s) for s in data.software}
    sholders: dict[str, set[str]] = defaultdict(set)
    for s, sw in data.software.items():
        for n in (sw.name, *sw.aliases):
            sholders[n.lower()].add(s)
    for s in sorted(data.software):
        sw = data.software[s]
        split = ssplit[s]
        label = f"{sw.name} ({s})"

        def sw_pool(kind: str | None, split: Split = split) -> list[tuple[str, str]]:
            return [
                (o.id, f"{o.name} ({o.id})") for o in data.software.values()
                if (kind is None or o.kind == kind) and (split == "dev" or ssplit[o.id] == "train")
            ]

        for alias in sw.aliases:
            if len(sholders[alias.lower()]) > 1:
                b.dropped["software_alias:shared_alias"] += 1
                continue
            for v in range(VARIANTS):
                stem = (
                    f"Which MITRE ATT&CK software entry is also known as {alias}?"
                    if v == 0
                    else f"A report names a {sw.kind} {alias}. Which ATT&CK software entry is it?"
                )
                b.add(
                    qtype="software_alias", split=split, key=s, subject=alias,
                    answer=(s, label), stem=stem, variant=v,
                    preferred=sw_pool(sw.kind), fallback=sw_pool(None),
                    exclude_ids=sholders[alias.lower()] | {s},
                    source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
                )
        names = [sw.name, *sw.aliases]
        for v, window in enumerate(text_windows(sw.description)):
            masked = mask_description(window, names, "[SOFTWARE]")
            if any(len(n) > 3 and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", masked, re.IGNORECASE) for n in names):
                b.dropped["software_from_description:name_left_in_text"] += 1
                continue
            stem = (
                "Which MITRE ATT&CK software entry does this description match?\n\n"
                f"Description: {masked}"
                if v == 0
                else f"A {sw.kind} in MITRE ATT&CK is described below.\n\n{masked}\n\nWhich software entry is it?"
            )
            b.add(
                qtype="software_from_description", split=split, key=s, subject=s,
                answer=(s, label), stem=stem, variant=v,
                preferred=sw_pool(sw.kind), fallback=sw_pool(None), exclude_ids={s},
                source=ATTACK_SOURCE, license_name=ATTACK_LICENSE,
            )


def cwe_capec_questions(
    b: Builder,
    cwe: dict[str, CweEntry],
    capec: dict[str, CapecEntry],
    all_cwe_capecs: dict[str, set[str]],
) -> None:
    ctx = b.ctx
    csplit: dict[str, Split] = {}
    for cid in capec:
        s = ctx.split_for(cid, None)
        if s == "test":
            b.dropped["capec:test_split_pattern"] += 1
            continue
        csplit[cid] = s
    capec_ok = {cid: capec[cid] for cid in csplit}
    wsplit = {w: b.own_split("cwe", w) for w in cwe}
    kids: dict[str, set[str]] = defaultdict(set)
    for w, ent in cwe.items():
        for p in ent.parents:
            kids[p].add(w)

    def ancestors(w: str) -> set[str]:
        out: set[str] = set()
        stack = list(cwe[w].parents)
        while stack:
            p = stack.pop()
            if p not in out:
                out.add(p)
                stack.extend(cwe[p].parents if p in cwe else ())
        return out

    def descendants(w: str) -> set[str]:
        out: set[str] = set()
        stack = list(kids.get(w, ()))
        while stack:
            c = stack.pop()
            if c not in out:
                out.add(c)
                stack.extend(kids.get(c, ()))
        return out

    def near(w: str) -> set[str]:
        return {w, *cwe[w].parents, *kids.get(w, ())} if w in cwe else {w}

    def cwe_label(w: str) -> str:
        return f"{cwe[w].name} ({w})"

    def cwe_pool(split: Split, pred: Callable[[CweEntry], bool]) -> list[tuple[str, str]]:
        return [
            (w, cwe_label(w)) for w, e in cwe.items()
            if pred(e) and (split == "dev" or wsplit[w] == "train")
        ]

    def capec_label(c: str) -> str:
        return f"{capec[c].name} ({c})"

    def capec_pool(split: Split, pred: Callable[[CapecEntry], bool]) -> list[tuple[str, str]]:
        return [
            (c, capec_label(c)) for c, e in capec_ok.items()
            if pred(e) and (split == "dev" or csplit[c] == "train")
        ]

    linked_cwes = {w for e in capec_ok.values() for w in e.cwes if w in cwe}

    for cid in sorted(capec_ok, key=lambda c: int(c.split("-")[1])):
        e = capec_ok[cid]
        split = csplit[cid]
        clabel = capec_label(cid)
        gold = [w for w in e.cwes if w in cwe]
        gold_near: set[str] = set()
        for w in e.cwes:
            gold_near |= near(w)
        # 11. CWE of a CAPEC pattern, 12. CAPEC pattern of a CWE
        for w in gold:
            wl = cwe_label(w)
            for v in range(VARIANTS):
                stem = (
                    f"Which CWE weakness is related to the CAPEC attack pattern {clabel}?"
                    if v == 0
                    else f"The CAPEC attack pattern {clabel} targets which weakness?"
                )
                b.add(
                    qtype="capec_cwe", split=split, key=cid, subject=cid,
                    answer=(w, wl), stem=stem, variant=v,
                    preferred=cwe_pool(split, lambda o, a=cwe[w].abstraction: o.id in linked_cwes and o.abstraction == a),
                    fallback=cwe_pool(split, lambda o: o.id in linked_cwes),
                    exclude_ids=gold_near, source=CAPEC_SOURCE, license_name=CAPEC_LICENSE,
                )
                # Every pattern naming this CWE or a direct parent or child of it.
                holders = {c for x in near(w) for c in all_cwe_capecs.get(x, set())}
                fam = set(e.parents) | set(e.children)
                stem = (
                    f"Which CAPEC attack pattern is related to the weakness {wl}?"
                    if v == 0
                    else f"An attacker exploits the weakness {wl}. Which CAPEC attack pattern describes this?"
                )
                b.add(
                    qtype="cwe_capec", split=split, key=cid, subject=w,
                    answer=(cid, clabel), stem=stem, variant=v,
                    preferred=capec_pool(split, lambda o, a=e.abstraction, h=holders: o.abstraction == a and o.id not in h),
                    fallback=capec_pool(split, lambda o, h=holders: o.id not in h),
                    exclude_ids=holders | fam | {cid}, source=CAPEC_SOURCE, license_name=CAPEC_LICENSE,
                )
        # 13. CAPEC pattern from description
        names = name_variants(e.name)
        for v, window in enumerate(text_windows(e.description)):
            masked = mask_description(window, names, "[ATTACK PATTERN]")
            stem = (
                f"Which CAPEC attack pattern does this description match?\n\nDescription: {masked}"
                if v == 0
                else f"A CAPEC attack pattern is described below.\n\n{masked}\n\nWhich attack pattern is it?"
            )
            fam = set(e.parents) | set(e.children) | {cid}
            b.add(
                qtype="capec_from_description", split=split, key=cid, subject=cid,
                answer=(cid, clabel), stem=stem, variant=v,
                preferred=capec_pool(split, lambda o, a=e.abstraction: o.abstraction == a),
                fallback=capec_pool(split, lambda o: True),
                exclude_ids=fam, source=CAPEC_SOURCE, license_name=CAPEC_LICENSE,
            )

    for w in sorted(cwe, key=lambda c: int(c.split("-")[1])):
        e = cwe[w]
        split = wsplit[w]
        wl = cwe_label(w)
        lineage = ancestors(w) | descendants(w) | {w}
        # 14. CWE from description
        texts = text_windows(e.description, max_windows=1) + text_windows(e.extended, max_windows=1)
        names = name_variants(e.name)
        siblings = {s for p in e.parents for s in kids.get(p, ())} - {w}
        for v, window in enumerate(texts[:VARIANTS]):
            masked = mask_description(window, names, "[WEAKNESS]")
            stem = (
                f"Which CWE weakness does this description match?\n\nDescription: {masked}"
                if v == 0
                else f"A CWE weakness is described below.\n\n{masked}\n\nWhich weakness is it?"
            )
            b.add(
                qtype="cwe_from_description", split=split, key=w, subject=w,
                answer=(w, wl), stem=stem, variant=v,
                preferred=cwe_pool(split, lambda o, s=siblings: o.id in s),
                fallback=cwe_pool(split, lambda o, a=e.abstraction: o.abstraction == a),
                exclude_ids=lineage, source=CWE_SOURCE, license_name=CWE_LICENSE,
            )
        # 15. direct parent in the CWE-1000 research view
        for p in e.parents:
            pl = cwe_label(p)
            for v in range(VARIANTS):
                stem = (
                    f"In the CWE research view (CWE-1000), the weakness {wl} is a direct child of which weakness?"
                    if v == 0
                    else f"Which weakness is the direct parent (ChildOf) of {wl} in the CWE-1000 research view?"
                )
                b.add(
                    qtype="cwe_parent", split=split, key=w, subject=w,
                    answer=(p, pl), stem=stem, variant=v,
                    preferred=cwe_pool(split, lambda o, a=cwe[p].abstraction: o.abstraction == a),
                    fallback=cwe_pool(split, lambda o: True),
                    exclude_ids=lineage, source=CWE_SOURCE, license_name=CWE_LICENSE,
                )


# Items ---------------------------------------------------------------------------


def cap_types(questions: list[Question], ctx: GenContext, cap: int = TYPE_CAP_TRAIN) -> list[Question]:
    """At most ``cap`` train questions per type, chosen by stable hash; dev is kept whole."""
    by_type: dict[tuple[str, str], list[Question]] = defaultdict(list)
    for q in questions:
        by_type[(q.qtype, q.split)].append(q)
    out: list[Question] = []
    for (qtype, split), qs in sorted(by_type.items()):
        if split == "train" and len(qs) > cap:
            qs = sorted(qs, key=lambda q: (stable_unit(f"t21:cap:{qid(q)}", ctx.split_seed), qid(q)))[:cap]
        out.extend(qs)
    return out


def qid(q: Question) -> str:
    return safe_key(q.qtype, q.subject, q.answer_id, f"v{q.variant}")


def build_items(ctx: GenContext, questions: list[Question]) -> list[Item]:
    """Assign answer letters evenly per (type, split) in stable hash order and render items."""
    groups: dict[tuple[str, str], list[Question]] = defaultdict(list)
    for q in questions:
        groups[(q.qtype, q.split)].append(q)
    items: list[Item] = []
    for (_qtype, split), qs in sorted(groups.items()):
        ordered = sorted(qs, key=lambda q: (stable_unit(f"t21:pos:{qid(q)}", ctx.split_seed), qid(q)))
        for idx, q in enumerate(ordered):
            gold_pos = idx % N_OPTIONS
            options = list(q.distractors)
            options.insert(gold_pos, (q.answer_id, q.answer_text))
            lines = "\n".join(f"{LETTERS[i]}) {text}" for i, (_, text) in enumerate(options))
            user = f"{q.stem}\n\n{lines}\n\nReply format: {REPLY_FORMAT}"
            items.append(
                Item(
                    id=f"{TASK}_{split}_{qid(q)}",
                    task=TASK,
                    split=split,  # type: ignore[arg-type]
                    prompt=[
                        ChatMessage(role="system", content=SYSTEM_PROMPT),
                        ChatMessage(role="user", content=user),
                    ],
                    answer=canonical_answer_json({"choice": LETTERS[gold_pos]}),
                    meta=ItemMeta(
                        source=q.source,
                        source_id=q.key,
                        date=None,
                        license=q.license,
                        generator_version=GENERATOR_VERSION,
                        train_ok=True,
                        extra=ctx.meta_extra(
                            question_type=q.qtype,
                            subject=q.subject,
                            answer_id=q.answer_id,
                            answer_text=q.answer_text,
                            option_ids=[cid for cid, _ in options],
                            variant=q.variant,
                        ),
                    ),
                )
            )
    items.sort(key=lambda i: i.id)
    return items


def collect_questions(ctx: GenContext) -> tuple[list[Question], dict[str, int]]:
    cutoff = ctx.cutoff_date
    b = Builder(ctx)
    attack_questions(b, load_attack(ctx.catalog_dir / "attack" / ATTACK_BUNDLE, cutoff))
    cwe = load_cwe(ctx.catalog_dir / "cwe" / "cwec_latest.xml", cutoff)
    capec, all_cwe_capecs = load_capec(ctx.catalog_dir / "capec" / "capec_latest.xml", cutoff)
    cwe_capec_questions(b, cwe, capec, all_cwe_capecs)
    return b.questions, dict(b.dropped)


def generate(ctx: GenContext) -> list[Item]:
    questions, _ = collect_questions(ctx)
    return build_items(ctx, cap_types(questions, ctx))
