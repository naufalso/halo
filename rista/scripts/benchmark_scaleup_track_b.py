#!/usr/bin/env python
"""Benchmark scale-up Phase 2 and 3, Track B: new t15 and t18 test items from ATT&CK 20.1.

Labels come from ATT&CK itself (``label_source: source_original``), so there are no
judge calls. The builder reuses the t15 and t18 generators' masking, bundling and
cleaning helpers and does not change them.

Subsets (benchmark ``v2-provisional``):

* ``new_attack_source_t15_existing``: t15 items in the existing format. Bundles of
  post-cutoff procedure sentences of campaigns that ATT&CK attributes to one group,
  descriptions of campaigns created on or after the cutoff and attributed to one group,
  and group bundles of 3 or 4 post-cutoff sentences (the generator needs 5).
* ``new_attack_software_bundle``: t15 bundles of post-cutoff procedure sentences of the
  software in ``--novel-software`` (created on or after the cutoff, used by exactly one
  group, names absent from training). Software names are masked as ``[SOFTWARE]``: the
  bundle's software, every software used only by the answer group, and every software
  ATT&CK created on or after the cutoff.
* ``new_attack_t18_dossier``: t18 dossiers from the post-cutoff relationships of a group
  that its frozen dossier did not sample (chunks of at most 15 targets, at least 3), and
  dossiers of groups with exactly 2 post-cutoff relationships.
* ``new_attack_campaign_dossier``: t18 dossiers of campaigns with at least 3 post-cutoff
  relationships (chunks as above), prompt "Target campaign".

Commands (all Python runs go through srun on the prod partition):

    build  --out DIR            build every item (no gate record yet), pilot IDs, summary
    check  --items F --out DIR  validation, scorer test, masking check per item
    known-limits --out F        known limits of frozen t15 and t18 test items
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from cybercti.catalogs.attack import AttackCatalog
from cybercti.data.config import GenContext, load_data_config
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json
from cybercti.tasks import t15, t18
from cybercti.tasks._attack_items import (
    ATTACK_LICENSE,
    ATTACK_SOURCE,
    ProcedureRecord,
    clean_text,
    mask_ids,
    procedure_records,
    require_attack,
)

CUT = "2025-07-01"
SEED = 42
PILOT_SEED = 20261210
BUILD_VERSION = "bsu2-track-b-0.1.0"
BENCHMARK_VERSION = "v2-provisional"
ID_PREFIX = "v2p-"
RAW_DIR = "$PROJECT_DIR/workspace/CyberCTI/data/raw"
FROZEN_DIR = "$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks"
SOFTWARE_MASK = "[SOFTWARE]"
SOFTWARE_ID_RE = re.compile(r"(?<![A-Za-z0-9])S\d{4}(?![0-9])")
AA_RE = re.compile(r"\baa(\d{2})-(\d{3})([a-z])\b", re.IGNORECASE)
T18_DOSSIER_SIZE = 30
T18_MAX_TARGETS = 15
T18_MIN_TARGETS = 3
T15_MIN_SMALL_BUNDLE = 3

SUB_T15_EXISTING = "new_attack_source_t15_existing"
SUB_SOFTWARE = "new_attack_software_bundle"
SUB_T18 = "new_attack_t18_dossier"
SUB_CAMPAIGN = "new_attack_campaign_dossier"
SUBSETS = (SUB_T15_EXISTING, SUB_SOFTWARE, SUB_T18, SUB_CAMPAIGN)
PILOT_QUOTA = {SUB_T15_EXISTING: 9, SUB_SOFTWARE: 20, SUB_T18: 14, SUB_CAMPAIGN: 7}

T15_SOFTWARE_SYSTEM = (
    "You are a cyber threat intelligence analyst. Attribute the activity to the MITRE "
    "ATT&CK threat group it describes. The group's names and aliases are replaced with "
    f"{t15.GROUP_MASK}, campaigns attributed to it with {t15.CAMPAIGN_MASK}, and the names "
    f"of the malware and tools with {SOFTWARE_MASK}. Give at most 3 group names, most "
    "likely first. Reply with a single JSON object."
)
T18_CAMPAIGN_SYSTEM = (
    "You are a cyber threat intelligence analyst. Extract ATT&CK techniques for the "
    "named campaign from the numbered dossier. Every claimed technique must cite only "
    "the sentence IDs that describe that campaign using that technique. Ignore "
    "distractor sentences about threat groups. Reply with a single JSON object."
)
T18_REPLY = 'Output JSON format: {"claims": [{"technique": "Txxxx.xxx", "evidence": ["s1"]}]}'
T18_SOFTWARE_SYSTEM = (
    "You are a cyber threat intelligence analyst. Extract ATT&CK techniques for the "
    "named software (malware or tool) from the numbered dossier. Every claimed technique must "
    "cite only the sentence IDs that describe that software using that technique. Ignore "
    "distractor sentences about threat groups. Reply with a single JSON object."
)
SUB_T18_RECUT8 = "new_attack_t18_recut8"
SUB_T18_SOFTWARE = "new_attack_software_dossier"
T18_RECUT_MAX = 8
SUB_T18_SOFTWARE_NOGROUP = "new_attack_software_dossier_nogroup"
SUB_T18_LEFTOVER = "new_attack_t18_leftover"


# ----------------------------------------------------------------------------- helpers


def sha1_norm(text: str) -> str:
    """Phase 1 sentence key: lower case, non-alphanumerics to spaces, sha1 prefix."""
    norm = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()
    return hashlib.sha1(norm.encode()).hexdigest()[:16]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_ctx(raw_dir: str = RAW_DIR) -> GenContext:
    return GenContext.from_config(load_data_config(), cutoff_date=CUT, seed=SEED, raw_dir=raw_dir)


def advisories_by_rel(raw_dir: str = RAW_DIR) -> dict[str, list[str]]:
    """Relationship STIX ID -> CISA AA advisory IDs cited in its external references."""
    path = Path(raw_dir) / "catalogs" / "attack" / "enterprise-attack.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for obj in raw["objects"]:
        if obj.get("type") != "relationship":
            continue
        found = {
            f"AA{m.group(1)}-{m.group(2)}{m.group(3).upper()}"
            for ref in obj.get("external_references", []) or []
            for field in ("url", "description")
            for m in AA_RE.finditer(str(ref.get(field, "")))
        }
        if found:
            out[obj["id"]] = sorted(found)
    return out


def word_re(name: str) -> re.Pattern[str]:
    return re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])", re.IGNORECASE)


def group_names(attack: AttackCatalog, gids) -> list[str]:
    out: set[str] = set()
    for g in gids:
        grp = attack.groups.get(g)
        if grp is None:
            continue
        for alias in (grp.name, *grp.aliases):
            out.update(t15._name_variants(alias))
    return sorted(out)


def entity_names(attack: AttackCatalog, ids) -> list[str]:
    out: set[str] = set()
    for i in ids:
        ent = attack.entities.get(i)
        if ent is not None:
            out.update((ent.name, *ent.aliases))
    return sorted(out)


def post_cutoff_software(attack: AttackCatalog) -> list[str]:
    return sorted(
        sid for sid, e in attack.entities.items()
        if e.type in ("malware", "tool") and (e.created or "") >= CUT
    )


def solo_software(users: dict[str, frozenset[str]], group_ids: frozenset[str]) -> list[str]:
    """Software that only the answer group (or groups sharing an alias with it) uses."""
    return sorted(sid for sid, g in users.items() if g and g <= group_ids)


class Builder:
    def __init__(self, ctx: GenContext, novel_software: set[str], aa_by_rel: dict[str, list[str]]):
        self.ctx = ctx
        self.attack = require_attack(ctx)
        self.users = t15.software_users(self.attack)
        self.records = procedure_records(self.attack)
        self.novel = novel_software
        self.aa = aa_by_rel
        self.post_soft = post_cutoff_software(self.attack)
        self._masks: dict[str, t15.GroupMask] = {}

    # ------------------------------------------------------------------ t15 pieces

    def mask(self, gid: str) -> t15.GroupMask:
        if gid not in self._masks:
            self._masks[gid] = t15.build_group_mask(self.attack, gid, self.users)
        return self._masks[gid]

    def software_mask(self, gid: str, bundle_sids: list[str]) -> tuple[t15.GroupMask, list[str]]:
        """The group mask plus [SOFTWARE] for bundle, solo and post-cutoff software."""
        base = self.mask(gid)
        sids = sorted(set(bundle_sids) | set(self.post_soft) | set(solo_software(self.users, base.group_ids)))
        terms = dict(base.terms)
        for sid in sids:
            for alias in entity_names(self.attack, [sid]):
                if terms.get(alias) in (t15.GROUP_MASK, t15.CAMPAIGN_MASK):
                    continue
                terms[alias] = SOFTWARE_MASK
        return dataclasses.replace(base, terms=terms), sids

    def is_test(self, rec: ProcedureRecord) -> bool:
        return self.ctx.split_for(rec.key, rec.date) == "test"

    def record_advisories(self, recs) -> list[str]:
        return sorted({a for r in recs for rid in r.rel_ids for a in self.aa.get(rid, ())})

    def t15_item(
        self, *, key: str, subset: str, kind: str, gid: str, system: str, user: str,
        source_id: str, date: str, cluster: str, extra: dict[str, Any], subject_ids: list[str],
        names: list[str], content: dict[str, Any],
    ) -> Item:
        group = self.attack.groups[gid]
        m = self.mask(gid)
        answer_names = group_names(self.attack, m.group_ids)
        meta_extra = self.ctx.meta_extra(
            kind=kind,
            group_id=group.id,
            group_name=group.name,
            gold_aliases=list(m.gold_aliases),
            masked_group_ids=sorted(m.group_ids),
            masked_campaign_ids=sorted(m.campaign_ids),
            **extra,
        )
        meta_extra.update(self.provisional_extra(
            subset=subset, cluster=cluster,
            subject={"cve": [], "ghsa": [], "advisory": content.get("advisory", []),
                     "attack_id": sorted({gid, *m.group_ids, *subject_ids}), "capec": [],
                     "names": sorted({*answer_names, *names}), "strings": []},
            content_keys={"answer_group_ids": sorted(m.group_ids), "answer_names": answer_names,
                          **content},
        ))
        return Item(
            id=f"{ID_PREFIX}t15_test_{key}",
            task="t15",
            split="test",
            prompt=[ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)],
            answer=canonical_answer_json({"groups": [group.name]}),
            meta=ItemMeta(source=ATTACK_SOURCE, source_id=source_id, date=date,
                          license=ATTACK_LICENSE, generator_version=BUILD_VERSION,
                          train_ok=False, extra=meta_extra),
        )

    @staticmethod
    def provisional_extra(*, subset: str, cluster: str, subject: dict, content_keys: dict) -> dict:
        return {
            "benchmark_version": BENCHMARK_VERSION,
            "label_source": "source_original",
            "subset": subset,
            "subject": subject,
            "content_keys": content_keys,
            "cluster": cluster,
            "drafting_models": [],
            "prompt_version": BUILD_VERSION,
            "agreement": "source_original",
            "human_review": "pending",
        }

    def bundle_lines(self, chunk, mask: t15.GroupMask, soft_ids: list[str] | None = None):
        lines: list[str] = []
        agg: dict[str, Any] = {"masked_link_count": 0, "masked_terms": set(), "masked_id_count": 0,
                               "unique_software_mentioned": set(), "masked_software_id_count": 0}
        for n, rec in enumerate(chunk, start=1):
            text, stats = t15.mask_group_text(rec.raw, mask)
            if soft_ids is not None:
                text, n_sid = mask_ids(text, SOFTWARE_ID_RE, SOFTWARE_MASK,
                                       keep=lambda s: s.upper() not in set(soft_ids))
                agg["masked_software_id_count"] += n_sid
            lines.append(f"{n}. {text}")
            agg["masked_link_count"] += stats["masked_link_count"]
            agg["masked_id_count"] += stats["masked_id_count"]
            agg["masked_terms"].update(stats["masked_terms"])
            agg["unique_software_mentioned"].update(stats["unique_software_mentioned"])
        stats_out = {k: sorted(v) if isinstance(v, set) else v for k, v in agg.items()}
        if soft_ids is None:
            stats_out.pop("masked_software_id_count")
        return lines, stats_out

    def chunks(self, pool: list[ProcedureRecord], rng_key: str, min_bundle: int = t15.MIN_BUNDLE):
        pool = sorted(pool, key=lambda r: r.key)
        if len(pool) < min_bundle:
            return []
        count = -(-len(pool) // t15.MAX_BUNDLE)
        base, rem = divmod(len(pool), count)
        sizes = [base + (1 if i < rem else 0) for i in range(count)]
        rng = random.Random(rng_key)
        rng.shuffle(pool)
        out, start = [], 0
        for size in sizes:
            out.append(pool[start:start + size])
            start += size
        return out

    def t15_bundle(self, *, key: str, subset: str, kind: str, gid: str, chunk, mask, system: str,
                   header: str, soft_ids: list[str] | None, extra_content: dict, source_tag: str) -> Item:
        lines, stats = self.bundle_lines(chunk, mask, soft_ids)
        user = header + "\n" + "\n".join(lines) + f"\n\nReply format: {t15.REPLY_FORMAT}"
        rel_ids = sorted({x for r in chunk for x in r.rel_ids})
        content = {"rel_ids": rel_ids, "advisory": self.record_advisories(chunk),
                   "sentence_sha1": [sha1_norm(clean_text(r.raw)) for r in chunk], **extra_content}
        names = [*content.get("campaign_names", []), *content.get("software_names", [])]
        subj_ids = [*content.get("campaign_ids", []), *content.get("software_ids", [])]
        return self.t15_item(
            key=key, subset=subset, kind=kind, gid=gid, system=system, user=user,
            source_id=f"{self.attack.entities[gid].stix_id}#{source_tag}",
            date=max(r.date for r in chunk), cluster=gid,
            extra={"record_keys": [r.key for r in chunk], **stats}, subject_ids=subj_ids,
            names=names, content=content,
        )

    def build_t15(self) -> list[Item]:
        items: list[Item] = []
        attack = self.attack
        test_recs = [r for r in self.records if self.is_test(r)]
        # Campaign sentence bundles: campaigns attributed to exactly one group.
        camp_pool: dict[str, list[ProcedureRecord]] = defaultdict(list)
        for r in test_recs:
            if r.source_type == "campaign":
                g = attack.campaign_group_ids.get(r.source_id, frozenset())
                if len(g) == 1:
                    camp_pool[next(iter(g))].append(r)
        for gid, pool in sorted(camp_pool.items()):
            for idx, chunk in enumerate(self.chunks(pool, f"{SEED}:t15-campaign:{gid}:test")):
                cids = sorted({r.source_id for r in chunk})
                items.append(self.t15_bundle(
                    key=f"{gid}_camp_b{idx}", subset=SUB_T15_EXISTING, kind="procedure_bundle",
                    gid=gid, chunk=chunk, mask=self.mask(gid), system=t15.SYSTEM_PROMPT,
                    header="Procedure examples attributed to one threat group:", soft_ids=None,
                    extra_content={"campaign_ids": cids, "campaign_names": entity_names(attack, cids)},
                    source_tag=f"test-camp-b{idx}",
                ))
        # Descriptions of campaigns created on or after the cutoff, one attributed group.
        for cid, ent in sorted(attack.entities.items()):
            if ent.type != "campaign" or not ent.description or (ent.created or "") < CUT:
                continue
            g = attack.campaign_group_ids.get(cid, frozenset())
            if len(g) != 1:
                continue
            gid = next(iter(g))
            text, stats = t15.mask_group_text(ent.description, self.mask(gid))
            user = (f"Campaign profile, attributed to one threat group:\n{text}\n\n"
                    f"Reply format: {t15.REPLY_FORMAT}")
            items.append(self.t15_item(
                key=f"{cid}_desc", subset=SUB_T15_EXISTING, kind="campaign_description", gid=gid,
                system=t15.SYSTEM_PROMPT, user=user, source_id=ent.stix_id, date=ent.created,
                cluster=gid, extra={"campaign_id": cid, "campaign_created": ent.created, **stats},
                subject_ids=[cid], names=list(ent.aliases),
                content={"campaign_ids": [cid], "campaign_names": entity_names(attack, [cid]),
                         "advisory": [], "rel_ids": [],
                         "sentence_sha1": [sha1_norm(clean_text(ent.description))]},
            ))
        # Group bundles of 3 or 4 post-cutoff sentences.
        grp_pool: dict[str, list[ProcedureRecord]] = defaultdict(list)
        for r in test_recs:
            if r.source_type == "intrusion-set":
                grp_pool[r.source_id].append(r)
        for gid, pool in sorted(grp_pool.items()):
            if not (T15_MIN_SMALL_BUNDLE <= len(pool) < t15.MIN_BUNDLE):
                continue
            for idx, chunk in enumerate(self.chunks(pool, f"{SEED}:t15-small:{gid}:test",
                                                    min_bundle=T15_MIN_SMALL_BUNDLE)):
                items.append(self.t15_bundle(
                    key=f"{gid}_small_b{idx}", subset=SUB_T15_EXISTING, kind="procedure_bundle",
                    gid=gid, chunk=chunk, mask=self.mask(gid), system=t15.SYSTEM_PROMPT,
                    header="Procedure examples attributed to one threat group:", soft_ids=None,
                    extra_content={}, source_tag=f"test-small-b{idx}",
                ))
        # Software bundles.
        soft_pool: dict[str, list[ProcedureRecord]] = defaultdict(list)
        for r in test_recs:
            if r.source_type in ("malware", "tool") and r.source_id in self.novel:
                u = self.users.get(r.source_id, frozenset())
                if len(u) == 1:
                    soft_pool[next(iter(u))].append(r)
        for gid, pool in sorted(soft_pool.items()):
            for idx, chunk in enumerate(self.chunks(pool, f"{SEED}:t15-software:{gid}:test")):
                bundle_sids = sorted({r.source_id for r in chunk})
                mask, masked_sids = self.software_mask(gid, bundle_sids)
                item = self.t15_bundle(
                    key=f"{gid}_soft_b{idx}", subset=SUB_SOFTWARE, kind="software_bundle", gid=gid,
                    chunk=chunk, mask=mask, system=T15_SOFTWARE_SYSTEM,
                    header="Procedure examples of malware and tools used by one threat group:",
                    soft_ids=masked_sids,
                    extra_content={"software_ids": bundle_sids,
                                   "software_names": entity_names(attack, bundle_sids)},
                    source_tag=f"test-soft-b{idx}",
                )
                item.meta.extra["bundle_software_ids"] = bundle_sids
                item.meta.extra["masked_software_ids"] = masked_sids
                items.append(item)
        for it in items:
            soft = it.meta.extra.get("unique_software_mentioned") or []
            if soft:
                it.meta.extra["known_limit"] = "unique_software_leaks_answer"
        return items

    # ------------------------------------------------------------------ t18 pieces

    def build_t18(self, frozen_t18: list[dict]) -> list[Item]:
        attack = self.attack
        clean = t18.clean_procedure_text
        post_group: dict[str, list] = defaultdict(list)
        for rel in attack.group_technique_rels:
            if rel.created >= CUT and clean(rel.description):
                post_group[rel.group_id].append(rel)
        post_camp: dict[str, list] = defaultdict(list)
        for rel in attack.procedure_rels:
            if rel.source_type == "campaign" and rel.created >= CUT and clean(rel.description):
                post_camp[rel.source_id].append(rel)
        in_frozen: dict[str, set[str]] = {}
        for row in frozen_t18:
            lines = row["prompt"][1]["content"].split("Dossier:\n", 1)[1].split("\n")
            in_frozen[row["meta"]["extra"]["target_group_id"]] = {
                sha1_norm(ln.split(": ", 1)[1]) for ln in lines if ": " in ln}
        items: list[Item] = []
        g3 = sorted(g for g, v in post_group.items() if len(v) >= T18_MIN_TARGETS)
        for gid in g3:
            left = sorted((r for r in post_group[gid]
                           if sha1_norm(clean(r.description)) not in in_frozen.get(gid, set())),
                          key=lambda r: (r.created, r.rel_id))
            parts = [left[i:i + T18_MAX_TARGETS] for i in range(0, len(left), T18_MAX_TARGETS)]
            parts = [p for p in parts if len(p) >= T18_MIN_TARGETS]
            for idx, part in enumerate(parts, start=1):
                items.append(self.t18_item(kind="group", target=gid, targets=part, post_group=post_group,
                                           key=f"{gid}_d{idx}", subset=SUB_T18))
        for gid in sorted(g for g, v in post_group.items() if len(v) == 2):
            items.append(self.t18_item(kind="group", target=gid, targets=post_group[gid],
                                       post_group=post_group, key=f"{gid}_t2", subset=SUB_T18))
        for cid in sorted(c for c, v in post_camp.items() if len(v) >= T18_MIN_TARGETS):
            rels = sorted(post_camp[cid], key=lambda r: (r.created, r.rel_id))
            parts = [rels[i:i + T18_MAX_TARGETS] for i in range(0, len(rels), T18_MAX_TARGETS)]
            parts = [p for p in parts if len(p) >= T18_MIN_TARGETS]
            for idx, part in enumerate(parts, start=1):
                items.append(self.t18_item(kind="campaign", target=cid, targets=part,
                                           post_group=post_group, key=f"{cid}_d{idx}",
                                           subset=SUB_CAMPAIGN))
        return items

    def build_t18_new_evidence(self, existing: list[dict], software_ids: list[str],
                               blocked_rel_ids: set[str]) -> tuple[list[Item], dict]:
        """t18 new-evidence additions (Dec 10 user decision, run5): software dossiers of software no
        group uses (cluster = the software), and one dossier per group of the post-cutoff group
        relationships not yet a target in ``existing`` and not in ``blocked_rel_ids`` (relationships
        of gated-out items). A dossier whose target sentence set equals an existing one is skipped."""
        attack = self.attack
        clean = t18.clean_procedure_text
        post_group: dict[str, list] = defaultdict(list)
        for rel in attack.group_technique_rels:
            if rel.created >= CUT and clean(rel.description):
                post_group[rel.group_id].append(rel)
        used: set[str] = set()
        seen: set[tuple] = set()
        for row in existing:
            st = row["meta"]["extra"]["sentence_techniques"]
            keys = [sha1_norm(ln.split(": ", 1)[1])
                    for ln in row["prompt"][1]["content"].split("Dossier:\n", 1)[1].split("\n")
                    if st.get(ln.split(": ", 1)[0])]
            used.update(keys)
            seen.add(tuple(sorted(keys)))
        stats: dict[str, Any] = {"software_chunks": 0, "software_duplicates": [], "leftover_groups": {},
                                 "leftover_blocked": 0, "leftover_duplicates": []}
        items: list[Item] = []
        post_soft: dict[str, list] = defaultdict(list)
        for rel in attack.procedure_rels:
            if rel.source_type in ("malware", "tool") and rel.created >= CUT and clean(rel.description):
                post_soft[rel.source_id].append(rel)
        for sid in sorted(software_ids):
            if self.users.get(sid):
                raise ValueError(f"{sid}: has owning groups {sorted(self.users[sid])}")
            rels = sorted(post_soft.get(sid, []), key=lambda r: (r.created, r.rel_id))
            parts = [rels[i:i + T18_MAX_TARGETS] for i in range(0, len(rels), T18_MAX_TARGETS)]
            parts = [p for p in parts if len(p) >= T18_MIN_TARGETS]
            for idx, part in enumerate(parts, start=1):
                stats["software_chunks"] += 1
                key = tuple(sorted(sha1_norm(clean(r.description)) for r in part))
                if key in seen:
                    stats["software_duplicates"].append(f"{sid}_ng{idx}")
                    continue
                seen.add(key)
                items.append(self.t18_item(kind="software", target=sid, targets=part, post_group=post_group,
                                           key=f"{sid}_ng{idx}", subset=SUB_T18_SOFTWARE_NOGROUP, cluster=sid))
        for gid in sorted(post_group):
            left = []
            for r in sorted(post_group[gid], key=lambda r: (r.created, r.rel_id)):
                if sha1_norm(clean(r.description)) in used:
                    continue
                if r.rel_id in blocked_rel_ids:
                    stats["leftover_blocked"] += 1
                    continue
                left.append(r)
            if not left:
                continue
            stats["leftover_groups"][gid] = len(left)
            for idx, i in enumerate(range(0, len(left), T18_MAX_TARGETS), start=1):
                part = left[i:i + T18_MAX_TARGETS]
                key = tuple(sorted(sha1_norm(clean(r.description)) for r in part))
                if key in seen:
                    stats["leftover_duplicates"].append(f"{gid}_lo{idx}")
                    continue
                seen.add(key)
                items.append(self.t18_item(kind="group", target=gid, targets=part, post_group=post_group,
                                           key=f"{gid}_lo{idx}", subset=SUB_T18_LEFTOVER))
        return items, stats

    def build_t18_ext(self, existing: list[dict], recut_campaigns: bool = False) -> tuple[list[Item], dict]:
        """t18 additions (Dec 10 user decision): re-cut of the gated new group dossiers to at most 8
        targets, and software dossiers of the novel software. ``existing``: every t18 item so far
        (frozen and new) as dicts; a new dossier whose target sentence set equals an existing one is
        skipped as a duplicate."""
        attack = self.attack
        clean = t18.clean_procedure_text
        post_group: dict[str, list] = defaultdict(list)
        for rel in attack.group_technique_rels:
            if rel.created >= CUT and clean(rel.description):
                post_group[rel.group_id].append(rel)
        grel = {r.rel_id: r for r in attack.group_technique_rels}
        prel = {r.rel_id: r for r in attack.procedure_rels}

        def target_key(row: dict) -> tuple:
            st = row["meta"]["extra"]["sentence_techniques"]
            lines = row["prompt"][1]["content"].split("Dossier:\n", 1)[1].split("\n")
            return tuple(sorted(sha1_norm(ln.split(": ", 1)[1]) for ln in lines
                                if st.get(ln.split(": ", 1)[0])))

        seen = {target_key(r) for r in existing}
        stats: dict[str, Any] = {"recut_chunks": 0, "recut_duplicates": [], "software_chunks": 0,
                                 "software_duplicates": []}
        items: list[Item] = []
        # (1) Re-cut: targets of the gated new group dossiers with at least 3 targets.
        pools: dict[str, set[str]] = defaultdict(set)
        kinds = {"group"} | ({"campaign"} if recut_campaigns else set())
        for row in existing:
            ex = row["meta"]["extra"]
            if ex.get("subset") not in (SUB_T18, SUB_CAMPAIGN) or ex.get("target_kind") not in kinds:
                continue
            if len(ex["target_rel_ids"]) < T18_MIN_TARGETS:
                continue
            tgt = ex.get("target_group_id") or ex.get("target_campaign_id")
            pools[(ex["target_kind"], tgt)].update(ex["target_rel_ids"])
        for (kind, tgt), rids in sorted(pools.items()):
            rels = sorted((grel[r] if kind == "group" else prel[r] for r in rids),
                          key=lambda r: (r.created, r.rel_id))
            parts = [rels[i:i + T18_RECUT_MAX] for i in range(0, len(rels), T18_RECUT_MAX)]
            parts = [p for p in parts if len(p) >= T18_MIN_TARGETS]
            for idx, part in enumerate(parts, start=1):
                stats["recut_chunks"] += 1
                key = tuple(sorted(sha1_norm(clean(r.description)) for r in part))
                if key in seen:
                    stats["recut_duplicates"].append(f"{tgt}_r8d{idx}")
                    continue
                seen.add(key)
                items.append(self.t18_item(kind=kind, target=tgt, targets=part, post_group=post_group,
                                           key=f"{tgt}_r8d{idx}", subset=SUB_T18_RECUT8))
        # (2) Software dossiers of the novel software (one owning group each).
        post_soft: dict[str, list] = defaultdict(list)
        for rel in attack.procedure_rels:
            if rel.source_type in ("malware", "tool") and rel.created >= CUT and clean(rel.description):
                post_soft[rel.source_id].append(rel)
        for sid in sorted(self.novel):
            owners = sorted(self.users.get(sid, frozenset()))
            if len(owners) != 1:
                raise ValueError(f"{sid}: expected one owning group, got {owners}")
            rels = sorted(post_soft.get(sid, []), key=lambda r: (r.created, r.rel_id))
            parts = [rels[i:i + T18_MAX_TARGETS] for i in range(0, len(rels), T18_MAX_TARGETS)]
            parts = [p for p in parts if len(p) >= T18_MIN_TARGETS]
            for idx, part in enumerate(parts, start=1):
                stats["software_chunks"] += 1
                key = tuple(sorted(sha1_norm(clean(r.description)) for r in part))
                if key in seen:
                    stats["software_duplicates"].append(f"{sid}_d{idx}")
                    continue
                seen.add(key)
                items.append(self.t18_item(kind="software", target=sid, targets=part, post_group=post_group,
                                           key=f"{sid}_d{idx}", subset=SUB_T18_SOFTWARE, cluster=owners[0]))
        return items, stats

    def t18_item(self, *, kind: str, target: str, targets: list, post_group: dict, key: str,
                 subset: str, cluster: str | None = None) -> Item:
        attack = self.attack
        clean = t18.clean_procedure_text
        soft_ids: list[str] = []
        owners: list[str] = []
        if kind == "group":
            excluded = set(t15.associated_group_ids(attack, target))
            name = attack.groups[target].name
            target_names = group_names(attack, excluded)
            camp_ids: list[str] = []
        elif kind == "software":
            owners = sorted(self.users.get(target, frozenset()))
            excluded = set()
            for g in owners:
                excluded |= set(t15.associated_group_ids(attack, g))
            name = attack.entities[target].name
            target_names = entity_names(attack, [target])
            camp_ids = []
            soft_ids = [target]
        else:
            attributed = attack.campaign_group_ids.get(target, frozenset())
            excluded = set()
            for g in attributed:
                excluded |= set(t15.associated_group_ids(attack, g))
            name = attack.entities[target].name
            target_names = entity_names(attack, [target])
            camp_ids = [target]
        name_res = [word_re(n) for n in target_names if len(n) >= 3]
        target_texts = {clean(r.description) for r in targets}
        pool = []
        for g in sorted(post_group):
            if g in excluded:
                continue
            for r in sorted(post_group[g], key=lambda r: (r.created, r.rel_id)):
                text = clean(r.description)
                if text in target_texts or any(p.search(text) for p in name_res):
                    continue
                pool.append(r)
        rng = random.Random(f"{SEED}:t18-{kind}:{key}")
        need = max(0, T18_DOSSIER_SIZE - len(targets))
        distractors = rng.sample(pool, min(need, len(pool)))
        tagged = [*((True, r) for r in targets), *((False, r) for r in distractors)]
        rng.shuffle(tagged)
        lines, sentence_techniques, distractor_sids = [], {}, []
        tech_to_sids: dict[str, list[str]] = defaultdict(list)
        target_rel_ids, distractor_rel_ids = [], []
        for idx, (is_target, rel) in enumerate(tagged, start=1):
            sid = f"s{idx}"
            lines.append(f"{sid}: {clean(rel.description)}")
            if is_target:
                sentence_techniques[sid] = [rel.technique_id]
                tech_to_sids[rel.technique_id].append(sid)
                target_rel_ids.append(rel.rel_id)
            else:
                sentence_techniques[sid] = []
                distractor_sids.append(sid)
                distractor_rel_ids.append(rel.rel_id)
        claims = [{"technique": t, "evidence": tech_to_sids[t]} for t in sorted(tech_to_sids)]
        label = {"group": "Target group", "campaign": "Target campaign", "software": "Target software"}[kind]
        system = {"group": t18.SYSTEM_PROMPT, "campaign": T18_CAMPAIGN_SYSTEM,
                  "software": T18_SOFTWARE_SYSTEM}[kind]
        user = f"{label}: {name}\n{T18_REPLY}\n\nDossier:\n" + "\n".join(lines)
        rel_aa = sorted({a for r in targets for a in self.aa.get(r.rel_id, ())})
        stix_id = attack.entities[target].stix_id if target in attack.entities else target
        extra = self.ctx.meta_extra(
            target_kind=kind,
            sentence_techniques=sentence_techniques,
            distractor_sentence_ids=distractor_sids,
            target_rel_ids=sorted(target_rel_ids),
            distractor_rel_ids=sorted(distractor_rel_ids),
        )
        if kind == "group":
            extra.update(target_group_id=target, target_group_name=name)
        elif kind == "software":
            extra.update(target_software_id=target, target_software_name=name, owner_group_ids=owners)
        else:
            extra.update(target_campaign_id=target, target_campaign_name=name,
                         attributed_group_ids=sorted(attack.campaign_group_ids.get(target, ())))
        ans_ids = sorted(excluded) if kind == "group" else []
        extra.update(self.provisional_extra(
            subset=subset, cluster=cluster or target,
            subject={"cve": [], "ghsa": [], "advisory": rel_aa,
                     "attack_id": sorted({target, *ans_ids}), "capec": [],
                     "names": sorted(set(target_names)), "strings": []},
            content_keys={
                "answer_group_ids": ans_ids,
                "answer_names": target_names if kind == "group" else [],
                "campaign_ids": camp_ids,
                "campaign_names": target_names if kind == "campaign" else [],
                "software_ids": soft_ids,
                "software_names": target_names if kind == "software" else [],
                "rel_ids": sorted(target_rel_ids), "advisory": rel_aa,
                "sentence_sha1": [sha1_norm(clean(r.description)) for r in targets],
                "distractor_sentence_sha1": [sha1_norm(clean(r.description)) for r in distractors],
            },
        ))
        return Item(
            id=f"{ID_PREFIX}t18_test_{key}_seed{SEED}",
            task="t18",
            split="test",
            prompt=[ChatMessage(role="system", content=system), ChatMessage(role="user", content=user)],
            answer=canonical_answer_json({"claims": claims}),
            meta=ItemMeta(source=ATTACK_SOURCE, source_id=f"{stix_id}#{key}",
                          date=max(r.created for r in targets), license=ATTACK_LICENSE,
                          generator_version=BUILD_VERSION, train_ok=False, extra=extra),
        )


# ----------------------------------------------------------------------------- checks


def mask_violations(text: str, names: list[str], protected: list[str]) -> tuple[list[str], list[str]]:
    """Names found in ``text`` outside a protected longer name; and allowed hits."""
    prot_spans = [(m.start(), m.end()) for p in protected for m in word_re(p).finditer(text)]
    bad, allowed = set(), set()
    for name in names:
        if len(name.strip()) < 2:
            continue
        for m in word_re(name).finditer(text):
            if any(s <= m.start() and m.end() <= e for s, e in prot_spans):
                allowed.add(name)
            else:
                bad.add(name)
    return sorted(bad), sorted(allowed)


def check_item(item: Item, attack: AttackCatalog, catalogs, users, frozen_ids: set[str],
               post_soft: list[str], words: set[str]) -> dict[str, Any]:
    from cybercti.scoring.scorers import score

    res: dict[str, Any] = {"item_id": item.id, "task": item.task, "subset": item.meta.extra.get("subset")}
    fails: list[str] = []
    ex = item.meta.extra
    try:
        Item.model_validate(json.loads(item.model_dump_json()))
    except Exception as exc:  # noqa: BLE001
        fails.append(f"schema: {exc}")
    if not item.id.startswith(ID_PREFIX) or item.id in frozen_ids or item.split != "test":
        fails.append("id_or_split")
    for field in ("benchmark_version", "label_source", "subset", "subject", "cluster", "drafting_models",
                  "prompt_version", "agreement", "human_review"):
        if field not in ex:
            fails.append(f"missing_extra:{field}")
    gold = score(item, item.answer, catalogs=catalogs, reasoning_separated=True)
    res["score_gold"] = gold.score
    user = item.prompt[1].content
    if item.task == "t15":
        masked_gids = set(ex["masked_group_ids"])
        wrong = None
        for gid in sorted(attack.groups):
            if gid in masked_gids:
                continue
            name = attack.groups[gid].name
            if not attack.same_group(name, json.loads(item.answer)["groups"],
                                     extra_aliases=ex.get("gold_aliases", [])):
                wrong = name
                break
        bad_reply = json.dumps({"groups": [wrong]})
        res["wrong_reply"] = bad_reply
        res["score_wrong"] = score(item, bad_reply, catalogs=catalogs, reasoning_separated=True).score
        names = group_names(attack, masked_gids) + sorted(masked_gids)
        names += entity_names(attack, ex["masked_campaign_ids"]) + list(ex["masked_campaign_ids"])
        # A longer software name that other groups use may hold a masked name
        # ("Cobalt Strike"); a software name equal to a masked name is not protected.
        masked_lower = {n.lower() for n in names}
        protected = sorted({
            a for sid, g in users.items() if g - masked_gids
            for a in entity_names(attack, [sid])
            if a.lower() not in masked_lower
            and any(word_re(n).search(a) for n in group_names(attack, masked_gids))
        })
        bad, allowed = mask_violations(user, names, protected)
        if ex.get("subset") == SUB_SOFTWARE:
            soft_ids = sorted(set(post_soft) | set(solo_software(users, frozenset(masked_gids))))
            sbad, _ = mask_violations(user, entity_names(attack, soft_ids) + soft_ids, [])
            res["software_leaks"] = sbad
            if sbad:
                fails.append("software_name_leak")
        res["actor_leaks"] = bad
        res["actor_allowed_inside_protected"] = allowed
        res["weak_names_hit"] = [n for n in bad if len(n) < 4 or n.lower() in words]
        if bad:
            fails.append("actor_name_leak")
        if res["score_gold"] != 1.0 or res["score_wrong"] != 0.0:
            fails.append("scorer")
    else:
        st = ex["sentence_techniques"]
        dsids = ex["distractor_sentence_ids"]
        claims = json.loads(item.answer)["claims"]
        tech = claims[0]["technique"] if claims else "T1059"
        bad_reply = json.dumps({"claims": [{"technique": tech, "evidence": [dsids[0]]}]})
        res["wrong_reply"] = bad_reply
        res["score_wrong"] = score(item, bad_reply, catalogs=catalogs, reasoning_separated=True).score
        # Structure: targets from the target, distractors from elsewhere, claims = targets.
        target_rel_ids = set(ex["target_rel_ids"])
        rel_by_id = {r.rel_id: r for r in attack.procedure_rels}
        grel_by_id = {r.rel_id: r for r in attack.group_technique_rels}
        if ex["target_kind"] == "group":
            tgt = ex["target_group_id"]
            excluded = set(t15.associated_group_ids(attack, tgt))
            ok_t = all(grel_by_id[r].group_id == tgt for r in target_rel_ids if r in grel_by_id)
            ok_t = ok_t and all(r in grel_by_id for r in target_rel_ids)
        elif ex["target_kind"] == "software":
            tgt = ex["target_software_id"]
            excluded = set()
            for g in ex.get("owner_group_ids", []):
                excluded |= set(t15.associated_group_ids(attack, g))
            ok_t = all(r in rel_by_id and rel_by_id[r].source_id == tgt for r in target_rel_ids)
            owners = ex.get("owner_group_ids", [])
            if ex.get("subset") == SUB_T18_SOFTWARE_NOGROUP:
                ok_t = ok_t and not owners and ex["cluster"] == tgt
            else:
                ok_t = ok_t and len(owners) == 1 and ex["cluster"] == owners[0]
        else:
            tgt = ex["target_campaign_id"]
            excluded = set()
            for g in ex.get("attributed_group_ids", []):
                excluded |= set(t15.associated_group_ids(attack, g))
            ok_t = all(r in rel_by_id and rel_by_id[r].source_id == tgt for r in target_rel_ids)
        ok_d = all(r in grel_by_id and grel_by_id[r].group_id not in excluded
                   for r in ex["distractor_rel_ids"])
        exp = defaultdict(list)
        for sid, techs in st.items():
            for t in techs:
                exp[t].append(sid)
        ok_c = sorted((c["technique"], sorted(c["evidence"])) for c in claims) == \
            sorted((t, sorted(s)) for t, s in exp.items())
        ok_n = len(st) == len(user.split("Dossier:\n", 1)[1].split("\n"))
        res["structure"] = {"targets_of_target": ok_t, "distractors_elsewhere": ok_d,
                            "claims_equal_targets": ok_c, "line_count": ok_n,
                            "n_targets": len(target_rel_ids), "n_distractors": len(dsids)}
        if not (ok_t and ok_d and ok_c and ok_n):
            fails.append("t18_structure")
        if res["score_gold"] != 1.0 or res["score_wrong"] != 0.0:
            fails.append("scorer")
    res["fails"] = fails
    res["ok"] = not fails
    return res


# ----------------------------------------------------------------------------- commands


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows) -> int:
    n = 0
    with open(path, "x", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def novel_software_ids(path: str) -> set[str]:
    return {r["id"] for r in read_jsonl(path) if r["post"] and not r["hit_names"]}


def pilot_ids(items: list[Item]) -> list[str]:
    rng = random.Random(PILOT_SEED)
    out: list[str] = []
    for subset in SUBSETS:
        ids = sorted(i.id for i in items if i.meta.extra["subset"] == subset)
        out.extend(sorted(rng.sample(ids, min(PILOT_QUOTA[subset], len(ids)))))
    return out


def candidate_row(item: Item) -> dict:
    """Keys-only row in the Phase 1 candidate format (for the subject-only gate)."""
    ex = item.meta.extra
    return {"track": "B", "task": item.task, "source": f"attack_20.1_{ex['subset']}",
            "candidate_id": item.id, "date": item.meta.date, "date_basis": "attack_created",
            "subject": ex["subject"], "content_keys": ex["content_keys"],
            "label_source": "source_original", "in_frozen_split": "none", "subset": ex["subset"],
            "cluster": ex["cluster"]}


def cmd_build(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    ctx = load_ctx(args.raw_dir)
    exclude = {s.strip().upper() for s in (args.exclude_software or "").split(",") if s.strip()}
    builder = Builder(ctx, novel_software_ids(args.novel_software) - exclude, advisories_by_rel(args.raw_dir))
    frozen18 = read_jsonl(Path(FROZEN_DIR) / "t18_test.jsonl")
    items = builder.build_t15() + builder.build_t18(frozen18)
    ids = [i.id for i in items]
    assert len(ids) == len(set(ids)), "duplicate item IDs"
    write_jsonl(out / "items_all.jsonl", (json.loads(i.model_dump_json()) for i in items))
    write_jsonl(out / "candidates_keys.jsonl", (candidate_row(i) for i in items))
    pilot = pilot_ids(items)
    (out / "pilot_ids.json").write_text(json.dumps(pilot, indent=1) + "\n", encoding="utf-8")
    by_subset = Counter(i.meta.extra["subset"] for i in items)
    clusters: dict[str, Counter] = defaultdict(Counter)
    kinds: Counter = Counter()
    for i in items:
        clusters[i.meta.extra["subset"]][i.meta.extra["cluster"]] += 1
        kinds[(i.meta.extra["subset"], i.meta.extra.get("kind") or i.meta.extra.get("target_kind"))] += 1
    summary = {
        "git_commit": git_commit(), "build_version": BUILD_VERSION, "seed": SEED, "cutoff": CUT,
        "raw_dir": args.raw_dir, "novel_software_file": args.novel_software,
        "excluded_software": sorted(exclude),
        "novel_software": len(builder.novel), "post_cutoff_software": len(builder.post_soft),
        "items": len(items), "by_subset": dict(by_subset),
        "by_subset_kind": {f"{a}/{b}": n for (a, b), n in sorted(kinds.items())},
        "clusters": {s: dict(sorted(c.items())) for s, c in clusters.items()},
        "pilot": {"seed": PILOT_SEED, "quota": PILOT_QUOTA, "n": len(pilot)},
        "known_limit_unique_software": sorted(i.id for i in items if i.meta.extra.get("known_limit")),
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def cmd_build_t18_new_evidence(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    ctx = load_ctx(args.raw_dir)
    builder = Builder(ctx, set(), advisories_by_rel(args.raw_dir))
    existing = read_jsonl(Path(FROZEN_DIR) / "t18_test.jsonl") + [r for f in args.existing for r in read_jsonl(f)]
    out_ids = {r["item_id"] for f in args.gated_out for r in read_jsonl(f) if r.get("task") == "t18"}
    blocked = {rid for f in args.built_items for r in read_jsonl(f) if r["id"] in out_ids
               for rid in r["meta"]["extra"].get("target_rel_ids", [])}
    assert len(out_ids) == len({r["id"] for f in args.built_items for r in read_jsonl(f) if r["id"] in out_ids})
    soft = [s.strip().upper() for s in args.software.split(",") if s.strip()]
    items, stats = builder.build_t18_new_evidence(existing, soft, blocked)
    ids = [i.id for i in items]
    assert len(ids) == len(set(ids)) and not (set(ids) & {r["id"] for r in existing}), "duplicate item IDs"
    write_jsonl(out / "items_all.jsonl", (json.loads(i.model_dump_json()) for i in items))
    write_jsonl(out / "candidates_keys.jsonl", (candidate_row(i) for i in items))
    clusters: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        clusters[i.meta.extra["subset"]][i.meta.extra["cluster"]] += 1
    summary = {"git_commit": git_commit(), "build_version": BUILD_VERSION, "seed": SEED,
               "existing_files": args.existing, "gated_out_files": args.gated_out, "software": soft,
               "blocked_rel_ids": len(blocked), "items": len(items),
               "by_subset": dict(Counter(i.meta.extra["subset"] for i in items)),
               "targets": {i.id: len(i.meta.extra["target_rel_ids"]) for i in items},
               "clusters": {s: dict(sorted(c.items())) for s, c in clusters.items()}, **stats}
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def cmd_build_t18_ext(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    ctx = load_ctx(args.raw_dir)
    exclude = {s.strip().upper() for s in (args.exclude_software or "").split(",") if s.strip()}
    builder = Builder(ctx, novel_software_ids(args.novel_software) - exclude, advisories_by_rel(args.raw_dir))
    existing = read_jsonl(Path(FROZEN_DIR) / "t18_test.jsonl") + [r for f in args.existing for r in read_jsonl(f)]
    items, stats = builder.build_t18_ext(existing, recut_campaigns=args.recut_campaigns)
    ids = [i.id for i in items]
    old_ids = {r["id"] for r in existing}
    assert len(ids) == len(set(ids)) and not (set(ids) & old_ids), "duplicate item IDs"
    write_jsonl(out / "items_all.jsonl", (json.loads(i.model_dump_json()) for i in items))
    write_jsonl(out / "candidates_keys.jsonl", (candidate_row(i) for i in items))
    clusters: dict[str, Counter] = defaultdict(Counter)
    for i in items:
        clusters[i.meta.extra["subset"]][i.meta.extra["cluster"]] += 1
    summary = {"git_commit": git_commit(), "build_version": BUILD_VERSION, "seed": SEED,
               "existing_files": args.existing, "recut_campaigns": args.recut_campaigns,
               "novel_software": len(builder.novel), "excluded_software": sorted(exclude),
               "items": len(items), "by_subset": dict(Counter(i.meta.extra["subset"] for i in items)),
               "clusters": {s: dict(sorted(c.items())) for s, c in clusters.items()}, **stats}
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def cmd_check(args: argparse.Namespace) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    ctx = load_ctx(args.raw_dir)
    attack = require_attack(ctx)
    users = t15.software_users(attack)
    frozen_ids = {r["id"] for t in ("t15", "t18") for r in read_jsonl(Path(FROZEN_DIR) / f"{t}_test.jsonl")}
    words = {w.strip().lower() for w in open(args.words, encoding="utf-8") if w.strip()}
    items = [Item.model_validate(r) for r in read_jsonl(args.items)]
    if args.ids:
        keep = set(json.loads(Path(args.ids).read_text()))
        items = [i for i in items if i.id in keep]
    rows = [check_item(i, attack, ctx.catalogs, users, frozen_ids, post_cutoff_software(attack), words)
            for i in items]
    write_jsonl(out / "check_items.jsonl", rows)
    summary = {
        "git_commit": git_commit(), "items_file": args.items, "ids_file": args.ids, "n": len(rows),
        "ok": sum(r["ok"] for r in rows),
        "fails_by_reason": dict(Counter(f.split(":")[0] for r in rows for f in r["fails"])),
        "by_subset": {s: {"n": sum(1 for r in rows if r["subset"] == s),
                          "ok": sum(1 for r in rows if r["subset"] == s and r["ok"])} for s in SUBSETS},
        "scorer": {"gold_1.0": sum(1 for r in rows if r["score_gold"] == 1.0),
                   "wrong_0.0": sum(1 for r in rows if r["score_wrong"] == 0.0)},
        "actor_allowed_inside_protected": sorted({n for r in rows for n in r.get("actor_allowed_inside_protected", [])}),
    }
    (out / "check_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


def cmd_known_limits(args: argparse.Namespace) -> None:
    rows = []
    content_fail = {"t15_test_G1015_b1", "t15_test_G1015_b2", "t18_test_G0082_seed42", "t18_test_G1015_seed42"}
    reasons = {
        "t15_test_G1015_b1": "post-cutoff relationship cites AA23-320A, whose original version is in training",
        "t15_test_G1015_b2": "post-cutoff relationship cites AA23-320A, whose original version is in training",
        "t18_test_G1015_seed42": "post-cutoff relationship cites AA23-320A, whose original version is in training",
        "t18_test_G0082_seed42": "post-cutoff relationship cites AA20-239A, which is in training",
    }
    for task in ("t15", "t18"):
        for r in read_jsonl(Path(FROZEN_DIR) / f"{task}_test.jsonl"):
            if r["id"] in content_fail:
                rows.append({"item_id": r["id"], "task": task, "known_limit": "content_seen_in_training",
                             "detail": reasons[r["id"]], "source": "Phase 1 content scan, track_B/run3/scan"})
            soft = r["meta"]["extra"].get("unique_software_mentioned") or []
            if task == "t15" and soft:
                rows.append({"item_id": r["id"], "task": task, "known_limit": "unique_software_leaks_answer",
                             "detail": "names software only the answer group uses: " + ", ".join(soft),
                             "kind": r["meta"]["extra"]["kind"]})
    found = {r["item_id"] for r in rows if r["known_limit"] == "content_seen_in_training"}
    assert found == content_fail, found
    n_soft = Counter(r.get("kind") for r in rows if r["known_limit"] == "unique_software_leaks_answer")
    assert n_soft == Counter({"description": 17, "procedure_bundle": 11}), n_soft
    n = write_jsonl(Path(args.out), rows)
    print(json.dumps({"rows": n, "content_seen_in_training": len(found), "unique_software": dict(n_soft),
                      "items_with_both": sorted({r["item_id"] for r in rows if r["item_id"] in found
                                                 and r["known_limit"] == "unique_software_leaks_answer"})}))


# ----------------------------------------------------------------------------- finalize and export

LEAK_COLUMNS = {"t15": ["actor_name_leak", "software_name_leak", "other_leak"],
                "t18": ["target_sentence_issue", "distractor_issue", "other_leak"]}
ANCHOR_COLUMNS = {"t15": ["blind_group", "actor_name_leak", "software_name_leak", "other_leak", "masking_decision"],
                  "t18": ["blind_target_sentence_ids", "target_sentence_issue", "distractor_issue", "other_leak",
                          "dossier_decision"]}


def gate_records(gate_dirs: list[str]) -> dict[str, dict]:
    """item_id -> gate row of the last given gate run that holds it."""
    out: dict[str, dict] = {}
    for d in gate_dirs:
        for r in read_jsonl(Path(d) / "gate_result.jsonl"):
            out[r["item_id"]] = {**r, "_dir": d}
    return out


def cmd_finalize(args: argparse.Namespace) -> None:
    """Keep items that pass the full gate, add the gate record, write through the kit writer."""
    from cybercti.benchlabel.items import write_provisional

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    gate = gate_records([args.gate_full])
    summary = json.loads((Path(args.gate_full) / "summary.json").read_text(encoding="utf-8"))
    frozen_ids = {r["id"] for t in ("t15", "t18") for r in read_jsonl(Path(FROZEN_DIR) / f"{t}_test.jsonl")}
    kept: dict[str, list[dict]] = defaultdict(list)
    dropped = []
    for row in read_jsonl(args.items):
        g = gate.get(row["id"])
        if g is None:
            raise SystemExit(f"{row['id']}: no full gate row")
        if not g["pass"]:
            counted = [r for r in g.get("reasons", []) if r.get("counted")]
            dropped.append({"item_id": row["id"], "task": row["task"], "subset": row["meta"]["extra"]["subset"],
                            "checks": sorted({r.get("check") for r in counted}),
                            "keys": sorted({str(r.get("key")) for r in counted})[:20],
                            "sets": sorted({r.get("set") for r in counted})})
            continue
        if not ((summary.get("git") or {}).get("commit") or summary.get("git_commit")):
            raise SystemExit("gate summary has no commit")
        row["meta"]["extra"]["gate"] = {
            "subject": "pass", "text": "pass", "gate_version": g.get("gate_version"),
            "rule": g.get("rule"), "gate_commit": (summary.get("git") or {}).get("commit") or summary.get("git_commit"),
            "gate_run": str(Path(args.gate_full).name)}
        minor = g.get("text_overlap_minor") or []
        if minor:
            # Gate README: 13-gram matches under the 0.2 floor pass and are copied into meta.extra.
            row["meta"]["extra"]["text_overlap_minor"] = [
                {"set": m.get("set"), "file": m.get("file"), "kind": m.get("kind"),
                 "containment": m.get("containment"), "shared_13gram_hashes": m.get("shared_13gram_hashes")}
                for m in minor]
        kept[row["task"]].append(row)
    counts = {}
    for task, rows in sorted(kept.items()):
        counts[task] = write_provisional(rows, out / f"{task}_new.jsonl", frozen_ids)
    write_jsonl(out / "gated_out.jsonl", dropped)
    res = {"git_commit": git_commit(), "items": args.items, "gate_full": args.gate_full,
           "written": counts, "gated_out": len(dropped),
           "gated_out_by_subset": dict(Counter(d["subset"] for d in dropped)),
           "gated_out_by_check": dict(Counter(c for d in dropped for c in d["checks"])),
           "text_overlap_minor": sorted(r["id"] for rows in kept.values() for r in rows
                                        if r["meta"]["extra"].get("text_overlap_minor"))}
    (out / "finalize_summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


def review_row(item: dict, anchor: bool) -> dict:
    ex = item["meta"]["extra"]
    task = item["task"]
    user = item["prompt"][1]["content"]
    if task == "t15":
        excerpt = user.split("\n\nReply format:", 1)[0]
        question = item["prompt"][0]["content"]
        gold = json.loads(item["answer"])["groups"][0]
        majority = gold
    else:
        head, dossier = user.split("\n\nDossier:\n", 1)
        excerpt = dossier
        question = item["prompt"][0]["content"] + "\n" + head.split("\n", 1)[0]
        claims = json.loads(item["answer"])["claims"]
        targets = sorted({s for c in claims for s in c["evidence"]}, key=lambda s: int(s[1:]))
        # Review sheet: the full gold claims; anchor: the target sentence IDs (the blind task).
        majority = json.dumps(targets) if anchor else item["answer"]
    row = {"item_id": item["id"], "task": task, "subset": ex["subset"], "source_excerpt": excerpt,
           "question": question, "votes": [], "majority_label": majority, "agreement": "source_original",
           "label_source": "source_original", "anchor": anchor, "cluster": ex.get("cluster")}
    if anchor:
        row["anchor_columns"] = ANCHOR_COLUMNS[task]
    else:
        row["extra_columns"] = LEAK_COLUMNS[task]
    return row


def cmd_export(args: argparse.Namespace) -> None:
    """Anchor draw (once per task, over all gated items) and the review sheets of one build."""
    from cybercti.benchlabel.review import anchor_ids, draw_anchors
    from cybercti.benchlabel.sheets import export_review

    track_dir = Path(args.track_dir)
    items = [r for f in args.items for r in read_jsonl(f)]
    gated = [{"item_id": r["id"], "task": r["task"], "subset": r["meta"]["extra"]["subset"]} for r in items]
    drawn = draw_anchors(gated, track_dir)
    anchors = anchor_ids(track_dir)
    if args.ids:
        keep = set(json.loads(Path(args.ids).read_text(encoding="utf-8")))
        items = [r for r in items if r["id"] in keep]
    out = track_dir / "review" / args.build
    out.mkdir(parents=True, exist_ok=True)
    rows = [review_row(r, r["id"] in anchors) for r in sorted(items, key=lambda r: r["id"])]
    write_jsonl(out / "review_rows.jsonl", rows)
    res = {"git_commit": git_commit(), "build": args.build, "items": len(rows),
           "anchors_added_now": drawn.get("added"),
           "anchors_per_task": {t: v["n"] for t, v in drawn["tasks"].items()}, "exports": {}}
    for task in ("t15", "t18"):
        trows = [r for r in rows if r["task"] == task]
        if trows:
            res["exports"][task] = export_review(trows, track_dir, build=args.build, track=f"B_{task}")
    (out / "export_summary.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


def extend_anchors(track_dir: Path, task: str, items: list[dict], n_task: int = 30,
                   seed: int = 20261210, all_new: int | None = None) -> dict:
    """Add anchor entries for new subsets of a task that already has a draw, without redrawing it.

    One entry per new subset, keyed ``<task>:<subset>``: size round(n_task x subset size /
    ``all_new``), drawn with ``random.Random(f"{seed}:{task}:{subset}")`` over the sorted item IDs.
    The kit's ``anchor_ids`` reads every entry. The previous file is kept as ``.prev``."""
    import datetime

    path = track_dir / "anchors.json"
    current = json.loads(path.read_text(encoding="utf-8"))
    by_subset: dict[str, list[str]] = defaultdict(list)
    for r in items:
        if r["task"] == task:
            by_subset[r["meta"]["extra"]["subset"]].append(r["id"])
    total = all_new or sum(len(v) for v in by_subset.values())
    added = []
    for subset, ids in sorted(by_subset.items()):
        key = f"{task}:{subset}"
        if key in current["tasks"]:
            continue
        n = min(len(ids), round(n_task * len(ids) / total))
        rng = random.Random(f"{seed}:{task}:{subset}")
        chosen = sorted(rng.sample(sorted(ids), n))
        current["tasks"][key] = {"seed": seed, "rule": f"round({n_task} x {len(ids)} / {total})",
                                 "n_candidates": len(ids), "n": n, "per_subset": {subset: n},
                                 "drawn_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                                 "item_ids": chosen}
        added.append(key)
    if added:
        prev = path.with_name(f"anchors.json.{datetime.datetime.now().strftime('%Y%m%dT%H%M%S')}.prev")
        prev.write_bytes(path.read_bytes())
        tmp = path.with_name("anchors.json.tmp")
        tmp.write_text(json.dumps(current, indent=1), encoding="utf-8")
        tmp.replace(path)
    return {"added": added, "sizes": {k: current["tasks"][k]["n"] for k in added}}


def cmd_extend_anchors(args: argparse.Namespace) -> None:
    items = [r for f in args.items for r in read_jsonl(f)]
    res = extend_anchors(Path(args.track_dir), args.task, items, all_new=args.all_new)
    print(json.dumps(res))


def track_b_decisions(decisions: list[dict], review_rows: list[dict], attack: AttackCatalog) -> list[dict]:
    """Turn the kit importer's decisions into Track B decisions for the assembler.

    Labels come from ATT&CK, so a blind anchor label never replaces the gold: an anchor row
    becomes accept, or reject when its masking or dossier decision says reject. Whether the blind
    label equals the gold (ATT&CK aliases count as equal for t15) is kept as ``anchor_match``, the
    leak signal. Review-sheet rows pass through unchanged.
    """
    rec = {r["item_id"]: r for r in review_rows}
    out = []
    for d in decisions:
        if not d.get("anchor"):
            out.append(d)
            continue
        r = rec[d["item_id"]]
        blind = d.get("blind") or {}
        first = ANCHOR_COLUMNS[r["task"]][0]
        label = (blind.get(first) or "").strip()
        if r["task"] == "t15":
            match = bool(label) and attack.same_group(label, [r["majority_label"]])
        else:
            got = {s.strip().lower() for s in re.split(r"[,\s\[\]\"]+", label) if s.strip()}
            match = got == {s.lower() for s in json.loads(r["majority_label"])}
        verdict = (blind.get(ANCHOR_COLUMNS[r["task"]][-1]) or "").strip().lower()
        out.append({**d, "decision": "reject" if verdict == "reject" else "accept", "corrected_label": None,
                    "anchor_match": match, "kit_anchor_decision": d.get("decision")})
    return out


def cmd_decisions(args: argparse.Namespace) -> None:
    ctx = load_ctx(args.raw_dir)
    rows = [r for f in args.review_rows for r in read_jsonl(f)]
    res = track_b_decisions(read_jsonl(args.decisions), rows, require_attack(ctx))
    n = write_jsonl(Path(args.out), res)
    print(json.dumps({"decisions": n, "anchors": sum(1 for d in res if d.get("anchor")),
                      "anchor_match": sum(1 for d in res if d.get("anchor_match"))}))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--raw-dir", default=RAW_DIR)
    b.add_argument("--novel-software", required=True,
                   help="Phase 1 software_name_hits.jsonl (post and no hit_names = novel)")
    b.add_argument("--exclude-software", default="",
                   help="comma-separated software IDs to leave out (names found in training by the gate)")
    c = sub.add_parser("check")
    c.add_argument("--items", required=True)
    c.add_argument("--ids", default=None, help="JSON list of item IDs to check (default all)")
    c.add_argument("--out", required=True)
    c.add_argument("--raw-dir", default=RAW_DIR)
    c.add_argument("--words", required=True, help="word list for weak-name flags")
    k = sub.add_parser("known-limits")
    k.add_argument("--out", required=True)
    n = sub.add_parser("build-t18-new-evidence")
    n.add_argument("--out", required=True)
    n.add_argument("--raw-dir", default=RAW_DIR)
    n.add_argument("--software", required=True, help="comma list of software IDs with no owning group")
    n.add_argument("--existing", nargs="+", required=True, help="t18 item files built so far (frozen is added)")
    n.add_argument("--gated-out", nargs="+", default=[], help="gated_out.jsonl files whose targets stay out")
    n.add_argument("--built-items", nargs="+", default=[], help="items_all.jsonl files that hold the gated-out items")
    x = sub.add_parser("build-t18-ext")
    x.add_argument("--out", required=True)
    x.add_argument("--raw-dir", default=RAW_DIR)
    x.add_argument("--novel-software", required=True)
    x.add_argument("--exclude-software", default="")
    x.add_argument("--existing", nargs="+", required=True, help="t18 item files built so far (frozen is added)")
    x.add_argument("--recut-campaigns", action="store_true")
    a = sub.add_parser("extend-anchors")
    a.add_argument("--items", nargs="+", required=True, help="gated items of the new subsets")
    a.add_argument("--track-dir", required=True)
    a.add_argument("--task", required=True)
    a.add_argument("--all-new", type=int, required=True, help="all new items of the task, earlier ones included")
    f = sub.add_parser("finalize")
    f.add_argument("--items", required=True)
    f.add_argument("--gate-full", required=True, help="full gate output folder (gate_result.jsonl)")
    f.add_argument("--out", required=True)
    e = sub.add_parser("export")
    e.add_argument("--items", required=True, nargs="+", help="provisional item files (all gated items)")
    e.add_argument("--track-dir", required=True)
    e.add_argument("--build", required=True, help="review/<build> folder, for example pilot or scale")
    e.add_argument("--ids", default=None, help="JSON list of item IDs for this build (default all)")
    d = sub.add_parser("decisions")
    d.add_argument("--decisions", required=True, help="decisions.jsonl from the kit importer")
    d.add_argument("--review-rows", required=True, nargs="+")
    d.add_argument("--out", required=True)
    d.add_argument("--raw-dir", default=RAW_DIR)
    args = ap.parse_args(argv)
    {"build": cmd_build, "check": cmd_check, "known-limits": cmd_known_limits, "finalize": cmd_finalize,
     "export": cmd_export, "decisions": cmd_decisions, "build-t18-ext": cmd_build_t18_ext,
     "build-t18-new-evidence": cmd_build_t18_new_evidence,
     "extend-anchors": cmd_extend_anchors}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
