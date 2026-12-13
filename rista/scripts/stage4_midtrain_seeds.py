"""Stage 4 mid-training (branch B), step 1: seed records and the exclusion rule.

Builds the train-split source records that Gemma will rewrite, from the frozen
Stage 3 data (cutoff 2025-07-01, split seed 42). A record that a Stage 3 task uses
goes in only if every task that uses it holds it in its frozen clean train file:
any key seen in a dev file, a test file, or removed from train by dedup is denied.
Catalog objects that no task keys (techniques, tactics, mitigations, software, CWE)
need a catalog date before the cutoff (``--catalog-date-field``). ATT&CK tactics and
technique-to-tactic links come from the last pre-cutoff release (``--pre-bundle``, 17.1),
and no tactic ID outside it is allowed in a rewrite. See the module
constants and ``report.json`` for every rule and count.

Run on a compute node (never the login node)::

    CYBERCTI_RAW_DIR=$PROJECT_DIR/workspace/CyberCTI/data/raw \\
    python scripts/stage4_midtrain_seeds.py --out-dir <dir> [--seed 42]

Writes ``seeds.jsonl`` (one record per line), ``report.json`` and ``run_info.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_midtrain_lib import (
    CVE_RE,
    NgramIndex,
    against_paths,
    catalog_label_ngrams,
    expand_allowed,
    extract_ids,
    git_state,
    now_utc,
    sha256_path,
    write_json,
)

from cybercti.catalogs.capec import _block_text, _local_tag
from cybercti.data.config import GenContext, load_data_config
from cybercti.tasks._attack_items import (
    capec_records,
    clean_capec_example,
    clean_text,
    procedure_blocklist,
    procedure_records_for,
    require_attack,
)

REPO = Path(__file__).resolve().parents[1]
TASKS = [
    "t01", "t02", "t03", "t04", "t05", "t06", "t07", "t08", "t09",
    "t12", "t13", "t14", "t15", "t16", "t17", "t18", "t19",
]
CVE_TASKS = {"t01", "t02", "t03", "t04", "t05", "t06"}
CTID_TASK_BY_TYPE = {
    "exploitation_technique": "t01",
    "primary_impact": "t02",
    "secondary_impact": "t03",
}
CTID_LABEL = {
    "exploitation_technique": "exploitation technique",
    "primary_impact": "primary impact",
    "secondary_impact": "secondary impact",
}
MAX_SEED_CHARS = 12_000
PROC_CHUNK = 12
ATOMIC_CHUNK = 8
ATTACK_SOURCE = "mitre_attack_enterprise_stix"
LIC = {
    "mitre_attack_enterprise_stix": "MITRE ATT&CK Terms of Use",
    "mitre_cwe": "MITRE CWE Terms of Use",
    "mitre_capec": "MITRE CAPEC Terms of Use",
    "nvd": "CVE Terms of Use (CVE text); NVD data (US government); CTID labels Apache-2.0; KEV CC0-1.0",
    "azure_sentinel": "MIT",
    "splunk_security_content": "Apache-2.0",
    "atomic_red_team": "MIT",
}
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WS = re.compile(r"\s+")
_REF_RE = re.compile(r"\s*\[REF-\d+\]")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def norm_text(text: str) -> str:
    return _WS.sub(" ", text.lower()).strip()


# ---------------------------------------------------------------------------
# Frozen Stage 3 files: train keys and the deny set
# ---------------------------------------------------------------------------


def item_keys(task: str, row: dict[str, Any]) -> tuple[set[str], set[str]]:
    """(record keys, pattern-level keys) of one item.

    Pattern-level keys (CAPEC IDs, ATT&CK group descriptions) are denied only when
    the item is dev or test; record keys are denied for removed train items too.
    """
    meta = row["meta"]
    extra = meta.get("extra") or {}
    sid = str(meta.get("source_id") or "")
    if task in CVE_TASKS:
        return {f"cve:{sid}"}, set()
    if task == "t07":
        return {f"sentinel:{sid}"}, set()
    if task in ("t08", "t19"):
        return {f"splunk:{sid}"}, set()
    if task == "t09":
        return {f"atomic:{sid}"}, set()
    if task in ("t12", "t13", "t14"):
        keys = {f"rel:{r}" for r in extra.get("relationship_ids", [])}
        keys.add(f"rec:{sid}")
        return keys, set()
    if task == "t15":
        if extra.get("kind") == "description":
            return {f"groupdesc:{extra.get('group_id')}"}, set()
        return {f"rec:{k}" for k in extra.get("record_keys", [])}, set()
    if task in ("t16", "t17"):
        idx = extra.get("example_index")
        return {f"capecex:{sid}#{idx}"}, {f"capec:{sid}"}
    return set(), set()  # t18: matched by text below


def scan_frozen(tasks_dir: Path, bench_dir: Path) -> dict[str, Any]:
    train: dict[str, set[str]] = defaultdict(set)  # task -> keys in clean train
    deny: set[str] = set()
    deny_why: Counter[str] = Counter()
    named_cves_test: set[str] = set()
    named_cves_bench: set[str] = set()
    t18_test_text: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    for task in TASKS:
        c: Counter[str] = Counter()
        clean_ids: set[str] = set()
        for row in iter_jsonl(tasks_dir / f"{task}_train.clean.jsonl"):
            clean_ids.add(row["id"])
            keys, _ = item_keys(task, row)
            train[task] |= keys
            c["train_clean"] += 1
        for row in iter_jsonl(tasks_dir / f"{task}_train.jsonl"):
            if row["id"] in clean_ids:
                continue
            keys, _ = item_keys(task, row)
            deny |= keys
            deny_why[f"{task}:train_removed_by_dedup"] += len(keys)
            c["train_removed"] += 1
        for split in ("dev", "test"):
            for row in iter_jsonl(tasks_dir / f"{task}_{split}.jsonl"):
                keys, pkeys = item_keys(task, row)
                deny |= keys | pkeys
                deny_why[f"{task}:{split}"] += len(keys | pkeys)
                c[split] += 1
                if split == "test":
                    from stage4_midtrain_lib import item_text

                    txt = item_text(row)
                    named_cves_test.update(m.group(0).upper() for m in CVE_RE.finditer(txt))
                    if task == "t18":
                        t18_test_text.append(norm_text(txt))
        counts[task] = dict(c)
    for path in sorted(bench_dir.glob("*.jsonl")):
        from stage4_midtrain_lib import item_text

        for row in iter_jsonl(path):
            txt = item_text(row)
            named_cves_bench.update(m.group(0).upper() for m in CVE_RE.finditer(txt))
            if path.name == "t18_test.jsonl":
                t18_test_text.append(norm_text(txt))
    return {
        "train": train,
        "deny": deny,
        "deny_why": dict(sorted(deny_why.items())),
        "named_cves_test": named_cves_test,
        "named_cves_bench": named_cves_bench,
        "t18_test_text": "\n".join(t18_test_text),
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Seed record helpers
# ---------------------------------------------------------------------------


class Seeds:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.kept: Counter[str] = Counter()
        self.excluded: dict[str, Counter[str]] = defaultdict(Counter)

    def add(
        self,
        *,
        kind: str,
        source: str,
        source_id: str,
        title: str,
        text: str,
        own_ids: set[str],
        related_ids: set[str],
        date: str | None,
        record_keys: list[str] | None = None,
    ) -> None:
        if len(text) > MAX_SEED_CHARS:
            text = text[:MAX_SEED_CHARS].rsplit("\n", 1)[0] + "\n[truncated]"
        self.rows.append(
            {
                "seed_id": f"{kind}:{source_id}",
                "kind": kind,
                "source": source,
                "source_id": source_id,
                "title": title,
                "text": text,
                "own_ids": sorted(own_ids),
                "record_ids": sorted(extract_ids(text)),
                "related_ids": sorted(related_ids),
                "date": date or "",
                "license": LIC[source],
                "record_keys": record_keys or [],
            }
        )
        self.kept[kind] += 1

    def drop(self, kind: str, reason: str, n: int = 1) -> None:
        self.excluded[kind][reason] += n


class CveFilter:
    """Removes sentences that name a held-out CVE from free text."""

    def __init__(self, ok: Any) -> None:
        self.ok = ok
        self.sentences_removed = 0

    def __call__(self, text: str) -> str:
        if not CVE_RE.search(text):
            return text
        out_lines = []
        for line in text.split("\n"):
            if not CVE_RE.search(line):
                out_lines.append(line)
                continue
            kept = []
            for sent in _SENT_SPLIT.split(line):
                bad = [m.group(0).upper() for m in CVE_RE.finditer(sent) if not self.ok(m.group(0).upper())]
                if bad:
                    self.sentences_removed += 1
                else:
                    kept.append(sent)
            if kept:
                out_lines.append(" ".join(kept))
        return "\n".join(out_lines)


# ---------------------------------------------------------------------------
# ATT&CK
# ---------------------------------------------------------------------------


def mitre_id(obj: dict[str, Any]) -> str | None:
    for ref in obj.get("external_references", []) or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return str(ref["external_id"]).upper()
    return None


def inactive(obj: dict[str, Any]) -> bool:
    return bool(obj.get("revoked") or obj.get("x_mitre_deprecated"))


def day(ts: Any) -> str:
    return str(ts or "")[:10]


def pre_cutoff_tactic_tables(
    objects: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, list[str]]]:
    """Active tactics by ID, tactic ID by short name, and the tactic IDs of each active technique,
    all from one ATT&CK bundle (the last pre-cutoff release)."""
    tactics: dict[str, dict[str, Any]] = {}
    short_to_tactic: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "x-mitre-tactic" and not inactive(o):
            tid = mitre_id(o)
            if tid:
                tactics[tid] = o
                short_to_tactic[o.get("x_mitre_shortname", "")] = tid
    links: dict[str, list[str]] = {}
    for o in objects:
        tid = mitre_id(o) if o.get("type") == "attack-pattern" and not inactive(o) else None
        if tid and tid.startswith("T"):
            links[tid] = [
                short_to_tactic[k["phase_name"]]
                for k in o.get("kill_chain_phases", []) or []
                if k.get("kill_chain_name") == "mitre-attack" and k.get("phase_name") in short_to_tactic
            ]
    return tactics, short_to_tactic, links


def build_attack(
    ctx: GenContext,
    seeds: Seeds,
    frozen: dict[str, Any],
    stix_path: Path,
    capec_train: set[str],
    date_field: str,
    cve_filter: CveFilter,
    report: dict[str, Any],
    pre_stix_path: Path,
) -> None:
    cutoff = ctx.cutoff_date
    objects = json.loads(stix_path.read_text(encoding="utf-8"))["objects"]
    by_stix = {o["id"]: o for o in objects if "id" in o}
    deny = frozen["deny"]
    train = frozen["train"]

    def obj_date(o: dict[str, Any]) -> str:
        return day(o.get(date_field) or o.get("created"))

    # Tactics and technique-to-tactic links come from the last pre-cutoff release (17.1), so no
    # post-cutoff tactic (TA0112), tactic rename (TA0005 "Stealth") or link reaches the seeds.
    tactics, _, pre_links = pre_cutoff_tactic_tables(
        json.loads(pre_stix_path.read_text(encoding="utf-8"))["objects"]
    )
    report["_pre_cutoff_tactics"] = set(tactics)
    # Techniques
    techs: dict[str, dict[str, Any]] = {}
    stix_to_tech: dict[str, str] = {}
    date_stats: Counter[str] = Counter()
    for o in objects:
        if o.get("type") != "attack-pattern":
            continue
        tid = mitre_id(o)
        if not tid or not tid.startswith("T"):
            continue
        if inactive(o):
            seeds.drop("attack_technique", "revoked_or_deprecated")
            continue
        if day(o.get("created")) >= cutoff:
            date_stats["technique_created_after_cutoff"] += 1
        if day(o.get("modified")) >= cutoff:
            date_stats["technique_modified_after_cutoff"] += 1
        techs[tid] = o
        stix_to_tech[o["id"]] = tid
    mitigations: dict[str, dict[str, Any]] = {}
    for o in objects:
        if o.get("type") == "course-of-action" and not inactive(o):
            mid = mitre_id(o)
            if mid and re.fullmatch(r"M\d{4}", mid):
                mitigations[mid] = o
    software: dict[str, dict[str, Any]] = {}
    for o in objects:
        if o.get("type") in ("malware", "tool") and not inactive(o):
            sid = mitre_id(o)
            if sid:
                software[sid] = o
    groups_n = sum(1 for o in objects if o.get("type") == "intrusion-set" and not inactive(o))
    campaigns_n = sum(1 for o in objects if o.get("type") == "campaign" and not inactive(o))
    seeds.drop("attack_group_description", "t15_test_all_group_descriptions", groups_n)
    seeds.drop("attack_campaign_description", "excluded_attribution_text", campaigns_n)

    def ok_date(o: dict[str, Any]) -> bool:
        return bool(obj_date(o)) and obj_date(o) < cutoff

    live_techs = {t for t, o in techs.items() if ok_date(o)}
    # Live in the generator release but not active in 17.1: no tactic links are stated for them.
    date_stats["live_technique_without_pre_cutoff_tactics"] = len(live_techs - set(pre_links))
    # Relationships
    parent_of: dict[str, str] = {}
    mitigates: dict[str, list[tuple[str, str]]] = defaultdict(list)  # M -> [(T, desc)]
    tech_mits: dict[str, set[str]] = defaultdict(set)
    group_uses_sw: dict[str, set[str]] = defaultdict(set)
    for o in objects:
        if o.get("type") != "relationship" or inactive(o):
            continue
        rt = o.get("relationship_type")
        src, tgt = by_stix.get(o.get("source_ref", "")), by_stix.get(o.get("target_ref", ""))
        if src is None or tgt is None:
            continue
        created = day(o.get("created"))
        if rt == "subtechnique-of":
            a, b = stix_to_tech.get(src["id"]), stix_to_tech.get(tgt["id"])
            if a and b:
                parent_of[a] = b
        elif rt == "mitigates":
            m, t = mitre_id(src), stix_to_tech.get(tgt["id"])
            if m in mitigations and t:
                if created >= cutoff or t not in live_techs:
                    date_stats["mitigates_rel_after_cutoff_or_new_technique"] += 1
                    continue
                mitigates[m].append((t, clean_text(str(o.get("description", "") or ""))))
                tech_mits[t].add(m)
        elif rt == "uses" and src.get("type") == "intrusion-set" and tgt.get("type") in ("malware", "tool"):  # noqa: SIM102 - merging would let later elif branches run
            if created < cutoff:
                group_uses_sw[mitre_id(tgt) or ""].add(mitre_id(src) or "")
    report["attack_date_stats"] = dict(date_stats)

    def tech_name(t: str) -> str:
        o = techs.get(t)
        if not o:
            return t
        name = o.get("name", t)
        p = parent_of.get(t)
        if p and p in techs:
            return f"{techs[p].get('name', p)}: {name}"
        return name

    def tech_tactics(t: str) -> list[str]:
        """Tactics of technique t in the pre-cutoff release (none if t is not active there)."""
        return list(pre_links.get(t, []))

    # Procedure records, as t12 to t14 use them (post-cutoff relationships dropped).
    attack = require_attack(ctx)
    blocked = procedure_blocklist(cutoff)
    t18_text = frozen["t18_test_text"]
    allowed_recs = []
    pr_stats: Counter[str] = Counter()
    rec_train_keys = train["t12"] | train["t13"] | train["t14"] | train["t15"]
    for rec in procedure_records_for(ctx, attack):
        split = ctx.split_for(rec.key, rec.date)
        if split != "train":
            pr_stats[f"split_{split}"] += 1
            continue
        if f"rec:{rec.key}" not in rec_train_keys:
            pr_stats["not_in_any_clean_train_file"] += 1
            continue
        keys = {f"rec:{rec.key}"} | {f"rel:{r}" for r in rec.rel_ids}
        if keys & deny:
            pr_stats["key_in_dev_test_or_dedup_removed"] += 1
            continue
        if blocked.intersection(rec.rel_ids):
            pr_stats["in_procedure_blocklist"] += 1
            continue
        if norm_text(rec.text) in t18_text:
            pr_stats["sentence_in_t18_test_dossier"] += 1
            continue
        allowed_recs.append(rec)
    pr_stats["kept"] = len(allowed_recs)
    report["procedure_records"] = dict(pr_stats)

    # -- attack_tactic
    tactic_techs: dict[str, list[str]] = defaultdict(list)
    for t in sorted(live_techs):
        for ta in tech_tactics(t):
            tactic_techs[ta].append(t)
    for ta, o in sorted(tactics.items()):
        if not ok_date(o):
            seeds.drop("attack_tactic", f"{date_field}_after_cutoff")
            continue
        tl = [t for t in tactic_techs[ta] if "." not in t]
        lines = [
            f"ATT&CK tactic {ta}: {o.get('name')}",
            f"Description: {clean_text(str(o.get('description', '')))}",
            "Techniques in this tactic: " + "; ".join(f"{t} {tech_name(t)}" for t in tl),
        ]
        seeds.add(
            kind="attack_tactic", source=ATTACK_SOURCE, source_id=ta, title=o.get("name", ta),
            text=cve_filter("\n".join(lines)), own_ids={ta}, related_ids=set(tl),
            date=obj_date(o),
        )

    # -- attack_technique
    rec_sources_by_tech: dict[str, set[str]] = defaultdict(set)
    for rec in allowed_recs:
        for t in rec.technique_ids:
            rec_sources_by_tech[t].add(rec.source_id)
    children: dict[str, list[str]] = defaultdict(list)
    for c, p in parent_of.items():
        if c in live_techs:
            children[p].append(c)
    for t in sorted(techs):
        o = techs[t]
        if t not in live_techs:
            seeds.drop("attack_technique", f"{date_field}_after_cutoff")
            continue
        capecs = []
        for ref in o.get("external_references", []) or []:
            if ref.get("source_name") == "capec" and ref.get("external_id"):
                cid = str(ref["external_id"]).upper()
                if cid in capec_train:
                    capecs.append(cid)
        tas = tech_tactics(t)
        mits = sorted(tech_mits.get(t, set()))
        kids = sorted(children.get(t, []))
        parent = parent_of.get(t)
        lines = [f"ATT&CK technique {t}: {tech_name(t)}"]
        if parent:
            lines.append(f"Sub-technique of {parent} {techs[parent].get('name', parent)}")
        if tas:
            lines.append("Tactics: " + ", ".join(f"{ta} {tactics[ta].get('name')}" for ta in tas))
        plats = o.get("x_mitre_platforms") or []
        if plats:
            lines.append("Platforms: " + ", ".join(plats))
        lines.append(f"Description: {clean_text(str(o.get('description', '')))}")
        det = clean_text(str(o.get("x_mitre_detection", "") or ""))
        if det:
            lines.append(f"Detection: {det}")
        if kids:
            lines.append("Sub-techniques: " + "; ".join(f"{k} {techs[k].get('name')}" for k in kids))
        if mits:
            lines.append("Mitigations: " + "; ".join(f"{m} {mitigations[m].get('name')}" for m in mits))
        if capecs:
            lines.append("Related CAPEC attack patterns: " + ", ".join(capecs))
        related = set(tas) | set(mits) | set(kids) | set(capecs) | rec_sources_by_tech.get(t, set())
        if parent:
            related.add(parent)
        seeds.add(
            kind="attack_technique", source=ATTACK_SOURCE, source_id=t, title=tech_name(t),
            text=cve_filter("\n".join(lines)), own_ids={t}, related_ids=related, date=obj_date(o),
        )

    # -- attack_mitigation
    for m in sorted(mitigations):
        o = mitigations[m]
        if not ok_date(o):
            seeds.drop("attack_mitigation", f"{date_field}_after_cutoff")
            continue
        rels = sorted(mitigates.get(m, []))
        lines = [
            f"ATT&CK mitigation {m}: {o.get('name')}",
            f"Description: {clean_text(str(o.get('description', '')))}",
        ]
        if rels:
            lines.append("Techniques this mitigation addresses:")
            for t, d in rels[:40]:
                lines.append(f"- {t} {tech_name(t)}" + (f": {d}" if d else ""))
            if len(rels) > 40:
                lines.append(f"- and {len(rels) - 40} more techniques")
        seeds.add(
            kind="attack_mitigation", source=ATTACK_SOURCE, source_id=m, title=o.get("name", m),
            text=cve_filter("\n".join(lines)), own_ids={m}, related_ids={t for t, _ in rels},
            date=obj_date(o),
        )

    # -- attack_software
    sw_techs: dict[str, set[str]] = defaultdict(set)
    for rec in allowed_recs:
        if rec.source_type in ("malware", "tool"):
            sw_techs[rec.source_id].update(rec.technique_ids)
    for s in sorted(software):
        o = software[s]
        if not ok_date(o):
            seeds.drop("attack_software", f"{date_field}_after_cutoff")
            continue
        aliases = [a for a in (o.get("x_mitre_aliases") or []) if a != o.get("name")]
        tl = sorted(sw_techs.get(s, set()))
        lines = [f"ATT&CK software {s}: {o.get('name')} ({o.get('type')})"]
        if aliases:
            lines.append("Aliases: " + ", ".join(aliases))
        plats = o.get("x_mitre_platforms") or []
        if plats:
            lines.append("Platforms: " + ", ".join(plats))
        lines.append(f"Description: {clean_text(str(o.get('description', '')))}")
        if tl:
            lines.append("Techniques used: " + "; ".join(f"{t} {tech_name(t)}" for t in tl[:60]))
        seeds.add(
            kind="attack_software", source=ATTACK_SOURCE, source_id=s, title=o.get("name", s),
            text=cve_filter("\n".join(lines)), own_ids={s},
            related_ids=set(tl) | group_uses_sw.get(s, set()), date=obj_date(o),
        )

    # -- procedure bundles by technique and by group
    ents = attack.entities
    by_tech: dict[str, list[Any]] = defaultdict(list)
    by_group: dict[str, list[Any]] = defaultdict(list)
    for rec in allowed_recs:
        for t in rec.technique_ids:
            by_tech[t].append(rec)
        if rec.source_type == "intrusion-set":
            by_group[rec.source_id].append(rec)

    def chunks(lst: list[Any], n: int) -> list[list[Any]]:
        k = -(-len(lst) // n)
        base, rem = divmod(len(lst), k)
        out, i = [], 0
        for j in range(k):
            size = base + (1 if j < rem else 0)
            out.append(lst[i : i + size])
            i += size
        return out

    for t in sorted(by_tech):
        recs = sorted(by_tech[t], key=lambda r: r.key)
        for ci, chunk in enumerate(chunks(recs, PROC_CHUNK)):
            lines = [f"Procedure examples for ATT&CK technique {t}: {tech_name(t)}"]
            if tech_tactics(t):
                lines.append("Tactics: " + ", ".join(f"{ta} {tactics[ta].get('name')}" for ta in tech_tactics(t)))
            src_ids = set()
            for rec in chunk:
                ent = ents.get(rec.source_id)
                kind = {"intrusion-set": "group", "malware": "malware", "tool": "tool", "campaign": "campaign"}.get(rec.source_type, rec.source_type)
                lines.append(f"- {rec.source_name} ({kind} {rec.source_id}): {rec.text}")
                src_ids.add(rec.source_id)
            seeds.add(
                kind="attack_procedures_technique", source=ATTACK_SOURCE,
                source_id=f"{t}#{ci}", title=tech_name(t),
                text=cve_filter("\n".join(lines)), own_ids={t},
                related_ids=src_ids | set(tech_tactics(t)) | ({parent_of[t]} if t in parent_of else set()),
                date=max(r.date for r in chunk), record_keys=[r.key for r in chunk],
            )
    for g in sorted(by_group):
        recs = sorted(by_group[g], key=lambda r: r.key)
        ent = ents.get(g)
        name = ent.name if ent else g
        aliases = [a for a in (ent.aliases if ent else ()) if a != name]
        for ci, chunk in enumerate(chunks(recs, PROC_CHUNK)):
            lines = [f"Procedure examples attributed to the threat group {name} ({g})"]
            if aliases:
                lines.append("Also known as: " + ", ".join(aliases))
            tl = set()
            for rec in chunk:
                for t in rec.technique_ids:
                    tl.add(t)
                ts = ", ".join(f"{t} {tech_name(t)}" for t in rec.technique_ids)
                lines.append(f"- [{ts}] {rec.text}")
            seeds.add(
                kind="attack_procedures_group", source=ATTACK_SOURCE,
                source_id=f"{g}#{ci}", title=name, text=cve_filter("\n".join(lines)),
                own_ids={g}, related_ids=tl, date=max(r.date for r in chunk),
                record_keys=[r.key for r in chunk],
            )
    report["technique_names"] = {t: tech_name(t) for t in sorted(techs)}


# ---------------------------------------------------------------------------
# CWE and CAPEC
# ---------------------------------------------------------------------------


def child(elem: ET.Element, tag: str) -> ET.Element | None:
    for c in elem:
        if _local_tag(c.tag) == tag:
            return c
    return None


def children_of(elem: ET.Element | None, tag: str) -> list[ET.Element]:
    if elem is None:
        return []
    return [c for c in elem if _local_tag(c.tag) == tag]


def txt(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return _REF_RE.sub("", _block_text(elem)).strip()


def one_line(s: str) -> str:
    return _WS.sub(" ", s).strip()


def submission_date(elem: ET.Element) -> str:
    hist = child(elem, "Content_History")
    sub = child(hist, "Submission") if hist is not None else None
    d = child(sub, "Submission_Date") if sub is not None else None
    return (d.text or "").strip()[:10] if d is not None else ""


def build_cwe_capec(
    ctx: GenContext,
    seeds: Seeds,
    frozen: dict[str, Any],
    cwe_xml: Path,
    capec_xml: Path,
    cve_ok: Any,
    cve_filter: CveFilter,
    report: dict[str, Any],
) -> None:
    cutoff = ctx.cutoff_date
    deny = frozen["deny"]
    # CAPEC split, as t16 and t17 assign it.
    capec_root = ET.parse(capec_xml).getroot()
    patterns: dict[str, ET.Element] = {}
    for e in capec_root.iter():
        if _local_tag(e.tag) == "Attack_Pattern" and e.attrib.get("ID"):
            patterns[f"CAPEC-{int(e.attrib['ID'])}"] = e
    capec_train: set[str] = set()
    cstats: Counter[str] = Counter()
    for cid, e in patterns.items():
        status = e.attrib.get("Status", "")
        if status in ("Deprecated", "Obsolete"):
            cstats[f"status_{status.lower()}"] += 1
            continue
        split = ctx.split_for(cid, None)
        if split != "train":
            cstats[f"split_{split}"] += 1
            continue
        if f"capec:{cid}" in deny:
            cstats["denied_by_dev_or_test_item"] += 1
            continue
        sd = submission_date(e)
        if sd and sd >= cutoff:
            cstats["submitted_after_cutoff"] += 1
            continue
        capec_train.add(cid)
    # Example texts per pattern that may be used: the merged example record must be
    # keyed train, and its t16/t17 item must not be denied (dedup removal).
    capec_cat = ctx.catalogs.capec
    ex_ok: dict[str, set[str]] = defaultdict(set)  # pattern -> example texts kept
    ex_stats: Counter[str] = Counter()
    for rec in capec_records(capec_cat, ctx.split_for):
        if ctx.split_for(rec.key, None) != "train":
            ex_stats["example_keyed_to_non_train_pattern"] += len(rec.owners)
            continue
        if f"capecex:{rec.key}#{rec.example_index}" in deny:
            ex_stats["example_item_removed_by_dedup"] += len(rec.owners)
            continue
        for cid, _ in rec.owners:
            ex_ok[cid].add(rec.text)
    report["capec_examples"] = dict(ex_stats)

    # CWE
    cwe_root = ET.parse(cwe_xml).getroot()
    cwe_entries: dict[str, ET.Element] = {}
    cwe_names: dict[str, str] = {}
    for e in cwe_root.iter():
        tag = _local_tag(e.tag)
        if tag in ("Weakness", "Category", "View") and e.attrib.get("ID"):
            cid = f"CWE-{int(e.attrib['ID'])}"
            cwe_names[cid] = e.attrib.get("Name", "")
            if tag == "Weakness":
                cwe_entries[cid] = e
    cwe_children: dict[str, set[str]] = defaultdict(set)
    for cid, e in cwe_entries.items():
        for rw in children_of(child(e, "Related_Weaknesses"), "Related_Weakness"):
            if rw.attrib.get("Nature") == "ChildOf":
                cwe_children[f"CWE-{int(rw.attrib['CWE_ID'])}"].add(cid)
    capec_by_cwe: dict[str, set[str]] = defaultdict(set)
    for cid in capec_train:
        for rw in children_of(child(patterns[cid], "Related_Weaknesses"), "Related_Weakness"):
            capec_by_cwe[f"CWE-{int(rw.attrib['CWE_ID'])}"].add(cid)

    obs_stats: Counter[str] = Counter()
    for cid in sorted(cwe_entries, key=lambda c: int(c.split("-")[1])):
        e = cwe_entries[cid]
        status = e.attrib.get("Status", "")
        if status in ("Deprecated", "Obsolete"):
            seeds.drop("cwe_weakness", f"status_{status.lower()}")
            continue
        sd = submission_date(e)
        if not sd or sd >= cutoff:
            seeds.drop("cwe_weakness", "submitted_after_cutoff_or_undated")
            continue
        name = e.attrib.get("Name", "")
        lines = [f"CWE weakness {cid}: {name}", f"Abstraction: {e.attrib.get('Abstraction', '')}"]
        lines.append(f"Description: {one_line(txt(child(e, 'Description')))}")
        ext = txt(child(e, "Extended_Description"))
        if ext:
            lines.append(f"Extended description: {ext}")
        related = set()
        rels = []
        for rw in children_of(child(e, "Related_Weaknesses"), "Related_Weakness"):
            other = f"CWE-{int(rw.attrib['CWE_ID'])}"
            related.add(other)
            if rw.attrib.get("View_ID") == "1000":
                rels.append(f"{rw.attrib.get('Nature')} {other} {cwe_names.get(other, '')}")
        if rels:
            lines.append("Relationships (research view): " + "; ".join(dict.fromkeys(rels)))
        kids = sorted(cwe_children.get(cid, set()))
        related |= set(kids)
        conseq = []
        for c in children_of(child(e, "Common_Consequences"), "Consequence"):
            scopes = ", ".join(one_line(s.text or "") for s in children_of(c, "Scope"))
            impacts = ", ".join(one_line(s.text or "") for s in children_of(c, "Impact"))
            note = one_line(txt(child(c, "Note")))
            conseq.append(f"- Scope: {scopes}. Impact: {impacts}." + (f" {note}" if note else ""))
        if conseq:
            lines.append("Common consequences:")
            lines.extend(conseq[:8])
        mits = []
        for m in children_of(child(e, "Potential_Mitigations"), "Mitigation"):
            phases = ", ".join(one_line(p.text or "") for p in children_of(m, "Phase"))
            d = one_line(txt(child(m, "Description")))
            if d:
                mits.append(f"- ({phases}) {d}" if phases else f"- {d}")
        if mits:
            lines.append("Potential mitigations:")
            lines.extend(mits[:6])
        dets = []
        for d in children_of(child(e, "Detection_Methods"), "Detection_Method"):
            meth = one_line(txt(child(d, "Method")))
            desc = one_line(txt(child(d, "Description")))
            if desc:
                dets.append(f"- {meth}: {desc}")
        if dets:
            lines.append("Detection methods:")
            lines.extend(dets[:4])
        obs = []
        for ob in children_of(child(e, "Observed_Examples"), "Observed_Example"):
            ref = one_line((child(ob, "Reference").text or "") if child(ob, "Reference") is not None else "").upper()
            desc = one_line(txt(child(ob, "Description")))
            if CVE_RE.fullmatch(ref):
                if not cve_ok(ref):
                    obs_stats["observed_example_cve_held_out_or_after_cutoff"] += 1
                    continue
                obs_stats["observed_example_cve_kept"] += 1
            obs.append(f"- {ref}: {desc}")
        if obs:
            lines.append("Observed examples:")
            lines.extend(obs[:8])
        capecs = []
        for rap in children_of(child(e, "Related_Attack_Patterns"), "Related_Attack_Pattern"):
            cp = f"CAPEC-{int(rap.attrib['CAPEC_ID'])}"
            if cp in capec_train:
                capecs.append(cp)
            else:
                obs_stats["related_capec_not_train_dropped"] += 1
        if capecs:
            lines.append("Related attack patterns: " + ", ".join(capecs))
        related |= set(capecs) | capec_by_cwe.get(cid, set())
        seeds.add(
            kind="cwe_weakness", source="mitre_cwe", source_id=cid, title=name,
            text=cve_filter("\n".join(lines)), own_ids={cid}, related_ids=related, date=sd,
        )
    report["cwe_links"] = dict(obs_stats)

    # CAPEC seeds
    capec_children: dict[str, set[str]] = defaultdict(set)
    for cid in capec_train:
        for rap in children_of(child(patterns[cid], "Related_Attack_Patterns"), "Related_Attack_Pattern"):
            if rap.attrib.get("Nature") == "ChildOf":
                capec_children[f"CAPEC-{int(rap.attrib['CAPEC_ID'])}"].add(cid)
    for cid in sorted(patterns, key=lambda c: int(c.split("-")[1])):
        if cid not in capec_train:
            continue
        e = patterns[cid]
        name = e.attrib.get("Name", "")
        lines = [f"CAPEC attack pattern {cid}: {name}", f"Abstraction: {e.attrib.get('Abstraction', '')}"]
        lines.append(f"Description: {one_line(txt(child(e, 'Description')))}")
        ext = txt(child(e, "Extended_Description"))
        if ext:
            lines.append(f"Extended description: {ext}")
        for tag, label in (("Likelihood_Of_Attack", "Likelihood of attack"), ("Typical_Severity", "Typical severity")):
            v = child(e, tag)
            if v is not None and (v.text or "").strip():
                lines.append(f"{label}: {v.text.strip()}")
        related: set[str] = set()
        rels = []
        for rap in children_of(child(e, "Related_Attack_Patterns"), "Related_Attack_Pattern"):
            other = f"CAPEC-{int(rap.attrib['CAPEC_ID'])}"
            if other in capec_train:
                rels.append(f"{rap.attrib.get('Nature')} {other}")
                related.add(other)
        if rels:
            lines.append("Related attack patterns: " + "; ".join(dict.fromkeys(rels)))
        related |= capec_children.get(cid, set())
        steps = []
        for st in children_of(child(e, "Execution_Flow"), "Attack_Step"):
            ph = one_line(txt(child(st, "Phase")))
            d = one_line(txt(child(st, "Description")))
            if d:
                steps.append(f"- {ph}: {d}")
        if steps:
            lines.append("Execution flow:")
            lines.extend(steps[:8])
        pre = [one_line(txt(p)) for p in children_of(child(e, "Prerequisites"), "Prerequisite")]
        if pre:
            lines.append("Prerequisites: " + " ".join(p for p in pre if p))
        skills = [f"{s.attrib.get('Level', '')}: {one_line(txt(s))}" for s in children_of(child(e, "Skills_Required"), "Skill") if one_line(txt(s))]
        if skills:
            lines.append("Skills required: " + " ".join(skills))
        conseq = []
        for c in children_of(child(e, "Consequences"), "Consequence"):
            scopes = ", ".join(one_line(s.text or "") for s in children_of(c, "Scope"))
            impacts = ", ".join(one_line(s.text or "") for s in children_of(c, "Impact"))
            conseq.append(f"{scopes} ({impacts})")
        if conseq:
            lines.append("Consequences: " + "; ".join(conseq))
        mits = [one_line(txt(m)) for m in children_of(child(e, "Mitigations"), "Mitigation")]
        if mits:
            lines.append("Mitigations:")
            lines.extend(f"- {m}" for m in mits[:6] if m)
        exs = []
        dropped_ex = 0
        for ex in children_of(child(e, "Example_Instances"), "Example"):
            t = clean_capec_example(_block_text(ex))
            if t in ex_ok.get(cid, set()):
                exs.append(one_line(t))
            else:
                dropped_ex += 1
        if dropped_ex:
            seeds.drop("capec_pattern_example", "held_out_or_removed", dropped_ex)
        if exs:
            lines.append("Examples:")
            lines.extend(f"- {x}" for x in exs[:4])
        cwes = [f"CWE-{int(rw.attrib['CWE_ID'])}" for rw in children_of(child(e, "Related_Weaknesses"), "Related_Weakness")]
        if cwes:
            lines.append("Related weaknesses: " + "; ".join(f"{c} {cwe_names.get(c, '')}" for c in cwes))
        attack_ids = []
        for tm in children_of(child(e, "Taxonomy_Mappings"), "Taxonomy_Mapping"):
            if tm.attrib.get("Taxonomy_Name") == "ATTACK":
                eid = one_line(txt(child(tm, "Entry_ID")))
                ename = one_line(txt(child(tm, "Entry_Name")))
                if eid:
                    tid = eid if eid.upper().startswith("T") else f"T{eid}"
                    attack_ids.append(tid)
                    lines.append(f"ATT&CK mapping: {tid} {ename}")
        related |= set(cwes) | set(attack_ids)
        seeds.add(
            kind="capec_pattern", source="mitre_capec", source_id=cid, title=name,
            text=cve_filter("\n".join(lines)), own_ids={cid}, related_ids=related,
            date=submission_date(e),
        )
    for k, v in cstats.items():
        seeds.drop("capec_pattern", k, v)
    report["capec_train_ids"] = len(capec_train)
    report["_capec_train"] = capec_train


# ---------------------------------------------------------------------------
# NVD CVE records (with CTID labels and KEV)
# ---------------------------------------------------------------------------


def build_cves(
    ctx: GenContext,
    seeds: Seeds,
    frozen: dict[str, Any],
    held_out: set[str],
    cwe_names: dict[str, str],
    tech_names: dict[str, str],
    cve_filter: CveFilter,
) -> None:
    from cybercti.data.nvd import load_corpus

    corpus = load_corpus(ctx)
    train = frozen["train"]
    cand = set()
    for t in CVE_TASKS:
        cand |= {k[4:] for k in train[t] if k.startswith("cve:")}
    for cve in sorted(cand):
        if cve in held_out:
            seeds.drop("nvd_cve", "denied_dev_test_dedup_or_named_in_test_or_benchmark")
            continue
        rec = corpus.nvd.records.get(cve)
        if rec is None:
            seeds.drop("nvd_cve", "not_in_nvd_load")
            continue
        cdate = corpus.cve_date(cve)
        if ctx.split_for(cve, cdate) != "train":
            raise AssertionError(f"{cve} in clean train but split_for says otherwise")
        lines = [f"{cve} (published {rec.published})", f"Description: {rec.description}"]
        ids: set[str] = set()
        cw = []
        for sv in rec.cwes:
            if sv.value.startswith("CWE-"):
                cw.append(f"{sv.value} {cwe_names.get(sv.value, '')} (from {sv.kind})".replace("  ", " "))
        if cw:
            lines.append("Weaknesses: " + "; ".join(dict.fromkeys(cw)))
        for label, vals in (("CVSS v3.1 base vector", rec.cvss31), ("CVSS v4.0 base vector", rec.cvss40)):
            vs = [f"{sv.value} (from {sv.kind})" for sv in vals]
            if vs:
                lines.append(f"{label}: " + "; ".join(dict.fromkeys(vs)))
        kev = corpus.kev.get(cve)
        if kev and kev < ctx.cutoff_date:
            lines.append(f"Listed in the CISA Known Exploited Vulnerabilities catalog on {kev}")
        labels = corpus.ctid.labels.get(cve, {})
        maps = []
        for mtype, task in CTID_TASK_BY_TYPE.items():
            if mtype in labels and f"cve:{cve}" in train[task]:
                ts = "; ".join(f"{t} {tech_names.get(t, '')}".strip() for t in labels[mtype].techniques)
                maps.append(f"{CTID_LABEL[mtype]}: {ts}")
        if maps:
            lines.append("ATT&CK mapping (CTID): " + " | ".join(maps))
        seeds.add(
            kind="nvd_cve", source="nvd", source_id=cve, title=cve,
            text=cve_filter("\n".join(lines)), own_ids={cve}, related_ids=ids, date=cdate,
        )


# ---------------------------------------------------------------------------
# Detection sources
# ---------------------------------------------------------------------------


def train_rows(tasks_dir: Path, task: str) -> Iterator[dict[str, Any]]:
    yield from iter_jsonl(tasks_dir / f"{task}_train.clean.jsonl")


def build_detections(
    ctx: GenContext,
    seeds: Seeds,
    frozen: dict[str, Any],
    tasks_dir: Path,
    tech_names: dict[str, str],
    cve_filter: CveFilter,
) -> None:
    deny = frozen["deny"]
    # Sentinel (t07)
    repo = ctx.source_dir("azure_sentinel") / "repo"
    for row in train_rows(tasks_dir, "t07"):
        meta = row["meta"]
        sid = meta["source_id"]
        if f"sentinel:{sid}" in deny:
            seeds.drop("sentinel_rule", "denied")
            continue
        path = repo / meta["extra"]["rel_path"]
        try:
            doc = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        except Exception:  # noqa: BLE001 - a bad source file is counted as a drop, not fatal
            seeds.drop("sentinel_rule", "yaml_error")
            continue
        if not isinstance(doc, dict) or str(doc.get("id", "")).strip() != sid:
            seeds.drop("sentinel_rule", "id_mismatch")
            continue
        techs = [str(t) for t in (doc.get("relevantTechniques") or [])]
        valid = meta["extra"].get("valid_techniques") or []
        lines = [f"Microsoft Sentinel analytic rule: {doc.get('name')}"]
        lines.append(f"Description: {one_line(str(doc.get('description', '')))}")
        if doc.get("severity"):
            lines.append(f"Severity: {doc.get('severity')}")
        conns = []
        for c in doc.get("requiredDataConnectors") or []:
            if isinstance(c, dict):
                conns.append(f"{c.get('connectorId')} ({', '.join(map(str, c.get('dataTypes') or []))})")
        if conns:
            lines.append("Data connectors: " + "; ".join(conns))
        if doc.get("tactics"):
            lines.append("Tactics: " + ", ".join(map(str, doc.get("tactics"))))
        tl = list(dict.fromkeys(techs + valid))
        lines.append("ATT&CK techniques: " + ", ".join(f"{t} {tech_names.get(t, '')}".strip() for t in tl))
        q = str(doc.get("query", "")).strip()
        if len(q) > 3000:
            q = q[:3000] + "\n[query truncated]"
        lines.append("KQL query:\n" + q)
        seeds.add(
            kind="sentinel_rule", source="azure_sentinel", source_id=sid, title=str(doc.get("name")),
            text=cve_filter("\n".join(lines)), own_ids=set(), related_ids=set(tl), date=meta.get("date"),
        )
    # Splunk (t08 and t19 share the key)
    repo = ctx.source_dir("splunk_security_content") / "repo"
    seen: set[str] = set()
    for task in ("t08", "t19"):
        for row in train_rows(tasks_dir, task):
            meta = row["meta"]
            sid = meta["source_id"]
            if sid in seen:
                continue
            seen.add(sid)
            if f"splunk:{sid}" in deny:
                seeds.drop("splunk_detection", "denied_in_t08_or_t19")
                continue
            rel = meta["extra"].get("rel_path") or meta["extra"].get("detection_path")
            try:
                doc = yaml.safe_load((repo / rel).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - a bad source file is counted as a drop, not fatal
                seeds.drop("splunk_detection", "yaml_error")
                continue
            if not isinstance(doc, dict) or str(doc.get("id", "")).strip() != sid:
                seeds.drop("splunk_detection", "id_mismatch")
                continue
            tags = doc.get("tags") or {}
            techs = [str(t) for t in (tags.get("mitre_attack_id") or [])]
            lines = [f"Splunk detection: {doc.get('name')} (type {doc.get('type', '')})"]
            lines.append(f"Description: {one_line(str(doc.get('description', '')))}")
            ds = doc.get("data_source") or []
            if ds:
                lines.append("Data sources: " + ", ".join(map(str, ds)))
            if techs:
                lines.append("ATT&CK techniques: " + ", ".join(f"{t} {tech_names.get(t, '')}".strip() for t in techs))
            stories = tags.get("analytic_story") or []
            if stories:
                lines.append("Analytic stories: " + ", ".join(map(str, stories)))
            s = str(doc.get("search", "")).strip()
            if len(s) > 3000:
                s = s[:3000] + "\n[search truncated]"
            lines.append("SPL search:\n" + s)
            for key, label in (("how_to_implement", "How to implement"), ("known_false_positives", "Known false positives")):
                v = one_line(str(doc.get(key, "") or ""))
                if v:
                    lines.append(f"{label}: {v}")
            seeds.add(
                kind="splunk_detection", source="splunk_security_content", source_id=sid,
                title=str(doc.get("name")), text=cve_filter("\n".join(lines)), own_ids=set(),
                related_ids=set(techs), date=meta.get("date"),
            )
    # Atomic Red Team (t09): descriptions only, no commands; bundled per technique.
    repo = ctx.source_dir("atomic_red_team") / "repo"
    by_tech: dict[str, list[tuple[str, dict[str, Any], str]]] = defaultdict(list)
    yaml_cache: dict[str, Any] = {}
    for row in train_rows(tasks_dir, "t09"):
        meta = row["meta"]
        guid = meta["source_id"]
        if f"atomic:{guid}" in deny:
            seeds.drop("atomic_test", "denied")
            continue
        rel = meta["extra"]["rel_path"]
        if rel not in yaml_cache:
            try:
                yaml_cache[rel] = yaml.safe_load((repo / rel).read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001 - an unreadable file yields no tests, not a crash
                yaml_cache[rel] = {}
        doc = yaml_cache[rel] or {}
        test = next((t for t in doc.get("atomic_tests", []) if t.get("auto_generated_guid") == guid), None)
        if test is None:
            seeds.drop("atomic_test", "guid_not_found")
            continue
        tid = str(doc.get("attack_technique", "")).upper()
        by_tech[tid].append((guid, test, meta.get("date") or ""))
    for tid in sorted(by_tech):
        tests = sorted(by_tech[tid], key=lambda x: x[0])
        for ci in range(0, len(tests), ATOMIC_CHUNK):
            chunk = tests[ci : ci + ATOMIC_CHUNK]
            lines = [f"Atomic Red Team tests for ATT&CK technique {tid}: {tech_names.get(tid, '')}"]
            for guid, test, _ in chunk:
                plats = ", ".join(test.get("supported_platforms") or [])
                ex = (test.get("executor") or {}).get("name", "")
                lines.append(f"- {test.get('name')} (platforms: {plats}; executor: {ex}): {one_line(str(test.get('description', '')))}")
            seeds.add(
                kind="atomic_tests", source="atomic_red_team", source_id=f"{tid}#{ci // ATOMIC_CHUNK}",
                title=tech_names.get(tid, tid), text=cve_filter("\n".join(lines)), own_ids={tid},
                related_ids=set(), date=max(d for _, _, d in chunk), record_keys=[g for g, _, _ in chunk],
            )
            seeds.kept["atomic_test_records"] += len(chunk)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def scrub_overlap(text: str, index: NgramIndex) -> tuple[str, int, list[str]]:
    """Drop sentences that share a 13-gram with a benchmark or test item."""
    removed = 0
    out_lines = []
    for line in text.split("\n"):
        if len(line.split()) < 13:
            out_lines.append(line)
            continue
        kept = []
        for sent in _SENT_SPLIT.split(line):
            if len(sent.split()) >= 13 and index.matches(sent):
                removed += 1
            else:
                kept.append(sent)
        if kept:
            out_lines.append(" ".join(kept))
    new = "\n".join(out_lines)
    return new, removed, index.matches(new)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tasks-dir", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks"))
    ap.add_argument("--benchmarks-dir", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks"))
    ap.add_argument("--cutoff", default="2025-07-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--catalog-date-field", choices=["created", "modified"], default="created")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--strict-labels", action="store_true", help="no catalog-label exemption in the 13-gram index")
    ap.add_argument("--no-scrub", action="store_true", help="report seed overlap without removing sentences")
    ap.add_argument("--pre-bundle", type=Path, default=None,
                    help="last pre-cutoff ATT&CK release (17.1); tactics and technique-to-tactic links come "
                         "from it (default: <catalogs>/attack/enterprise-attack-17.1.json)")
    args = ap.parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_data_config()
    ctx = GenContext.from_config(cfg, cutoff_date=args.cutoff, seed=args.seed)
    assert ctx.split_seed == 42, ctx.split_seed
    report: dict[str, Any] = {"cutoff": ctx.cutoff_date, "split_seed": ctx.split_seed, "raw_dir": str(ctx.raw_dir)}
    pre_bundle = args.pre_bundle or ctx.catalog_dir / "attack" / "enterprise-attack-17.1.json"
    if not pre_bundle.is_file():
        raise SystemExit(f"pre-cutoff ATT&CK bundle not found: {pre_bundle} (set --pre-bundle)")
    report["attack_pre_cutoff_bundle"] = str(pre_bundle)

    print(f"[{time.time() - t0:.0f}s] scanning frozen Stage 3 files", flush=True)
    frozen = scan_frozen(args.tasks_dir, args.benchmarks_dir)
    report["frozen_counts"] = frozen["counts"]
    report["deny_keys_by_reason"] = frozen["deny_why"]
    report["deny_keys_total"] = len(frozen["deny"])

    from cybercti.data.nvd import load_corpus

    corpus = load_corpus(ctx)
    deny_cves = {k[4:] for k in frozen["deny"] if k.startswith("cve:")}
    held_out = deny_cves | frozen["named_cves_test"] | frozen["named_cves_bench"]
    report["held_out_cves"] = {
        "subject_of_dev_test_or_removed_item": len(deny_cves),
        "named_in_cti_test_items": len(frozen["named_cves_test"]),
        "named_in_benchmarks": len(frozen["named_cves_bench"]),
        "union": len(held_out),
    }

    def cve_ok(cve: str) -> bool:
        if cve in held_out:
            return False
        rec = corpus.nvd.records.get(cve)
        if rec is not None:
            return rec.published < ctx.cutoff_date
        return int(cve.split("-")[1]) < int(ctx.cutoff_date[:4])

    cve_filter = CveFilter(cve_ok)
    seeds = Seeds()
    catalogs = ctx.catalog_dir
    print(f"[{time.time() - t0:.0f}s] CWE and CAPEC", flush=True)
    build_cwe_capec(ctx, seeds, frozen, catalogs / "cwe" / "cwec_latest.xml", catalogs / "capec" / "capec_latest.xml", cve_ok, cve_filter, report)
    capec_train = report.pop("_capec_train")
    print(f"[{time.time() - t0:.0f}s] ATT&CK", flush=True)
    build_attack(ctx, seeds, frozen, catalogs / "attack" / "enterprise-attack.json", capec_train, args.catalog_date_field, cve_filter, report, pre_bundle)
    pre_tactics = report.pop("_pre_cutoff_tactics")
    tech_names = report.pop("technique_names")
    cwe_names = {}
    for e in ET.parse(catalogs / "cwe" / "cwec_latest.xml").getroot().iter():
        if _local_tag(e.tag) in ("Weakness", "Category", "View") and e.attrib.get("ID"):
            cwe_names[f"CWE-{int(e.attrib['ID'])}"] = e.attrib.get("Name", "")
    print(f"[{time.time() - t0:.0f}s] NVD", flush=True)
    build_cves(ctx, seeds, frozen, held_out, cwe_names, tech_names, cve_filter)
    print(f"[{time.time() - t0:.0f}s] detections", flush=True)
    build_detections(ctx, seeds, frozen, args.tasks_dir, tech_names, cve_filter)
    report["cve_sentences_removed"] = cve_filter.sentences_removed

    # Self-checks: no kept record key is denied.
    deny = frozen["deny"]
    for row in seeds.rows:
        for k in row["record_keys"]:
            assert f"rec:{k}" not in deny and f"atomic:{k}" not in deny, (row["seed_id"], k)
        if row["kind"] == "nvd_cve":
            assert f"cve:{row['source_id']}" not in deny
        if row["kind"] == "sentinel_rule":
            assert f"sentinel:{row['source_id']}" not in deny
        if row["kind"] == "splunk_detection":
            assert f"splunk:{row['source_id']}" not in deny
        if row["kind"] == "capec_pattern":
            assert f"capec:{row['source_id']}" not in deny

    print(f"[{time.time() - t0:.0f}s] 13-gram index over benchmarks and CTI test items", flush=True)
    paths = against_paths(args.benchmarks_dir, args.tasks_dir)
    exclude = None if args.strict_labels else catalog_label_ngrams(catalogs)
    index = NgramIndex(paths, workers=args.workers, exclude=exclude)
    report["against_files"] = index.stats
    report["label_exemption"] = {
        "on": not args.strict_labels,
        "label_ngrams": 0 if exclude is None else len(exclude),
        "index_ngrams_removed": index.label_ngrams_excluded,
        "cvss_vectors_masked": True,
    }
    print(f"[{time.time() - t0:.0f}s] scrubbing {len(seeds.rows)} seeds", flush=True)
    overlap = defaultdict(Counter)
    post_tactic_rows: Counter[str] = Counter()
    final_rows = []
    for row in seeds.rows:
        hits_before = index.matches(row["text"])
        if hits_before:
            overlap[row["kind"]]["seeds_with_overlap_before_scrub"] += 1
            for f in hits_before:
                overlap[row["kind"]][f"file:{f}"] += 1
            if not args.no_scrub:
                new, n_removed, residual = scrub_overlap(row["text"], index)
                overlap[row["kind"]]["sentences_removed"] += n_removed
                row["text"] = new
                if residual:
                    overlap[row["kind"]]["seeds_dropped_residual_overlap"] += 1
                    seeds.drop(row["kind"], "13gram_overlap_after_scrub")
                    continue
        row["record_ids"] = sorted(extract_ids(row["text"]))
        allowed = expand_allowed(set(row["own_ids"]) | set(row["record_ids"]) | set(row["related_ids"]))
        # A tactic ID absent from the pre-cutoff release (TA0112) is never allowed, even when the
        # source text names it, so the filter drops any rewrite that states it.
        post_tactic_ids = {i for i in allowed if re.fullmatch(r"TA\d{4}", i) and i not in pre_tactics}
        if post_tactic_ids:
            post_tactic_rows[row["kind"]] += 1
        row["allowed_ids"] = sorted(allowed - post_tactic_ids)
        row["n_words"] = len(row["text"].split())
        final_rows.append(row)
    report["seed_overlap"] = {k: dict(v) for k, v in overlap.items()}
    report["seeds_with_post_cutoff_tactic_ids_removed_from_allowed"] = dict(post_tactic_rows)

    kept = Counter(r["kind"] for r in final_rows)
    words = defaultdict(int)
    for r in final_rows:
        words[r["kind"]] += r["n_words"]
    report["kept_seeds"] = dict(sorted(kept.items()))
    report["kept_words"] = dict(sorted(words.items()))
    report["kept_atomic_test_records"] = seeds.kept.get("atomic_test_records", 0)
    report["excluded"] = {k: dict(v) for k, v in sorted(seeds.excluded.items())}

    with (args.out_dir / "seeds.jsonl").open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_json(args.out_dir / "report.json", report)
    write_json(
        args.out_dir / "run_info.json",
        {
            "script": "scripts/stage4_midtrain_seeds.py",
            "script_sha256": sha256_path(Path(__file__)),
            "lib_sha256": sha256_path(Path(__file__).with_name("stage4_midtrain_lib.py")),
            "git": git_state(REPO),
            "args": {k: str(v) for k, v in vars(args).items()},
            "catalog_sha256": {
                "attack": sha256_path(catalogs / "attack" / "enterprise-attack.json"),
                "attack_pre_cutoff": sha256_path(pre_bundle),
                "cwe": sha256_path(catalogs / "cwe" / "cwec_latest.xml"),
                "capec": sha256_path(catalogs / "capec" / "capec_latest.xml"),
            },
            "finished_utc": now_utc(),
            "seconds": round(time.time() - t0, 1),
        },
    )
    print(json.dumps({"kept": report["kept_seeds"], "words": report["kept_words"]}, indent=1))
    print(f"[{time.time() - t0:.0f}s] done", flush=True)


if __name__ == "__main__":
    main()
