"""Scale-up v2 knowledge set: deterministic catalog facts for a short low-LR continuation
("knowledge annealing") after the mid-training v2 run, and the continuation mix.

Why: never-solved t12, t13 and t14 items fail mostly from missing catalog knowledge. The
mid-training v2 mix holds catalog facts only as prose rewrites; this set states every fact in
full, in several phrasings, as chat rows of the mid-training format.

Step `build` writes <out>/knowledge/ with knowledge.jsonl (copy a) and knowledge_copy_b.jsonl
(the same facts with other request phrasings and form picks), report.json, decontam_hits.jsonl
and samples.md. Facts come from pre-cutoff catalogs only:
  - ATT&CK Enterprise 17.1 (the last release before the 2025-07-01 cutoff). The
    technique-to-mitigation table is the label arm's (scripts/stage4_label_arm.py
    mitigation_table, the table of the label_arm_t14_precut relabel and of the SFT Stage 1
    catalog_mitigations rows): active techniques and mitigates relations created before the
    cutoff. Tactics are scripts/stage4_midtrain_seeds.py pre_cutoff_tactic_tables, parents
    come from subtechnique-of relations (scaleup_sft1_catalog.attack_tables). No revoked or
    deprecated object, nothing created on or after the cutoff.
  - CAPEC 3.9 (2023-01-24). Patterns are kept only under the capec_train rule of
    scaleup_sft1_catalog.cwe_capec_rows (Stage 3 split train, no dev or test item names them,
    not deprecated or obsolete, submitted before the cutoff).
  - CWE 5.0 (2026-10-28, the pinned file, which is a post-cutoff release): weaknesses only
    when not deprecated or obsolete and submitted before the cutoff, with the name in effect at
    the cutoff (restored from Content_History/Previous_Entry_Name when renamed later). CWE and
    CAPEC links come from CAPEC 3.9 Related_Weaknesses only, in both directions, because the
    CWE 5.0 links carry no dates; CWE-side links that CAPEC 3.9 lacks are counted and left out.
  - Technique to CAPEC: the capec external references of 17.1 techniques plus the ATTACK
    Taxonomy_Mappings of CAPEC 3.9, restricted to active 17.1 techniques and train patterns.
Relation types: technique_mitigations, mitigation_techniques, technique_tactics,
tactic_techniques, technique_subtechniques, subtechnique_parent, cwe_capec, capec_cwe,
technique_capec, capec_technique. Each fact gets --per-fact rows (3 to 5): one prose, one list
and one table reply (forms knowledge_prose, knowledge_list, knowledge_table), plus extra forms
by seeded hash, each with a request phrasing chosen by a seeded sha256 ranking. Copy b uses
the next request phrasings of the ranking and its own form picks.

Checks, as the SFT Stage 1 builder (scripts/scaleup_build_sft_stage1.py) runs them on its
catalog rows: an ID guard (every ATT&CK ID in a row must be active in 17.1 and created before
the cutoff, and no ID created on or after the cutoff in a later bundle may appear; CWE and
CAPEC IDs must be in the kept sets); word 13-grams of every paragraph against every benchmark
and CTI test file (scripts/stage4_assemble_sft.py Against, 13-grams shared by 1% or more of the
facts ignored as templates, one document per fact), hits dropped (with --label-exemption,
13-grams made only of a catalog ID and its official name are not hits, the mid-training
filter's rule; rows whose hits are all such labels are counted either way); rows naming a held-out CVE
dropped; rows whose normalised user prompt equals the prompt of a test or benchmark item
dropped; exact duplicates dropped. No MinHash pass: the Stage 1 and assembler checks have
none, and the mid-training MinHash is a near-duplicate pass inside the corpus, which would
remove the intended rephrasings here.

Step `mix` writes <out>/mix/: the knowledge rows of both copies plus replay rows sampled by a
seeded hash from the mid-training v2 mix (--replay-dir), --replay-ratio replay reply tokens
per knowledge reply token (both copies counted), split so that general rows keep
--general-share of the replay reply characters, all ordered by a seeded hash, as shards
midtrain-XXXXX.jsonl, SHA256SUMS and report.json. Replay lines are copied verbatim.

Both steps write to a fresh temporary folder and rename it at the end; they refuse to write
over an existing folder. Run only through Slurm (CPU, prod partition).

Usage:
  python scripts/scaleup_knowledge_set.py build --out outputs/scaleup/knowledge_v1
  python scripts/scaleup_knowledge_set.py mix --out outputs/scaleup/knowledge_v1
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaleup_sft1_catalog as cat
from scaleup_sft1_common import CVE_RE, _load, asm, la, user_text

from cybercti.catalogs.capec import _local_tag
from cybercti.data.dedup import normalize_exact
from cybercti.provenance import code_fingerprint, git_info, sha256_file

MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
DATA = MAIN / "data"
FORMS = ("knowledge_prose", "knowledge_list", "knowledge_table")
ROW_KEYS = ("messages", "reasoning_effort", "id", "source", "source_id", "form", "title", "phrasing",
            "domain", "license")
SRC_ATTACK = "mitre_attack_enterprise_stix"
LICENSES = {
    SRC_ATTACK: "MITRE ATT&CK Terms of Use",
    "mitre_cwe": "MITRE CWE Terms of Use",
    "mitre_capec": "MITRE CAPEC Terms of Use",
    "mitre_capec+mitre_attack": "MITRE CAPEC Terms of Use; MITRE ATT&CK Terms of Use",
}
CWE_RE = re.compile(r"\bCWE-\d+\b")
CAPEC_RE = re.compile(r"\bCAPEC-\d+\b")

# Request phrasings per relation type. {sid} is the subject ID and {sname} its name.
REQUESTS: dict[str, list[str]] = {
    "technique_mitigations": [
        "Which MITRE ATT&CK mitigations address {sid} ({sname})?",
        "List every ATT&CK Enterprise mitigation mapped to technique {sid}, {sname}.",
        "What are all the mitigations that MITRE ATT&CK maps to {sname} ({sid})?",
        "Give the complete set of ATT&CK mitigation IDs and names for {sid} ({sname}).",
        "Which mitigations does ATT&CK Enterprise list for the technique {sname}, {sid}?",
        "How would you mitigate {sid} ({sname}) according to MITRE ATT&CK? Name every mapped mitigation.",
        "For ATT&CK {sid} ({sname}), what is the full mitigation list?",
        "Name all the M-numbered ATT&CK mitigations that apply to {sid}, {sname}.",
    ],
    "mitigation_techniques": [
        "Which ATT&CK Enterprise techniques does mitigation {sid} ({sname}) address?",
        "List every technique and sub-technique that MITRE ATT&CK maps to the mitigation {sid}, {sname}.",
        "What does the ATT&CK mitigation {sname} ({sid}) mitigate? Give all techniques.",
        "Give the complete list of ATT&CK techniques mapped to mitigation {sid} ({sname}).",
        "Which techniques is {sid} ({sname}) mapped to in MITRE ATT&CK Enterprise?",
        "For the ATT&CK mitigation {sid}, {sname}, name every technique it addresses.",
        "What ATT&CK techniques fall under the mitigation {sname} ({sid})?",
    ],
    "technique_tactics": [
        "Which ATT&CK tactics does {sid} ({sname}) belong to?",
        "Under which MITRE ATT&CK Enterprise tactics is {sname} ({sid}) listed?",
        "Give every tactic of the ATT&CK technique {sid}, {sname}.",
        "What adversary goals (ATT&CK tactics) does {sid} ({sname}) serve?",
        "List the ATT&CK tactic IDs and names for {sname} ({sid}).",
        "In MITRE ATT&CK Enterprise, which tactics include {sid} ({sname})?",
        "Which kill chain phases (ATT&CK tactics) is {sid}, {sname}, mapped to?",
    ],
    "tactic_techniques": [
        "Which ATT&CK Enterprise techniques belong to the tactic {sid} ({sname})?",
        "List every technique and sub-technique under the MITRE ATT&CK tactic {sname} ({sid}).",
        "What techniques does ATT&CK list for the {sname} tactic, {sid}?",
        "Give the complete list of ATT&CK techniques in tactic {sid}, {sname}.",
        "Name all the ATT&CK Enterprise techniques that serve the tactic {sname} ({sid}).",
        "Which techniques and sub-techniques does MITRE ATT&CK map to {sid} ({sname})?",
    ],
    "technique_subtechniques": [
        "What are the sub-techniques of ATT&CK technique {sid} ({sname})?",
        "List every sub-technique of {sname} ({sid}) in MITRE ATT&CK Enterprise.",
        "Which sub-techniques does ATT&CK define under {sid}, {sname}?",
        "Give all the sub-technique IDs and names of the ATT&CK technique {sname} ({sid}).",
        "How is {sid} ({sname}) broken down into sub-techniques in ATT&CK Enterprise?",
        "Name the sub-techniques that MITRE ATT&CK lists under {sid} ({sname}).",
    ],
    "subtechnique_parent": [
        "What is the parent technique of the ATT&CK sub-technique {sid} ({sname})?",
        "Which ATT&CK technique is {sid} ({sname}) a sub-technique of?",
        "Give the parent technique ID and name of {sid}, {sname}.",
        "Under which MITRE ATT&CK Enterprise technique does the sub-technique {sname} ({sid}) sit?",
        "{sid} ({sname}) is an ATT&CK sub-technique. What is its parent technique?",
        "Which technique does ATT&CK sub-technique {sid} belong to?",
    ],
    "cwe_capec": [
        "Which CAPEC attack patterns are related to {sid} ({sname})?",
        "List every CAPEC attack pattern that exploits the weakness {sid}, {sname}.",
        "What attack patterns does MITRE CAPEC link to {sid} ({sname})?",
        "Give the CAPEC IDs and names of the attack patterns related to the CWE weakness {sname} ({sid}).",
        "Which CAPEC entries list {sid} ({sname}) as a related weakness?",
        "Name all the CAPEC attack patterns that target {sid}, {sname}.",
    ],
    "capec_cwe": [
        "Which CWE weaknesses are related to the attack pattern {sid} ({sname})?",
        "List every CWE weakness that {sid} ({sname}) exploits.",
        "What weaknesses does MITRE CAPEC link to {sid}, {sname}?",
        "Give the CWE IDs and names related to the CAPEC attack pattern {sname} ({sid}).",
        "Which CWE entries does CAPEC list as related weaknesses of {sid} ({sname})?",
        "Name all the CWE weaknesses behind the attack pattern {sid}, {sname}.",
    ],
    "technique_capec": [
        "Which CAPEC attack patterns map to the ATT&CK technique {sid} ({sname})?",
        "List the CAPEC attack patterns linked to {sname} ({sid}).",
        "What CAPEC entries correspond to ATT&CK {sid}, {sname}?",
        "Give every CAPEC ID and name that MITRE links to the technique {sid} ({sname}).",
        "Which attack patterns in MITRE CAPEC relate to ATT&CK technique {sname} ({sid})?",
    ],
    "capec_technique": [
        "Which ATT&CK techniques does the CAPEC attack pattern {sid} ({sname}) map to?",
        "List the MITRE ATT&CK techniques linked to {sid}, {sname}.",
        "What ATT&CK Enterprise techniques correspond to CAPEC {sid} ({sname})?",
        "Give every ATT&CK technique ID and name that MITRE links to the attack pattern {sname} ({sid}).",
        "Which ATT&CK techniques relate to {sid} ({sname})?",
    ],
}
# Form instructions appended to the request.
SUFFIX: dict[str, list[str]] = {
    "knowledge_prose": ["", " Answer in prose.", " Answer in a short paragraph."],
    "knowledge_list": [" Answer as a list.", " Give the answer as a bulleted list.", " Reply with a list of IDs and names."],
    "knowledge_table": [" Answer with a table.", " Put the answer in a Markdown table.", " Format the answer as a table of IDs and names."],
}
# Reply wording per relation: (noun singular, noun plural, prose lead, list head).
# The lead is formatted with sid, sname, n and noun.
WORDS: dict[str, dict[str, str]] = {
    "technique_mitigations": {"one": "mitigation", "many": "mitigations",
                              "lead": "MITRE ATT&CK Enterprise maps {n} {noun} to {sid} ({sname}):",
                              "head": "ATT&CK mitigations for {sid} ({sname}), {n} in total:"},
    "mitigation_techniques": {"one": "technique", "many": "techniques",
                              "lead": "The ATT&CK mitigation {sid} ({sname}) is mapped to {n} {noun}:",
                              "head": "Techniques that ATT&CK maps to {sid} ({sname}), {n} in total:"},
    "technique_tactics": {"one": "tactic", "many": "tactics",
                          "lead": "In MITRE ATT&CK Enterprise, {sid} ({sname}) belongs to {n} {noun}:",
                          "head": "ATT&CK tactics of {sid} ({sname}), {n} in total:"},
    "tactic_techniques": {"one": "technique or sub-technique", "many": "techniques and sub-techniques",
                          "lead": "MITRE ATT&CK Enterprise lists {n} {noun} under the tactic {sid} ({sname}):",
                          "head": "Techniques and sub-techniques of the tactic {sid} ({sname}), {n} in total:"},
    "technique_subtechniques": {"one": "sub-technique", "many": "sub-techniques",
                                "lead": "MITRE ATT&CK Enterprise defines {n} {noun} under {sid} ({sname}):",
                                "head": "Sub-techniques of {sid} ({sname}), {n} in total:"},
    "subtechnique_parent": {"one": "parent technique", "many": "parent techniques",
                            "lead": "{sid} ({sname}) is a sub-technique of",
                            "head": "Parent technique of the ATT&CK sub-technique {sid} ({sname}):"},
    "cwe_capec": {"one": "CAPEC attack pattern", "many": "CAPEC attack patterns",
                  "lead": "MITRE CAPEC links {n} {noun} to {sid} ({sname}):",
                  "head": "CAPEC attack patterns related to {sid} ({sname}), {n} in total:"},
    "capec_cwe": {"one": "CWE weakness", "many": "CWE weaknesses",
                  "lead": "MITRE CAPEC lists {n} related {noun} for {sid} ({sname}):",
                  "head": "CWE weaknesses related to {sid} ({sname}), {n} in total:"},
    "technique_capec": {"one": "CAPEC attack pattern", "many": "CAPEC attack patterns",
                        "lead": "MITRE links {n} {noun} to the ATT&CK technique {sid} ({sname}):",
                        "head": "CAPEC attack patterns linked to {sid} ({sname}), {n} in total:"},
    "capec_technique": {"one": "ATT&CK technique", "many": "ATT&CK techniques",
                        "lead": "MITRE links {n} {noun} to the attack pattern {sid} ({sname}):",
                        "head": "ATT&CK techniques linked to {sid} ({sname}), {n} in total:"},
}
SOURCE = {
    "technique_mitigations": SRC_ATTACK, "mitigation_techniques": SRC_ATTACK, "technique_tactics": SRC_ATTACK,
    "tactic_techniques": SRC_ATTACK, "technique_subtechniques": SRC_ATTACK, "subtechnique_parent": SRC_ATTACK,
    "cwe_capec": "mitre_capec", "capec_cwe": "mitre_capec",
    "technique_capec": "mitre_capec+mitre_attack", "capec_technique": "mitre_capec+mitre_attack",
}
RELATIONS = list(REQUESTS)


def h(*parts: object) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()


def id_key(x: str) -> tuple:
    """Sort key of catalog IDs: T1003 < T1003.001 < T1005; CWE-79 < CWE-100."""
    m = re.match(r"([A-Z]+)-?(\d+)(?:\.(\d+))?$", x)
    if not m:
        return (x, 0, 0)
    return (m.group(1), int(m.group(2)), int(m.group(3) or 0))


# ---------------------------------------------------------------------------
# Facts
# ---------------------------------------------------------------------------


def attack_facts(objects: list[dict], pre_bundle: Path, cutoff: str, ms) -> tuple[list[dict], dict, dict]:
    """ATT&CK facts of the 17.1 bundle. Returns facts, names of every allowed ATT&CK ID, stats."""
    late = sorted({o.get("type") for o in objects if str(o.get("created") or "")[:10] >= cutoff})
    if late:
        raise SystemExit(f"{pre_bundle}: objects created on or after {cutoff} ({late}); not a pre-cutoff bundle")
    table, _, tnames, mnames, mstats = la.mitigation_table(pre_bundle, cutoff)
    tab = cat.attack_tables(objects, ms.mitre_id, ms.inactive, ms.pre_cutoff_tactic_tables)
    tactics_all, _, links = ms.pre_cutoff_tactic_tables(objects)
    tactics = {ta: o.get("name", ta) for ta, o in tactics_all.items() if str(o.get("created") or "")[:10] < cutoff}
    techs = {t: tnames[t] for t in tnames}  # active, created before the cutoff ("Parent: Sub" names)
    parent = {t: e["parent"] for t, e in tab["techniques"].items() if t in techs and e["parent"] in techs}
    facts: list[dict] = []

    def add(rel: str, sid: str, sname: str, items: list[tuple[str, str]]) -> None:
        if items:
            facts.append({"relation": rel, "sid": sid, "sname": sname, "items": items})

    rev_mit: dict[str, set[str]] = collections.defaultdict(set)
    for t in sorted(table, key=id_key):
        mids = sorted(table[t], key=id_key)
        add("technique_mitigations", t, techs[t], [(m, mnames[m]) for m in mids])
        for m in mids:
            rev_mit[m].add(t)
    for m in sorted(rev_mit, key=id_key):
        add("mitigation_techniques", m, mnames[m], [(t, techs[t]) for t in sorted(rev_mit[m], key=id_key)])
    rev_tac: dict[str, set[str]] = collections.defaultdict(set)
    for t in sorted(techs, key=id_key):
        tas = [ta for ta in links.get(t, []) if ta in tactics]
        add("technique_tactics", t, techs[t], [(ta, tactics[ta]) for ta in tas])
        for ta in tas:
            rev_tac[ta].add(t)
    for ta in sorted(tactics, key=id_key):
        add("tactic_techniques", ta, tactics[ta], [(t, techs[t]) for t in sorted(rev_tac[ta], key=id_key)])
    kids: dict[str, list[str]] = collections.defaultdict(list)
    for t in sorted(parent, key=id_key):
        kids[parent[t]].append(t)
        add("subtechnique_parent", t, techs[t], [(parent[t], techs[parent[t]])])
    for p in sorted(kids, key=id_key):
        add("technique_subtechniques", p, techs[p], [(k, techs[k]) for k in kids[p]])
    names = {**techs, **tactics, **mnames}
    stats = {"techniques_active_pre_cutoff": len(techs), "tactics": len(tactics), "mitigations": len(mnames),
             "techniques_with_mitigations": len(table), "sub_techniques": len(parent),
             "mitigation_table_stats": mstats}
    return facts, names, stats


def cwe_names_at(cwe_xml: Path, cutoff: str, ms) -> tuple[dict[str, str], dict[str, set[str]], dict]:
    """Kept CWE weaknesses (not deprecated or obsolete, submitted before the cutoff) with the name
    in effect at the cutoff, and the CWE-side CAPEC links (for the report only)."""
    stats: collections.Counter = collections.Counter()
    names, side = {}, {}
    for e in ET.parse(cwe_xml).getroot().iter():
        if _local_tag(e.tag) != "Weakness" or not e.attrib.get("ID"):
            continue
        cid = f"CWE-{int(e.attrib['ID'])}"
        if e.attrib.get("Status", "") in ("Deprecated", "Obsolete"):
            stats["cwe_deprecated_or_obsolete"] += 1
            continue
        sd = ms.submission_date(e)
        if not sd or sd >= cutoff:
            stats["cwe_submitted_after_cutoff_or_undated"] += 1
            continue
        name = e.attrib.get("Name", "")
        later = sorted((pn.attrib.get("Date", ""), (pn.text or "").strip())
                       for pn in ms.children_of(ms.child(e, "Content_History"), "Previous_Entry_Name")
                       if pn.attrib.get("Date", "") >= cutoff and (pn.text or "").strip())
        if later:
            name = later[0][1]
            stats["cwe_name_restored_to_pre_cutoff"] += 1
        names[cid] = name
        side[cid] = {f"CAPEC-{int(r.attrib['CAPEC_ID'])}" for r in
                     ms.children_of(ms.child(e, "Related_Attack_Patterns"), "Related_Attack_Pattern")}
    stats["cwe_weaknesses_kept"] = len(names)
    return names, side, dict(stats)


def capec_facts(capec_xml: Path, cwe_xml: Path, cutoff: str, split_for, deny: set[str], ms,
                techs: dict[str, str], objects: list[dict]) -> tuple[list[dict], dict, dict]:
    """CWE <-> CAPEC and technique <-> CAPEC facts. Returns facts, kept IDs with names, stats."""
    stats: collections.Counter = collections.Counter()
    root = ET.parse(capec_xml).getroot()
    if root.attrib.get("Date", "9999") >= cutoff:
        raise SystemExit(f"{capec_xml}: release date {root.attrib.get('Date')} is not before {cutoff}")
    patterns = {f"CAPEC-{int(e.attrib['ID'])}": e for e in root.iter()
                if _local_tag(e.tag) == "Attack_Pattern" and e.attrib.get("ID")}
    train: dict[str, str] = {}
    for cid, e in patterns.items():
        status = e.attrib.get("Status", "")
        sd = ms.submission_date(e)
        if status in ("Deprecated", "Obsolete"):
            stats[f"capec_status_{status.lower()}"] += 1
        elif split_for(cid, None) != "train":
            stats[f"capec_split_{split_for(cid, None)}"] += 1
        elif f"capec:{cid}" in deny:
            stats["capec_denied_by_dev_or_test_item"] += 1
        elif sd and sd >= cutoff:
            stats["capec_submitted_after_cutoff"] += 1
        else:
            train[cid] = e.attrib.get("Name", "")
    stats["capec_train_patterns"] = len(train)
    cwe_names, cwe_side, cstats = cwe_names_at(cwe_xml, cutoff, ms)
    stats.update(cstats)
    pairs: set[tuple[str, str]] = set()  # (CWE, CAPEC) from CAPEC 3.9
    tech_pairs: set[tuple[str, str]] = set()  # (technique, CAPEC)
    for cid, e in patterns.items():
        for rw in ms.children_of(ms.child(e, "Related_Weaknesses"), "Related_Weakness"):
            w = f"CWE-{int(rw.attrib['CWE_ID'])}"
            if cid not in train:
                stats["capec_cwe_links_pattern_not_train"] += 1
            elif w not in cwe_names:
                stats["capec_cwe_links_cwe_not_kept"] += 1
            else:
                pairs.add((w, cid))
        if cid not in train:
            continue
        for tm in ms.children_of(ms.child(e, "Taxonomy_Mappings"), "Taxonomy_Mapping"):
            if tm.attrib.get("Taxonomy_Name") != "ATTACK":
                continue
            eid = ms.one_line(ms.txt(ms.child(tm, "Entry_ID")))
            if not eid:
                continue
            t = eid.upper() if eid.upper().startswith("T") else f"T{eid}"
            if t in techs:
                tech_pairs.add((t, cid))
                stats["technique_capec_links_from_capec"] += 1
            else:
                stats["technique_capec_links_technique_not_active_17.1"] += 1
    for o in objects:
        t = ms.mitre_id(o) if o.get("type") == "attack-pattern" else None
        if not t or t not in techs:
            continue
        for ref in o.get("external_references") or []:
            if ref.get("source_name") == "capec" and ref.get("external_id"):
                c = str(ref["external_id"]).upper()
                if c in train:
                    if (t, c) not in tech_pairs:
                        stats["technique_capec_links_only_in_attack"] += 1
                    tech_pairs.add((t, c))
                else:
                    stats["technique_capec_links_pattern_not_train"] += 1
    stats["cwe_side_links_not_in_capec_3.9_left_out"] = sum(
        1 for w, cs in cwe_side.items() for c in cs if c in train and (w, c) not in pairs)
    stats["cwe_capec_pairs"] = len(pairs)
    stats["technique_capec_pairs"] = len(tech_pairs)
    facts: list[dict] = []
    fwd, rev = collections.defaultdict(set), collections.defaultdict(set)
    for w, c in pairs:
        fwd[w].add(c)
        rev[c].add(w)
    for w in sorted(fwd, key=id_key):
        facts.append({"relation": "cwe_capec", "sid": w, "sname": cwe_names[w],
                      "items": [(c, train[c]) for c in sorted(fwd[w], key=id_key)]})
    for c in sorted(rev, key=id_key):
        facts.append({"relation": "capec_cwe", "sid": c, "sname": train[c],
                      "items": [(w, cwe_names[w]) for w in sorted(rev[c], key=id_key)]})
    tf, tr = collections.defaultdict(set), collections.defaultdict(set)
    for t, c in tech_pairs:
        tf[t].add(c)
        tr[c].add(t)
    for t in sorted(tf, key=id_key):
        facts.append({"relation": "technique_capec", "sid": t, "sname": techs[t],
                      "items": [(c, train[c]) for c in sorted(tf[t], key=id_key)]})
    for c in sorted(tr, key=id_key):
        facts.append({"relation": "capec_technique", "sid": c, "sname": train[c],
                      "items": [(t, techs[t]) for t in sorted(tr[c], key=id_key)]})
    return facts, {**cwe_names, **train}, dict(stats)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


def join_and(xs: list[str]) -> str:
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1]


def md_cell(s: str) -> str:
    return s.replace("|", "\\|")


def reply(fact: dict, form: str) -> str:
    rel, items = fact["relation"], fact["items"]
    w = WORDS[rel]
    n = len(items)
    fmt = {"sid": fact["sid"], "sname": fact["sname"], "n": n, "noun": w["one"] if n == 1 else w["many"]}
    if form == "knowledge_prose":
        body = join_and([f"{i} ({nm})" for i, nm in items])
        return f"{w['lead'].format(**fmt)} {body}."
    head = w["head"].format(**fmt)
    if form == "knowledge_list":
        return head + "\n" + "\n".join(f"- {i}: {nm}" for i, nm in items)
    rows = "\n".join(f"| {i} | {md_cell(nm)} |" for i, nm in items)
    return f"{head}\n\n| ID | Name |\n|---|---|\n{rows}"


def fact_forms(seed: int, copy: str, key: str, per_fact: int) -> list[str]:
    """Forms of one fact in one copy: every form once, then extra forms by seeded hash."""
    extra = [min(FORMS, key=lambda f: h(seed, "extra_form", copy, key, i, f)) for i in range(per_fact - len(FORMS))]
    return list(FORMS) + extra


def fact_requests(seed: int, copy_index: int, rel: str, key: str, per_fact: int) -> list[int]:
    """Request phrasing indices of one fact: copy a takes the first per_fact of a seeded ranking,
    copy b the next ones (wrapping around)."""
    n = len(REQUESTS[rel])
    order = sorted(range(n), key=lambda i: h(seed, "request", rel, key, i))
    return [order[(copy_index * per_fact + j) % n] for j in range(per_fact)]


def fact_rows(fact: dict, seed: int, copy: str, per_fact: int) -> list[dict]:
    rel, sid = fact["relation"], fact["sid"]
    key = f"{rel}:{sid}"
    ci = "ab".index(copy)
    forms = fact_forms(seed, copy, key, per_fact)
    reqs = fact_requests(seed, ci, rel, key, per_fact)
    rows = []
    for j, (k, form) in enumerate(zip(reqs, forms, strict=True)):
        suf = SUFFIX[form][int(h(seed, "suffix", copy, key, j), 16) % len(SUFFIX[form])]
        q = REQUESTS[rel][k].format(sid=sid, sname=fact["sname"]) + suf
        src = SOURCE[rel]
        rows.append({
            "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": reply(fact, form)}],
            "reasoning_effort": "off",
            "id": f"knowledge:{rel}:{sid}|{form}|{copy}{j}",
            "source": src,
            "source_id": sid,
            "form": form,
            "title": f"{sid} {fact['sname']}",
            "phrasing": k,
            "domain": None,
            "license": LICENSES[src],
        })
    return rows


def relation_of(row: dict) -> str:
    return row["id"].split(":", 2)[1]


def check_row(r: dict) -> str | None:
    if tuple(r) != ROW_KEYS:
        return f"columns {list(r)}"
    if r["reasoning_effort"] != "off" or not isinstance(r["phrasing"], int) or r["domain"] is not None:
        return "reasoning_effort, phrasing or domain"
    m = r["messages"]
    if [x["role"] for x in m] != ["user", "assistant"] or any(set(x) != {"role", "content"} for x in m):
        return "messages must be one user and one assistant turn with role and content"
    if not all(isinstance(x["content"], str) and x["content"].strip() for x in m):
        return "empty turn"
    return None


def id_guard(text: str, allowed_attack: set[str], post_cutoff: set[str], kept_cwe: set[str],
             kept_capec: set[str]) -> list[str]:
    """IDs in a row that break the pre-cutoff rule."""
    bad = set(cat.post_cutoff_ids(text, allowed_attack))
    bad |= {m.group(0) for m in cat.ATTACK_ID_RE.finditer(text)} & post_cutoff
    bad |= set(CWE_RE.findall(text)) - kept_cwe
    bad |= set(CAPEC_RE.findall(text)) - kept_capec
    return sorted(bad)


def post_cutoff_attack_ids(bundles: list[Path], cutoff: str, ms) -> set[str]:
    """ATT&CK IDs of objects created on or after the cutoff in later bundles (T1685, TA0112, ...)."""
    out: set[str] = set()
    for b in bundles:
        if not b.is_file():
            continue
        for o in json.loads(b.read_text(encoding="utf-8"))["objects"]:
            i = ms.mitre_id(o)
            if i and str(o.get("created") or "")[:10] >= cutoff:
                out.add(i)
    return out


def tokens(rows: list[dict]) -> dict:
    allc = sum(len(m["content"]) for r in rows for m in r["messages"])
    rep = sum(len(m["content"]) for r in rows for m in r["messages"] if m["role"] == "assistant")
    return {"rows": len(rows), "chars_all_turns": allc, "chars_replies": rep, "tokens_est_all_turns": allc // 4,
            "tokens_est_replies": rep // 4}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def fresh_dir(final: Path) -> Path:
    if final.exists():
        raise SystemExit(f"{final} exists; not overwriting")
    tmp = final.with_name(f".{final.name}.tmp-{os.environ.get('SLURM_JOB_ID', os.getpid())}")
    if tmp.exists():
        raise SystemExit(f"{tmp} exists; not overwriting")
    tmp.mkdir(parents=True)
    return tmp


def by(rows: list[dict], fn) -> dict:
    return dict(sorted(collections.Counter(fn(r) for r in rows).items()))


def token_table(rows: list[dict], fn) -> dict:
    groups = collections.defaultdict(list)
    for r in rows:
        groups[fn(r)].append(r)
    return {k: tokens(v) for k, v in sorted(groups.items())}


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


def build(args: argparse.Namespace) -> None:
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:.0f}s] {msg}", flush=True)

    if not 3 <= args.per_fact <= 5:
        raise SystemExit("--per-fact must be 3 to 5")
    final = args.out / args.name
    out = fresh_dir(final)
    commit, dirty = git_info()
    ms = _load("midtrain_seeds", "stage4_midtrain_seeds.py")
    objects = json.loads(args.pre_bundle.read_text(encoding="utf-8"))["objects"]
    afacts, attack_names, astats = attack_facts(objects, args.pre_bundle, args.cutoff, ms)
    techs = {k: v for k, v in attack_names.items() if k.startswith("T") and not k.startswith("TA")}
    from cybercti.data.config import GenContext, load_data_config

    ctx = GenContext.from_config(load_data_config(), cutoff_date=args.cutoff, seed=args.seed, raw_dir=DATA / "raw")
    frozen = ms.scan_frozen(args.tasks_dir, args.benchmarks_dir)
    cfacts, cnames, cstats = capec_facts(args.capec_xml, args.cwe_xml, args.cutoff, ctx.split_for, frozen["deny"], ms,
                                        techs, objects)
    facts = afacts + cfacts
    log(f"facts {len(facts)}")
    report: dict[str, Any] = {
        "git_commit": commit, "git_dirty": dirty, "git_code_fingerprint": code_fingerprint(), "seed": args.seed,
        "cutoff": args.cutoff, "per_fact": args.per_fact, "args": {k: str(v) for k, v in vars(args).items()},
        "inputs": {str(p): sha256_file(p) for p in (args.pre_bundle, args.cwe_xml, args.capec_xml)},
        "catalog_versions": {"attack": "Enterprise 17.1 (bundle objects created up to 2025-04-23)",
                             "capec": "3.9 (2023-01-24)", "cwe": "5.0 (2026-10-28), entries and names at the cutoff"},
        "attack": astats, "cwe_capec": cstats,
        "facts_by_relation": by(facts, lambda f: f["relation"]),
        "items_by_relation": {rel: sum(len(f["items"]) for f in facts if f["relation"] == rel) for rel in RELATIONS},
        "licenses": LICENSES,
    }
    # Consistency: the forward mitigation table must equal the SFT Stage 1 catalog_mitigations lists.
    if args.sft_stage1 and args.sft_stage1.is_file():
        want: dict[str, set[str]] = {}
        with open(args.sft_stage1, encoding="utf-8") as fh:
            for line in fh:
                if '"catalog_mitigations' not in line:
                    continue
                r = json.loads(line)
                if r.get("task") != "catalog_mitigations":
                    continue
                t = r["id"].split(":", 1)[1].split("#", 1)[0]
                want[t] = set(re.findall(r"^- (M\d{4}):", r["messages"][-1]["content"], re.MULTILINE))
        have = {f["sid"]: {i for i, _ in f["items"]} for f in facts if f["relation"] == "technique_mitigations"}
        diff = sorted(t for t in set(want) | set(have) if want.get(t) != have.get(t))
        report["sft_stage1_catalog_mitigations_check"] = {
            "file": str(args.sft_stage1), "techniques_in_sft": len(want), "techniques_here": len(have),
            "techniques_differing": len(diff), "examples": diff[:20]}
        log(f"SFT Stage 1 table check: {len(want)} there, {len(have)} here, {len(diff)} differ")

    copies = {c: [r for f in facts for r in fact_rows(f, args.seed, c, args.per_fact)] for c in "ab"}
    rows = copies["a"] + copies["b"]
    report["rows_built"] = {c: len(v) for c, v in copies.items()}
    log(f"rows built {len(rows)}")

    # 1. Schema and ID guard.
    post = post_cutoff_attack_ids(args.later_bundles, args.cutoff, ms)
    allowed = set(attack_names)
    if allowed & post:
        raise SystemExit(f"IDs both pre-cutoff and created after the cutoff: {sorted(allowed & post)[:10]}")
    kept_cwe = {k for k in cnames if k.startswith("CWE-")}
    kept_capec = {k for k in cnames if k.startswith("CAPEC-")}
    removed: dict[int, str] = {}
    guard_ex = []
    for i, r in enumerate(rows):
        err = check_row(r)
        if err:
            raise SystemExit(f"{r['id']}: {err}")
        bad = id_guard("\n".join(m["content"] for m in r["messages"]), allowed, post, kept_cwe, kept_capec)
        if bad:
            removed[i] = "id_guard"
            if len(guard_ex) < 20:
                guard_ex.append({"id": r["id"], "ids": bad})
    report["post_cutoff_ids_in_later_bundles"] = {"count": len(post), "examples": sorted(post, key=id_key)[:20]}
    report["id_guard_examples"] = guard_ex

    # 2. 13-gram check against every benchmark and CTI test file (Stage 1 rule for catalog rows).
    against = asm.Against(args.against)
    report["against"] = {"files": len(against.files), "ngrams": len(against.keys)}
    log(f"13-gram index: {len(against.files)} files")

    def paragraph_grams(r: dict) -> np.ndarray:
        paras = [p for m in r["messages"] for p in re.split(r"\n\s*\n", m["content"]) if p.strip()]
        arrs = [asm.ngrams(p) for p in paras]
        return np.unique(np.concatenate(arrs)) if arrs else np.empty(0, dtype=np.uint64)

    grams = [paragraph_grams(r) for r in rows]
    by_rel = collections.defaultdict(list)
    by_fact = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_rel[relation_of(r)].append(i)
        by_fact[f"{relation_of(r)}:{r['source_id']}"].append(i)
    # SFT-side templates: 13-grams in 1% or more of the facts (one document per fact, all its
    # phrasings and both copies), so the 8 rows of one fact never make its own content a template.
    tpl = asm.doc_freq_templates([np.unique(np.concatenate([grams[i] for i in idxs])) for idxs in by_fact.values()])
    report["sft_side_template_ngrams"] = {"documents": len(by_fact), "ngrams": len(tpl)}
    # Catalog-label 13-grams (an ID with its official name; the mid-training filter's label
    # exemption, scripts/stage4_midtrain_lib.py). Off by default (SFT rule): hits made only of
    # labels are then counted; with --label-exemption they are not hits.
    mlib = _load("midtrain_lib", "stage4_midtrain_lib.py")
    labels = set(mlib.catalog_label_ngrams(args.catalog_dir).tolist())
    report["label_exemption"] = {"on": args.label_exemption, "label_ngrams": len(labels)}
    hits = []
    label_only = collections.Counter()
    for i, r in enumerate(rows):
        if i in removed:
            continue
        found = {g: fn for g, fn in against.lookup(grams[i]).items() if g not in tpl}
        if found and set(found) <= labels:
            label_only[relation_of(r)] += 1
        if args.label_exemption:
            found = {g: fn for g, fn in found.items() if g not in labels}
        if found:
            removed[i] = "ngram13"
            text = "\n\n".join(m["content"] for m in r["messages"])
            hits.append({"id": r["id"], "n_shared": len(found), "against": sorted(set(found.values())),
                         "label_only": set(found) <= labels, "spans": asm.shared_spans(text, set(found))})
    report["label_exemption"]["rows_whose_hits_are_all_label_ngrams"] = dict(sorted(label_only.items()))
    log(f"13-gram hits {len(hits)}; rows whose hits are all catalog labels {sum(label_only.values())}")

    # 3. Held-out CVEs named anywhere in the row.
    held_out = {k[4:] for k in frozen["deny"] if k.startswith("cve:")} | frozen["named_cves_test"] | frozen["named_cves_bench"]
    for i, r in enumerate(rows):
        if i not in removed and {m.upper() for m in CVE_RE.findall("\n".join(x["content"] for x in r["messages"]))} & held_out:
            removed[i] = "held_out_cve_named"

    # 4. Exact prompt equal to a test or benchmark prompt (t12, t13 and t14 test reported apart).
    test_prompts: dict[str, set[str]] = {}
    for f in against.files:
        test_prompts[Path(f).name] = {normalize_exact(user_text(it)) for it in read_jsonl(Path(f))}
    prompt_hits = collections.Counter()
    for i, r in enumerate(rows):
        k = normalize_exact(user_text(r))
        for name, ps in test_prompts.items():
            if k in ps:
                prompt_hits[name] += 1
                removed.setdefault(i, "test_prompt_repeated")
    report["test_prompt_check"] = {
        "files": len(test_prompts), "hits_by_file": dict(prompt_hits),
        "t12_t13_t14_test_prompts": {t: len(test_prompts.get(f"{t}_test.jsonl", ())) for t in ("t12", "t13", "t14")},
        "rows_repeating_a_t12_t13_t14_test_prompt": sum(prompt_hits.get(f"{t}_test.jsonl", 0) for t in ("t12", "t13", "t14")),
    }

    # 5. Exact duplicates (normalised prompt and reply).
    seen: set[str] = set()
    for i, r in enumerate(rows):
        if i in removed:
            continue
        key = normalize_exact(user_text(r)) + "\x00" + normalize_exact(r["messages"][-1]["content"])
        if key in seen:
            removed[i] = "exact_duplicate"
        seen.add(key)

    drops = collections.defaultdict(collections.Counter)
    for i, why in removed.items():
        drops[why][relation_of(rows[i])] += 1
    report["drops"] = {k: dict(sorted(v.items())) for k, v in drops.items()}
    kept = {c: [r for i, r in enumerate(rows) if i not in removed and r["id"].rsplit("|", 1)[1][0] == c] for c in "ab"}
    facts_left = {f"{relation_of(r)}:{r['source_id']}" for c in "ab" for r in kept[c]}
    report["facts_with_no_row_left"] = by([f for f in facts if f"{f['relation']}:{f['sid']}" not in facts_left],
                                          lambda f: f["relation"])
    rel_drop_share = {rel: round(sum(v.get(rel, 0) for v in drops.values()) / max(1, len(idx)), 4)
                      for rel, idx in sorted(by_rel.items())}
    report["drop_share_by_relation"] = rel_drop_share
    for c in "ab":
        report[f"copy_{c}"] = {
            "rows_by_form": by(kept[c], lambda r: r["form"]),
            "rows_by_relation": by(kept[c], relation_of),
            "tokens": tokens(kept[c]),
            "tokens_by_form": token_table(kept[c], lambda r: r["form"]),
            "tokens_by_relation": token_table(kept[c], relation_of),
        }
    report["token_note"] = "characters / 4 over message contents, no chat template (an estimate, not a tokenizer count)"
    write_jsonl(out / "knowledge.jsonl", kept["a"])
    write_jsonl(out / "knowledge_copy_b.jsonl", kept["b"])
    write_jsonl(out / "decontam_hits.jsonl", hits)
    sm = ["# Knowledge set samples", "", "One row per relation type and form (copy a).", ""]
    shown = set()
    for r in kept["a"]:
        k = (relation_of(r), r["form"])
        if k in shown or len(r["messages"][-1]["content"]) > 1500:
            continue
        shown.add(k)
        sm += [f"## {k[0]} / {k[1]}", "", f"id `{r['id']}`", "", "**user**: " + r["messages"][0]["content"], "",
               "```", r["messages"][1]["content"], "```", ""]
    (out / "samples.md").write_text("\n".join(sm) + "\n", encoding="utf-8")
    report["outputs"] = {p.name: sha256_file(p) for p in sorted(out.glob("*.jsonl"))}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    out.rename(final)
    log(f"wrote {final}: copy a {len(kept['a'])}, copy b {len(kept['b'])}, drops {({k: sum(v.values()) for k, v in drops.items()})}")


def reply_chars(r: dict) -> int:
    return sum(len(m.get("content") or "") for m in r["messages"] if m["role"] == "assistant")


def select_replay(files: list[Path], budget: dict[str, int], seed: int) -> tuple[list[str], dict]:
    """Replay lines by seeded hash order within each part (corpus, general) until the part's
    reply-character budget is reached. Two passes: sizes, then the chosen lines verbatim."""
    meta = collections.defaultdict(list)  # part -> (hash, chars, file index, line index)
    for fi, f in enumerate(files):
        with open(f, encoding="utf-8") as fh:
            for li, line in enumerate(fh):
                if not line.strip():
                    continue
                r = json.loads(line)
                part = "general" if r.get("form") == "general" else "corpus"
                meta[part].append((h(seed, "kanneal_replay", r["id"]), reply_chars(r), fi, li))
    chosen: set[tuple[int, int]] = set()
    stats = {}
    for part, lst in sorted(meta.items()):
        lst.sort()
        used = n = 0
        for _hx, c, fi, li in lst:
            if used >= budget.get(part, 0):
                break
            chosen.add((fi, li))
            used += c
            n += 1
        stats[part] = {"pool_rows": len(lst), "pool_reply_chars": sum(x[1] for x in lst), "rows": n,
                       "reply_chars": used, "budget_reply_chars": budget.get(part, 0)}
    lines = []
    for fi, f in enumerate(files):
        with open(f, encoding="utf-8") as fh:
            for li, line in enumerate(fh):
                if (fi, li) in chosen:
                    lines.append(line.rstrip("\n"))
    return lines, stats


def mix(args: argparse.Namespace) -> None:
    t0 = time.time()
    kdir = args.out / args.knowledge_name
    final = args.out / args.name
    out = fresh_dir(final)
    commit, dirty = git_info()
    know = read_jsonl(kdir / "knowledge.jsonl") + read_jsonl(kdir / "knowledge_copy_b.jsonl")
    kchars = sum(reply_chars(r) for r in know)
    total = int(args.replay_ratio * kchars)
    budget = {"general": int(args.general_share * total), "corpus": total - int(args.general_share * total)}
    files = sorted(args.replay_dir.glob("midtrain-*.jsonl"))
    if not files:
        raise SystemExit(f"no midtrain-*.jsonl in {args.replay_dir}")
    lines, rstats = select_replay(files, budget, args.seed)
    print(f"[{time.time() - t0:.0f}s] replay rows {len(lines)}", flush=True)
    items = [(h(args.seed, "kanneal_mix", r["id"]), json.dumps(r, ensure_ascii=False)) for r in know]
    ids = {r["id"] for r in know}
    for ln in lines:
        rid = json.loads(ln)["id"]
        if rid in ids:
            raise SystemExit(f"duplicate id {rid}")
        ids.add(rid)
        items.append((h(args.seed, "kanneal_mix", rid), ln))
    items.sort()
    sums = []
    for s in range(0, len(items), args.shard_rows):
        dst = out / f"midtrain-{s // args.shard_rows:05d}.jsonl"
        with open(dst, "w", encoding="utf-8") as fo:
            fo.writelines(x[1] + "\n" for x in items[s:s + args.shard_rows])
        sums.append(f"{sha256_file(dst)}  {dst.name}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    rchars = sum(v["reply_chars"] for v in rstats.values())
    gen_rows = [json.loads(ln) for ln in lines if '"form": "general"' in ln]
    report = {
        "rows": len(items), "rows_knowledge": len(know), "rows_replay": len(lines),
        "knowledge_rows_by_form": by(know, lambda r: r["form"]),
        "knowledge_rows_by_relation": by(know, relation_of),
        "knowledge_reply_chars": kchars, "replay_reply_chars": rchars,
        "tokens_est_replies": {"knowledge": kchars // 4, "replay": rchars // 4, "total": (kchars + rchars) // 4},
        "replay_to_knowledge_ratio": round(rchars / max(1, kchars), 3),
        "replay_ratio_target": args.replay_ratio, "replay": rstats,
        "general_share_of_replay": round(rstats.get("general", {}).get("reply_chars", 0) / max(1, rchars), 4),
        "general_share_of_mix": round(rstats.get("general", {}).get("reply_chars", 0) / max(1, kchars + rchars), 4),
        "general_by_domain": by(gen_rows, lambda r: r.get("domain") or ""),
        "token_note": "characters / 4 over assistant turns (training is on completions only), an estimate, not a "
                      "tokenizer count; the knowledge side counts both copies",
        "seed": args.seed, "git_commit": commit, "git_dirty": dirty,
        "inputs": {"knowledge": {p.name: sha256_file(p) for p in (kdir / "knowledge.jsonl", kdir / "knowledge_copy_b.jsonl")},
                   "replay_dir": str(args.replay_dir),
                   "replay_sha256sums": sha256_file(args.replay_dir / "SHA256SUMS")
                   if (args.replay_dir / "SHA256SUMS").is_file() else None},
        "outputs": sums,
    }
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    out.rename(final)
    print(json.dumps({k: report[k] for k in ("rows", "rows_knowledge", "rows_replay", "tokens_est_replies",
                                             "replay_to_knowledge_ratio", "general_share_of_replay")}), flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="step", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--cutoff", default="2025-07-01")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--per-fact", type=int, default=4, help="rows per fact and copy (3 to 5)")
    b.add_argument("--pre-bundle", type=Path, default=DATA / "raw/catalogs/attack/enterprise-attack-17.1.json")
    b.add_argument("--later-bundles", type=Path, nargs="*",
                   default=[DATA / "raw/catalogs/attack/enterprise-attack-18.0.json",
                            DATA / "raw/catalogs/attack/enterprise-attack.json"])
    b.add_argument("--cwe-xml", type=Path, default=DATA / "raw/catalogs/cwe/cwec_latest.xml")
    b.add_argument("--capec-xml", type=Path, default=DATA / "raw/catalogs/capec/capec_latest.xml")
    b.add_argument("--tasks-dir", type=Path, default=DATA / "processed/stage3/2025-07-01/tasks")
    b.add_argument("--benchmarks-dir", type=Path, default=DATA / "processed/benchmarks")
    b.add_argument("--against", nargs="*", default=asm.DEFAULT_AGAINST)
    b.add_argument("--sft-stage1", type=Path, default=MAIN / "outputs/scaleup/sft_stage1_v3/sft_stage1.jsonl",
                   help="SFT Stage 1 file whose catalog_mitigations lists the forward table must equal")
    b.add_argument("--name", default="knowledge", help="output folder name under --out")
    b.add_argument("--label-exemption", action="store_true",
                   help="leave catalog-label 13-grams (ID with official name) out of the 13-gram check, as the "
                        "mid-training filter does (default: off, the SFT rule)")
    b.add_argument("--catalog-dir", type=Path, default=DATA / "raw/catalogs", help="for the catalog-label 13-grams")
    m = sub.add_parser("mix")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--seed", type=int, default=42)
    m.add_argument("--replay-dir", type=Path, default=MAIN / "outputs/scaleup/midtrain_v2/final/v2d_g30")
    m.add_argument("--replay-ratio", type=float, default=3.0, help="replay reply tokens per knowledge reply token")
    m.add_argument("--general-share", type=float, default=0.3, help="general share of the replay reply characters")
    m.add_argument("--shard-rows", type=int, default=50000)
    m.add_argument("--name", default="mix", help="output folder name under --out")
    m.add_argument("--knowledge-name", default="knowledge", help="knowledge folder name under --out")
    args = ap.parse_args(argv)
    (build if args.step == "build" else mix)(args)


if __name__ == "__main__":
    main()
