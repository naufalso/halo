"""SFT Stage 1 source: catalog gold rows from MITRE ATT&CK 17.1, CWE and CAPEC.

Licences: MITRE ATT&CK Terms of Use, MITRE CWE Terms of Use, MITRE CAPEC Terms of Use
(docs/decisions.md, third-party training data: copying and redistribution allowed with
MITRE's copyright notice kept).

Every ATT&CK fact comes from the last pre-cutoff release (17.1 bundle): techniques and their
names, parents, tactics and platforms, tactics, groups with aliases, software with aliases and
the technique-to-mitigation lists (the label arm's table, scripts/stage4_label_arm.py, built
from the 17.1 bundle as scripts/stage4_postcutoff_labels.py --pre-bundle does). So no
post-cutoff ID (TA0112, T1685 and the like) can appear, and catalog rows agree with the
pre-cutoff relabelled t13 and t14 gold rows. Train-side filters of
scripts/stage4_midtrain_seeds.py: no group descriptions (every group description is t15 test
text), no campaigns, no procedure sentences; CAPEC patterns only when the Stage 3 split rule
keys them train, no dev or test item names them, they are not deprecated and were submitted
before the cutoff (the seeds' capec_train rule); CWE weaknesses only when not deprecated and
submitted before the cutoff; related CAPEC patterns of a CWE are kept only when train.
Replies are short facts (ID, name, links and the leading sentences of a description).

Each entry gets PER_ENTRY phrasings of its kind, chosen by a seeded sha256 ranking
(scaleup_sft1_common.pick); the t14-style mitigation rows reuse the label arm's phrasings,
picks and reply builder unchanged.
"""

from __future__ import annotations

import collections
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from scaleup_sft1_common import first_sentences, la, label_row, msg, pick

from cybercti.catalogs.capec import _local_tag
from cybercti.tasks._attack_items import clean_text

LICENSES = {
    "mitre_attack_17.1": "MITRE ATT&CK Terms of Use",
    "mitre_cwe": "MITRE CWE Terms of Use",
    "mitre_capec": "MITRE CAPEC Terms of Use",
}
PER_ENTRY = 2
ATTACK_ID_RE = re.compile(r"(?<![A-Za-z0-9])(?:TA|T|M|G|S|C)\d{4}(?:\.\d{3})?(?![0-9])")

TEMPLATES: dict[str, list[str]] = {
    "technique_describe": [
        "What is MITRE ATT&CK technique {tid}?",
        "Describe the ATT&CK Enterprise technique {tid}.",
        "Which technique does the ATT&CK ID {tid} refer to?",
        "Explain ATT&CK {tid} briefly: name, tactics and what it covers.",
        "In MITRE ATT&CK Enterprise, what is {tid}?",
    ],
    "technique_id": [
        "What is the MITRE ATT&CK ID of the technique \"{name}\"?",
        "Give the ATT&CK Enterprise technique ID for {name}.",
        "Which ATT&CK ID corresponds to the technique {name}?",
        "I need the ATT&CK technique ID of \"{name}\". What is it?",
    ],
    "technique_tactics": [
        "Which ATT&CK tactics does {tid} ({name}) belong to?",
        "Under which MITRE ATT&CK tactic is the technique {name} ({tid}) listed?",
        "Give the ATT&CK tactic IDs of technique {tid}.",
        "What adversary goal (ATT&CK tactic) does {name} ({tid}) serve?",
    ],
    "tactic_describe": [
        "What is the MITRE ATT&CK tactic {ta}?",
        "Describe ATT&CK Enterprise tactic {ta}.",
        "What does the ATT&CK tactic {name} ({ta}) cover?",
        "Which ATT&CK tactic has the ID {ta}?",
    ],
    "tactic_id": [
        "What is the ATT&CK tactic ID of {name}?",
        "Give the MITRE ATT&CK Enterprise tactic ID for the tactic \"{name}\".",
        "Which TA ID does ATT&CK use for the {name} tactic?",
    ],
    "group_names": [
        "What is the MITRE ATT&CK group {gid}?",
        "Which threat group has the ATT&CK ID {gid}, and what other names does it go by?",
        "Give the name and aliases of ATT&CK group {gid}.",
        "Which names does MITRE ATT&CK list for the group {gid}?",
    ],
    "group_alias": [
        "Which MITRE ATT&CK group is also known as {alias}?",
        "{alias} is a threat group name. Which ATT&CK group ID and primary name does it map to?",
        "What is the ATT&CK group ID of the actor called {alias}?",
    ],
    "software_describe": [
        "What is MITRE ATT&CK software {sid}?",
        "Describe the ATT&CK software entry {sid}.",
        "Which malware or tool has the ATT&CK ID {sid}?",
        "Give the name, type and aliases of ATT&CK software {sid}.",
    ],
    "software_alias": [
        "What is the MITRE ATT&CK software ID of {alias}?",
        "Which ATT&CK software entry covers {alias}?",
        "Give the ATT&CK ID and type (malware or tool) of {alias}.",
    ],
    "cwe_describe": [
        "What is {cid}?",
        "Describe the CWE weakness {cid}.",
        "Which weakness does MITRE CWE list as {cid}?",
        "Explain {cid} briefly: its name, abstraction level and what it covers.",
    ],
    "cwe_id": [
        "What is the CWE ID of the weakness \"{name}\"?",
        "Give the MITRE CWE ID for {name}.",
        "Which CWE entry is named \"{name}\"?",
    ],
    "capec_describe": [
        "What is {cid}?",
        "Describe the CAPEC attack pattern {cid}.",
        "Which attack pattern does MITRE CAPEC list as {cid}, and which weaknesses does it exploit?",
        "Explain {cid} briefly, with its related CWE weaknesses.",
    ],
    "capec_id": [
        "What is the CAPEC ID of the attack pattern \"{name}\"?",
        "Give the MITRE CAPEC ID for {name}.",
        "Which CAPEC entry is named \"{name}\"?",
    ],
}


def join_and(xs: list[str]) -> str:
    if len(xs) <= 1:
        return "".join(xs)
    return ", ".join(xs[:-1]) + " and " + xs[-1]


# ---------------------------------------------------------------------------
# ATT&CK 17.1
# ---------------------------------------------------------------------------


def attack_tables(objects: list[dict], mitre_id, inactive, tactic_tables) -> dict[str, Any]:
    """Active techniques, tactics, groups and software of one bundle (17.1), with names,
    parents, tactic links, platforms, aliases and cleaned descriptions."""
    tactics, _, links = tactic_tables(objects)
    techs, stix_tech = {}, {}
    groups, software = {}, {}
    for o in objects:
        if inactive(o):
            continue
        oid = mitre_id(o)
        if not oid:
            continue
        if o.get("type") == "attack-pattern" and oid.startswith("T"):
            techs[oid] = o
            stix_tech[o["id"]] = oid
        elif o.get("type") == "intrusion-set" and oid.startswith("G"):
            groups[oid] = o
        elif o.get("type") in ("malware", "tool") and oid.startswith("S"):
            software[oid] = o
    parent: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "relationship" and o.get("relationship_type") == "subtechnique-of" and not inactive(o):
            a, b = stix_tech.get(o.get("source_ref", "")), stix_tech.get(o.get("target_ref", ""))
            if a and b:
                parent[a] = b

    def tname(t: str) -> str:
        p = parent.get(t)
        return f"{techs[p]['name']}: {techs[t]['name']}" if p in techs else techs[t]["name"]

    return {
        "techniques": {t: {"name": tname(t), "short_name": o["name"], "parent": parent.get(t),
                           "tactics": list(links.get(t, [])), "platforms": list(o.get("x_mitre_platforms") or []),
                           "description": clean_text(str(o.get("description") or ""))}
                       for t, o in techs.items()},
        "tactics": {ta: {"name": o.get("name", ta), "description": clean_text(str(o.get("description") or ""))}
                    for ta, o in tactics.items()},
        "groups": {g: {"name": o.get("name", g),
                       "aliases": [a for a in dict.fromkeys(o.get("aliases") or []) if a and a != o.get("name")]}
                   for g, o in groups.items()},
        "software": {s: {"name": o.get("name", s), "type": o.get("type"),
                         "aliases": [a for a in dict.fromkeys(o.get("x_mitre_aliases") or []) if a and a != o.get("name")],
                         "platforms": list(o.get("x_mitre_platforms") or []),
                         "description": clean_text(str(o.get("description") or ""))}
                     for s, o in software.items()},
    }


def attack_rows(tab: dict[str, Any], seed: int, per_entry: int = PER_ENTRY) -> list[dict]:
    rows = []
    techs, tactics = tab["techniques"], tab["tactics"]

    def tac_list(t: str) -> list[str]:
        return [f"{ta} {tactics[ta]['name']}" for ta in techs[t]["tactics"] if ta in tactics]

    def add(kind: str, key: str, fmt: dict, reply: str, source: str = "mitre_attack_17.1") -> None:
        for k in pick(seed, f"catalog:{kind}", key, len(TEMPLATES[kind]), per_entry):
            q = TEMPLATES[kind][k].format(**fmt)
            rows.append(label_row([msg("user", q), msg("assistant", reply)],
                                  f"catalog_{kind}:{key}#{k}", f"catalog_{kind}", source, k))

    for t in sorted(techs):
        e = techs[t]
        tl = tac_list(t)
        parts = [f"{t} is the MITRE ATT&CK Enterprise technique \"{e['short_name']}\""]
        if e["parent"] and e["parent"] in techs:
            parts[0] += f", a sub-technique of {e['parent']} {techs[e['parent']]['short_name']}"
        parts[0] += "."
        if tl:
            parts.append(("Tactic: " if len(tl) == 1 else "Tactics: ") + "; ".join(tl) + ".")
        if e["platforms"]:
            parts.append("Platforms: " + ", ".join(e["platforms"]) + ".")
        if e["description"]:
            parts.append(first_sentences(e["description"]))
        add("technique_describe", t, {"tid": t}, " ".join(parts))
        add("technique_id", t, {"name": e["name"]}, f"The ATT&CK Enterprise technique {e['name']} has the ID {t}.")
        if tl:
            add("technique_tactics", t, {"tid": t, "name": e["name"]},
                f"{t} ({e['name']}) belongs to the ATT&CK tactic{'s' if len(tl) > 1 else ''} {join_and(tl)}.")
    for ta in sorted(tactics):
        e = tactics[ta]
        add("tactic_describe", ta, {"ta": ta, "name": e["name"]},
            f"{ta} is the MITRE ATT&CK Enterprise tactic {e['name']}. {first_sentences(e['description'])}".strip())
        add("tactic_id", ta, {"name": e["name"]}, f"The ATT&CK Enterprise tactic {e['name']} has the ID {ta}.")
    for g in sorted(tab["groups"]):
        e = tab["groups"][g]
        al = e["aliases"]
        reply = f"{g} is the MITRE ATT&CK group {e['name']}." + (
            f" ATT&CK also lists it as {join_and(al)}." if al else " ATT&CK lists no other names for it.")
        add("group_names", g, {"gid": g}, reply)
        for a in al:
            for k in pick(seed, "catalog:group_alias", f"{g}:{a}", len(TEMPLATES["group_alias"]), 1):
                q = TEMPLATES["group_alias"][k].format(alias=a)
                rows.append(label_row([msg("user", q), msg("assistant", f"{a} is a name of the MITRE ATT&CK group {g}, {e['name']}.")],
                                      f"catalog_group_alias:{g}:{a}#{k}", "catalog_group_alias", "mitre_attack_17.1", k))
    for s in sorted(tab["software"]):
        e = tab["software"][s]
        parts = [f"{s} is {e['name']}, a {e['type']} in MITRE ATT&CK."]
        if e["aliases"]:
            parts.append(f"Also known as {join_and(e['aliases'])}.")
        if e["platforms"]:
            parts.append("Platforms: " + ", ".join(e["platforms"]) + ".")
        if e["description"]:
            parts.append(first_sentences(e["description"], 240))
        add("software_describe", s, {"sid": s}, " ".join(parts))
        for a in e["aliases"]:
            for k in pick(seed, "catalog:software_alias", f"{s}:{a}", len(TEMPLATES["software_alias"]), 1):
                q = TEMPLATES["software_alias"][k].format(alias=a)
                rows.append(label_row([msg("user", q), msg("assistant", f"{a} is ATT&CK software {s}, {e['name']} ({e['type']}).")],
                                      f"catalog_software_alias:{s}:{a}#{k}", "catalog_software_alias", "mitre_attack_17.1", k))
    return rows


def mitigation_rows(pre_bundle: Path, seed: int) -> tuple[list[dict], dict]:
    """t14-style catalog rows of the label arm (technique -> every mitigation, 3 phrasings), with
    the 17.1 table as scripts/stage4_postcutoff_labels.py --pre-bundle builds it."""
    table, _, tnames, mnames, stats = la.mitigation_table(pre_bundle, "9999-12-31")
    rows = []
    for t in sorted(table):
        reply = la.reply_for(t, tnames[t], sorted(table[t]), mnames)
        for k in la.pick_phrasings(seed, t):
            req = la.PHRASINGS[k].format(tid=t, name=tnames[t])
            rows.append(label_row([msg("user", req), msg("assistant", reply)], f"catalog_mitigations:{t}#{k}",
                                  "catalog_mitigations", "mitre_attack_17.1", k))
    return rows, {"techniques_with_mitigations": len(table), **{k: v for k, v in stats.items() if k != "mitigates_created_after_cutoff"}}


# ---------------------------------------------------------------------------
# CWE and CAPEC (train side, as scripts/stage4_midtrain_seeds.py)
# ---------------------------------------------------------------------------


def cwe_capec_rows(cwe_xml: Path, capec_xml: Path, cutoff: str, split_for, deny: set[str], seed: int, ms,
                   per_entry: int = PER_ENTRY) -> tuple[list[dict], dict]:
    """ms is the scripts/stage4_midtrain_seeds module (XML helpers). split_for is GenContext.split_for."""
    stats: collections.Counter = collections.Counter()
    capec_root = ET.parse(capec_xml).getroot()
    patterns = {f"CAPEC-{int(e.attrib['ID'])}": e for e in capec_root.iter()
                if _local_tag(e.tag) == "Attack_Pattern" and e.attrib.get("ID")}
    capec_train: set[str] = set()
    for cid, e in patterns.items():
        status = e.attrib.get("Status", "")
        if status in ("Deprecated", "Obsolete"):
            stats[f"capec_status_{status.lower()}"] += 1
        elif split_for(cid, None) != "train":
            stats[f"capec_split_{split_for(cid, None)}"] += 1
        elif f"capec:{cid}" in deny:
            stats["capec_denied_by_dev_or_test_item"] += 1
        elif (ms.submission_date(e) or "") >= cutoff and ms.submission_date(e):
            stats["capec_submitted_after_cutoff"] += 1
        else:
            capec_train.add(cid)
    cwe_root = ET.parse(cwe_xml).getroot()
    cwe_names: dict[str, str] = {}
    weak: dict[str, ET.Element] = {}
    for e in cwe_root.iter():
        tag = _local_tag(e.tag)
        if tag in ("Weakness", "Category", "View") and e.attrib.get("ID"):
            cwe_names[f"CWE-{int(e.attrib['ID'])}"] = e.attrib.get("Name", "")
            if tag == "Weakness":
                weak[f"CWE-{int(e.attrib['ID'])}"] = e
    rows = []

    def add(kind: str, key: str, fmt: dict, reply: str, source: str) -> None:
        for k in pick(seed, f"catalog:{kind}", key, len(TEMPLATES[kind]), per_entry):
            rows.append(label_row([msg("user", TEMPLATES[kind][k].format(**fmt)), msg("assistant", reply)],
                                  f"catalog_{kind}:{key}#{k}", f"catalog_{kind}", source, k))

    kept_cwe = 0
    for cid in sorted(weak, key=lambda c: int(c.split("-")[1])):
        e = weak[cid]
        status = e.attrib.get("Status", "")
        if status in ("Deprecated", "Obsolete"):
            stats[f"cwe_status_{status.lower()}"] += 1
            continue
        sd = ms.submission_date(e)
        if not sd or sd >= cutoff:
            stats["cwe_submitted_after_cutoff_or_undated"] += 1
            continue
        kept_cwe += 1
        name = e.attrib.get("Name", "")
        parents = [f"CWE-{int(rw.attrib['CWE_ID'])}" for rw in ms.children_of(ms.child(e, "Related_Weaknesses"), "Related_Weakness")
                   if rw.attrib.get("Nature") == "ChildOf" and rw.attrib.get("View_ID") == "1000"]
        parents = list(dict.fromkeys(parents))
        capecs = [f"CAPEC-{int(r.attrib['CAPEC_ID'])}" for r in ms.children_of(ms.child(e, "Related_Attack_Patterns"), "Related_Attack_Pattern")]
        capecs_train = [c for c in dict.fromkeys(capecs) if c in capec_train]
        stats["cwe_related_capec_not_train_left_out"] += len(set(capecs)) - len(capecs_train)
        parts = [f"{cid} is the CWE weakness \"{name}\" (abstraction: {e.attrib.get('Abstraction', '')})."]
        if parents:
            parts.append("In the research view it is a child of " + join_and([f"{p} {cwe_names.get(p, '')}".strip() for p in parents]) + ".")
        desc = ms.one_line(ms.txt(ms.child(e, "Description")))
        if desc:
            parts.append(first_sentences(desc))
        if capecs_train:
            parts.append("Related CAPEC attack patterns: " + ", ".join(capecs_train[:8]) + ".")
        add("cwe_describe", cid, {"cid": cid}, " ".join(parts), "mitre_cwe")
        add("cwe_id", cid, {"name": name}, f"The CWE weakness \"{name}\" is {cid}.", "mitre_cwe")
    stats["cwe_weaknesses_kept"] = kept_cwe
    for cid in sorted(capec_train, key=lambda c: int(c.split("-")[1])):
        e = patterns[cid]
        name = e.attrib.get("Name", "")
        cwes = list(dict.fromkeys(f"CWE-{int(rw.attrib['CWE_ID'])}" for rw in ms.children_of(ms.child(e, "Related_Weaknesses"), "Related_Weakness")))
        parts = [f"{cid} is the CAPEC attack pattern \"{name}\" (abstraction: {e.attrib.get('Abstraction', '')})."]
        desc = ms.one_line(ms.txt(ms.child(e, "Description")))
        if desc:
            parts.append(first_sentences(desc))
        if cwes:
            parts.append("Related weaknesses: " + "; ".join(f"{c} {cwe_names.get(c, '')}".strip() for c in cwes) + ".")
        add("capec_describe", cid, {"cid": cid}, " ".join(parts), "mitre_capec")
        add("capec_id", cid, {"name": name}, f"The CAPEC attack pattern \"{name}\" is {cid}.", "mitre_capec")
    stats["capec_train_patterns"] = len(capec_train)
    return rows, dict(stats)


def post_cutoff_ids(text: str, allowed: set[str]) -> list[str]:
    """ATT&CK IDs in text that are not active in the pre-cutoff release."""
    return sorted({m.group(0) for m in ATTACK_ID_RE.finditer(text)} - allowed)


def build(pre_bundle: Path, cwe_xml: Path, capec_xml: Path, cutoff: str, split_for, deny: set[str], seed: int,
          ms, per_entry: int = PER_ENTRY) -> tuple[list[dict], dict]:
    objects = json.loads(pre_bundle.read_text(encoding="utf-8"))["objects"]
    tab = attack_tables(objects, ms.mitre_id, ms.inactive, ms.pre_cutoff_tactic_tables)
    allowed = set(tab["techniques"]) | set(tab["tactics"]) | set(tab["groups"]) | set(tab["software"])
    allowed |= {ms.mitre_id(o) for o in objects if o.get("type") == "course-of-action" and not ms.inactive(o) and ms.mitre_id(o)}
    rows = attack_rows(tab, seed, per_entry)
    mrows, mstats = mitigation_rows(pre_bundle, seed)
    crows, cstats = cwe_capec_rows(cwe_xml, capec_xml, cutoff, split_for, deny, seed, ms, per_entry)
    rows += mrows + crows
    keep, dropped, examples = [], collections.Counter(), []
    for r in rows:
        bad = post_cutoff_ids("\n".join(m["content"] for m in r["messages"]), allowed)
        if bad:
            dropped[r["task"]] += 1
            if len(examples) < 20:
                examples.append({"id": r["id"], "ids": bad})
            continue
        keep.append(r)
    stats = {"attack_entries": {k: len(v) for k, v in tab.items()}, "mitigations": mstats, "cwe_capec": cstats,
             "rows_by_kind": dict(sorted(collections.Counter(r["task"] for r in keep).items())),
             "rows_dropped_id_not_in_pre_cutoff_release": dict(dropped),
             "rows_dropped_id_examples": examples, "per_entry": per_entry,
             "licenses": LICENSES}
    return keep, stats
