"""Tests for the ATT&CK, CAPEC and CWE generators t12 to t17.

A small synthetic STIX bundle and CAPEC/CWE XML cover the logic (masking, merging,
splits, gold formats). When ``$CYBERCTI_RAW_DIR`` (or ``data/raw``) holds the real
catalogs, the same invariants are checked on every real item.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

import pytest

from cybercti.catalogs import CatalogBundle
from cybercti.data.build import check_items
from cybercti.data.config import GenContext
from cybercti.schema import Item
from cybercti.scoring.scorers import score
from cybercti.tasks import _attack_items, t12, t13, t14, t15, t16, t17, t18
from cybercti.tasks._attack_items import (
    capec_records,
    mask_term_map,
    mask_terms,
    names_in_text,
    procedure_records,
)

REPO = Path(__file__).resolve().parents[1]
CUTOFF = "2025-07-01"
GENERATORS = {"t12": t12, "t13": t13, "t14": t14, "t15": t15, "t16": t16, "t17": t17}


def _ctx(raw_dir: Path, seed: int = 42, dev_fraction: float = 0.05) -> GenContext:
    return GenContext(
        cutoff_date=CUTOFF,
        seed=seed,
        split_seed=42,
        dev_fraction=dev_fraction,
        undated_test_fraction=0.10,
        raw_dir=raw_dir,
    )


# Synthetic catalogs -----------------------------------------------------------


def _ref(ext_id: str, kind: str) -> list[dict]:
    return [
        {
            "source_name": "mitre-attack",
            "external_id": ext_id,
            "url": f"https://attack.mitre.org/{kind}/{ext_id.replace('.', '/')}",
        }
    ]


def _obj(stix_type: str, uid: str, ext_id: str, kind: str, name: str, **kw) -> dict:
    return {
        "type": stix_type,
        "id": f"{stix_type}--{uid}",
        "name": name,
        "created": kw.pop("created", "2018-01-01T00:00:00.000Z"),
        "modified": kw.pop("modified", "2024-01-01T00:00:00.000Z"),
        "external_references": _ref(ext_id, kind),
        **kw,
    }


def _rel(
    uid: str, rel_type: str, src: dict, dst: dict, created: str, desc: str = "", **kw
) -> dict:
    out = {
        "type": "relationship",
        "id": f"relationship--{uid}",
        "relationship_type": rel_type,
        "source_ref": src["id"],
        "target_ref": dst["id"],
        "created": f"{created}T00:00:00.000Z",
        "modified": f"{created}T00:00:00.000Z",
        **kw,
    }
    if desc:
        out["description"] = desc
    return out


def _phase(name: str) -> list[dict]:
    return [{"kill_chain_name": "mitre-attack", "phase_name": name}]


def _glink(name: str, gid: str) -> str:
    return f"[{name}](https://attack.mitre.org/groups/{gid})"


def _write_stix(path: Path) -> None:
    ta_exec = _obj(
        "x-mitre-tactic",
        "ta2",
        "TA0002",
        "tactics",
        "Execution",
        x_mitre_shortname="execution",
    )
    ta_pers = _obj(
        "x-mitre-tactic",
        "ta3",
        "TA0003",
        "tactics",
        "Persistence",
        x_mitre_shortname="persistence",
    )
    ta_disc = _obj(
        "x-mitre-tactic",
        "ta7",
        "TA0007",
        "tactics",
        "Discovery",
        x_mitre_shortname="discovery",
    )
    t1059 = _obj(
        "attack-pattern",
        "t1059",
        "T1059",
        "techniques",
        "Command and Scripting Interpreter",
        kill_chain_phases=_phase("execution"),
    )
    t1059_1 = _obj(
        "attack-pattern",
        "t1059-1",
        "T1059.001",
        "techniques",
        "PowerShell",
        kill_chain_phases=_phase("execution"),
        x_mitre_is_subtechnique=True,
    )
    t1053 = _obj(
        "attack-pattern",
        "t1053",
        "T1053",
        "techniques",
        "Scheduled Task/Job",
        kill_chain_phases=_phase("execution") + _phase("persistence"),
    )
    t1053_5 = _obj(
        "attack-pattern",
        "t1053-5",
        "T1053.005",
        "techniques",
        "Scheduled Task",
        kill_chain_phases=_phase("execution") + _phase("persistence"),
        x_mitre_is_subtechnique=True,
    )
    t1082 = _obj(
        "attack-pattern",
        "t1082",
        "T1082",
        "techniques",
        "System Information Discovery",
        kill_chain_phases=_phase("discovery"),
    )
    t_dep = _obj(
        "attack-pattern",
        "tdep",
        "T1999",
        "techniques",
        "Old Technique",
        kill_chain_phases=_phase("execution"),
        x_mitre_deprecated=True,
    )
    m1042 = _obj(
        "course-of-action",
        "m1042",
        "M1042",
        "mitigations",
        "Disable or Remove Feature or Program",
    )
    m1026 = _obj(
        "course-of-action",
        "m1026",
        "M1026",
        "mitigations",
        "Privileged Account Management",
    )
    m1038 = _obj(
        "course-of-action", "m1038", "M1038", "mitigations", "Execution Prevention"
    )
    g1 = _obj(
        "intrusion-set",
        "g1",
        "G0001",
        "groups",
        "Alpha Team",
        aliases=["Alpha Team", "Bravo Bear"],
        description=f"{_glink('Alpha Team', 'G0001')} (also Bravo Bear) ran [Operation Zulu](https://attack.mitre.org/campaigns/C0001) with AlphaRAT. It overlaps with {_glink('Cobalt Group', 'G0002')}.(Citation: Vendor Alpha 2019)",
    )
    g2 = _obj(
        "intrusion-set",
        "g2",
        "G0002",
        "groups",
        "Cobalt Group",
        aliases=["Cobalt Group", "Cobalt Gang"],
        description="Cobalt Group is a financially motivated group that used Cobalt Strike and G0002 tooling.",
        modified="2025-10-01T00:00:00.000Z",
    )
    g_rev = _obj(
        "intrusion-set", "grev", "G0099", "groups", "Revoked Group", revoked=True
    )
    s1 = _obj(
        "malware", "s1", "S0001", "software", "AlphaRAT", x_mitre_aliases=["AlphaRAT"]
    )
    s2 = _obj(
        "tool",
        "s2",
        "S0002",
        "software",
        "Cobalt Strike",
        x_mitre_aliases=["Cobalt Strike"],
    )
    c1 = _obj(
        "campaign",
        "c1",
        "C0001",
        "campaigns",
        "Operation Zulu",
        aliases=["Operation Zulu"],
    )

    objs = [
        ta_exec,
        ta_pers,
        ta_disc,
        t1059,
        t1059_1,
        t1053,
        t1053_5,
        t1082,
        t_dep,
        m1042,
        m1026,
        m1038,
        g1,
        g2,
        g_rev,
        s1,
        s2,
        c1,
    ]
    rels = [
        _rel("mit1", "mitigates", m1042, t1059_1, "2018-01-01"),
        _rel("mit2", "mitigates", m1026, t1053_5, "2018-01-01"),
        _rel("mit3", "mitigates", m1038, t1059, "2018-01-01"),
        _rel("att1", "attributed-to", c1, g1, "2020-01-01"),
        _rel("sw1", "uses", g1, s1, "2019-01-01"),
        _rel("sw2", "uses", g1, s2, "2019-01-01"),
        _rel("sw3", "uses", g2, s2, "2019-01-01"),
    ]
    g1_link = _glink("Alpha Team", "G0001")
    for i in range(8):
        rels.append(
            _rel(
                f"g1pre{i}",
                "uses",
                g1,
                t1059_1,
                f"2019-0{i + 1}-15",
                f"{g1_link} has used PowerShell variant {i} to run payloads.(Citation: Report {i})",
            )
        )
    for i in range(6):
        rels.append(
            _rel(
                f"g1post{i}",
                "uses",
                g1,
                t1053_5,
                f"2025-0{i + 7 if i < 3 else 9}-1{i}",
                f"{g1_link} created a scheduled task number {i} for persistence during Operation Zulu.(Citation: Late {i})",
            )
        )
    rels += [
        # Same text for two techniques of one group: merged into one record.
        _rel(
            "dupA",
            "uses",
            g2,
            t1059_1,
            "2020-05-05",
            "[Cobalt Group](https://attack.mitre.org/groups/G0002) ran <code>whoami</code> through a script.",
        ),
        _rel(
            "dupB",
            "uses",
            g2,
            t1082,
            "2021-05-05",
            "[Cobalt Group](https://attack.mitre.org/groups/G0002) ran <code>whoami</code> through a script.",
        ),
        _rel(
            "mal1",
            "uses",
            s1,
            t1082,
            "2020-02-02",
            "[AlphaRAT](https://attack.mitre.org/software/S0001) collects the OS version (T1082).",
        ),
        _rel(
            "camp1",
            "uses",
            c1,
            t1053_5,
            "2025-08-08",
            "During [Operation Zulu](https://attack.mitre.org/campaigns/C0001), actors used schtasks.",
        ),
        _rel(
            "revoked",
            "uses",
            g1,
            t1059_1,
            "2019-03-03",
            "Revoked relationship text.",
            revoked=True,
        ),
        _rel(
            "deptech", "uses", g1, t_dep, "2019-03-03", "Uses a deprecated technique."
        ),
        _rel("nodesc", "uses", g1, t1082, "2019-03-03"),
    ]
    bundle = {"type": "bundle", "id": "bundle--x", "objects": objs + rels}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle), encoding="utf-8")


_CAPEC_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Attack_Pattern_Catalog xmlns="http://capec.mitre.org/capec-3" xmlns:xhtml="http://www.w3.org/1999/xhtml">
 <Attack_Patterns>
  <Attack_Pattern ID="66" Name="SQL Injection" Status="Draft">
   <Related_Attack_Patterns><Related_Attack_Pattern Nature="ChildOf" CAPEC_ID="248"/></Related_Attack_Patterns>
   <Example_Instances>
    <Example><xhtml:p>An adversary sends a quote to the login form and uses SQL Injection to read the users table, see CAPEC-66 and CWE-89 [REF-1].</xhtml:p>
     <xhtml:div>SELECT * FROM users WHERE name = '' OR 1=1</xhtml:div></Example>
    <Example>A shared example text used by two patterns.</Example>
   </Example_Instances>
   <Related_Weaknesses><Related_Weakness CWE_ID="89"/><Related_Weakness CWE_ID="20"/></Related_Weaknesses>
  </Attack_Pattern>
  <Attack_Pattern ID="248" Name="Command Injection" Status="Stable">
   <Example_Instances><Example>The adversary appends a shell command to a ping parameter.</Example>
    <Example>A shared example text used by two patterns.</Example></Example_Instances>
   <Related_Weaknesses><Related_Weakness CWE_ID="77"/><Related_Weakness CWE_ID="9999"/></Related_Weaknesses>
  </Attack_Pattern>
  <Attack_Pattern ID="7" Name="Blind SQL Injection" Status="Deprecated">
   <Example_Instances><Example>Deprecated example.</Example></Example_Instances>
   <Related_Weaknesses><Related_Weakness CWE_ID="89"/></Related_Weaknesses>
  </Attack_Pattern>
  <Attack_Pattern ID="8" Name="Obsolete Pattern" Status="Obsolete">
   <Example_Instances><Example>Obsolete example.</Example></Example_Instances>
  </Attack_Pattern>
  <Attack_Pattern ID="9" Name="No Weakness Pattern" Status="Draft">
   <Example_Instances><Example>An example whose pattern lists no weaknesses.</Example></Example_Instances>
  </Attack_Pattern>
 </Attack_Patterns>
</Attack_Pattern_Catalog>
"""

_CWE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-7">
 <Weaknesses>
  <Weakness ID="20" Name="Improper Input Validation" Status="Stable"/>
  <Weakness ID="89" Name="SQL Injection Weakness" Status="Stable">
   <Related_Weaknesses><Related_Weakness Nature="ChildOf" CWE_ID="20" View_ID="1000"/></Related_Weaknesses>
  </Weakness>
  <Weakness ID="77" Name="Command Injection Weakness" Status="Deprecated"/>
 </Weaknesses>
</Weakness_Catalog>
"""


@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory) -> Path:
    raw = tmp_path_factory.mktemp("raw")
    _write_stix(raw / "catalogs/attack/enterprise-attack.json")
    (raw / "catalogs/capec").mkdir(parents=True)
    (raw / "catalogs/capec/capec_latest.xml").write_text(_CAPEC_XML, encoding="utf-8")
    (raw / "catalogs/cwe").mkdir(parents=True)
    (raw / "catalogs/cwe/cwec_latest.xml").write_text(_CWE_XML, encoding="utf-8")
    return raw


@pytest.fixture(scope="module")
def synth_items(synth_dir) -> dict[str, list[Item]]:
    ctx = _ctx(synth_dir)
    return {tid: mod.generate(ctx) for tid, mod in GENERATORS.items()}


# Shared invariants (synthetic and real) ---------------------------------------


_ANY_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:TA\d{4}|T\d{4}(?:[./]\d{3})?|M\d{4})(?![0-9])"
)


def _gold_names(task: str, gold: dict, item: Item, attack) -> list[str]:
    if task == "t12":
        return t12.technique_names(
            attack, [gold["technique"], *item.meta.extra["valid_techniques"]]
        )
    if task == "t13":
        return [attack.tactics[t].name for t in gold["tactics"]]
    return [attack.mitigations[m].name for m in gold["mitigations"]]


def _record_key(item: Item) -> str:
    return item.meta.source_id


_SPLIT_RANK = {"train": 0, "dev": 1, "test": 2}
_DOSSIER_LINE_RE = re.compile(r"^s\d+: (.*)$", re.MULTILINE)


def _t18_sentence_records(ctx: GenContext) -> dict[str, set[tuple[str, str]]]:
    """Pre-cutoff dossier sentence -> (record key, record split) of its records."""
    attack = ctx.catalogs.attack
    rel_to_rec = {rid: rec for rec in procedure_records(attack) for rid in rec.rel_ids}
    out: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for rel in attack.group_technique_rels:
        rec = rel_to_rec.get(rel.rel_id)
        if rec is not None and rel.created < ctx.cutoff_date:
            out[t18.clean_procedure_text(rel.description)].add(
                (rec.key, ctx.split_for(rec.key, rec.date))
            )
    return out


def _check_t18_sentence_splits(
    item: Item,
    sentence_records: dict[str, set[tuple[str, str]]],
    split_by_key: dict[str, str],
) -> None:
    """Every sentence of a train or dev dossier is a record of that split in t12-t14."""
    dossier = item.prompt[-1].content.split("Dossier:\n", 1)[1]
    sentences = _DOSSIER_LINE_RE.findall(dossier)
    assert sentences, item.id
    for sentence in sentences:
        records = sentence_records.get(sentence)
        assert records, (item.id, sentence)
        splits = {
            split_by_key.setdefault(f"attack:{key}", rec_split)
            for key, rec_split in records
        }
        assert item.split in splits, (item.id, sentence, splits)


def check_invariants(items_by_task: dict[str, list[Item]], ctx: GenContext) -> None:
    catalogs = ctx.catalogs
    split_by_key: dict[str, str] = {}
    t18_records = _t18_sentence_records(ctx) if "t18" in items_by_task else {}
    for task, items in items_by_task.items():
        check_items(task, items, ctx)
        for item in items:
            # Gold scores 1.0 against its own item, with and without catalogs.
            assert score(item, item.answer, catalogs=catalogs).score == 1.0, item.id
            if task in ("t12", "t13", "t15", "t16"):
                assert score(item, item.answer, catalogs=None).score == 1.0, item.id
            user = item.prompt[-1].content
            assert "Citation" not in user, item.id
            assert "attack.mitre.org" not in user, item.id
            gold = item.parsed_answer()
            if task in ("t12", "t13", "t14"):
                # IDs are always removed; names stay and are flagged.
                for match in _ANY_ID_RE.finditer(user):
                    tok = match.group(0).replace("/", ".").upper()
                    assert tok not in catalogs.attack.techniques, (item.id, tok)
                    assert tok not in catalogs.attack.tactics, (item.id, tok)
                    assert tok not in catalogs.attack.mitigations, (item.id, tok)
                assert not re.search(r"(?:CAPEC|CWE)-\d", user, re.IGNORECASE), item.id
                names = _gold_names(task, gold, item, catalogs.attack)
                assert item.meta.extra["gold_name_in_text"] == bool(
                    names_in_text(user, names)
                ), item.id
            if task == "t12":
                for tid in [gold["technique"], *item.meta.extra["valid_techniques"]]:
                    assert tid not in user, item.id
            if task == "t13":
                for ta in gold["tactics"]:
                    assert ta not in user
            if task == "t14":
                assert (
                    gold["mitigations"] == sorted(gold["mitigations"])
                    and gold["mitigations"]
                )
                for mid in gold["mitigations"]:
                    assert mid not in user
            if task == "t15":
                assert len(gold["groups"]) == 1
                if (
                    item.split == "test"
                    and item.meta.extra["kind"] == "procedure_bundle"
                ):
                    assert item.meta.date >= ctx.cutoff_date
                for alias in item.meta.extra["gold_aliases"]:
                    hits = re.findall(
                        rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])",
                        user,
                        re.IGNORECASE,
                    )
                    # Only a shared tool name (Cobalt Strike) may keep a stem visible.
                    for m in re.finditer(
                        rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])",
                        user,
                        re.IGNORECASE,
                    ):
                        assert (
                            user[m.start() :]
                            .lower()
                            .startswith(alias.lower() + " strike")
                        ), (
                            item.id,
                            alias,
                            hits,
                        )
            if task == "t16":
                assert not re.search(r"CAPEC-?\d", user), item.id
                assert gold["capec"] not in user
            if task == "t17":
                assert not re.search(r"CWE-?\d", user), item.id
                assert gold["cwe"] and gold["cwe"] == sorted(
                    gold["cwe"], key=lambda c: int(c.split("-")[1])
                )
            if task in ("t16", "t17"):
                # A text shared by several patterns takes the strictest owner split.
                owners = (
                    [gold["capec"], *item.meta.extra["valid_capecs"]]
                    if task == "t16"
                    else item.meta.extra["capec_ids"]
                )
                assert item.split == max(
                    (ctx.split_for(c, None) for c in owners), key=_SPLIT_RANK.get
                ), item.id
            if task == "t18":
                if item.split != "test":
                    _check_t18_sentence_splits(item, t18_records, split_by_key)
                continue
            if task == "t15" and item.meta.extra["kind"] == "procedure_bundle":
                # A bundled sentence sits in the split t12 gives it.
                for key in item.meta.extra["record_keys"]:
                    assert (
                        split_by_key.setdefault(f"attack:{key}", item.split)
                        == item.split
                    ), key
                continue
            if task == "t15":
                continue
            # One record, one split, across tasks.
            key = (
                f"{'capec' if task in ('t16', 't17') else 'attack'}:{_record_key(item)}"
            )
            assert split_by_key.setdefault(key, item.split) == item.split, (task, key)


# Synthetic tests ---------------------------------------------------------------


def test_mask_term_map_longest_first_plural_and_protect() -> None:
    text, found = mask_terms(
        "Uses scheduled tasks and a Scheduled Task/Job.",
        ["Scheduled Task", "Scheduled Task/Job"],
        "[X]",
    )
    assert text == "Uses [X] and a [X]."
    assert found == ["Scheduled Task", "Scheduled Task/Job"]
    text, found = mask_term_map(
        "Cobalt used Cobalt Strike.", {"Cobalt": "[G]", "Cobalt Strike": None}
    )
    assert text == "[G] used Cobalt Strike."
    assert found == ["Cobalt"]
    assert (
        mask_terms("AUDITPOL disables Audit.", ["Audit"], "[M]")[0]
        == "AUDITPOL disables [M]."
    )
    # "_" is a word character by default; alnum_boundaries lets a term touch it.
    note = "Dropped !READ_ME_MEDUSA!!!.txt and Cobalt_Strike_beacon."
    terms = {"Medusa": "[G]", "Cobalt": "[G]", "Cobalt Strike": None}
    assert mask_term_map(note, terms)[0] == note
    assert mask_term_map(note, terms, alnum_boundaries=True) == (
        "Dropped !READ_ME_[G]!!!.txt and [G]_Strike_beacon.",
        ["Cobalt", "Medusa"],
    )
    assert mask_term_map("Cobalt used Cobalt Strike.", terms, alnum_boundaries=True)[
        0
    ] == ("[G] used Cobalt Strike.")


def test_names_in_text_skips_generic_technique_names() -> None:
    # T1588.002 "Tool" and T1053.002 "At" are common words, as in t07 to t09.
    text = "The group used a tool at night to run PowerShell."
    assert names_in_text(text, ["Tool", "At", "PowerShell"]) == ["PowerShell"]
    assert names_in_text(text, ["Tool", "At"]) == []


def test_t15_mask_reaches_names_next_to_underscores(synth_dir) -> None:
    attack = CatalogBundle.load_default(synth_dir / "catalogs").attack
    users = t15.software_users(attack)
    alpha = t15.build_group_mask(attack, "G0001", users)
    text, stats = t15.mask_group_text("Left !READ_ME_ALPHA!!!.txt behind.", alpha)
    assert text == "Left !READ_ME_[GROUP]!!!.txt behind."
    assert stats["masked_terms"] == ["Alpha"]
    # The shared tool keeps its name; the stem next to "_" is still masked.
    cobalt = t15.build_group_mask(attack, "G0002", users)
    text, _ = t15.mask_group_text("Cobalt Gang ran Cobalt Strike as cobalt_x.", cobalt)
    assert text == "[GROUP] ran Cobalt Strike as [GROUP]_x."


def test_capec_shared_example_takes_strictest_owner_split(synth_dir) -> None:
    capec = CatalogBundle.load_default(synth_dir / "catalogs").capec
    shared = "A shared example text used by two patterns."

    def by_text(recs):
        return {r.text: r for r in recs}

    # CAPEC-66 owns it first; CAPEC-248 in test moves the key there.
    rec = by_text(
        capec_records(capec, lambda k, d: "test" if k == "CAPEC-248" else "train")
    )[shared]
    assert (rec.key, rec.example_index) == ("CAPEC-248", 2)
    assert rec.capec_ids == ("CAPEC-66", "CAPEC-248")  # gold stays the first owner
    # Ties keep the first owner, and no split function keeps the old key.
    tie = by_text(capec_records(capec, lambda k, d: "dev"))[shared]
    assert (tie.key, tie.example_index) == ("CAPEC-66", 2)
    assert by_text(capec_records(capec))[shared].key == "CAPEC-66"


def test_t18_dossiers_follow_record_splits(synth_dir) -> None:
    # A large dev fraction mixes train and dev records within one group.
    ctx = _ctx(synth_dir, dev_fraction=0.5)
    items = {"t12": t12.generate(ctx), "t18": t18.generate(ctx)}
    check_invariants(items, ctx)
    splits = {i.split for i in items["t18"]}
    assert {"train", "dev", "test"} <= splits, splits
    stage1 = t18.generate_t18_items(
        ctx.catalogs.attack, split="test", cutoff_date=CUTOFF, seed=42
    )
    assert [i.prompt for i in stage1] == [
        i.prompt for i in items["t18"] if i.split == "test"
    ]


def test_catalog_extension_is_additive(synth_dir) -> None:
    attack = CatalogBundle.load_default(synth_dir / "catalogs").attack
    # The old group relationship list is unchanged: group sources only, revoked and
    # deprecated skipped, no description -> skipped.
    assert {r.group_id for r in attack.group_technique_rels} == {"G0001", "G0002"}
    assert len(attack.group_technique_rels) == 8 + 6 + 2
    kinds = {r.source_type for r in attack.procedure_rels}
    assert kinds == {"intrusion-set", "malware", "campaign"}
    assert "relationship--revoked" not in {r.rel_id for r in attack.procedure_rels}
    assert attack.campaign_group_ids == {"C0001": frozenset({"G0001"})}
    assert attack.group_software_ids["G0002"] == frozenset({"S0002"})
    capec = CatalogBundle.load_default(synth_dir / "catalogs").capec
    assert capec.patterns["CAPEC-66"].related_weaknesses == ("CWE-89", "CWE-20")
    assert "SELECT" in capec.patterns["CAPEC-66"].examples[0].split("\n")[1]


def test_generators_are_deterministic(synth_dir, synth_items) -> None:
    ctx = _ctx(synth_dir)
    for tid, mod in GENERATORS.items():
        _attack_items.procedure_records.cache_clear()
        _attack_items._capec_records_by_text.cache_clear()
        again = mod.generate(_ctx(synth_dir))
        assert [i.to_jsonl_line() for i in again] == [
            i.to_jsonl_line() for i in synth_items[tid]
        ]
    # A new sampling seed never moves a record to another split.
    other = {tid: mod.generate(ctx.with_seed(7)) for tid, mod in GENERATORS.items()}
    for tid in ("t12", "t13", "t14", "t16", "t17"):
        assert [(i.id, i.split) for i in other[tid]] == [
            (i.id, i.split) for i in synth_items[tid]
        ]


def test_synthetic_invariants(synth_dir, synth_items) -> None:
    check_invariants(synth_items, _ctx(synth_dir))


def test_t12_merges_duplicates_and_removes_ids(synth_items) -> None:
    items = synth_items["t12"]
    dup = [i for i in items if "whoami" in i.prompt[1].content]
    assert len(dup) == 1
    assert dup[0].parsed_answer() == {"technique": "T1059.001"}
    assert dup[0].meta.extra["valid_techniques"] == ["T1082"]
    assert dup[0].meta.date == "2020-05-05"
    assert "`whoami`" in dup[0].prompt[1].content
    ps = next(i for i in items if "variant 0" in i.prompt[1].content)
    assert "PowerShell" in ps.prompt[1].content
    assert ps.meta.extra["gold_name_in_text"] is True
    assert ps.meta.extra["gold_names_found"] == ["PowerShell"]
    assert "Alpha Team has used" in ps.prompt[1].content
    mal = next(i for i in items if "OS version" in i.prompt[1].content)
    assert "T1082" not in mal.prompt[1].content and "([ID])" in mal.prompt[1].content
    assert mal.meta.extra["removed_id_count"] == 1
    assert mal.meta.extra["gold_name_in_text"] is False
    test_items = [i for i in items if i.split == "test"]
    assert test_items and all(
        i.meta.date >= CUTOFF and i.meta.train_ok is False for i in test_items
    )
    assert all(i.meta.train_ok for i in items if i.split != "test")


def test_t13_t14_drop_disagreeing_and_unmitigated(synth_items) -> None:
    t13_text = [i.prompt[1].content for i in synth_items["t13"]]
    assert not any("whoami" in t for t in t13_text)  # TA0002 vs TA0007: dropped
    t14_text = [i.prompt[1].content for i in synth_items["t14"]]
    assert not any("OS version" in t for t in t14_text)  # T1082 has no mitigations
    task = [
        i
        for i in synth_items["t13"]
        if "scheduled task number 0" in i.prompt[1].content.lower()
    ]
    assert task and task[0].parsed_answer() == {"tactics": ["TA0002", "TA0003"]}
    assert "persistence" in task[0].prompt[1].content.lower()
    assert task[0].meta.extra["gold_names_found"] == ["Persistence"]
    ps = next(i for i in synth_items["t14"] if "variant 1" in i.prompt[1].content)
    assert ps.parsed_answer() == {"mitigations": ["M1042"]}
    assert ps.meta.extra["parent_mitigations"] == ["M1038"]
    assert ps.meta.extra["technique"] == "T1059.001"


def test_t15_masks_group_aliases_campaigns_and_keeps_shared_tools(synth_items) -> None:
    items = synth_items["t15"]
    desc = {
        i.meta.extra["group_id"]: i
        for i in items
        if i.meta.extra["kind"] == "description"
    }
    alpha = desc["G0001"].prompt[1].content
    assert "Alpha Team" not in alpha and "Bravo" not in alpha and "Zulu" not in alpha
    assert "[GROUP]" in alpha and "[CAMPAIGN]" in alpha and "AlphaRAT" in alpha
    assert "Cobalt Group" in alpha  # another group's name stays
    assert desc["G0001"].meta.extra["unique_software_mentioned"] == ["AlphaRAT"]
    cobalt = desc["G0002"].prompt[1].content
    assert "Cobalt Strike" in cobalt and "G0002" not in cobalt
    assert cobalt.startswith("Threat group profile:\n[GROUP] is")
    # Descriptions are dated by the group's modified day, not created.
    assert desc["G0002"].meta.date == "2025-10-01" and desc["G0002"].split == "test"
    assert desc["G0002"].meta.extra["group_created"] == "2018-01-01"
    assert desc["G0001"].meta.date == "2024-01-01" and desc["G0001"].split != "test"
    bundles = [i for i in items if i.meta.extra["kind"] == "procedure_bundle"]
    assert {(i.split, len(i.meta.extra["record_keys"])) for i in bundles} >= {
        ("test", 6)
    }
    test_bundle = next(i for i in bundles if i.split == "test")
    assert test_bundle.meta.date == "2025-09-15"
    assert "Operation Zulu" not in test_bundle.prompt[1].content
    for item in items:
        assert score(item, json.dumps({"groups": ["Bravo Bear"]})).score == (
            1.0 if item.meta.extra["group_id"] == "G0001" else 0.0
        )
        assert score(item, json.dumps({"groups": ["x", "y", "z", "w"]})).score == 0.0


def test_t16_t17_capec(synth_items) -> None:
    t16_items = {i.id.split("_", 2)[2]: i for i in synth_items["t16"]}
    assert set(t16_items) == {
        "CAPEC-66_ex1",
        "CAPEC-66_ex2",
        "CAPEC-248_ex1",
        "CAPEC-9_ex1",
    }
    sql = t16_items["CAPEC-66_ex1"]
    user = sql.prompt[1].content
    assert (
        "SQL Injection" not in user
        and "[ATTACK PATTERN]" in user
        and "[REF-" not in user
    )
    assert "\nSELECT" in user
    shared = t16_items["CAPEC-66_ex2"]
    assert shared.meta.extra["valid_capecs"] == ["CAPEC-248"]
    assert score(shared, json.dumps({"capec": "CAPEC-248"})).score == 1.0
    t17_items = {i.id.split("_", 2)[2]: i for i in synth_items["t17"]}
    # CWE-77 is deprecated and CWE-9999 unknown, so CAPEC-248 has no CWE left; the
    # shared text then has two different CWE sets and is dropped; CAPEC-9 has none.
    assert set(t17_items) == {"CAPEC-66_ex1"}
    assert t17_items["CAPEC-66_ex1"].parsed_answer() == {"cwe": ["CWE-20", "CWE-89"]}
    assert t17_items["CAPEC-66_ex1"].split == sql.split


# Real catalogs -----------------------------------------------------------------


def _real_raw_dir() -> Path | None:
    env = os.environ.get("CYBERCTI_RAW_DIR")
    for cand in ([Path(env)] if env else []) + [REPO / "data/raw"]:
        if (cand / "catalogs/attack/enterprise-attack.json").exists() and (
            cand / "catalogs/capec/capec_latest.xml"
        ).exists():
            return cand
    return None


REAL_RAW = _real_raw_dir()


@pytest.mark.skipif(REAL_RAW is None, reason="real ATT&CK/CAPEC catalogs not found")
def test_real_catalog_items() -> None:
    ctx = _ctx(REAL_RAW)
    items = {tid: mod.generate(ctx) for tid, mod in GENERATORS.items()}
    items["t18"] = t18.generate(ctx)
    check_invariants(items, ctx)
    counts = {tid: defaultdict(int) for tid in items}
    for tid, rows in items.items():
        for item in rows:
            counts[tid][item.split] += 1
    for tid in ("t12", "t13", "t14"):
        assert counts[tid]["train"] > 5000 and counts[tid]["test"] > 1000, (
            tid,
            counts[tid],
        )
    assert counts["t15"]["test"] > 20
    assert counts["t16"]["train"] > 200 and counts["t17"]["train"] > 150
    t15_test = [
        i
        for i in items["t15"]
        if i.split == "test" and i.meta.extra["kind"] == "procedure_bundle"
    ]
    assert all(5 <= len(i.meta.extra["record_keys"]) <= 10 for i in t15_test)


def test_record_before_drops_post_cutoff_relationships() -> None:
    from dataclasses import dataclass

    from cybercti.tasks._attack_items import ProcedureRecord, record_before

    @dataclass(frozen=True)
    class _Rel:
        rel_id: str
        technique_id: str
        created: str

    rels = (
        _Rel("relationship--a", "T1059", "2024-01-01"),
        _Rel("relationship--b", "T1105", "2025-09-22"),
    )
    rec = ProcedureRecord(
        key="relationship--a",
        date="2024-01-01",
        text="x",
        raw="x",
        source_type="intrusion-set",
        source_id="g",
        source_name="G",
        technique_ids=("T1059", "T1105"),
        rel_ids=("relationship--a", "relationship--b"),
        rels=rels,  # type: ignore[arg-type]
    )
    out = record_before(rec, "2025-07-01")
    assert out.technique_ids == ("T1059",) and out.rel_ids == ("relationship--a",)
    assert out.key == rec.key and out.date == rec.date
    assert record_before(rec, "2026-01-01") is rec
