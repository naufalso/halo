"""Tests for the t20 (CTI NER) and t21 (catalog MCQ) generators and their overlap checks.

All inputs are small synthetic fixtures written to ``tmp_path``; no real data is read.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from cybercti.data.build import check_items
from cybercti.data.config import GenContext
from cybercti.schema import Item
from cybercti.scoring.scorers import score
from cybercti.tasks import t20, t21, validate_item

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


build_script = _load_script("scaleup_build_t20_t21")
bench_script = _load_script("build_cti_extraction_benchmarks")

CUTOFF = "2025-07-01"


def make_ctx(raw: Path) -> GenContext:
    return GenContext(
        cutoff_date=CUTOFF,
        seed=42,
        split_seed=42,
        dev_fraction=0.05,
        undated_test_fraction=0.10,
        raw_dir=raw,
    )


# t20 fixtures ------------------------------------------------------------------------

CYNER_TRAIN = [
    [("Emotet", "B-Malware"), ("spreads", "O"), ("through", "O"), ("phishing", "O"), ("emails", "O"), (".", "O")],
    [("APT28", "B-Organization"), ("exploited", "O"), ("CVE-2017-0199", "B-Vulnerability"), ("in", "O"),
     ("Microsoft", "B-System"), ("Office", "I-System"), (".", "O")],
    [("The", "O"), ("dropper", "O"), ("contacts", "O"), ("evil.example.com", "B-Indicator"), (".", "O")],
    [("Emotet", "B-Malware"), ("Shared", "O"), ("sentence", "O"), ("in", "O"), ("both", "O"), ("files", "O"), (".", "O")],
] + [
    [("Nothing", "O"), ("to", "O"), ("see", "O"), (f"here{i}", "O"), (".", "O")] for i in range(8)
]
CYNER_VALID = [
    [("Emotet", "B-Malware"), ("Shared", "O"), ("sentence", "O"), ("in", "O"), ("both", "O"), ("files", "O"), (".", "O")],
    [("TrickBot", "B-Malware"), ("loads", "O"), ("modules", "O"), (".", "O")],
]


def write_conll(path: Path, sents: list[list[tuple[str, str]]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join("\n".join(f"{t}\t{g}" for t, g in s) for s in sents) + "\n", encoding="utf-8")


def write_ner_raw(raw: Path) -> None:
    cti = raw / "scaleup" / "cti"
    write_conll(cti / "cyner" / "train.txt", CYNER_TRAIN)
    write_conll(cti / "cyner" / "valid.txt", CYNER_VALID)
    azerg = []
    for i in range(30):
        native = i % 3 == 0
        azerg.append(
            {
                "paragraph": f"Passage {i}: GravityRAT {i} contacted the server of Group{i} in Ruritania.",
                "entities": [
                    {"name": f"GravityRAT {i}", "type": "MALWARE"},
                    {"name": "Ruritania", "type": "LOCATION"},
                ],
                "record_id": f"train:{i:04d}",
                "source_dataset": "AZERG Data" if native else "AnnoCTRPlus",
                "passage_sha256": f"sha{i}",
            }
        )
    (cti / "azerg" / "consolidated").mkdir(parents=True)
    (cti / "azerg" / "consolidated" / "train.json").write_text(json.dumps(azerg), encoding="utf-8")
    (cti / "annoctr_cc_by_sa").mkdir(parents=True)
    for split in ("train", "dev"):
        rows = [
            {
                "id": f"vendor_2021-01-0{d}_report__s{s:04d}",
                "tokens": ["Lazarus", "targeted", "banks", "in", "Ruritania", split, str(d), str(s)],
                "all_tags": ["B-GROUP", "O", "B-SECTOR", "O", "B-LOC", "O", "O", "O"],
            }
            for d in range(1, 4)
            for s in range(3)
        ]
        (cti / "annoctr_cc_by_sa" / f"{split}.json").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )


def test_t20_decoder_and_prompt_match_benchmark_builder() -> None:
    tokens = ["Super", "Mario", "Run", "uses", "DroidJack", "RAT", "on", "Android", "."]
    tags = ["B-Malware", "I-Malware", "I-Malware", "O", "S-Malware", "B-System", "O", "E-System", "O"]
    assert t20.decode_bio_entities(tokens, tags) == bench_script._decode_bio_bmes_entities(tokens, tags)
    text = "A\tB-X\nb\tI-X\n\nc\tO\nd\tO\ne\tO\n"
    assert t20.parse_conll_sentences(text) == bench_script._parse_conll_sentences(text)
    assert t20.SYSTEM_PROMPT == bench_script.NER_SYSTEM_PROMPT


def test_t20_generate_is_deterministic_and_gold_scores_full(tmp_path: Path) -> None:
    write_ner_raw(tmp_path)
    ctx = make_ctx(tmp_path)
    items = t20.generate(ctx)
    again = t20.generate(ctx)
    assert [i.to_jsonl_line() for i in items] == [i.to_jsonl_line() for i in again]
    check_items("t20", items, ctx)
    assert {i.split for i in items} <= {"train", "dev"}
    for item in items:
        validate_item(item)
        result = score(item, item.answer)
        assert result.score == 1.0 and not result.parse_failed
    # A wrong type gets partial or no credit, so the scorer is really comparing.
    item = next(i for i in items if json.loads(i.answer)["entities"])
    wrong = {"entities": [{"text": e["text"], "type": "Other"} for e in json.loads(item.answer)["entities"]]}
    assert score(item, json.dumps(wrong)).score == 0.0


def test_t20_prompt_shape_matches_benchmark_items(tmp_path: Path) -> None:
    write_ner_raw(tmp_path)
    item = next(i for i in t20.generate(make_ctx(tmp_path)) if i.meta.source == "cyner")
    user = item.prompt[1].content
    assert item.prompt[0].role == "system" and item.prompt[1].role == "user"
    assert user.startswith("Entity types: Indicator, Malware, Organization, System, Vulnerability\n")
    assert 'Output JSON format: {"entities": [{"text": "...", "type": "..."}]}\n\nText:\n' in user


def test_t20_dev_text_never_in_train_and_empty_capped(tmp_path: Path) -> None:
    write_ner_raw(tmp_path)
    items = t20.generate(make_ctx(tmp_path))
    shared = [i for i in items if "Shared sentence" in i.prompt[1].content]
    assert [i.split for i in shared] == ["dev"]
    train_cyner = [i for i in items if i.split == "train" and i.meta.source == "cyner"]
    empty = sum(1 for i in train_cyner if not json.loads(i.answer)["entities"])
    assert empty <= t20.EMPTY_SHARE_MAX * len(train_cyner) + 1e-9
    assert 0 < empty


def test_t20_annoctr_isolation(tmp_path: Path) -> None:
    write_ner_raw(tmp_path)
    ctx = make_ctx(tmp_path)
    permissive = t20.generate(ctx)
    sa = t20.generate_annoctr(ctx)
    assert permissive and sa
    assert {i.meta.source for i in permissive} == {"cyner", "azerg"}
    assert all(i.meta.license in ("MIT", "Apache-2.0") for i in permissive)
    assert all(i.meta.extra.get("source_dataset", "AZERG Data") == "AZERG Data" for i in permissive)
    assert {i.meta.source for i in sa} == {"annoctr", "azerg_annoctrplus"}
    assert all(i.meta.license == "CC-BY-SA-4.0" for i in sa)
    assert not {i.id for i in permissive} & {i.id for i in sa}


def test_t20_unknown_entity_type_fails(tmp_path: Path) -> None:
    write_conll(tmp_path / "x.txt", [[("Emotet", "B-Weird"), ("is", "O"), ("bad", "O")]])
    with pytest.raises(ValueError, match="not in"):
        t20.cyner_records(tmp_path / "x.txt", "train")


# t21 fixtures ------------------------------------------------------------------------

TACTICS = [
    ("TA0001", "Initial Access", "initial-access"),
    ("TA0002", "Execution", "execution"),
    ("TA0003", "Persistence", "persistence"),
    ("TA0005", "Defense Evasion", "defense-evasion"),
    ("TA0007", "Discovery", "discovery"),
]


def _obj(kind: str, ext_id: str | None, name: str, created: str = "2020-01-01T00:00:00Z", **kw) -> dict:
    o = {"type": kind, "id": f"{kind}--{ext_id or name}", "created": created, "modified": created, "name": name}
    if ext_id:
        o["external_references"] = [{"source_name": "mitre-attack", "external_id": ext_id}]
    o.update(kw)
    return o


def _rel(rtype: str, src: str, tgt: str, created: str = "2020-01-01T00:00:00Z") -> dict:
    return {
        "type": "relationship", "id": f"relationship--{rtype}-{src}-{tgt}", "created": created,
        "modified": created, "relationship_type": rtype, "source_ref": src, "target_ref": tgt,
    }


def desc(name: str, n: int) -> str:
    return (
        f"Adversaries may use {name} to reach goal number {n} inside a victim network quietly. "
        f"This behavior number {n} often follows earlier activity and leaves traces in many logs for defenders. "
        f"Defenders can look for unusual process trees and parent child pairs related to case {n}."
    )


def write_attack(path: Path) -> None:
    objs: list[dict] = []
    for ta, name, short in TACTICS:
        objs.append(_obj("x-mitre-tactic", ta, name, x_mitre_shortname=short))
    objs.append(_obj("x-mitre-tactic", "TA0112", "Defense Impairment", created="2025-10-01T00:00:00Z",
                     x_mitre_shortname="defense-impairment"))
    techs = {
        "T1001": ("Phishing Lure", ["initial-access"]),
        "T1002": ("Script Runner", ["execution"]),
        "T1003": ("Boot Hook", ["persistence"]),
        "T1004": ("Log Wiper", ["defense-evasion"]),
        "T1005": ("Host Survey", ["discovery"]),
        "T1006": ("Service Abuse", ["execution", "persistence"]),
        "T1007": ("Account Probe", ["discovery"]),
        "T1008": ("Trust Abuse", ["defense-evasion", "persistence"]),
        "T1009": ("Remote Access Gate", ["initial-access", "persistence"]),
        "T1010": ("Task Planner", ["execution", "persistence"]),
        "T1002.001": ("Shell Scripts", ["execution"]),
        "T1002.002": ("Batch Files", ["execution"]),
        "T1003.001": ("Registry Keys", ["persistence"]),
    }
    for n, (tid, (name, phases)) in enumerate(sorted(techs.items())):
        objs.append(_obj("attack-pattern", tid, name, description=desc(name, n),
                         kill_chain_phases=[{"kill_chain_name": "mitre-attack", "phase_name": p} for p in phases]))
    objs.append(_obj("attack-pattern", "T1098", "Future Trick", created="2025-08-01T00:00:00Z",
                     description=desc("Future Trick", 98),
                     kill_chain_phases=[{"kill_chain_name": "mitre-attack", "phase_name": "execution"}]))
    objs.append(_obj("attack-pattern", "T1099", "Old Trick", revoked=True, description=desc("Old Trick", 99),
                     kill_chain_phases=[{"kill_chain_name": "mitre-attack", "phase_name": "execution"}]))
    for m in range(1, 8):
        objs.append(_obj("course-of-action", f"M100{m}", f"Mitigation Name {m}"))
    for tid, ms in {"T1001": [1], "T1002": [2, 3], "T1003": [4], "T1005": [5], "T1009": [1, 6], "T1004": [7]}.items():
        for m in ms:
            objs.append(_rel("mitigates", f"course-of-action--M100{m}", f"attack-pattern--{tid}"))
    objs.append(_rel("mitigates", "course-of-action--M1006", "attack-pattern--T1098"))
    groups = {
        "G0001": ["Fancy Otter", "Storm-1"],
        "G0002": ["Cozy Heron", "Dark Halo"],
        "G0003": ["Lazy Panda"],
        "G0004": ["Shared Bear"],
        "G0005": ["Shared Bear", "Night Wolf"],
        "G0006": ["Quiet Fox"],
    }
    for gid, aliases in groups.items():
        name = f"APT-{gid}"
        objs.append(_obj("intrusion-set", gid, name, aliases=[name, *aliases],
                         description="Group description text that t21 must never use."))
    for n in range(1, 8):
        kind = "malware" if n <= 5 else "tool"
        name = f"Tool{n}" if kind == "tool" else f"Malware{n}"
        objs.append(_obj(kind, f"S000{n}", name, x_mitre_aliases=[name, f"Alias{n}"],
                         description=f"{name} is a {kind} written in C++ that collects files and system data number {n}. "
                         f"It was first reported in {2010 + n} and keeps changing its loader and its network protocol."))
    sources = {"Process": ["Process Creation", "OS API Execution"], "File": ["File Creation", "File Modification"],
               "Network Traffic": ["Network Connection Creation", "Network Traffic Flow"]}
    for src, comps in sources.items():
        objs.append(_obj("x-mitre-data-source", None, src))
        for comp in comps:
            objs.append(_obj("x-mitre-data-component", None, comp,
                             x_mitre_data_source_ref=f"x-mitre-data-source--{src}"))
    for tid, comps in {"T1002": ["Process Creation"], "T1004": ["File Modification"],
                       "T1001": ["Network Traffic Flow"], "T1005": ["OS API Execution"]}.items():
        for comp in comps:
            objs.append(_rel("detects", f"x-mitre-data-component--{comp}", f"attack-pattern--{tid}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"type": "bundle", "objects": objs}), encoding="utf-8")


CWE_NS = "http://cwe.mitre.org/cwe-7"
CAPEC_NS = "http://capec.mitre.org/capec-3"


def _history(date: str) -> str:
    return f"<Content_History><Submission><Submission_Date>{date}</Submission_Date></Submission></Content_History>"


def write_cwe(path: Path) -> None:
    entries = [
        (20, "Improper Input Validation", "Class", "Stable", [], "2006-07-19"),
        (74, "Injection Flaw Family", "Class", "Stable", [20], "2006-07-19"),
        (79, "Cross Site Scripting Flaw", "Base", "Stable", [74], "2006-07-19"),
        (89, "SQL Injection Flaw", "Base", "Stable", [74], "2006-07-19"),
        (78, "OS Command Injection Flaw", "Base", "Stable", [74], "2006-07-19"),
        (22, "Path Traversal Flaw", "Base", "Stable", [20], "2006-07-19"),
        (287, "Improper Authentication", "Class", "Draft", [], "2006-07-19"),
        (306, "Missing Authentication Step", "Base", "Draft", [287], "2006-07-19"),
        (798, "Hard Coded Credentials", "Base", "Draft", [287], "2010-01-15"),
        (400, "Resource Exhaustion", "Class", "Draft", [], "2006-07-19"),
        (770, "Allocation Without Limits", "Base", "Draft", [400], "2009-05-13"),
        (999, "Retired Weakness", "Base", "Deprecated", [20], "2006-07-19"),
        (1500, "Brand New Weakness", "Base", "Draft", [20], "2025-09-01"),
    ]
    parts = []
    for wid, name, abst, status, parents, date in entries:
        rel = "".join(f'<Related_Weakness Nature="ChildOf" CWE_ID="{p}" View_ID="1000"/>' for p in parents)
        parts.append(
            f'<Weakness ID="{wid}" Name="{name}" Abstraction="{abst}" Status="{status}">'
            f"<Description>The product has the weakness {name.lower()} which lets an attacker change "
            f"how data number {wid} is handled by the system.</Description>"
            f"<Related_Weaknesses>{rel}</Related_Weaknesses>{_history(date)}</Weakness>"
        )
    xml = f'<Weakness_Catalog xmlns="{CWE_NS}"><Weaknesses>{"".join(parts)}</Weaknesses></Weakness_Catalog>'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")


def capec_ids_by_split(ctx: GenContext, n_train: int) -> tuple[list[int], int]:
    train: list[int] = []
    test: int | None = None
    for i in range(1, 2000):
        split = ctx.split_for(f"CAPEC-{i}", None)
        if split == "train" and len(train) < n_train:
            train.append(i)
        elif split == "test" and test is None:
            test = i
        if len(train) == n_train and test is not None:
            return train, test
    raise AssertionError("not enough CAPEC ids")


def write_capec(path: Path, ctx: GenContext) -> tuple[list[str], str]:
    train, test = capec_ids_by_split(ctx, 9)
    cwes = [79, 89, 78, 22, 306, 798, 770, 20, 287]
    parts = []
    for i, (cid, cwe) in enumerate(zip(train + [test], cwes + [89], strict=True)):
        parent = f'<Related_Attack_Pattern Nature="ChildOf" CAPEC_ID="{train[0]}"/>' if i in (1, 2) else ""
        parts.append(
            f'<Attack_Pattern ID="{cid}" Name="Pattern Number {cid}" Abstraction="{"Meta" if i == 0 else "Standard"}" '
            f'Status="Draft"><Description>An adversary abuses pattern {cid} by sending crafted input to the target '
            f"so that the application number {cid} behaves in an unintended way.</Description>"
            f"<Related_Attack_Patterns>{parent}</Related_Attack_Patterns>"
            f'<Related_Weaknesses><Related_Weakness CWE_ID="{cwe}"/></Related_Weaknesses>{_history("2014-06-23")}'
            "</Attack_Pattern>"
        )
    xml = f'<Attack_Pattern_Catalog xmlns="{CAPEC_NS}"><Attack_Patterns>{"".join(parts)}</Attack_Patterns></Attack_Pattern_Catalog>'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml, encoding="utf-8")
    return [f"CAPEC-{c}" for c in train], f"CAPEC-{test}"


@pytest.fixture
def catalog_ctx(tmp_path: Path) -> tuple[GenContext, str]:
    # A larger dev share so the small fixture has dev subjects too.
    ctx = dataclasses.replace(make_ctx(tmp_path), dev_fraction=0.2)
    write_attack(tmp_path / "catalogs" / "attack" / t21.ATTACK_BUNDLE)
    write_cwe(tmp_path / "catalogs" / "cwe" / "cwec_latest.xml")
    _, test_capec = write_capec(tmp_path / "catalogs" / "capec" / "capec_latest.xml", ctx)
    return ctx, test_capec


def _options(item: Item) -> dict[str, str]:
    _, opts = build_script.split_mcq(item.prompt[1].content)
    return opts


def test_t21_generate_is_deterministic_and_gold_scores_full(catalog_ctx) -> None:
    ctx, _ = catalog_ctx
    items = t21.generate(ctx)
    assert [i.to_jsonl_line() for i in items] == [i.to_jsonl_line() for i in t21.generate(ctx)]
    check_items("t21", items, ctx)
    types = {i.meta.extra["question_type"] for i in items}
    for expected in ("technique_from_description", "technique_tactic", "tactic_technique",
                     "technique_mitigation", "mitigation_technique", "subtechnique_parent",
                     "technique_data_component", "group_alias", "software_alias",
                     "software_from_description", "capec_cwe", "cwe_capec",
                     "capec_from_description", "cwe_from_description", "cwe_parent"):
        assert expected in types, expected
    for item in items:
        validate_item(item)
        gold = item.parsed_answer()["choice"]
        assert score(item, item.answer).score == 1.0
        wrong = next(letter for letter in t21.LETTERS if letter != gold)
        assert score(item, json.dumps({"choice": wrong})).score == 0.0
        opts = _options(item)
        assert sorted(opts) == list(t21.LETTERS)
        assert len({o.lower() for o in opts.values()}) == 4
        assert opts[gold] == item.meta.extra["answer_text"]
        assert item.meta.extra["option_ids"][t21.LETTERS.index(gold)] == item.meta.extra["answer_id"]
        assert item.prompt[1].content.endswith('Reply format: {"choice": "<LETTER>"}')


def test_t21_letters_balanced_per_type(catalog_ctx) -> None:
    ctx, _ = catalog_ctx
    counts: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for item in t21.generate(ctx):
        counts[(item.meta.extra["question_type"], item.split)][item.parsed_answer()["choice"]] += 1
    for key, c in counts.items():
        values = [c.get(letter, 0) for letter in t21.LETTERS]
        assert max(values) - min(values) <= 1, (key, c)


def test_t21_excludes_held_out_and_post_cutoff_records(catalog_ctx) -> None:
    ctx, test_capec = catalog_ctx
    items = t21.generate(ctx)
    banned = {"TA0112", "T1098", "T1099", "CWE-999", "CWE-1500", test_capec}
    for item in items:
        ids = {item.meta.extra["subject"], item.meta.extra["answer_id"], *item.meta.extra["option_ids"]}
        assert not ids & banned, (item.id, ids & banned)
        assert "Defense Impairment" not in item.prompt[1].content
        assert "Group description text" not in item.prompt[1].content
        assert item.split in ("train", "dev")


def test_t21_distractors_are_never_correct(catalog_ctx) -> None:
    ctx, _ = catalog_ctx
    attack = t21.load_attack(ctx.catalog_dir / "attack" / t21.ATTACK_BUNDLE, CUTOFF)
    holders: dict[str, set[str]] = defaultdict(set)
    for gid, (name, aliases) in attack.groups.items():
        for n in (name, *aliases):
            holders[n.lower()].add(gid)
    for item in t21.generate(ctx):
        extra = item.meta.extra
        wrong = [o for o in extra["option_ids"] if o != extra["answer_id"]]
        assert len(wrong) == 3
        qtype = extra["question_type"]
        if qtype == "technique_tactic":
            assert not set(wrong) & set(attack.techniques[extra["subject"]].tactics)
        elif qtype == "technique_mitigation":
            assert not set(wrong) & attack.tech_mits[extra["subject"]]
        elif qtype == "tactic_technique":
            assert all(extra["subject"] not in attack.techniques[w].tactics for w in wrong)
        elif qtype == "group_alias":
            assert not set(wrong) & holders[extra["subject"].lower()]
            assert "Shared Bear" != extra["subject"]


def test_t21_train_options_avoid_dev_subjects(catalog_ctx) -> None:
    ctx, _ = catalog_ctx
    items = t21.generate(ctx)
    dev_keys = {i.meta.source_id for i in items if i.split == "dev"}
    for item in items:
        if item.split == "train":
            wrong = set(item.meta.extra["option_ids"]) - {item.meta.extra["answer_id"]}
            assert not wrong & dev_keys


# Overlap checks on fixtures ---------------------------------------------------------


def _ner_item(ctx: GenContext, text: str, key: str, split: str = "train") -> Item:
    rec = t20.NerRecord(
        source="cyner", key=key, group=key, text=text, entities=(("Emotet", "Malware"),),
        types=t20.CYNER_TYPES, license="MIT", upstream_split="train",
    )
    return t20.build_item(ctx, split, rec)


def test_t20_overlap_checks_flag_benchmark_text(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    long_text = ("Emotet operators sent invoices with macros to finance teams across Europe and then moved "
                 "laterally with stolen credentials over several weeks")
    against = build_script.TextIndex()
    against.add("Emotet is back .", "bench:1", exact=True)
    against.add(f"Intro line. {long_text}. Outro line.", "bench:2", exact=False)
    against.add("Header\nThe loader writes a mutex before it unpacks the payload.", "bench:3", exact=False)
    against.freeze()
    annoctr = build_script.TextIndex()
    annoctr.add("Lazarus targeted banks in Ruritania with a new loader this spring", "anno:1", exact=True)
    annoctr.freeze()
    items = [
        _ner_item(ctx, "Emotet is back.", "a"),
        _ner_item(ctx, f"Report: {long_text}.", "b"),
        _ner_item(ctx, "Analysts saw that the loader writes a mutex before it unpacks the payload.", "c"),
        _ner_item(ctx, "Lazarus targeted banks in Ruritania with a new loader this spring", "d"),
        _ner_item(ctx, "Emotet was quiet in March and nobody saw new samples.", "e"),
    ]
    path = tmp_path / "t20_train.jsonl"
    rows = build_script.t20_checks({path: items}, against, annoctr, permissive={path})
    reasons = {r["id"].rsplit("_", 1)[-1]: r["reason"] for r in rows}
    assert reasons == {
        "a": "ner_text_exact",
        "b": "ner_ngram13",
        "c": "ner_short_sentence",
        "d": "annoctr_isolation",
    }
    sa_path = tmp_path / "cc_by_sa" / "t20_train.jsonl"
    rows = build_script.t20_checks({sa_path: items[3:4]}, against, annoctr, permissive={path})
    assert rows == []


def test_t20_heldout_drops_train_items_sharing_dev_text(tmp_path: Path) -> None:
    ctx = make_ctx(tmp_path)
    dev = [_ner_item(ctx, "TrickBot loads modules from a remote server every hour.", "d1", "dev")]
    train = [
        _ner_item(ctx, "TrickBot loads modules from a remote server every hour.", "t1"),
        _ner_item(ctx, "QakBot was not seen this week.", "t2"),
    ]
    rows = build_script.t20_heldout({Path("train"): train}, {Path("dev"): dev}, removed=set())
    assert [r["id"] for r in rows] == [train[0].id]


def test_t21_overlap_checks_on_fixtures(catalog_ctx, tmp_path: Path) -> None:
    ctx, _ = catalog_ctx
    items = t21.generate(ctx)
    target = next(i for i in items if i.meta.extra["question_type"] == "technique_tactic")
    stem, gold = build_script.mcq_stem_gold(target)
    para = next(
        i for i in items if i.meta.extra["question_type"] == "group_alias" and i.meta.extra["variant"] == 0
    )
    pstem, pgold = build_script.mcq_stem_gold(para)
    bench = [
        ("ctibench_mcq.jsonl:1", stem, gold, f"{stem}\n\nA) x\nB) y"),
        ("cybermetric_500.jsonl:2", f"Which ATT&CK group is known as {pstem.split('known as ')[-1]}",
         pgold, "q"),
        ("redsage_cti.jsonl:3", "What is the capital of Ruritania?", "Strelsau", "q"),
    ]
    rows, stats, _ = build_script.t21_checks({tmp_path / "t21_train.jsonl": items}, bench, 0.6)
    by_id = {r["id"]: r for r in rows}
    assert by_id[target.id]["reason"] == "mcq_stem_exact"
    assert by_id[para.id]["reason"] == "mcq_lexical_sim"
    assert len(rows) < len(items) / 2
    assert stats["label_answer_equals_benchmark_gold"] >= 1


def test_t21_description_threshold_and_body(catalog_ctx, tmp_path: Path) -> None:
    ctx, _ = catalog_ctx
    items = t21.generate(ctx)
    target = next(i for i in items if build_script.is_description(i))
    stem, _ = build_script.mcq_stem_gold(target)
    body = build_script.description_body(stem)
    assert body and "Description:" not in body and "?" not in body.split()[-1]
    assert body in stem
    bench = [("redsage_cti.jsonl:9", f"What is the primary goal when {body}", "Something else", "q")]
    path = tmp_path / "t21_train.jsonl"
    strict, _, _ = build_script.t21_checks({path: [target]}, bench, 0.99)
    loose, _, _ = build_script.t21_checks({path: [target]}, bench, 0.99, desc_sim_threshold=0.3)
    assert strict == []
    assert [r["reason"] for r in loose] == ["mcq_lexical_sim"]


def test_t21_heldout_uses_facts_not_shared_templates(catalog_ctx) -> None:
    ctx, _ = catalog_ctx
    items = t21.generate(ctx)
    train = [i for i in items if i.split == "train"]
    dev = [i for i in items if i.split == "dev"]
    assert build_script.t21_heldout({Path("train"): train}, {Path("dev"): dev}, removed=set()) == []
    # A train copy of a dev fact is caught.
    if dev:
        copy = dev[0].model_copy(update={"id": "t21_train_copy", "split": "train"})
        rows = build_script.t21_heldout({Path("train"): [copy]}, {Path("dev"): dev}, removed=set())
        assert [r["id"] for r in rows] == ["t21_train_copy"]
