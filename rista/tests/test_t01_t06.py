"""Tests for the CVE tasks t01 to t06 and their loaders (cybercti.data.nvd).

Everything runs on a small synthetic fixture under ``tmp_path``: one NVD feed with
its ``.meta`` hash, two Mappings Explorer sets, an attack_to_cve CSV, a KEV file, a
minimal ATT&CK STIX bundle and a minimal CWE XML.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

import pytest

from cybercti.data import nvd
from cybercti.data.build import check_items
from cybercti.data.config import GenContext
from cybercti.scoring.scorers import score
from cybercti.tasks import t01, t02, t03, t04, t05, t06

CUTOFF = "2025-07-01"
TASKS = {"t01": t01, "t02": t02, "t03": t03, "t04": t04, "t05": t05, "t06": t06}

V31_NVD = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
V31_CNA = "CVSS:3.1/AV:N/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H"
V40_FULL = (
    "CVSS:4.0/AV:N/AC:L/AT:N/PR:L/UI:N/VC:L/VI:L/VA:L/SC:N/SI:N/SA:N/E:X/CR:X/IR:X/AR:X/"
    "MAV:X/MAC:X/MAT:X/MPR:X/MUI:X/MVC:X/MVI:X/MVA:X/MSC:X/MSI:X/MSA:X/S:X/AU:X/R:X/V:X/"
    "RE:X/U:X"
)
V40_BASE = "CVSS:4.0/AV:N/AC:L/AT:N/PR:L/UI:N/VC:L/VI:L/VA:L/SC:N/SI:N/SA:N"
LONG = (
    " The issue affects all supported releases of the product before the fixed version."
)


def _cve(
    cve_id: str,
    published: str,
    desc: str,
    *,
    status: str = "Analyzed",
    tags: list[str] | None = None,
    cwes: list[tuple[str, str, str]] | None = None,
    v31: list[tuple[str, str, str]] | None = None,
    v30: bool = False,
    v40: list[tuple[str, str, str]] | None = None,
    cna: str = "cna@example.com",
) -> dict:
    metrics: dict = {}
    if v31:
        metrics["cvssMetricV31"] = [
            {"source": s, "type": t, "cvssData": {"version": "3.1", "vectorString": v}}
            for s, t, v in v31
        ]
    if v30:
        metrics["cvssMetricV30"] = [
            {
                "source": "nvd@nist.gov",
                "type": "Primary",
                "cvssData": {
                    "vectorString": "CVSS:3.0/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"
                },
            }
        ]
    if v40:
        metrics["cvssMetricV40"] = [
            {"source": s, "type": t, "cvssData": {"version": "4.0", "vectorString": v}}
            for s, t, v in v40
        ]
    return {
        "cve": {
            "id": cve_id,
            "sourceIdentifier": cna,
            "published": f"{published}T10:00:00.000",
            "vulnStatus": status,
            "cveTags": [{"sourceIdentifier": cna, "tags": tags}] if tags else [],
            "descriptions": [
                {"lang": "en", "value": desc},
                {"lang": "es", "value": "x"},
            ],
            "metrics": metrics,
            "weaknesses": [
                {"source": s, "type": t, "description": [{"lang": "en", "value": v}]}
                for s, t, v in (cwes or [])
            ],
        }
    }


NVD_RECORDS = [
    # Old CVE with CTID labels in both sets (unchanged): train or dev for every task.
    _cve(
        "CVE-2024-0001",
        "2024-03-01",
        "A flaw in the Example Web Server lets a remote attacker run commands through a "
        "crafted request. CVSS 3.1 Base Score 9.8 (Confidentiality, Integrity and "
        "Availability impacts). CVSS Vector: (CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H).",
        cwes=[
            ("nvd@nist.gov", "Primary", "CWE-78"),
            ("cna@example.com", "Secondary", "CWE-77"),
            ("nvd@nist.gov", "Primary", "NVD-CWE-Other"),
        ],
        v31=[
            ("cna@example.com", "Secondary", V31_CNA),
            ("nvd@nist.gov", "Primary", V31_NVD),
        ],
        v40=[("cna@example.com", "Secondary", V40_FULL)],
    ),
    # Old CVE first mapped in the newest set: test for t01 to t03, dropped for t04 to t06.
    _cve(
        "CVE-2023-0002",
        "2023-05-01",
        "A privilege escalation flaw in the Example kernel driver lets a local user gain "
        "SYSTEM rights by sending a crafted IOCTL to the device." + LONG,
        cwes=[("nvd@nist.gov", "Primary", "CWE-416")],
        v31=[
            ("nvd@nist.gov", "Primary", "CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:H/I:H/A:H")
        ],
    ),
    # Published after the cutoff: test everywhere it has labels.
    _cve(
        "CVE-2025-123456",
        "2025-09-10",
        "Improper Neutralization of Input During Web Page Generation ('Cross-site "
        "Scripting') vulnerability in Example Plugin allows Stored XSS (CWE-79). The "
        "Example team gave this vulnerability a CVSS v.4.0 score of 6.3 with vector "
        "CVSS:4.0/AV:N/AC:L/AT:N/PR:L/UI:N/VC:L/VI:L/VA:L/SC:N/SI:N/SA:N.",
        cwes=[("cna@example.com", "Secondary", "CWE-79")],
        v31=[
            (
                "cna@example.com",
                "Secondary",
                "CVSS:3.1/AV:N/AC:L/PR:L/UI:R/S:C/C:L/I:L/A:N",
            )
        ],
        v40=[("cna@example.com", "Secondary", V40_BASE)],
    ),
    _cve(
        "CVE-2022-0003",
        "2022-01-01",
        "** REJECT ** Not used." + LONG,
        status="Rejected",
    ),
    _cve(
        "CVE-2022-0004",
        "2022-01-02",
        "A disputed issue in Example parser allows something odd to happen." + LONG,
        tags=["disputed"],
        v31=[("nvd@nist.gov", "Primary", V31_NVD)],
    ),
    _cve(
        "CVE-2022-0005",
        "2022-01-03",
        "Example Remote Code Execution Vulnerability",
        v31=[("nvd@nist.gov", "Primary", V31_NVD)],
    ),
    _cve(
        "CVE-2019-0006",
        "2019-02-01",
        "A buffer overflow in Example FTP server allows remote attackers to crash the "
        "service with a long USER command." + LONG,
        v30=True,
        cwes=[("nvd@nist.gov", "Primary", "NVD-CWE-noinfo")],
    ),
    _cve(
        "CVE-2020-0007",
        "2020-06-01",
        "A deserialization flaw in Example app server allows remote attackers to execute "
        "PowerShell on the host. The dmesg log shows [T1387] lines." + LONG,
        cwes=[("nvd@nist.gov", "Primary", "CWE-502")],
    ),
    _cve(
        "CVE-2021-0008",
        "2021-06-01",
        "An authentication bypass in Example VPN appliance allows remote attackers to "
        "read arbitrary files from the device without logging in." + LONG,
    ),
]

STIX = {
    "type": "bundle",
    "objects": [
        {
            "type": "x-mitre-tactic",
            "id": f"x-mitre-tactic--{n}",
            "x_mitre_shortname": short,
            "name": short,
            "external_references": [{"source_name": "mitre-attack", "external_id": ta}],
        }
        for n, (ta, short) in enumerate(
            [
                ("TA0001", "initial-access"),
                ("TA0002", "execution"),
                ("TA0003", "persistence"),
                ("TA0004", "privilege-escalation"),
            ]
        )
    ]
    + [
        {
            "type": "attack-pattern",
            "id": f"attack-pattern--{tid}",
            "name": name,
            "kill_chain_phases": [
                {"kill_chain_name": "mitre-attack", "phase_name": phase}
            ],
            "external_references": [
                {"source_name": "mitre-attack", "external_id": tid}
            ],
            **flags,
        }
        for tid, name, phase, flags in [
            ("T1190", "Exploit Public-Facing Application", "initial-access", {}),
            ("T1059", "Command and Scripting Interpreter", "execution", {}),
            ("T1059.001", "PowerShell", "execution", {}),
            ("T1505.003", "Web Shell", "persistence", {}),
            (
                "T1068",
                "Exploitation for Privilege Escalation",
                "privilege-escalation",
                {},
            ),
            ("T1086", "PowerShell", "execution", {"revoked": True}),
            ("T1064", "Scripting", "execution", {"x_mitre_deprecated": True}),
        ]
    ]
    + [
        {
            "type": "relationship",
            "id": "relationship--r1",
            "relationship_type": "revoked-by",
            "source_ref": "attack-pattern--T1086",
            "target_ref": "attack-pattern--T1059.001",
        }
    ],
}

CWE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-7" Name="CWE" Version="4.x">
  <Weaknesses>
    <Weakness ID="79" Name="Improper Neutralization of Input During Web Page Generation" Status="Stable">
      <Related_Weaknesses><Related_Weakness Nature="ChildOf" CWE_ID="74" View_ID="1000"/></Related_Weaknesses>
    </Weakness>
    <Weakness ID="74" Name="Improper Neutralization of Special Elements in Output Used by a Downstream Component" Status="Incomplete"/>
    <Weakness ID="77" Name="Improper Neutralization of Special Elements used in a Command" Status="Draft">
      <Related_Weaknesses><Related_Weakness Nature="ChildOf" CWE_ID="74" View_ID="1000"/></Related_Weaknesses>
    </Weakness>
    <Weakness ID="78" Name="Improper Neutralization of Special Elements used in an OS Command" Status="Stable">
      <Related_Weaknesses><Related_Weakness Nature="ChildOf" CWE_ID="77" View_ID="1000"/></Related_Weaknesses>
    </Weakness>
    <Weakness ID="416" Name="Use After Free" Status="Stable"/>
    <Weakness ID="502" Name="Deserialization of Untrusted Data" Status="Draft"/>
    <Weakness ID="1" Name="DEPRECATED: Old Entry" Status="Deprecated"/>
  </Weaknesses>
  <Categories>
    <Category ID="264" Name="Permissions, Privileges, and Access Controls" Status="Obsolete"/>
  </Categories>
</Weakness_Catalog>
"""


def _me_file(created: str, version: str, objs: list[tuple[str, str, str]]) -> dict:
    return {
        "metadata": {
            "attack_version": version,
            "creation_date": created,
            "last_update": created,
            "mapping_framework": "kev",
        },
        "mapping_objects": [
            {
                "capability_id": cve,
                "mapping_type": mtype,
                "attack_object_id": tid,
                "comments": "analyst note",
                "status": "complete",
            }
            for cve, mtype, tid in objs
        ],
    }


ME_OLD = [
    ("CVE-2024-0001", "exploitation_technique", "T1190"),
    ("CVE-2024-0001", "primary_impact", "T1059"),
    ("CVE-2024-0001", "secondary_impact", "T1059"),
    ("CVE-2024-0001", "secondary_impact", "T1505.003"),
    ("CVE-2021-0008", "exploitation_technique", "T1190"),
]
ME_NEW = [
    *ME_OLD,
    ("CVE-2023-0002", "exploitation_technique", "T1068"),
    ("CVE-2023-0002", "exploitation_technique", "T1190"),
    ("CVE-2023-0002", "primary_impact", "T1068"),
    ("CVE-2025-123456", "exploitation_technique", "T1190"),
    ("CVE-2025-123456", "primary_impact", "T1059.001"),
    # Secondary T1059 is the parent of the primary shown in the prompt: removed.
    ("CVE-2025-123456", "secondary_impact", "T1059"),
    ("CVE-2025-123456", "secondary_impact", "T1505.003"),
]


def _write_fixture(root: Path, nvd_records: list[dict] | None = None) -> Path:
    raw = root / "raw"
    nvd_dir = raw / "sources" / "nvd"
    nvd_dir.mkdir(parents=True)
    feed = json.dumps({"vulnerabilities": nvd_records or NVD_RECORDS}).encode()
    (nvd_dir / "nvdcve-2.0-2024.json.gz").write_bytes(gzip.compress(feed, mtime=0))
    (nvd_dir / "nvdcve-2.0-2024.meta").write_text(
        f"size:{len(feed)}\nsha256:{hashlib.sha256(feed).hexdigest().upper()}\n"
    )
    (nvd_dir / "FETCH.txt").write_text("name: nvd\n")
    me = raw / "sources" / "ctid_mappings_explorer" / "repo" / "mappings" / "kev"
    for ver, kev, created, objs in (
        ("15.1", "kev-02.13.2025", "09/10/2024", ME_OLD),
        ("16.1", "kev-07.28.2025", "07/28/2025", ME_NEW),
    ):
        d = me / f"attack-{ver}" / kev / "enterprise"
        d.mkdir(parents=True)
        (d / f"{kev}_attack-{ver}-enterprise.json").write_text(
            json.dumps(_me_file(created, ver, objs))
        )
    a2c = raw / "sources" / "ctid_attack_to_cve" / "repo"
    a2c.mkdir(parents=True)
    with (a2c / "Att&ckToCveMappings.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "CVE ID",
                "Primary Impact",
                "Secondary Impact",
                "Exploitation Technique",
                "Uncategorized",
                "Phase",
            ]
        )
        w.writerow(["CVE-2020-0007", "T1086; TT1565", "T1064", "T1190.", "", "Phase 1"])
        w.writerow(["CVE-2021-0008", "T1059", "", "T1068", "", "Phase 2"])
    kev = raw / "sources" / "cisa_kev"
    kev.mkdir(parents=True)
    (kev / "known_exploited_vulnerabilities.json").write_text(
        json.dumps(
            {
                "vulnerabilities": [
                    {"cveID": "CVE-2024-0001", "dateAdded": "2024-06-01"},
                    {"cveID": "CVE-2023-0002", "dateAdded": "2025-07-20"},
                    {"cveID": "CVE-2025-123456", "dateAdded": "2025-09-12"},
                ]
            }
        )
    )
    (raw / "catalogs" / "attack").mkdir(parents=True)
    (raw / "catalogs" / "attack" / "enterprise-attack.json").write_text(
        json.dumps(STIX)
    )
    (raw / "catalogs" / "cwe").mkdir(parents=True)
    (raw / "catalogs" / "cwe" / "cwec_latest.xml").write_text(CWE_XML)
    return raw


def _ctx(raw: Path, seed: int = 42) -> GenContext:
    return GenContext(
        cutoff_date=CUTOFF,
        seed=seed,
        split_seed=42,
        dev_fraction=0.05,
        undated_test_fraction=0.10,
        raw_dir=raw,
    )


def _clear_caches() -> None:
    nvd._CORPUS_CACHE.clear()
    nvd._load_nvd_cached.cache_clear()
    nvd._resolver_cached.cache_clear()
    nvd.load_cwe_names.cache_clear()


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    _clear_caches()
    yield _write_fixture(tmp_path)
    _clear_caches()


def _all_items(ctx: GenContext) -> dict[str, list]:
    return {tid: mod.generate(ctx) for tid, mod in TASKS.items()}


def _by_cve(items: list) -> dict[str, object]:
    return {i.meta.source_id: i for i in items}


# --------------------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------------------


def test_nvd_filters_and_sha(raw: Path) -> None:
    load = nvd.load_nvd(_ctx(raw))
    assert set(load.records) == {
        "CVE-2024-0001",
        "CVE-2023-0002",
        "CVE-2025-123456",
        "CVE-2019-0006",
        "CVE-2020-0007",
        "CVE-2021-0008",
    }
    assert load.stats["dropped"] == {
        "disputed": 1,
        "rejected": 1,
        "short_description": 1,
    }
    rec = load.records["CVE-2024-0001"]
    assert "CVSS" not in rec.description and "AV:N" not in rec.description
    assert rec.description.startswith("A flaw in the Example Web Server")
    # v4.0 vectors are reduced to base metrics in canonical order.
    assert rec.cvss40[0].value == V40_BASE
    assert {v.kind for v in rec.cvss31} == {"nvd", "cna"}


def test_nvd_sha_mismatch_fails(tmp_path: Path) -> None:
    _clear_caches()
    raw = _write_fixture(tmp_path)
    (raw / "sources/nvd/nvdcve-2.0-2024.meta").write_text("sha256:" + "0" * 64 + "\n")
    with pytest.raises(ValueError, match="sha256 mismatch"):
        nvd.load_nvd(_ctx(raw))
    _clear_caches()


def test_nvd_requires_fetch_marker(tmp_path: Path) -> None:
    _clear_caches()
    raw = _write_fixture(tmp_path)
    (raw / "sources/nvd/FETCH.txt").unlink()
    with pytest.raises(FileNotFoundError, match="FETCH.txt"):
        nvd.load_nvd(_ctx(raw))
    _clear_caches()


def test_ctid_labels_dates_and_resolution(raw: Path) -> None:
    ctx = _ctx(raw)
    corpus = nvd.load_corpus(ctx)
    labels = corpus.ctid.labels
    # Newest set wins; ME beats attack_to_cve on overlap.
    assert corpus.ctid.source["CVE-2021-0008"] == nvd.ME_SOURCE
    assert labels["CVE-2021-0008"]["exploitation_technique"].techniques == ("T1190",)
    assert "primary_impact" not in labels["CVE-2021-0008"]
    # attack_to_cve: revoked T1086 -> T1059.001, malformed and deprecated IDs dropped,
    # trailing dot accepted.
    a2c = labels["CVE-2020-0007"]
    assert corpus.ctid.source["CVE-2020-0007"] == nvd.A2C_SOURCE
    assert a2c["primary_impact"].techniques == ("T1059.001",)
    assert a2c["exploitation_technique"].techniques == ("T1190",)
    assert "secondary_impact" not in a2c
    # Label dates: unchanged since the older set -> its creation date (then KEV, published).
    assert (
        corpus.ctid_label_date("CVE-2024-0001", "exploitation_technique")
        == "2024-09-10"
    )
    # New in the newest set -> its creation date.
    assert (
        corpus.ctid_label_date("CVE-2023-0002", "exploitation_technique")
        == "2025-07-28"
    )
    assert corpus.cve_date("CVE-2023-0002") == "2025-07-28"
    assert corpus.cve_date("CVE-2024-0001") == "2024-09-10"
    # attack_to_cve labels add no date beyond the published day.
    assert corpus.cve_date("CVE-2020-0007") == "2020-06-01"


# --------------------------------------------------------------------------------------
# Generators
# --------------------------------------------------------------------------------------


def test_generators_pass_build_checks_and_are_deterministic(raw: Path) -> None:
    ctx = _ctx(raw)
    first = _all_items(ctx)
    for tid, items in first.items():
        assert items, tid
        check_items(tid, items, ctx)
    _clear_caches()
    second = _all_items(ctx)
    for tid in TASKS:
        assert [i.model_dump() for i in first[tid]] == [
            i.model_dump() for i in second[tid]
        ]


def test_one_split_per_cve_and_cutoff_rule(raw: Path) -> None:
    ctx = _ctx(raw)
    items = _all_items(ctx)
    split_of: dict[str, set[str]] = {}
    for rows in items.values():
        for item in rows:
            split_of.setdefault(item.meta.source_id, set()).add(item.split)
            if item.split == "test":
                assert item.meta.date >= CUTOFF and item.meta.train_ok is False
            else:
                assert item.meta.date < CUTOFF and item.meta.train_ok is True
    assert all(len(s) == 1 for s in split_of.values()), split_of
    # Old CVE first mapped after the cutoff: test for the CTID tasks, and its NVD labels
    # (public since 2023) are dropped rather than put in test.
    assert _by_cve(items["t01"])["CVE-2023-0002"].split == "test"
    assert _by_cve(items["t02"])["CVE-2023-0002"].split == "test"
    for tid in ("t04", "t05", "t06"):
        assert "CVE-2023-0002" not in _by_cve(items[tid])
    assert _by_cve(items["t05"])["CVE-2025-123456"].split == "test"
    # v3.0-only records are not relabelled as v3.1.
    assert "CVE-2019-0006" not in _by_cve(items["t05"])
    # NVD-CWE-noinfo only -> no t04 item.
    assert "CVE-2019-0006" not in _by_cve(items["t04"])


def test_gold_scores_one_including_alternatives(raw: Path) -> None:
    items = _all_items(_ctx(raw))
    for tid, rows in items.items():
        for item in rows:
            res = score(item, item.answer)
            assert res.score == pytest.approx(1.0), (tid, item.id, res)
            assert res.correct, (tid, item.id)
            extra = item.meta.extra
            alts = extra.get("valid_techniques", []) + extra.get("valid_vectors", [])
            key = "technique" if tid in ("t01", "t02", "t03") else "vector"
            for alt in alts:
                res = score(item, json.dumps({key: alt}))
                assert res.score == pytest.approx(1.0), (tid, item.id, alt)


def test_gold_formats(raw: Path) -> None:
    items = _all_items(_ctx(raw))
    t01_items = _by_cve(items["t01"])
    # Several techniques of one type: first listed is gold, the rest are alternatives.
    item = t01_items["CVE-2023-0002"]
    assert item.parsed_answer() == {"technique": "T1068"}
    assert item.meta.extra["valid_techniques"] == ["T1190"]
    # t03: a secondary that is also a primary is removed from gold.
    t03_item = _by_cve(items["t03"])["CVE-2024-0001"]
    assert t03_item.parsed_answer() == {"technique": "T1505.003"}
    assert t03_item.meta.extra["valid_techniques"] == []
    assert "T1059 (Command and Scripting Interpreter)" in t03_item.prompt[1].content
    t03_new = _by_cve(items["t03"])["CVE-2025-123456"]
    assert t03_new.parsed_answer() == {"technique": "T1505.003"}
    assert t03_new.meta.extra["valid_techniques"] == []
    # t04: sorted union over providers, NVD-CWE-* dropped.
    assert _by_cve(items["t04"])["CVE-2024-0001"].parsed_answer() == {
        "cwe": ["CWE-77", "CWE-78"]
    }
    # t05: NVD primary is gold, the differing CNA vector is an alternative.
    t05_item = _by_cve(items["t05"])["CVE-2024-0001"]
    assert t05_item.parsed_answer() == {"vector": V31_NVD}
    assert t05_item.meta.extra["valid_vectors"] == [V31_CNA]
    assert t05_item.meta.extra["gold_provider"] == "nvd"
    # t06: base metrics only.
    assert _by_cve(items["t06"])["CVE-2024-0001"].parsed_answer() == {
        "vector": V40_BASE
    }


_VECTOR_RE = re.compile(r"AV:[NALP]/|CVSS:\d\.\d/[A-Z]")


def test_no_answer_leakage_in_prompts(raw: Path) -> None:
    items = _all_items(_ctx(raw))
    for tid, rows in items.items():
        for item in rows:
            user = item.prompt[1].content
            text = "\n".join(m.content for m in item.prompt)
            assert item.meta.source_id in user  # the CVE ID is kept
            desc = user.split("Description: ", 1)[1].split("\n", 1)[0]
            assert not _VECTOR_RE.search(desc), (tid, desc)
            assert not re.search(
                r"CVSS\S*\s+\S*\s*score\s+of\s+\d", desc, re.IGNORECASE
            ), desc
            assert "analyst note" not in text
            gold = item.parsed_answer()
            if tid in ("t01", "t02"):
                for t in [gold["technique"], *item.meta.extra["valid_techniques"]]:
                    assert t not in text
            if tid == "t03":
                for t in [gold["technique"], *item.meta.extra["valid_techniques"]]:
                    assert t not in text
            if tid == "t04":
                assert not re.search(r"CWE-\d", desc), desc
                assert "Improper Neutralization" not in desc
                assert "Cross-site Scripting" not in desc
    t04_xss = _by_cve(items["t04"])["CVE-2025-123456"].prompt[1].content
    assert "vulnerability in Example Plugin allows Stored XSS" in t04_xss


# --------------------------------------------------------------------------------------
# Cleaners
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kept", "gone"),
    [
        (
            (
                "Successful attacks can result in takeover of Example. CVSS 3.1 Base Score "
                "9.8 (Confidentiality, Integrity and Availability impacts). CVSS Vector: "
                "(CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H)."
            ),
            "Successful attacks can result in takeover of Example.",
            ["9.8", "CVSS", "AV:N"],
        ),
        (
            "This is CWE-863 and has an estimated CVSS score of (2.2 Low). Fixed in 4.0.",
            "This is CWE-863 and has. Fixed in 4.0.",
            ["2.2", "CVSS"],
        ),
        (
            "The team gave this vulnerability a CVSS v.4.0 score of 6.3 with vector.",
            "The team gave this vulnerability with vector.",
            ["6.3", "CVSS"],
        ),
        (
            "No impact on subsequent systems (SC:N/SI:N/SA:N). The attack can be automated (AU:Y).",
            "No impact on subsequent systems. The attack can be automated.",
            ["SC:N", "AU:Y"],
        ),
        (
            "Old style vector AV:N/AC:L/Au:N/C:P/I:P/A:P is given.",
            "Old style vector is given.",
            ["AV:N"],
        ),
    ],
)
def test_strip_cvss(text: str, kept: str, gone: list[str]) -> None:
    out = nvd.strip_cvss(text)
    assert out == kept
    for g in gone:
        assert g not in out


def test_strip_cvss_keeps_plain_mentions() -> None:
    text = (
        "The CVSS score assumes that the software passes data received over a network."
    )
    assert nvd.strip_cvss(text) == text
    text = "This description and the CVSS score in this record describe releases 1.30.0 and later."
    assert nvd.strip_cvss(text) == text


def test_strip_cvss_drops_sentence_with_score() -> None:
    text = (
        "Attackers can take over accounts. The CVSS score is adjusted to 9.8 in "
        "single-tenant deployments, reflecting the impact. Upgrade to 2.4.1."
    )
    assert nvd.strip_cvss(text) == "Attackers can take over accounts. Upgrade to 2.4.1."


def test_cwe_id_glued_to_version_is_removed() -> None:
    st = nvd.CweNameStripper([])
    assert st.clean(
        "supportutils version 3.0.10-95.51.1CWE-312: and prior versions."
    ) == ("supportutils version 3.0.10-95.51.1 and prior versions.")


def test_strip_technique_ids_only_with_attack_context() -> None:
    kernel = "The dmesg says: [T1387] BUG: unable to handle page fault."
    assert nvd.strip_technique_ids(kernel) == kernel
    attack = "Attackers used MITRE ATT&CK technique T1190 (Exploit Public-Facing Application)."
    out = nvd.strip_technique_ids(attack)
    assert "T1190" not in out and "Exploit Public-Facing Application" in out


def test_cwe_stripper() -> None:
    st = nvd.CweNameStripper(
        [
            "Improper Neutralization of Input During Web Page Generation",
            "Server-Side Request Forgery",
            "Missing Authorization",
            "Use After Free",
            "Deadlock",
        ]
    )
    assert (
        st.clean(
            "Improper Neutralization of Input During Web Page Generation ('Cross-site "
            "Scripting') vulnerability in Foo allows Stored XSS."
        )
        == "vulnerability in Foo allows Stored XSS."
    )
    assert st.clean("Server-Side Request Forgery (SSRF) vulnerability in Bar.") == (
        "vulnerability in Bar."
    )
    assert st.clean("Missing Authorization vulnerability in Baz (CWE-862).") == (
        "vulnerability in Baz."
    )
    # Case-sensitive: ordinary prose is kept.
    assert st.clean("A use after free in Blink allowed a heap corruption.") == (
        "A use after free in Blink allowed a heap corruption."
    )
    assert st.clean("XSS (XSS, CWE-79) in Qux.") == "XSS (XSS) in Qux."


def test_choose_vectors_priority() -> None:
    sv = nvd.SourcedValue
    adp = sv("adp@x", "adp", "Secondary", V31_CNA)
    cna = sv("cna@x", "cna", "Secondary", V31_CNA)
    nvd_v = sv("nvd@nist.gov", "nvd", "Primary", V31_NVD)
    assert nvd.choose_vectors((adp, cna, nvd_v)) == (nvd_v, [V31_CNA])
    assert nvd.choose_vectors((adp, cna)) == (cna, [])
    assert nvd.choose_vectors((adp,)) == (adp, [])
    assert nvd.choose_vectors(()) is None


# --------------------------------------------------------------------------------------
# Review fixes: punctuated CWE names, Groupings, set-change dating, spaced vectors,
# glued CWE IDs, t04 gold filter, Mappings Explorer set order
# --------------------------------------------------------------------------------------


def test_cwe_stripper_finds_names_after_punctuation() -> None:
    names = [
        "Exposure of Sensitive Information to an Unauthorized Actor",
        "Cross-Site Request Forgery",
        "Reusing a Nonce, Key Pair in Encryption",
        "Permissions, Privileges, and Access Controls",
        "Use After Free",
    ]
    st = nvd.CweNameStripper(names)
    cases = [
        (
            "The flaw is an “Exposure of Sensitive Information to an Unauthorized "
            "Actor” issue in the Example portal."
        ),
        "A CSRF (Cross-Site Request Forgery) issue in the Example admin page.",
        'The Example cipher has a "Reusing a Nonce, Key Pair in Encryption" weakness.',
        "Example has a **Use After Free** in the parser.",
        "Example has a `Use After Free` in the parser.",
        "Example has a [Use After Free] in the parser.",
        "Example/Use After Free in the parser.",
        # First word with its own comma, matched from the raw token as before.
        "Permissions, Privileges, and Access Controls issue in Example.",
    ]
    for text in cases:
        out = st.clean(text)
        for name in names:
            assert name not in out, (text, out)
        assert "Example" in out
        # No empty quote pairs are left where a quoted name was.
        assert not re.search(r"“\s*”|\"\s*\"|`\s*`|\*\*\s*\*\*", out), out
    assert (
        st.clean(
            "The flaw is an “Exposure of Sensitive Information to an Unauthorized "
            "Actor” issue in the Example portal."
        )
        == "The flaw is an issue in the Example portal."
    )
    # Only quotes that wrapped a removed name go; other empty quotes stay.
    assert st.clean('Example passes "" to "Use After Free" code.') == (
        'Example passes "" to code.'
    )


CWE5_XML = """<?xml version="1.0" encoding="UTF-8"?>
<Weakness_Catalog xmlns="http://cwe.mitre.org/cwe-8" Name="CWE" Version="5.0">
  <Weaknesses>
    <Weakness ID="79" Name="Improper Neutralization of Input During Web Page Generation" Status="Stable"/>
    <Weakness ID="200" Name="Exposure of Sensitive Information to an Unauthorized Actor" Status="Draft"/>
    <Weakness ID="1" Name="DEPRECATED: Old Entry" Status="Deprecated"/>
    <Weakness ID="20" Name="Old Obsolete Weakness Entry" Status="Obsolete"/>
  </Weaknesses>
  <Groupings>
    <Grouping ID="310" Name="Cryptographic Issues" Status="Draft"/>
    <Grouping ID="264" Name="Permissions, Privileges, and Access Controls" Status="Obsolete"/>
    <Grouping ID="17" Name="DEPRECATED: Code" Status="Deprecated"/>
  </Groupings>
  <Categories>
    <Category ID="399" Name="Resource Management Errors" Status="Draft"/>
  </Categories>
</Weakness_Catalog>
"""


def test_load_cwe_names_reads_groupings(tmp_path: Path) -> None:
    path = tmp_path / "cwec.xml"
    path.write_text(CWE5_XML)
    names = nvd.load_cwe_names(str(path))
    nvd.load_cwe_names.cache_clear()
    assert "Cryptographic Issues" in names
    assert "Permissions, Privileges, and Access Controls" in names
    assert "Exposure of Sensitive Information to an Unauthorized Actor" in names
    assert not any(n.startswith("DEPRECATED") for n in names)
    st = nvd.CweNameStripper(list(names))
    assert st.clean("Cryptographic Issues in the Example TLS library.") == (
        "in the Example TLS library."
    )


def _rewrite_me_sets(raw: Path, old: list, new: list) -> None:
    me = raw / "sources" / "ctid_mappings_explorer" / "repo" / "mappings" / "kev"
    for ver, kev, created, objs in (
        ("15.1", "kev-02.13.2025", "09/10/2024", old),
        ("16.1", "kev-07.28.2025", "07/28/2025", new),
    ):
        path = me / f"attack-{ver}" / kev / "enterprise"
        (path / f"{kev}_attack-{ver}-enterprise.json").write_text(
            json.dumps(_me_file(created, ver, objs))
        )


def test_ctid_label_dated_by_oldest_set_sharing_a_technique(tmp_path: Path) -> None:
    _clear_caches()
    raw = _write_fixture(tmp_path)
    _rewrite_me_sets(
        raw,
        [
            # Shrinks in the newest set: {T1068, T1190} -> {T1190}.
            ("CVE-2024-0001", "exploitation_technique", "T1068"),
            ("CVE-2024-0001", "exploitation_technique", "T1190"),
            # No overlap with the newest set: {T1059} -> {T1068}.
            ("CVE-2024-0001", "primary_impact", "T1059"),
            # Grows in the newest set: {T1190} -> {T1190, T1068}.
            ("CVE-2021-0008", "exploitation_technique", "T1190"),
        ],
        [
            ("CVE-2024-0001", "exploitation_technique", "T1190"),
            ("CVE-2024-0001", "primary_impact", "T1068"),
            ("CVE-2021-0008", "exploitation_technique", "T1190"),
            ("CVE-2021-0008", "exploitation_technique", "T1068"),
        ],
    )
    ctx = _ctx(raw)
    corpus = nvd.load_corpus(ctx)
    labels = corpus.ctid.labels
    assert labels["CVE-2024-0001"]["exploitation_technique"].techniques == ("T1190",)
    assert labels["CVE-2024-0001"]["exploitation_technique"].date_floor == "2024-09-10"
    assert labels["CVE-2021-0008"]["exploitation_technique"].techniques == (
        "T1190",
        "T1068",
    )
    assert labels["CVE-2021-0008"]["exploitation_technique"].date_floor == "2024-09-10"
    assert labels["CVE-2024-0001"]["primary_impact"].date_floor == "2025-07-28"
    assert corpus.cve_date("CVE-2021-0008") == "2024-09-10"
    # The growing label is train or dev, not test.
    t01_items = _by_cve(t01.generate(ctx))
    assert t01_items["CVE-2021-0008"].split != "test"
    # The CVE with a new, disjoint primary impact is still test-dated; its t01 label
    # was public before the cutoff, so that item is dropped.
    assert corpus.cve_date("CVE-2024-0001") == "2025-07-28"
    assert "CVE-2024-0001" not in t01_items
    assert _by_cve(t02.generate(ctx))["CVE-2024-0001"].split == "test"
    _clear_caches()


def test_mapping_explorer_sets_sorted_by_dir_date(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    me = repo / "mappings" / "kev"
    for ver, kev, created in (
        ("15.1", "kev-12.01.2024", "12/01/2024"),
        ("15.1", "kev-02.13.2025", "02/13/2025"),
        ("16.1", "kev-07.28.2025", "07/28/2025"),
    ):
        d = me / f"attack-{ver}" / kev / "enterprise"
        d.mkdir(parents=True)
        (d / f"{kev}_attack-{ver}-enterprise.json").write_text(
            json.dumps(_me_file(created, ver, []))
        )
    sets = nvd.mapping_explorer_sets(repo)
    assert [created for created, _ in sets] == [
        "2024-12-01",
        "2025-02-13",
        "2025-07-28",
    ]
    assert [p.parents[1].name for _, p in sets] == [
        "kev-12.01.2024",
        "kev-02.13.2025",
        "kev-07.28.2025",
    ]


@pytest.mark.parametrize(
    "text",
    [
        (
            "The team gave this vulnerability with vector AV:N/AC:L/AT:N/PR:N/UI:N / "
            "VC:H/VI:H/VA:H/SC:N/SI:N/SA:N. Upgrade to 9.5.2."
        ),
        (
            "Vector: CVSS:4.0/AV:N / AC:L / AT:N / PR:N / UI:N / VC:H / VI:H / VA:H / "
            "SC:N / SI:N / SA:N. Upgrade to 9.5.2."
        ),
        "Vector: CVSS:3.1/ AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H. Upgrade to 9.5.2.",
    ],
)
def test_strip_cvss_spaced_vector(text: str) -> None:
    out = nvd.strip_cvss(text)
    assert not re.search(r"\b[A-Z]{1,2}:[A-Z]\b", out), out
    assert "CVSS" not in out, out
    assert out.endswith("Upgrade to 9.5.2.")


def test_cwe_id_inside_file_name_is_removed() -> None:
    st = nvd.CweNameStripper([])
    out = st.clean("Apply Patch_CWE502_20260316.zip from the vendor site to Example.")
    assert "CWE" not in out and "502" not in out.replace("20260316", ""), out
    assert "20260316.zip" in out
    out = st.clean("See advisory ref_cwe-79 for Example and CWE_22: details.")
    assert not re.search(r"cwe", out, re.IGNORECASE), out
    # The number after CWE is taken whole, not cut short.
    assert st.clean("Example has CWE-1021 in its UI.") == "Example has in its UI."


def test_t04_gold_keeps_live_cwe_entries_only(tmp_path: Path) -> None:
    from cybercti.tasks import t17

    _clear_caches()
    records = [
        *NVD_RECORDS,
        _cve(
            "CVE-2024-0100",
            "2024-04-01",
            "A flaw in the Example mail server leaks other users' messages to a "
            "remote attacker through a crafted search query." + LONG,
            cwes=[
                ("nvd@nist.gov", "Primary", "CWE-200"),
                ("nvd@nist.gov", "Primary", "CWE-310"),  # Grouping
                ("cna@example.com", "Secondary", "CWE-1"),  # Deprecated weakness
                ("cna@example.com", "Secondary", "CWE-20"),  # Obsolete weakness
                ("cna@example.com", "Secondary", "CWE-99999"),  # unknown
            ],
        ),
        _cve(
            "CVE-2024-0101",
            "2024-04-02",
            "A flaw in the Example access layer lets a remote attacker change other "
            "users' settings without the right role." + LONG,
            cwes=[("nvd@nist.gov", "Primary", "CWE-264")],  # Obsolete Grouping
        ),
        _cve(
            "CVE-2024-0102",
            "2024-04-03",
            "A flaw in the Example cache daemon lets a remote attacker exhaust memory "
            "with many small requests." + LONG,
            cwes=[("nvd@nist.gov", "Primary", "CWE-399")],  # live Category
        ),
    ]
    raw = _write_fixture(tmp_path, records)
    (raw / "catalogs" / "cwe" / "cwec_latest.xml").write_text(CWE5_XML)
    ctx = _ctx(raw)
    items = _by_cve(t04.generate(ctx))
    item = items["CVE-2024-0100"]
    # Live Weakness and live Grouping kept; Deprecated, Obsolete and unknown dropped.
    assert item.parsed_answer() == {"cwe": ["CWE-200", "CWE-310"]}
    assert item.meta.extra["nvd_cwes_raw"] == [
        "CWE-1",
        "CWE-20",
        "CWE-200",
        "CWE-310",
        "CWE-99999",
    ]
    assert "CVE-2024-0101" not in items
    assert items["CVE-2024-0102"].parsed_answer() == {"cwe": ["CWE-399"]}
    check_items("t04", list(items.values()), ctx)
    # The catalog fields t17 and the scorer use stay Weakness-only.
    cat = ctx.catalogs.cwe
    assert cat.known_cwes == {"CWE-79", "CWE-200", "CWE-1", "CWE-20"}
    assert set(cat.statuses) == set(cat.known_cwes)
    assert cat.entry_statuses["CWE-310"] == "Draft"
    assert cat.entry_statuses["CWE-399"] == "Draft"
    assert cat.entry_statuses["CWE-264"] == "Obsolete"
    # t17 still drops Groupings and Categories with its own rule.
    assert t17.SKIPPED_CWE_STATUSES == frozenset({"Deprecated", "Obsolete"})
    assert "CWE-310" not in cat.known_cwes and "CWE-399" not in cat.known_cwes
    _clear_caches()


def test_round2_cwe_separators_plurals_and_cvss_pair() -> None:
    st = nvd.CweNameStripper(["Improper Access Control", "Server-Side Request Forgery"])
    for text in (
        "A CWE‑502: vulnerability exists in Example.",
        "Example has a CWE- 416: use issue.",
        "Example has CWE - 401: Failure to release memory.",
    ):
        assert "CWE" not in st.clean(text), text
    out = st.clean("Example has Improper Access Controls in its admin page.")
    assert "Access Control" not in out, out
    out = st.clean("A SSRF(Server-Side Request Forgery) flaw in Example.")
    assert "Request Forgery" not in out, out
    out = nvd.strip_cvss(
        "Example divides by zero. Estimated CVSS v3.1 vector: "
        "CVSS:3.1/AV:L/AC:L/PR:L/UI:N/S:U/C:N/I:N/A:H (4.6, Medium). Upgrade to 2.0."
    )
    assert "4.6" not in out and "Medium" not in out and "vector" not in out, out
    assert out.startswith("Example divides by zero.") and out.endswith(
        "Upgrade to 2.0."
    )


def test_round3_glued_names_urls_and_tidy_order() -> None:
    st = nvd.CweNameStripper(
        [
            "Server-Side Request Forgery",
            "Heap-based Buffer Overflow",
            "Improper Access Control",
            "Insufficient Control of Network Message Volume (Network Amplification)",
        ]
    )
    out = st.clean("Example has aServer-Side Request Forgery (SSRF) in its proxy.")
    assert "Request Forgery" not in out and "SSRF" not in out, out
    out = st.clean("A Heap-based Buffer Overflowvulnerability in Example.")
    assert "Buffer Overflow" not in out, out
    out = st.clean("Example has Improper Access Controlvulnerability.")
    assert "Access Control" not in out, out
    out = st.clean(
        "Example sends Insufficient Control of Network Message Volume "
        "(Network Amplification, CWE-406) to peers."
    )
    assert "Network Message Volume" not in out and "406" not in out, out
    out = st.clean("See https://cwe.mitre.org/data/definitions/416.html for Example.")
    assert "416" not in out and "cwe.mitre" not in out, out


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        ("The flaw is rated as AT:P in Example.", "AT:P"),
        ("Attack complexity is high (`AC:H`) in Example.", "AC:H"),
        ("User interaction is `UI:R`/`UI:P` in Example.", "UI:"),
        ("Impacts are VVC:N/VI:H/VA:H for Example.", "VI:H"),
        ("Concrete CMS security team ranked this 5.8 with vector. Credit to A.", "5.8"),
        ("The Concrete CMS Security Team gave this a rank of 5.9 with vector.", "5.9"),
        ("Example. CVSS scoring is 5.3 for this issue.", "5.3"),
        ("Severity: medium (5.8). Upgrade Example.", "5.8"),
    ],
)
def test_round3_cvss_remnants(text: str, gone: str) -> None:
    out = nvd.strip_cvss(text)
    assert gone not in out, out


def test_round3_loose_metrics_keep_ordinary_text() -> None:
    text = "Copy C:\\Windows\\x.dll and set RE:subject in Example 2.0 (Medium)."
    assert nvd.strip_cvss(text) == text
