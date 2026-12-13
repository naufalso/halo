"""Tests for W3 detection generators (t07 Sentinel, t08 Splunk, t09 Atomic Red Team)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from cybercti.data.build import build, check_items
from cybercti.data.config import GenContext, load_data_config
from cybercti.data.detections import (
    DEFAULT_INTERIM_DIR,
    MAX_PROMPT_CHARS,
    all_technique_ids,
    load_revoked_technique_info,
    mask_ids_and_urls,
    read_repo_commit,
    save_date_cache,
)
from cybercti.schema import canonical_answer_json
from cybercti.scoring import score
from cybercti.tasks import t07, t08, t09

_LEAK_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])T\d{4}(?:[._-]?\d{3})?(?![A-Za-z0-9])"
    # IDs glued to letters (AtomicTestT1105.js, T1137005_x); a leak only if a real technique.
    r"|(?P<glued>(?-i:(?:(?<!\d)T|(?<![A-Za-z0-9])t)\d{4}(?:[._-]?\d{3})?(?!\d)))"
    r"|(?<![A-Za-z0-9])TA\d{4}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9])attack\.t\d{4}(?:\.\d{3})?"
    r"|attack\.mitre\.org"
    # A sub-technique number left behind a masked parent ID.
    r"|\[TECHNIQUE_ID\][._-]\d{3}"
    r"|`[a-zA-Z0-9_]+_filter`",
    re.IGNORECASE,
)


def _find_leak(text: str, known_ids: frozenset[str]) -> str | None:
    """First ID, tag or URL leak in ``text``; glued IDs count only if in the catalog."""
    for match in _LEAK_ID_RE.finditer(text):
        glued = match.group("glued")
        if glued is None:
            return match.group(0)
        norm = glued.replace("_", ".")
        if norm in known_ids or norm.split(".", 1)[0] in known_ids:
            return glued
    return None


def _known_ids(ctx: GenContext) -> frozenset[str]:
    return all_technique_ids(
        ctx.catalogs.attack, *load_revoked_technique_info(ctx.catalog_dir)
    )


def _write_minimal_stix(catalog_dir: Path) -> None:
    attack_dir = catalog_dir / "attack"
    attack_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "type": "bundle",
        "id": "bundle--test",
        "objects": [
            {
                "type": "x-mitre-tactic",
                "id": "x-mitre-tactic--exec",
                "name": "Execution",
                "x_mitre_shortname": "execution",
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "TA0002"}
                ],
            },
            {
                "type": "x-mitre-tactic",
                "id": "x-mitre-tactic--def",
                "name": "Defense Evasion",
                "x_mitre_shortname": "defense-evasion",
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "TA0005"}
                ],
            },
            {
                "type": "attack-pattern",
                "id": "attack-pattern--t1059",
                "name": "Command and Scripting Interpreter",
                "kill_chain_phases": [
                    {"kill_chain_name": "mitre-attack", "phase_name": "execution"}
                ],
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "T1059"}
                ],
            },
            {
                "type": "attack-pattern",
                "id": "attack-pattern--t1059-001",
                "name": "PowerShell",
                "x_mitre_is_subtechnique": True,
                "kill_chain_phases": [
                    {"kill_chain_name": "mitre-attack", "phase_name": "execution"}
                ],
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "T1059.001"}
                ],
            },
            {
                "type": "attack-pattern",
                "id": "attack-pattern--t1053-002",
                "name": "At",
                "x_mitre_is_subtechnique": True,
                "kill_chain_phases": [
                    {"kill_chain_name": "mitre-attack", "phase_name": "execution"}
                ],
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "T1053.002"}
                ],
            },
            {
                "type": "attack-pattern",
                "id": "attack-pattern--t1218-005",
                "name": "Mshta",
                "x_mitre_is_subtechnique": True,
                "kill_chain_phases": [
                    {"kill_chain_name": "mitre-attack", "phase_name": "defense-evasion"}
                ],
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "T1218.005"}
                ],
            },
            {
                "type": "attack-pattern",
                "id": "attack-pattern--t1562",
                "name": "Impair Defenses",
                "revoked": True,
                "kill_chain_phases": [
                    {"kill_chain_name": "mitre-attack", "phase_name": "defense-evasion"}
                ],
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "T1562"}
                ],
            },
            {
                "type": "attack-pattern",
                "id": "attack-pattern--t1685",
                "name": "Impair Defenses New",
                "kill_chain_phases": [
                    {"kill_chain_name": "mitre-attack", "phase_name": "defense-evasion"}
                ],
                "external_references": [
                    {"source_name": "mitre-attack", "external_id": "T1685"}
                ],
            },
            {
                "type": "relationship",
                "id": "relationship--rev1",
                "relationship_type": "revoked-by",
                "source_ref": "attack-pattern--t1562",
                "target_ref": "attack-pattern--t1685",
            },
        ],
    }
    (attack_dir / "enterprise-attack.json").write_text(
        json.dumps(bundle), encoding="utf-8"
    )


def _write_fetch_txt(source_root: Path, name: str, commit: str) -> None:
    source_root.mkdir(parents=True, exist_ok=True)
    (source_root / "FETCH.txt").write_text(
        f"name: {name}\ncommit: {commit}\n", encoding="utf-8"
    )


def _setup_synthetic_sources(tmp_path: Path) -> GenContext:
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "interim"
    _write_minimal_stix(raw_dir / "catalogs")

    # 1. Azure Sentinel fixture
    s_root = raw_dir / "sources" / "azure_sentinel"
    s_repo = s_root / "repo"
    _write_fetch_txt(s_root, "azure_sentinel", "deadbeef01")
    (s_repo / "Detections" / "PowerShell").mkdir(parents=True, exist_ok=True)
    (s_repo / "Solutions" / "Core" / "Analytic Rules").mkdir(
        parents=True, exist_ok=True
    )

    # Duplicate ID across Detections/ (older) and Solutions/ (newer) + T1059 + T1059.001 collapse
    (s_repo / "Detections" / "PowerShell" / "ps_rule.yaml").write_text(
        """
id: 11111111-1111-1111-1111-111111111111
name: Suspicious PowerShell Execution T1059.001
description: 'Detects PowerShell usage at least once per host (https://attack.mitre.org/techniques/T1059/001).'
tactics:
  - Execution
relevantTechniques:
  - T1059
  - T1059.001
query: |
  // Check T1059_001 PowerShell invocation
  SecurityEvent | where Process has "powershell.exe"
""".strip(),
        encoding="utf-8",
    )
    (s_repo / "Solutions" / "Core" / "Analytic Rules" / "ps_rule_sol.yaml").write_text(
        """
id: 11111111-1111-1111-1111-111111111111
name: Suspicious PowerShell Execution T1059.001
description: 'Detects PowerShell usage at least once per host (https://attack.mitre.org/techniques/T1059/001).'
tactics:
  - Execution
relevantTechniques:
  - T1059
  - T1059.001
query: |
  // Check T1059_001 PowerShell invocation
  SecurityEvent | where Process has "powershell.exe"
""".strip(),
        encoding="utf-8",
    )
    # Post-cutoff rule with revoked T1562 -> T1685 and >6000 char query
    long_kql = "SecurityEvent\n" + (
        "| where CommandLine !contains 'benign_entry'\n" * 250
    )
    (s_repo / "Solutions" / "Core" / "Analytic Rules" / "revoked_long.yaml").write_text(
        json.dumps(
            {
                "id": "22222222-2222-2222-2222-222222222222",
                "name": "Rule to Impair Defenses",
                "description": "Triggers when an actor attempts to Impair Defenses (T1562).",
                "tactics": ["DefenseEvasion"],
                "relevantTechniques": ["T1562", "T1218.005"],
                "query": long_kql,
            }
        ),
        encoding="utf-8",
    )
    # Rule with >3 techniques (should be dropped)
    (s_repo / "Detections" / "PowerShell" / "too_many.yaml").write_text(
        """
id: 33333333-3333-3333-3333-333333333333
name: Too Many Techniques
description: Four techniques
relevantTechniques: [T1059, T1059.001, T1053.002, T1218.005]
query: SecurityEvent | take 5
""".strip(),
        encoding="utf-8",
    )
    save_date_cache(
        cache_dir / "azure_sentinel_dates.json",
        "azure_sentinel",
        "deadbeef01",
        "test",
        {
            "Detections/PowerShell/ps_rule.yaml": "2024-03-15",
            "Solutions/Core/Analytic Rules/ps_rule_sol.yaml": "2025-09-01",
            "Solutions/Core/Analytic Rules/revoked_long.yaml": "2025-08-10",
            "Detections/PowerShell/too_many.yaml": "2024-01-01",
        },
    )

    # 2. Splunk fixture
    sp_root = raw_dir / "sources" / "splunk_security_content"
    sp_repo = sp_root / "repo"
    _write_fetch_txt(sp_root, "splunk_security_content", "deadbeef02")
    (sp_repo / "detections" / "endpoint").mkdir(parents=True, exist_ok=True)
    (sp_repo / "detections" / "deprecated").mkdir(parents=True, exist_ok=True)
    (sp_repo / "macros").mkdir(parents=True, exist_ok=True)

    (sp_repo / "macros" / "sysmon.yml").write_text(
        "name: sysmon\ndefinition: EventCode=1\n", encoding="utf-8"
    )
    (sp_repo / "detections" / "endpoint" / "mshta_exec.yml").write_text(
        """
name: Suspicious Mshta Spawn
id: aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa
creation_date: '2024-05-01'
status: production
description: Detects Mshta execution (T1218.005) at least twice.
search: '`sysmon` process_name="mshta.exe" | `suspicious_mshta_filter`'
mitre_attack_id:
  - T1218.005
analytic_story:
  - Living Off The Land
""".strip(),
        encoding="utf-8",
    )
    (sp_repo / "detections" / "endpoint" / "post_cutoff_ps.yml").write_text(
        """
name: PowerShell Script Block
id: bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb
creation_date: '2025-09-20'
status: production
description: Detects PowerShell script block logging for TA0002.
search: '`sysmon` process_name="powershell.exe" | `comment("PowerShell T1059.001")` | `ps_filter`'
mitre_attack_id:
  - T1059.001
  - T1562
""".strip(),
        encoding="utf-8",
    )
    (sp_repo / "detections" / "deprecated" / "old_rule.yml").write_text(
        """
name: Deprecated Rule
id: cccccccc-cccc-cccc-cccc-cccccccccccc
creation_date: '2021-01-01'
status: deprecated
description: Should be skipped.
search: '`sysmon` | `old_filter`'
mitre_attack_id:
  - T1059.001
""".strip(),
        encoding="utf-8",
    )
    (sp_repo / "detections" / "endpoint" / "four_techs.yml").write_text(
        """
name: Four Techniques
id: dddddddd-dddd-dddd-dddd-dddddddddddd
creation_date: '2024-01-01'
status: production
description: Dropped because >3 techniques.
search: '`sysmon`'
mitre_attack_id: [T1059, T1059.001, T1053.002, T1218.005]
""".strip(),
        encoding="utf-8",
    )

    # 3. Atomic Red Team fixture
    ar_root = raw_dir / "sources" / "atomic_red_team"
    ar_repo = ar_root / "repo"
    _write_fetch_txt(ar_root, "atomic_red_team", "deadbeef03")
    (ar_repo / "atomics" / "T1059.001").mkdir(parents=True, exist_ok=True)
    (ar_repo / "atomics" / "T1218.005").mkdir(parents=True, exist_ok=True)
    (ar_repo / "atomics" / "T1059.001" / "T1059.001.yaml").write_text(
        """
attack_technique: T1059.001
display_name: "Command and Scripting Interpreter: PowerShell"
atomic_tests:
  - name: Run PowerShell Command (T1059.001)
    auto_generated_guid: 11111111-aaaa-4444-8888-111111111111
    description: Executes PowerShell via PathToAtomicsFolder\\T1059.001\\T1059.001.yaml
    executor:
      name: powershell
      command: |
        powershell.exe -Command "Write-Host hello" # T1059.001
  - name: Manual PowerShell Check
    auto_generated_guid: 22222222-aaaa-4444-8888-222222222222
    description: Manual steps for PowerShell test.
    executor:
      name: manual
      steps: |
        1. Open powershell.exe and run test_T1059.ps1
  - name: Echo A String
    auto_generated_guid: 44444444-aaaa-4444-8888-444444444444
    description: Prints a string from AtomicTestT1059.001.ps1 to annotations.mitre_attack.mitre_tactic_id.
    executor:
      name: powershell
      command: |
        Write-Host hello > C:\\AtomicRedTeamT1059.001\\T1059_001out.txt
        reg query HKLM\\Services\\T1059PacketCapture /v Time_Event4722 # 4sgryt3436
""".strip(),
        encoding="utf-8",
    )
    (ar_repo / "atomics" / "T1218.005" / "T1218.005.yaml").write_text(
        """
attack_technique: T1218.005
display_name: Mshta
atomic_tests:
  - name: Mshta HTA Execution
    auto_generated_guid: 33333333-aaaa-4444-8888-333333333333
    description: Runs Mshta at least once.
    executor:
      name: command_prompt
      command: mshta.exe http://example.com/test.hta
""".strip(),
        encoding="utf-8",
    )
    save_date_cache(
        cache_dir / "atomic_red_team_dates.json",
        "atomic_red_team",
        "deadbeef03",
        "test",
        {
            "11111111-aaaa-4444-8888-111111111111": "2023-02-01",
            "22222222-aaaa-4444-8888-222222222222": "2025-10-05",
            "33333333-aaaa-4444-8888-333333333333": "2024-06-01",
            "44444444-aaaa-4444-8888-444444444444": "2024-02-01",
        },
    )

    return GenContext(
        cutoff_date="2025-07-01",
        seed=42,
        split_seed=42,
        dev_fraction=0.05,
        undated_test_fraction=0.10,
        raw_dir=raw_dir,
        extra={"detections_cache_dir": str(cache_dir)},
    )


def test_t07_t09_synthetic_end_to_end(tmp_path: Path) -> None:
    ctx = _setup_synthetic_sources(tmp_path)
    known_ids = _known_ids(ctx)

    for task_id, mod in [("t07", t07), ("t08", t08), ("t09", t09)]:
        items = mod.generate(ctx)
        assert items == mod.generate(ctx)
        check_items(task_id, items, ctx)
        # Seed invariance for splits
        alt_items = mod.generate(ctx.with_seed(99))
        assert [(it.meta.source_id, it.split) for it in items] == [
            (it.meta.source_id, it.split) for it in alt_items
        ]

        for it in items:
            user_text = it.prompt[1].content
            assert len(user_text) <= MAX_PROMPT_CHARS
            assert _find_leak(user_text, known_ids) is None, (
                f"Leak in {it.id}: {user_text}"
            )

            # Scorer must give 1.0 to the gold answer and every alternative valid technique.
            res = score(it, it.answer, catalogs=ctx.catalogs)
            assert (
                res.score == 1.0
                and res.minerva_score == 1.0
                and res.correct
                and not res.parse_failed
            )
            for alt in it.meta.extra["valid_techniques"]:
                alt_res = score(
                    it, canonical_answer_json({"technique": alt}), catalogs=ctx.catalogs
                )
                assert (
                    alt_res.score == 1.0
                    and alt_res.minerva_score == 1.0
                    and alt_res.correct
                    and not alt_res.parse_failed
                )

    # Verify Sentinel dedup (oldest date kept), bare parent collapse, revoked remap, and truncation
    t07_items = {it.meta.source_id: it for it in t07.generate(ctx)}
    assert set(t07_items) == {
        "11111111-1111-1111-1111-111111111111",
        "22222222-2222-2222-2222-222222222222",
    }
    ps_item = t07_items["11111111-1111-1111-1111-111111111111"]
    assert ps_item.meta.date == "2024-03-15"
    assert ps_item.split in ("train", "dev")
    assert ps_item.meta.train_ok is True
    assert ps_item.meta.extra["valid_techniques"] == ["T1059.001"]
    assert "powershell.exe" in ps_item.prompt[1].content
    assert "at least once" in ps_item.prompt[1].content
    # Option B (Dec 5): names stay, IDs go; the item flags the name.
    assert "PowerShell" in ps_item.prompt[1].content.split("KQL query:")[0]
    assert ps_item.meta.extra["gold_name_in_text"] is True

    long_item = t07_items["22222222-2222-2222-2222-222222222222"]
    assert long_item.split == "test" and long_item.meta.train_ok is False
    assert long_item.meta.extra["query_truncated"] is True
    assert long_item.meta.extra["valid_techniques"] == ["T1685", "T1218.005"]
    assert isinstance(long_item.meta.extra["gold_name_in_text"], bool)

    # Verify Splunk deprecated skip, macro expansion, filter stripping, and code integrity
    t08_items = {it.meta.source_id: it for it in t08.generate(ctx)}
    assert set(t08_items) == {
        "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
        "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
    }
    mshta_item = t08_items["aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"]
    assert mshta_item.meta.date == "2024-05-01"
    assert mshta_item.meta.extra["filter_stripped"] is True
    assert mshta_item.meta.extra["macros_expanded"] is True
    assert "EventCode=1" in mshta_item.prompt[1].content
    assert 'process_name="mshta.exe"' in mshta_item.prompt[1].content
    assert isinstance(mshta_item.meta.extra["gold_name_in_text"], bool)

    ps_spl = t08_items["bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"]
    assert ps_spl.split == "test" and ps_spl.meta.train_ok is False
    assert ps_spl.meta.extra["valid_techniques"] == ["T1059.001", "T1685"]
    assert ps_spl.meta.extra["gold_name_in_text"] is True
    assert 'process_name="powershell.exe"' in ps_spl.prompt[1].content

    # Verify Atomic Red Team per-GUID date, manual steps, and filename/T-number masking
    t09_items = {it.meta.source_id: it for it in t09.generate(ctx)}
    assert len(t09_items) == 4
    a1 = t09_items["11111111-aaaa-4444-8888-111111111111"]
    assert a1.meta.date == "2023-02-01"
    assert a1.split in ("train", "dev")
    assert "powershell.exe" in a1.prompt[1].content
    a2 = t09_items["22222222-aaaa-4444-8888-222222222222"]
    assert a2.meta.date == "2025-10-05"
    assert a2.split == "test" and a2.meta.train_ok is False
    assert a2.meta.extra["executor"] == "manual"
    a3 = t09_items["33333333-aaaa-4444-8888-333333333333"]
    assert "at least once" in a3.prompt[1].content
    assert "mshta.exe" in a3.prompt[1].content
    # Glued IDs go, look-alike query tokens stay, and the Executor line counts
    # for gold_name_in_text.
    a4 = t09_items["44444444-aaaa-4444-8888-444444444444"]
    a4_text = a4.prompt[1].content
    assert "AtomicTest[TECHNIQUE_ID].ps1" in a4_text
    assert "AtomicRedTeam[TECHNIQUE_ID]\\[TECHNIQUE_ID]out.txt" in a4_text
    assert "HKLM\\Services\\[TECHNIQUE_ID]PacketCapture" in a4_text
    assert "Time_Event4722" in a4_text and "4sgryt3436" in a4_text
    assert "annotations.mitre_attack.mitre_tactic_id" in a4_text
    assert "PowerShell" not in a4_text.split("Executor:")[0]
    assert a4.meta.extra["gold_name_in_text"] is True


def test_mask_ids_and_urls_glued_ids_and_tags() -> None:
    known = frozenset({"T1105", "T1546.011", "T1036.003", "T1205"})
    text = (
        "AtomicTestT1105.js AtomicRedTeamT1546.011 run_T1036_003_x "
        "\\Services\\T1205PacketCapture Time_Event4722 Event4723 4sgryt3436 T9999abc "
        "\\T1036_003x"
    )
    out, changed = mask_ids_and_urls(text, known)
    assert changed
    assert out == (
        "AtomicTest[TECHNIQUE_ID].js AtomicRedTeam[TECHNIQUE_ID] run_[TECHNIQUE_ID]_x "
        "\\Services\\[TECHNIQUE_ID]PacketCapture Time_Event4722 Event4723 4sgryt3436 "
        "T9999abc \\[TECHNIQUE_ID]x"
    )
    # Without a catalog only IDs with no letter or digit around them go.
    assert mask_ids_and_urls(text)[0] == text.replace(
        "_T1036_003_", "_[TECHNIQUE_ID]_"
    ).replace("\\T1036_003x", "\\[TECHNIQUE_ID]_003x")

    spl = (
        "| tstats count from datamodel=Risk.All_Risk "
        "by All_Risk.annotations.mitre_attack.mitre_tactic_id Invoke-Attack.ps1"
    )
    assert mask_ids_and_urls(spl) == (spl, False)
    tags = (
        "tags: attack.execution, attack.t1059.001, attack.TA0002, attack.g0007, "
        "attack.s0002, attack.initial-access, attack.defense_evasion attack.impact_x"
    )
    assert mask_ids_and_urls(tags)[0] == (
        "tags: [MITRE_TAG], [MITRE_TAG], [MITRE_TAG], [MITRE_TAG], "
        "[MITRE_TAG], [MITRE_TAG], [MITRE_TAG] attack.impact_x"
    )
    # Every ATT&CK link goes, not only technique and tactic pages.
    assert mask_ids_and_urls(
        "See https://attack.mitre.org/software/S0266/ (attack.mitre.org)."
    ) == ("See [MITRE_URL] ([MITRE_URL]).", True)


def test_build_determinism_synthetic(tmp_path: Path) -> None:
    ctx = _setup_synthetic_sources(tmp_path)
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    r1 = build(["t07", "t08", "t09"], ctx, out1)
    r2 = build(["t07", "t08", "t09"], ctx, out2)
    for tid in ("t07", "t08", "t09"):
        assert set(r1[tid]["files"]) == set(r2[tid]["files"])
        for split, info in r1[tid]["files"].items():
            assert r2[tid]["files"][split]["sha256"] == info["sha256"]


def _real_sources_ready() -> bool:
    raw = Path(os.environ.get("CYBERCTI_RAW_DIR", "data/raw"))
    if not (raw / "catalogs" / "attack" / "enterprise-attack.json").is_file():
        return False
    for name in ("azure_sentinel", "splunk_security_content", "atomic_red_team"):
        if not (raw / "sources" / name / "repo").is_dir():
            return False
    atomic_cache = DEFAULT_INTERIM_DIR / "atomic_red_team_dates.json"
    if not atomic_cache.is_file():
        return False
    commit = read_repo_commit(raw / "sources" / "atomic_red_team" / "repo")
    try:
        data = json.loads(atomic_cache.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("commit") == commit


@pytest.mark.skipif(
    not _real_sources_ready(),
    reason="Real sources or precomputed atomic date cache not present",
)
def test_real_t07_t09_build_leakage_and_scorer(tmp_path: Path) -> None:
    ctx = GenContext.from_config(load_data_config())
    known_ids = _known_ids(ctx)
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    r1 = build(["t07", "t08", "t09"], ctx, out1)
    r2 = build(["t07", "t08", "t09"], ctx, out2)

    for tid, mod in [("t07", t07), ("t08", t08), ("t09", t09)]:
        assert {"train", "test"} <= set(r1[tid]["files"])
        for split, info in r1[tid]["files"].items():
            assert r2[tid]["files"][split]["sha256"] == info["sha256"]

        items = mod.generate(ctx)
        assert len(items) > 1000
        for it in items:
            user_text = it.prompt[1].content
            assert len(user_text) <= MAX_PROMPT_CHARS
            assert _find_leak(user_text, known_ids) is None, (
                f"Leak in {it.id}: {user_text[:300]}"
            )
            assert "[REDACTED]" not in user_text
            assert isinstance(it.meta.extra.get("gold_name_in_text"), bool)
            res = score(it, it.answer, catalogs=ctx.catalogs)
            assert (
                res.score == 1.0
                and res.minerva_score == 1.0
                and res.correct
                and not res.parse_failed
            )
            for alt in it.meta.extra.get("valid_techniques", []):
                alt_res = score(
                    it,
                    canonical_answer_json({"technique": alt}),
                    catalogs=ctx.catalogs,
                )
                assert (
                    alt_res.score == 1.0
                    and alt_res.minerva_score == 1.0
                    and alt_res.correct
                )


def test_mask_glued_ids_without_separator_or_with_hyphen() -> None:
    known = frozenset({"T1137.005", "T1137.001", "T1547.007", "T1222.002", "T1003"})
    text = (
        "T1137005_hidden_rule_create.ps1 /tmp/t1547007_loginwindow-backup.plist "
        "/tmp/ T1222002 T1137-001_Flag1.txt boot1003 reboot1003x"
    )
    out, _ = mask_ids_and_urls(text, known)
    assert out == (
        "[TECHNIQUE_ID]_hidden_rule_create.ps1 /tmp/[TECHNIQUE_ID]_loginwindow-backup.plist "
        "/tmp/ [TECHNIQUE_ID] [TECHNIQUE_ID]_Flag1.txt boot1003 reboot1003x"
    )
