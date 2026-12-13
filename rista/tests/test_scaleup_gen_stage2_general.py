"""Unit tests for Stage 2 general normalization/sharding and per-kind midtrain forms."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]

_S2_SPEC = importlib.util.spec_from_file_location(
    "scaleup_gen_stage2_general",
    _ROOT / "scripts" / "scaleup_gen_stage2_general.py",
)
assert _S2_SPEC and _S2_SPEC.loader
s2gen = importlib.util.module_from_spec(_S2_SPEC)
_S2_SPEC.loader.exec_module(s2gen)

_MT_SPEC = importlib.util.spec_from_file_location(
    "stage4_midtrain_generate",
    _ROOT / "scripts" / "stage4_midtrain_generate.py",
)
assert _MT_SPEC and _MT_SPEC.loader
mtgen = importlib.util.module_from_spec(_MT_SPEC)
_MT_SPEC.loader.exec_module(mtgen)


def test_normalize_messages_for_gemma_handles_tools_systems_and_merging() -> None:
    msgs = [
        {"role": "system", "content": "Primary system rule."},
        {"role": "system", "content": "Extra policy rule."},
        {"role": "user", "content": "First user ask."},
        {"role": "assistant", "content": ""},
        {"role": "tool", "content": '{"ok": true}'},
        {"role": "user", "content": "Follow-up question."},
        {"role": "assistant", "content": "   "},
    ]
    norm = s2gen.normalize_messages_for_gemma(msgs)
    assert norm == [
        {"role": "system", "content": "Primary system rule.\n\nExtra policy rule."},
        {
            "role": "user",
            "content": 'First user ask.\n\n[Tool Output]\n{"ok": true}\n\nFollow-up question.',
        },
    ]

    # Alternating valid user/assistant/tool/user conversation keeps assistant turns intact.
    alt = [
        {"role": "user", "content": "Look up order."},
        {"role": "assistant", "content": "Calling lookup."},
        {"role": "tool", "content": "order=42"},
        {"role": "user", "content": "Summarize it."},
    ]
    assert s2gen.normalize_messages_for_gemma(alt) == [
        {"role": "user", "content": "Look up order."},
        {"role": "assistant", "content": "Calling lookup."},
        {"role": "user", "content": "[Tool Output]\norder=42\n\nSummarize it."},
    ]


def test_normalize_messages_for_gemma_rejects_invalid_endpoints() -> None:
    assert s2gen.normalize_messages_for_gemma([]) is None
    assert s2gen.normalize_messages_for_gemma([{"role": "system", "content": "only sys"}]) is None
    assert (
        s2gen.normalize_messages_for_gemma(
            [
                {"role": "assistant", "content": "started wrong"},
                {"role": "user", "content": "hi"},
            ]
        )
        is None
    )
    assert (
        s2gen.normalize_messages_for_gemma(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "ended on assistant"},
            ]
        )
        is None
    )


def test_iter_shard_and_stratified_preflight(tmp_path: Path) -> None:
    p = tmp_path / "prompts.jsonl"
    rows = []
    for dom in s2gen.STAGE2_DOMAINS:
        for i in range(4):
            rows.append(
                {
                    "id": f"{dom}_{i}",
                    "domain": dom,
                    "source": "src",
                    "generator": "-",
                    "license": "nvidia-open-model-license",
                    "dataset": "ds",
                    "messages": [{"role": "user", "content": f"Prompt {dom} {i}"}],
                }
            )
    rows.append(
        {
            "id": "bad_row",
            "domain": "chat",
            "messages": [{"role": "assistant", "content": "only assistant"}],
        }
    )
    p.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    reqs, skips = s2gen.iter_stage2_requests(p, seed=42)
    assert len(reqs) == 28
    assert skips == {"starts_with_assistant": 1}

    shards = [s2gen.shard_requests(reqs, shard_index=i, num_shards=4) for i in range(4)]
    assert sum(len(s) for s in shards) == 28
    assert len({r["id"] for s in shards for r in s}) == 28

    with pytest.raises(ValueError):
        s2gen.shard_requests(reqs, shard_index=4, num_shards=4)

    pick = s2gen.select_stratified_preflight(reqs, 14)
    assert len(pick) == 14
    dom_counts = {d: sum(1 for r in pick if r["domain"] == d) for d in s2gen.STAGE2_DOMAINS}
    assert all(c == 2 for c in dom_counts.values())


def test_midtrain_build_requests_respects_per_kind_forms() -> None:
    cfg = {
        "model": {"hf_id": "m", "revision": "r"},
        "system": "sys",
        "forms": {"lesson": "L", "paraphrase": "P", "qa": "Q"},
        "analysis_form_by_kind": {"default": "lesson"},
        "plan": {
            "seed": 101,
            "forms": ["lesson", "paraphrase", "qa"],
            "kinds": {
                "attack_technique": {"samples_per_form": 1, "max_seeds": None},
                "nvd_cve": {
                    "samples_per_form": 1,
                    "max_seeds": None,
                    "one_form_per_seed": True,
                    "forms": ["lesson", "qa"],
                },
            },
        },
    }
    seeds = [
        {
            "seed_id": "atk_1",
            "kind": "attack_technique",
            "source": "s",
            "source_id": "T1059",
            "text": "Technique text",
        },
        *[
            {
                "seed_id": f"cve_{i}",
                "kind": "nvd_cve",
                "source": "nvd",
                "source_id": f"CVE-2024-000{i}",
                "text": f"CVE text {i}",
            }
            for i in range(12)
        ],
    ]
    reqs = mtgen.build_requests(cfg, seeds, pilot=False)
    atk_forms = sorted(r["form"] for r in reqs if r["kind"] == "attack_technique")
    cve_forms = {r["form"] for r in reqs if r["kind"] == "nvd_cve"}
    assert atk_forms == ["lesson", "paraphrase", "qa"]
    assert cve_forms <= {"lesson", "qa"}
    assert len([r for r in reqs if r["kind"] == "nvd_cve"]) == 12
