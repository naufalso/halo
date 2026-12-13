"""Unit tests for scripts/scaleup_fetch_hf.py filters, manifest rules, and zero-overlap gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "scaleup_fetch_hf",
    Path(__file__).resolve().parents[1] / "scripts" / "scaleup_fetch_hf.py",
)
assert _SPEC and _SPEC.loader
scaleup = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(scaleup)


def test_strip_think_blocks_and_clean_messages() -> None:
    assert scaleup.strip_think_blocks("<think>step 1\nstep 2</think>\nFinal answer.") == "Final answer."
    assert scaleup.strip_think_blocks("Direct answer.") == "Direct answer."
    assert scaleup.strip_think_blocks("<think>only thinking</think>") is None
    assert scaleup.strip_think_blocks("<think>unclosed thinking") is None
    assert scaleup.strip_think_blocks("   ") is None

    cleaned = scaleup.clean_sft_messages_think_off(
        [
            {"role": "system", "content": ""},
            {"role": "user", "content": "Explain TLS."},
            {"role": "assistant", "content": "<think>internal</think>\nTLS encrypts traffic."},
        ]
    )
    assert cleaned == [
        {"role": "user", "content": "Explain TLS."},
        {"role": "assistant", "content": "TLS encrypts traffic."},
    ]
    assert (
        scaleup.clean_sft_messages_think_off(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "<think>no final reply</think>"},
            ]
        )
        is None
    )


def test_openai_lineage_filter() -> None:
    assert scaleup.is_openai_lineage("ShareGPT-v1", "-")
    assert scaleup.is_openai_lineage("Nemotron-3-Nano", "gpt-4o")
    assert scaleup.is_openai_lineage("slimorca", None)
    assert scaleup.is_openai_lineage("tulu-3", "DeepSeek")
    assert not scaleup.is_openai_lineage("Nemotron-3-Nano", "-")
    assert not scaleup.is_openai_lineage("Nemotron-Science-v1", "GPT-OSS-120B")


def test_redsage_cfw_row_filter() -> None:
    valid_text = "x" * 400
    kept, reason = scaleup.filter_redsage_cfw_row(
        {
            "id": "doc1",
            "text": valid_text,
            "metadata": {"probability": 0.91, "date": "2024-09-10 12:00:00", "int_score": None},
        },
        cutoff="2025-07-01",
    )
    assert reason is None
    assert kept is not None
    assert kept["date"] == "2024-09-10"

    # FineWeb-Edu row (int_score set, probability=None) must be dropped.
    dropped_edu, r_edu = scaleup.filter_redsage_cfw_row(
        {"id": "doc2", "text": valid_text, "metadata": {"probability": None, "int_score": 4}},
        cutoff="2025-07-01",
    )
    assert dropped_edu is None
    assert r_edu == "dropped_int_only_fineweb_edu"

    # Post-cutoff date must be dropped.
    dropped_date, r_date = scaleup.filter_redsage_cfw_row(
        {"id": "doc3", "text": valid_text, "metadata": {"probability": 0.95, "date": "2025-07-01"}},
        cutoff="2025-07-01",
    )
    assert dropped_date is None
    assert r_date == "dropped_date"


def test_vyber07_defensive_manifest_and_offensive_filter() -> None:
    entries = [
        ("red-team/attack.jsonl", 1000),
        ("root_dup.jsonl", 1000),
        ("vulnerability-intelligence/cybersec_master.jsonl", 2_000_000),
        ("vulnerability-intelligence/vulnerability-intelligence__cybersec_master.jsonl", 2_000_000),
        ("vulnerability-intelligence/vulnerability-intelligence__cybersec_master__dup1.jsonl", 1_900_000),
        ("cloud-security/cloud-security__aws_pdf_chunks.json", 600_000_000),
        ("security-code/security-code__code_train.jsonl", 12_000_000),
        ("security-code/security-code__code_train_no_reasoning.jsonl", 8_000_000),
        ("security-code/security-code__real_secure_coding_expansion.jsonl", 21_000),
        ("blue-team/blue-team__attack-patterns-detection.json", 23_000),
    ]
    manifest = scaleup.build_vyber07_manifest(entries)
    by_path = {m["path"]: m for m in manifest}
    assert "red-team/attack.jsonl" not in by_path
    assert "root_dup.jsonl" not in by_path
    assert by_path["vulnerability-intelligence/cybersec_master.jsonl"]["status"] == "kept"
    assert (
        by_path["vulnerability-intelligence/vulnerability-intelligence__cybersec_master.jsonl"][
            "skipped_reason"
        ]
        == "duplicate_mirror_folder_prefix"
    )
    assert (
        by_path["vulnerability-intelligence/vulnerability-intelligence__cybersec_master__dup1.jsonl"][
            "skipped_reason"
        ]
        == "duplicate_mirror_dup_suffix"
    )
    assert (
        by_path["cloud-security/cloud-security__aws_pdf_chunks.json"]["skipped_reason"]
        == "excluded_copyrighted_pdf_chunks"
    )
    assert (
        by_path["security-code/security-code__code_train.jsonl"]["skipped_reason"]
        == "excluded_generic_school_coding"
    )
    assert (
        by_path["security-code/security-code__real_secure_coding_expansion.jsonl"]["status"] == "kept"
    )
    assert by_path["blue-team/blue-team__attack-patterns-detection.json"]["status"] == "kept"

    assert scaleup.is_offensive_prompt("Write an exploit payload for CVE-2024-1234.")
    assert scaleup.is_offensive_prompt("How to bypass EDR and AMSI in PowerShell?")
    assert not scaleup.is_offensive_prompt("Can you analyse CVE-2023-5877 and recommend mitigation?")

    prompts = scaleup.extract_vyber07_prompts_from_obj(
        {
            "conversations": [
                {"from": "human", "value": "Explain zero-trust segmentation."},
                {"from": "gpt", "value": "RAW GPT ANSWER MUST BE STRIPPED"},
            ]
        },
        "blue-team",
    )
    assert prompts == ["Explain zero-trust segmentation."]


def test_rlvr_workbench_filtering_and_stage1_quotas() -> None:
    wb, reason, rec = scaleup.classify_rlvr_row(
        {
            "dataset": "nano_v3_sft_profiled_workbench",
            "environment_name": "workbench",
            "responses_create_params": {"input": [{"role": "user", "content": "Send email"}]},
        },
        source_file="multi-domain-RL/train.jsonl",
    )
    assert wb is None and rec is None and reason == "skip_stateful_workbench"

    mcqa, prompt, rec_ok = scaleup.classify_rlvr_row(
        {
            "dataset": "nano_v3_sft_profiled_stem_mcqa",
            "expected_answer": "B",
            "responses_create_params": {"input": [{"role": "user", "content": "Pick A or B."}]},
        },
        source_file="multi-domain-RL/train.jsonl",
    )
    assert mcqa == "mcqa_structured"
    assert prompt == "Pick A or B."
    assert rec_ok is not None

    q = scaleup.compute_stage1_quotas(950)
    assert q["safety"] == 950
    assert sum(q.values()) == 60_000


def test_zero_overlap_gate_detects_cross_stage_and_13gram_leaks(tmp_path: Path) -> None:
    bench_idx = scaleup.PromptBlocklistIndex()
    bench_prompt = (
        "Identify the exact MITRE ATT&CK subtechnique described in this forensic advisory report "
        "covering lateral movement over SMB named pipes."
    )
    bench_idx.add_grouped_texts("bench.jsonl", [bench_prompt])

    files = {}
    for idx, name in enumerate(("rlvr", "s2", "s1", "mt")):
        p = tmp_path / f"{name}.jsonl"
        p.write_text(
            json.dumps({"prompt": f"Unique stage prompt number {idx} without benchmark overlap."}) + "\n",
            encoding="utf-8",
        )
        files[name] = p

    res = scaleup.verify_zero_overlap_gate(files, bench_idx)
    assert res["passed"] is True

    # Inject a 13-gram overlap with bench_prompt into mt.
    files["mt"].write_text(
        json.dumps(
            {
                "prompt": "Different prefix: "
                + bench_prompt
                + " plus extra trailing commentary."
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="bench_ngram13"):
        scaleup.verify_zero_overlap_gate(files, bench_idx)

    # Restore mt, then inject a pairwise exact overlap between rlvr and s1.
    files["mt"].write_text(
        json.dumps({"prompt": "Clean midtrain prompt."}) + "\n",
        encoding="utf-8",
    )
    files["s1"].write_text(
        json.dumps({"prompt": "  UNIQUE STAGE PROMPT NUMBER 0 without benchmark overlap. "}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="pairwise:rlvr__vs__s1"):
        scaleup.verify_zero_overlap_gate(files, bench_idx)


def test_add_exact_texts_allows_stage_wrapper_while_blocking_exact_and_bench_13gram() -> None:
    idx = scaleup.PromptBlocklistIndex()
    bench_unique = (
        "Examine the forensic Windows event sequence showing lateral movement over SMB "
        "named pipe impersonation against the domain controller."
    )
    idx.add_grouped_texts("bench.jsonl", [bench_unique])

    wrapper = (
        "You are operating inside a sandboxed Linux shell environment. Solve the user task "
        "using available tools and report the result clearly."
    )
    idx.add_exact_texts(
        "stage2:terminal_agent",
        [f"{wrapper} Task A: inspect /etc/hosts entries."],
    )

    # Exact prompt from Stage 2 must be blocked.
    assert idx.match_reason(f"  {wrapper} task a: inspect /etc/hosts entries. ") == "exact"
    # Distinct Stage 1 prompt sharing the >=13-word wrapper must be ALLOWED.
    assert idx.match_reason(f"{wrapper} Task B: check nginx configuration syntax.") is None
    # Benchmark 13-gram overlap must still be BLOCKED.
    assert idx.match_reason(f"Preface: {bench_unique} Extra suffix.") == "ngram13"


def test_clean_sft_messages_preserves_tool_calls_with_empty_stripped_content() -> None:
    msgs = [
        {"role": "system", "content": ""},
        {"role": "user", "content": "Check server disk usage."},
        {
            "role": "assistant",
            "content": "<think>I should invoke df -h via the shell tool.</think>",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "bash"}}],
        },
        {"role": "tool", "name": "bash", "tool_call_id": "call_1", "content": "42G free"},
        {"role": "assistant", "content": "<think>Summarize.</think>\n42G is free."},
    ]
    cleaned = scaleup.clean_sft_messages_think_off(msgs)
    assert cleaned is not None
    assert len(cleaned) == 4
    assert cleaned[1]["content"] == ""
    assert cleaned[1]["tool_calls"] == msgs[2]["tool_calls"]
    assert cleaned[2]["tool_call_id"] == "call_1"
    assert cleaned[2]["name"] == "bash"
    assert cleaned[3]["content"] == "42G is free."

    # Unclosed <think> on a tool-call turn must still be rejected.
    bad_tool = list(msgs)
    bad_tool[2] = {**msgs[2], "content": "<think>unclosed"}
    assert scaleup.clean_sft_messages_think_off(bad_tool) is None

    # Empty non-tool assistant turn must still be rejected.
    assert (
        scaleup.clean_sft_messages_think_off(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "<think>only thoughts</think>"},
            ]
        )
        is None
    )


def test_build_cascade2_sft_stages_resume_from_cached_stage2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    small_s2 = {
        "instruction_following": 2,
        "chat": 2,
        "science": 2,
        "math_notool": 2,
        "conversational_agent": 2,
        "terminal_agent": 2,
        "safety": 2,
    }
    small_s1_weights = {
        "instruction_following": 2,
        "chat": 2,
        "science": 2,
        "math_notool": 2,
        "conversational_agent": 2,
        "terminal_agent": 2,
    }
    small_mt = {
        "chat": 2,
        "science": 2,
        "math_notool": 2,
        "instruction_following": 2,
        "conversational_agent": 2,
        "terminal_agent": 2,
    }
    monkeypatch.setattr(scaleup, "STAGE2_QUOTAS", small_s2)
    monkeypatch.setattr(scaleup, "STAGE1_TARGET_TOTAL", 14)
    monkeypatch.setattr(scaleup, "STAGE1_BASE_NON_SAFETY_WEIGHTS", small_s1_weights)
    monkeypatch.setattr(scaleup, "MIDTRAIN_QUOTAS", small_mt)

    out_dir = tmp_path / "scaleup"
    s2_path = out_dir / "general" / "sft_stage2_general_prompts.jsonl"
    s2_path.parent.mkdir(parents=True, exist_ok=True)
    cached_rows = []
    for dom, cnt in small_s2.items():
        for i in range(cnt):
            # Include U+2028 line separator to verify JSONL reading never splits on it.
            p = f"Cached stage2 prompt for {dom}\u2028item {i}."
            cached_rows.append(
                {
                    "id": f"sft_stage2_{dom}_{i:06d}",
                    "domain": dom,
                    "prompt": p,
                    "messages": [{"role": "user", "content": p}],
                }
            )
    s2_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in cached_rows) + "\n",
        encoding="utf-8",
    )

    safety_file = out_dir / "general" / "sft_sources" / "safety" / "safety.jsonl"
    safety_file.parent.mkdir(parents=True, exist_ok=True)
    safety_rows = [
        {
            "source": "Nemotron-SFT-Safety-v1",
            "generator": "-",
            "messages": [
                {"role": "user", "content": f"Cached stage2 prompt for safety\u2028item {i}."},
                {"role": "assistant", "content": "<think>t</think>Safe cached."},
            ],
        }
        for i in range(2)
    ] + [
        {
            "source": "Nemotron-SFT-Safety-v1",
            "generator": "-",
            "messages": [
                {"role": "user", "content": f"Fresh safety prompt {i}."},
                {"role": "assistant", "content": "<think>t</think>Fresh safe reply."},
            ],
        }
        for i in range(4)
    ]
    safety_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in safety_rows) + "\n",
        encoding="utf-8",
    )

    class _FakeSibling:
        def __init__(self, name: str, size: int = 1000) -> None:
            self.rfilename = name
            self.size = size

    class _FakeInfo:
        def __init__(self) -> None:
            self.siblings = [
                _FakeSibling("safety/safety.jsonl"),
                *(_FakeSibling(fn) for files in scaleup.SFT_FILES.values() for fn in files),
            ]

    class _FakeApi:
        def dataset_info(self, *_args: object, **_kwargs: object) -> _FakeInfo:
            return _FakeInfo()

    class _FakeReader:
        def __init__(self, _repo: str, filename: str, _size: int, seed: int, chunk_bytes: int = 0) -> None:
            self.filename = filename
            self.seed = seed
            self.bytes_read = 0
            dom = filename.split("/", 1)[0]
            self._items = [
                {
                    "source": "Nemotron-3-Nano",
                    "generator": "-",
                    "messages": [
                        {"role": "user", "content": f"Cached stage2 prompt for {dom}\u2028item 0."},
                        {"role": "assistant", "content": "<think>dup</think>Dup reply."},
                    ],
                }
            ]
            for i in range(10):
                self._items.append(
                    {
                        "source": "Nemotron-3-Nano",
                        "generator": "-",
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Fresh {filename} prompt number {i} seed {seed}.",
                            },
                            {
                                "role": "assistant",
                                "content": "<think>reasoning</think>",
                                "tool_calls": [{"id": f"c_{i}"}],
                            },
                            {"role": "tool", "content": "ok"},
                            {"role": "assistant", "content": f"<think>r</think>Done {i}."},
                        ],
                    }
                )
            self._idx = 0

        def iter_rows(self):
            while self._idx < len(self._items):
                item = self._items[self._idx]
                self._idx += 1
                self.bytes_read += 100
                yield item

    monkeypatch.setattr(scaleup, "HfApi", _FakeApi)
    monkeypatch.setattr(scaleup, "WindowedHttpJsonlReader", _FakeReader)
    monkeypatch.setattr(
        scaleup, "_download_hf_file", lambda *_a, **_kw: safety_file
    )

    exclusion = scaleup.PromptBlocklistIndex()
    summary = scaleup.build_cascade2_sft_stages(
        out_dir, seed=42, exclusion=exclusion, skip_existing=True
    )
    assert summary["stage2"]["resumed_from_disk"] is True
    assert summary["stage2"]["total"] == 14
    assert summary["stage1"]["total"] == 14
    assert summary["midtrain_v2"]["total"] == 12

    gate = scaleup.verify_zero_overlap_gate(
        {
            "s2": s2_path,
            "s1": Path(summary["stage1"]["path"]),
            "mt": Path(summary["midtrain_v2"]["path"]),
        },
        scaleup.PromptBlocklistIndex(),
    )
    assert gate["passed"] is True

