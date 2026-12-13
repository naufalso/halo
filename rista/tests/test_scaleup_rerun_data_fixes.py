"""Tests for scripts/scaleup_rerun_data_fixes.py: the post-cutoff ID filter and the turn-boundary split."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rerun_fixes", REPO / "scripts/scaleup_rerun_data_fixes.py")
fx = importlib.util.module_from_spec(spec)
sys.modules["rerun_fixes"] = fx
spec.loader.exec_module(fx)


class CharRenderer:
    """Length = characters of every content plus 10 per message (stands in for the tokenizer)."""

    def length(self, messages, effort):
        return sum(len(m.get("content") or "") + 10 for m in messages)

    def reply_tokens(self, messages):
        return sum(len(m.get("content") or "") for m in messages if m["role"] == "assistant")


def m(role, n, tag=""):
    return {"role": role, "content": (tag or role[0]) * n, "reasoning": ""}


def test_exchanges_keep_tool_results_with_their_call():
    rest = [m("user", 1), m("assistant", 1), m("tool", 1), m("assistant", 1), m("user", 1), m("assistant", 1),
            m("user", 1)]
    ex = fx.exchanges(rest)
    assert [[x["role"] for x in e] for e in ex] == [["user", "assistant", "tool", "assistant"], ["user", "assistant"]]


def test_split_never_repeats_an_assistant_turn_and_keeps_the_task():
    msgs = [m("system", 5, "S"), m("user", 20, "T")]
    for i in range(6):
        if i:
            msgs.append(m("user", 30, str(i)))
        msgs.append(m("assistant", 40, chr(ord("a") + i)))
    row = {"id": "r", "messages": msgs, "reasoning_effort": "off"}
    parts, info = fx.split_row(row, CharRenderer(), limit=200)
    assert len(parts) > 1 and info["exchanges_dropped"] == 0
    seen = [x["content"] for p in parts for x in p if x["role"] == "assistant"]
    assert seen == [x["content"] for x in msgs if x["role"] == "assistant"]  # each reply once, in order
    for p in parts:
        assert p[0]["content"] == "S" * 5 and p[1]["content"] == "T" * 20  # system and task in every chunk
        assert CharRenderer().length(p, "off") <= 200
        assert p[-1]["role"] == "assistant"


def test_split_drops_an_exchange_that_cannot_fit():
    msgs = [m("user", 10, "T"), m("assistant", 10), m("user", 500, "X"), m("assistant", 10, "y"),
            m("user", 10, "Z"), m("assistant", 10, "z")]
    parts, info = fx.split_row({"id": "r", "messages": msgs}, CharRenderer(), limit=100)
    assert info["exchanges_dropped"] == 1 and info["reply_tokens_dropped"] == 10
    assert all("X" * 500 not in x["content"] for p in parts for x in p)
    assert [x["content"] for p in parts for x in p if x["role"] == "assistant"] == ["a" * 10, "z" * 10]


def test_single_turn_row_too_long_gives_no_parts():
    parts, info = fx.split_row({"id": "r", "messages": [m("user", 500), m("assistant", 5)]}, CharRenderer(), 100)
    assert parts == [] and info["exchanges_dropped"] == 1


def test_postcut_matches_audit_rule(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    rows = [
        {"id": "keep", "messages": [{"role": "user", "content": "T1059 and T1685x are fine"}]},
        {"id": "drop_msg", "messages": [{"role": "assistant", "content": "uses T1685.005 here"}]},
        {"id": "drop_meta", "title": "TA0112", "messages": [{"role": "user", "content": "x"}]},
        {"id": "drop_json", "messages": [{"role": "user", "content": json.dumps({"t": ["T1680"]})}]},
    ]
    (src / "a.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ids = tmp_path / "ctx.json"
    ids.write_text(json.dumps({"cutoff": "2025-07-01", "post_technique_ids": ["T1680", "T1685.005", "TA0112"]}))
    out = tmp_path / "out"
    ns = type("A", (), {"ids_json": str(ids), "src_dir": str(src), "glob": "*.jsonl", "out_dir": str(out),
                        "count_only": False, "report_dir": "", "nproc": 1})
    fx.cmd_postcut(ns)
    kept = (out / "a.jsonl").read_text().splitlines()
    assert kept == [json.dumps(rows[0])]
    rep = json.loads((out / "report.json").read_text())
    assert rep["rows_dropped"] == 3 and rep["dropped_rows_hit_outside_messages_only"] == 1
    assert (out / "SHA256SUMS").read_text().split()[1] == "a.jsonl"
    with pytest.raises(SystemExit):
        fx.cmd_postcut(ns)  # never overwrites
