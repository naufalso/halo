"""Tests for scripts/scaleup_rl_v3.py (allocation and per-row reply stats)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import scaleup_rl_v3 as v3


def test_allocate_by_weight_when_every_stratum_is_large():
    q = v3.allocate({"a": 1000, "b": 1000, "c": 1000}, {"a": 1, "b": 2, "c": 1}, 400)
    assert q == {"a": 100, "b": 200, "c": 100}


def test_allocate_small_stratum_gives_all_and_rest_is_shared():
    q = v3.allocate({"a": 10, "b": 1000, "c": 1000}, {"a": 2, "b": 1, "c": 1}, 400)
    assert q["a"] == 10
    assert q["b"] + q["c"] == 390
    assert abs(q["b"] - q["c"]) <= 1


def test_allocate_takes_everything_when_pool_is_smaller_than_target():
    q = v3.allocate({"a": 5, "b": 7}, {"a": 1, "b": 1, "c": 3}, 100)
    assert q == {"a": 5, "b": 7}


def test_allocate_never_exceeds_availability():
    avail = {"a": 3, "b": 50, "c": 9, "d": 400}
    q = v3.allocate(avail, {"a": 10, "b": 10, "c": 40, "d": 5}, 120)
    assert sum(q.values()) == 120
    assert all(q[s] <= avail[s] for s in q)


def test_reply_stats_long_counts_prompt_plus_completion_and_length_finish():
    rs = [
        {"score": 1.0, "finish_reason": "stop", "completion_tokens": 7000},  # 7000 + 1500 > 8192
        {"score": 0.0, "finish_reason": "length", "completion_tokens": 8192},
        {"score": 0.0, "finish_reason": "stop", "completion_tokens": 1000},
        {"score": 0.5, "finish_reason": "stop", "completion_tokens": None, "api_error": "x"},
    ]
    st = v3.reply_stats(rs, 1500, 8192)
    assert st["n"] == 4
    assert st["n_long"] == 2
    assert st["n_length"] == 1
    assert st["errors"] == 1
    assert st["score_min"] == 0.0 and st["score_max"] == 1.0
