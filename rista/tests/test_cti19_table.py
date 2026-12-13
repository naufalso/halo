"""Tests for the several-seed part of scripts/cti19_table.py (means, stratified 2 SE, paired differences)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "cti19_table", Path(__file__).resolve().parents[1] / "scripts" / "cti19_table.py"
)
ct = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(ct)


def test_mean_se_stratified_by_task():
    per = {"a": {"1": 0.0, "2": 100.0}, "b": {"1": 50.0, "2": 50.0, "3": 50.0}}
    mu, se = ct.mean_se(per, ["a", "b"])
    assert mu == pytest.approx(50.0)
    # var_a = 5000 (n 2), var_b = 0: SE = sqrt(5000 / 2) / 2
    assert se == pytest.approx((5000 / 2) ** 0.5 / 2)


def _seed_data(model, seeds, val):
    return {s: {model: {"task": {t: {f"{t}_{i}": val(s, t, i) for i in range(ct.EXPECTED[t])} for t in ct.TASKS},
                        "src": {}}} for s in seeds}


def test_multi_seed_rows_average_seeds_and_pair_items():
    seeds = [42, 43, 44]
    a = _seed_data("su_v5_ep2", seeds, lambda s, t, i: 1.0 if (i + s) % 2 else 0.0)
    b = _seed_data("r9", seeds, lambda s, t, i: 0.0)
    by_seed = {s: {**a[s], **b[s]} for s in seeds}
    # r9 lacks t10 at seed 44: its CTI-19 is "mixed" with no 2 SE, its CTI-17 keeps all three seeds
    del by_seed[44]["r9"]["task"]["t10"]
    rows = ct.multi_seed_rows(by_seed, seeds, ["su_v5_ep2", "r9"])
    ra = next(r for r in rows if r["model"] == "su_v5_ep2")
    rb = next(r for r in rows if r["model"] == "r9")
    assert ra["cti17_seeds"] == "42,43,44" and ra["cti17_2se"] is not None
    assert rb["cti17_seeds"] == "42,43,44" and rb["cti19_seeds"] == "mixed" and rb["cti19_2se"] is None
    # seed-averaged item scores of a: 1/3 or 2/3 -> task means near 50
    assert ra["task_mean"]["t01"] == pytest.approx(100 * (sum(((i + 42) % 2 + (i + 43) % 2 + (i + 44) % 2) / 3
                                                               for i in range(118)) / 118))
    p = ct.paired(rows, "su_v5_ep2", "r9", seeds)
    assert p["cti17"] == pytest.approx(ra["cti17"]) and p["cti17_2se"] is not None and p["cti19"] is None
