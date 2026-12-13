"""Tests for the Stage 3 data foundation: config, split rule, build checks, t18 entry point."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cybercti.data.build import build, check_items
from cybercti.data.config import GenContext, load_data_config, stable_unit
from cybercti.schema import ChatMessage, Item, ItemMeta

REPO = Path(__file__).resolve().parents[1]
CATALOG = REPO / "data/raw/catalogs/attack/enterprise-attack.json"


def _ctx(**kw) -> GenContext:
    base = {
        "cutoff_date": "2025-07-01",
        "seed": 42,
        "split_seed": 42,
        "dev_fraction": 0.05,
        "undated_test_fraction": 0.10,
        "raw_dir": REPO / "data/raw",
    }
    base.update(kw)
    return GenContext(**base)


def _item(split: str, date: str | None, train_ok: bool | None) -> Item:
    return Item(
        id=f"t12_{split}_{date}",
        task="t12",
        split=split,
        prompt=[ChatMessage(role="user", content="x")],
        answer=json.dumps({"technique": "T1059"}),
        meta=ItemMeta(
            source="s",
            source_id="k",
            date=date,
            license="Apache-2.0",
            generator_version="0",
            train_ok=train_ok,
        ),
    )


def test_config_loads_and_env_overrides_raw_dir(monkeypatch, tmp_path) -> None:
    cfg = load_data_config()
    assert len(cfg.cutoff_date) == 10
    monkeypatch.setenv("CYBERCTI_RAW_DIR", str(tmp_path))
    ctx = GenContext.from_config(load_data_config(), cutoff_date="2024-01-01", seed=7)
    assert ctx.raw_dir == tmp_path
    assert ctx.cutoff_date == "2024-01-01"
    assert ctx.seed == 7 and ctx.split_seed == cfg.seed
    with pytest.raises(ValueError):
        GenContext.from_config(cfg, cutoff_date="2024-1-1")


def test_stable_unit_is_deterministic_and_uniform() -> None:
    vals = [stable_unit(f"CVE-{i}", 42) for i in range(20000)]
    assert vals == [stable_unit(f"CVE-{i}", 42) for i in range(20000)]
    assert all(0.0 <= v < 1.0 for v in vals)
    assert 0.09 < sum(v < 0.1 for v in vals) / len(vals) < 0.11


def test_split_rule() -> None:
    ctx = _ctx()
    assert ctx.split_for("a", "2025-07-01") == "test"
    assert ctx.split_for("a", "2025-07-01T00:00:00Z") == "test"
    assert ctx.split_for("a", "2025-06-30") in {"train", "dev"}
    keys = [f"k{i}" for i in range(20000)]
    dated = [ctx.split_for(k, "2020-01-01") for k in keys]
    assert set(dated) == {"train", "dev"}
    assert 0.04 < dated.count("dev") / len(keys) < 0.06
    undated = [ctx.split_for(k, None) for k in keys]
    assert 0.09 < undated.count("test") / len(keys) < 0.11
    assert 0.04 < undated.count("dev") / len(keys) < 0.06
    # The sampling seed never moves records between splits.
    assert [ctx.with_seed(99).split_for(k, None) for k in keys] == undated


def test_check_items_enforces_cutoff_and_train_ok() -> None:
    ctx = _ctx()
    check_items(
        "t12",
        [_item("test", "2025-08-01", False), _item("train", "2024-01-01", True)],
        ctx,
    )
    with pytest.raises(ValueError, match="before the cutoff"):
        check_items("t12", [_item("test", "2025-01-01", False)], ctx)
    with pytest.raises(ValueError, match="on or after the cutoff"):
        check_items("t12", [_item("train", "2025-08-01", True)], ctx)
    with pytest.raises(ValueError, match="train_ok=False"):
        check_items("t12", [_item("test", "2025-08-01", None)], ctx)
    with pytest.raises(ValueError, match="duplicate"):
        check_items(
            "t12", [_item("train", None, True), _item("train", None, True)], ctx
        )


@pytest.mark.skipif(not CATALOG.exists(), reason="ATT&CK catalog not fetched")
def test_t18_generate_through_build(tmp_path) -> None:
    ctx = _ctx()
    report = build(["t18"], ctx, tmp_path)
    files = report["t18"]["files"]
    assert {"train", "test"} <= set(files)
    again = build(["t18"], ctx, tmp_path / "again")
    for split, info in files.items():
        assert again["t18"]["files"][split]["sha256"] == info["sha256"]


@pytest.mark.skipif(not CATALOG.exists(), reason="ATT&CK catalog not fetched")
def test_blocklisted_sentences_stay_out_of_t15_t18_train() -> None:
    from cybercti.tasks import t15, t18
    from cybercti.tasks._attack_items import clean_text, procedure_blocklist

    ctx = _ctx()
    blocked = procedure_blocklist(ctx.cutoff_date)
    if not blocked:
        pytest.skip("no blocklist")
    attack = ctx.catalogs.attack
    # t15 masks the group name, so compare each blocked sentence after its first two
    # words ("APT28 has ..."), in full. Tails that a non-blocked relationship also
    # carries ("<group> has sent spearphishing emails containing malicious links.")
    # are skipped: the same words may come from that other relationship.
    texts = set()
    other = set()
    for r in attack.procedure_rels:
        tail = clean_text(r.description).split(" ", 2)[-1]
        if r.rel_id in blocked:
            if len(tail) > 40:
                texts.add(tail)
        else:
            other.add(tail)
    texts -= other
    assert texts
    for module in (t15, t18):
        for item in module.generate(ctx):
            if item.split == "test":
                continue
            user = item.prompt[-1].content
            hits = [t for t in texts if t in user]
            assert not hits, (item.id, hits[:1])


def test_blocklist_refuses_other_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    from cybercti.tasks._attack_items import BLOCKLIST_ENV, procedure_blocklist

    procedure_blocklist.cache_clear()
    with pytest.raises(ValueError, match="regenerate"):
        procedure_blocklist("1999-01-01")
    monkeypatch.setenv(BLOCKLIST_ENV, "off")
    procedure_blocklist.cache_clear()
    assert procedure_blocklist("1999-01-01") == frozenset()
    procedure_blocklist.cache_clear()
