"""Baseten teacher runs: runner ledger options, item guard, config loading, t20 decoys, render."""

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import scaleup_teacher_baseten as bt
import stage4_hint_pilot as hp
import stage4_teacher as st

GEN = {"temperature": 1.0, "top_p": 0.95, "prompt_tokens_est": 2000}
TYPES = "ATTACK_PATTERN, CAMPAIGN, IDENTITY, INDICATOR, MALWARE, THREAT_ACTOR, TOOL, VULNERABILITY"


def ner_item(ents: list[dict]) -> dict:
    return {"id": "t20_train_x", "task": "t20", "split": "train",
            "prompt": [{"role": "system", "content": "s"},
                       {"role": "user", "content": f"Entity types: {TYPES}\nText:\nabc"}],
            "answer": json.dumps({"entities": ents}), "meta": {"extra": {}}}


def test_config_loads_with_extends_and_t20_rule():
    cfg = st.load_cfg(ROOT / "configs" / "scaleup_teacher_baseten.yaml")
    assert cfg["_sft"]["t20_min_f1"] == 1.0
    assert "set_min_recall" in cfg["_sft"] and "extends" not in cfg["_sft"]
    prov = cfg["providers"]["baseten"]
    assert prov["seed_param"] is None and prov["max_rps"] == 0.2 and prov["max_retries"] == 0 and prov["require_usage"]


def test_request_kwargs_no_seed_and_omit_top_p():
    kw = st.request_kwargs({"seed_param": None}, {"omit_params": ["top_p"]}, GEN, 42, None)
    assert "seed" not in kw and "top_p" not in kw and kw["temperature"] == 1.0 and "extra_body" not in kw
    kw = st.request_kwargs({"seed_param": None}, {}, GEN, 42, None)
    assert kw["top_p"] == 0.95 and "seed" not in kw


def test_worst_cost_uses_prompt_size():
    short = [{"role": "user", "content": "x" * 100}]
    long = [{"role": "user", "content": "x" * 20000}]
    assert st.worst_cost(short, 8192, GEN, 0.3, 1.2) == pytest.approx((8192 * 1.2 + 2000 * 0.3) / 1e6)
    assert st.worst_cost(long, 4096, GEN, 0.3, 1.2) == pytest.approx((4096 * 1.2 + 10000 * 0.3) / 1e6)


def test_guard_items(tmp_path):
    rl = tmp_path / "rl.jsonl"
    rl.write_text(json.dumps({"id": "t14_train_rl"}) + "\n")
    dc = tmp_path / "dc.jsonl"
    dc.write_text(json.dumps({"id": "t20_train_bench"}) + "\n")
    cfg = {"inputs": {"rl_holdout": [str(rl)], "decontam": [str(dc)]}}
    st.guard_items(cfg, [{"id": "t14_train_ok::bt1_gold", "split": "train"}])
    for bad in ({"id": "t14_train_rl::bt1_gold", "split": "train"}, {"id": "t20_train_bench", "split": "train"},
                {"id": "t14_test_x", "split": "test"}):
        with pytest.raises(SystemExit):
            st.guard_items(cfg, [bad])
    st.guard_items({}, [{"id": "anything", "split": "test"}])  # configs without inputs: no guard


def test_render_entities_stable_and_lists_unchanged():
    keys = {"t20": "entities", "t14": "mitigations"}
    a = {"entities": [{"text": "b", "type": "TOOL"}, {"text": "a", "type": "MALWARE"}]}
    b = {"entities": list(reversed(a["entities"]))}
    assert hp.render("t20", a, keys) == hp.render("t20", b, keys)
    assert hp.render("t14", {"mitigations": ["M1038", "M1031"]}, keys) == '{"mitigations": ["M1031", "M1038"]}'


def test_ner_decoy_rule():
    ents = [{"text": "Emotet", "type": "MALWARE"}, {"text": "APT28", "type": "THREAT_ACTOR"},
            {"text": "1.2.3.4", "type": "INDICATOR"}]
    for k in range(20):
        d = hp.ner_decoy(ner_item(ents), random.Random(k))["entities"]
        assert len(d) == 2  # one dropped
        changed = [e for e in d if e not in ents]
        assert len(changed) == 1
        assert changed[0]["type"] in TYPES.split(", ")
    one = hp.ner_decoy(ner_item([{"text": "Emotet", "type": "MALWARE"}]), random.Random(0))["entities"]
    assert one == [{"text": "Emotet", "type": "TOOL"}]
    assert hp.ner_decoy(ner_item([]), random.Random(0)) is None


def test_ner_decoy_mixed_case_types():
    it = ner_item([{"text": "MazarBOT", "type": "Malware"}, {"text": "Gmail", "type": "System"}])
    it["prompt"][1]["content"] = "Entity types: Indicator, Malware, Organization, System, Vulnerability\nText:\nabc"
    listed = {"Indicator", "Malware", "Organization", "System", "Vulnerability"}
    for k in range(20):
        d = hp.ner_decoy(it, random.Random(k))["entities"]
        assert len(d) == 2 and all(e["type"] in listed for e in d)
        assert sum(e not in json.loads(it["answer"])["entities"] for e in d) == 1
    sys_only = ner_item([{"text": "Gmail", "type": "System"}])
    sys_only["prompt"][1]["content"] = "Entity types: Indicator, Malware, Organization, System\nText:\nabc"
    assert hp.ner_decoy(sys_only, random.Random(0))["entities"] == [{"text": "Gmail", "type": "Organization"}]


def test_largest_remainder():
    out = bt.largest_remainder({"t14": 2000, "t12": 1500, "t13": 900, "t06": 86}, 50)
    assert sum(out.values()) == 50 and out["t14"] >= out["t12"] >= out["t13"] >= out["t06"]


def _row(i: str, api: str | None, reply: str = "r") -> dict:
    r = {"messages": [{"role": "system", "content": "s", "reasoning": None},
                      {"role": "user", "content": f"u{i}", "reasoning": None},
                      {"role": "assistant", "content": reply, "reasoning": "t"}],
         "id": i, "task": "t12", "source": "teacher1", "sample_idx": 0}
    if api:
        r["source_api"] = api
    return r


def _line(r: dict) -> bytes:
    return (json.dumps(r, ensure_ascii=False) + "\n").encode()


def test_swap_row_keeps_key_order_and_prompt():
    old = _row("a", "nebius")
    new = {**_row("a", None, reply="new"), "source": "teacher_bt1_fast", "sample_idx": 2}
    out = bt.swap_row(old, new, {"source_api": "baseten"})
    assert list(out) == list(old)
    assert out["messages"][-1]["content"] == "new" and out["sample_idx"] == 2
    assert out["source"] == "teacher_bt1_fast" and out["source_api"] == "baseten"
    bad = {**new, "messages": [{**new["messages"][0], "content": "other"}, *new["messages"][1:]]}
    with pytest.raises(SystemExit):
        bt.swap_row(old, bad, {"source": "s", "source_api": "baseten"})


def test_diff_v3_v4_swap_drop_and_change():
    v3 = [_row("a", None), _row("b", "nebius"), _row("c", "mistral"), _row("d", "nebius"), _row("e", None)]
    v3_lines = [_line(r) for r in v3]
    sw = {"source": "teacher_bt1", "source_api": "baseten"}
    b_new = bt.swap_row(v3[1], {**_row("b", None, reply="new"), "sample_idx": 1}, sw)
    v4_lines = [v3_lines[0], _line(b_new), v3_lines[2], v3_lines[4]]  # d dropped
    diff, ok = bt.diff_v3_v4(v3_lines, v3, v4_lines, "baseten", 1)
    assert ok and diff["other_identical"] == 3 and diff["nebius_swapped"] == 1 and diff["nebius_dropped"] == 1
    changed = [v3_lines[0], _line(b_new), _line(_row("c", "mistral", reply="x")), v3_lines[4]]
    assert not bt.diff_v3_v4(v3_lines, v3, changed, "baseten", 1)[1]
    assert not bt.diff_v3_v4(v3_lines, v3, v4_lines, "baseten", 0)[1]


def test_model_sources_and_fast_rate():
    cfg = st.load_cfg(ROOT / "configs" / "scaleup_teacher_baseten.yaml")
    src = bt.model_sources(cfg)
    assert src == {"deepseek-ai/DeepSeek-V4.1-Flash-1017": "teacher_bt1",
                   "deepseek-ai/DeepSeek-V4.1-Flash-1017-Fast": "teacher_bt1_fast"}
    assert cfg["models"]["flash_fast"]["baseten"]["max_rps"] == 1.5
    assert "max_rps" not in cfg["models"]["flash"]["baseten"] and cfg["providers"]["baseten"]["max_rps"] == 0.2


def test_rescan_flag_row_v3c_rule():
    import re
    import types

    import scaleup_swap_rescan as rs

    rules = types.SimpleNamespace(cve_re=re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE),
                                  held_out={"CVE-2024-0001", "CVE-2024-0002"}, named_test={"CVE-2024-0002"})

    def row(user: str, reasoning: str) -> dict:
        return {"id": "x", "task": "t12", "sample_idx": 0, "source": "teacher_bt1",
                "messages": [{"role": "system", "content": "s", "reasoning": None},
                             {"role": "user", "content": user, "reasoning": None},
                             {"role": "assistant", "content": "a", "reasoning": reasoning}]}

    assert rs.flag_row(row("no cve", "CVE-2023-9999"), rules) is None
    deny_reply = rs.flag_row(row("no cve", "cve-2024-0001"), rules)
    assert deny_reply and not deny_reply["drop"]          # deny-only, outside the prompt: kept
    assert rs.flag_row(row("CVE-2024-0001", "x"), rules)["drop"]   # held-out in the prompt
    assert rs.flag_row(row("x", "CVE-2024-0002"), rules)["drop"]   # test/benchmark CVE anywhere


def test_ratelimit_headers():
    h = {"X-RateLimit-Limit-Requests": "15", "Content-Type": "json", "Retry-After": "4"}
    assert st.ratelimit_headers(h) == {"x-ratelimit-limit-requests": "15", "retry-after": "4"}
