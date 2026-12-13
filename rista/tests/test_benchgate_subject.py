"""Tests of the gate's subject check on a small synthetic index (benchmark scale-up, task G)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cybercti.benchgate import subject as subj
from cybercti.benchgate.sentences import (
    SentenceLookup,
    pieces,
    sentence_hash,
    text_keys,
)


def _write_index(tmp: Path, train_rows: list[dict], frozen_test_rows: list[dict]) -> Path:
    idx = tmp / "subject_index"
    (idx / "keys").mkdir(parents=True)
    (idx / "raw").mkdir()
    names = {
        "apt29": {"ambiguous": False, "forms": ["APT29"], "refs": ["G0016"]},
        "cozy bear": {"ambiguous": False, "forms": ["Cozy Bear"], "refs": ["G0016"]},
        "cobalt strike": {"ambiguous": False, "forms": ["Cobalt Strike"], "refs": ["S0154"]},
        "new campaign x": {"ambiguous": False, "forms": ["New Campaign X"], "refs": ["C0063"]},
        "old campaign": {"ambiguous": False, "forms": ["Old Campaign"], "refs": ["C0024"]},
        "sandworm": {"ambiguous": True, "forms": ["Sandworm"], "refs": ["G0034"]},
    }
    ctx = {
        "attack_ids": ["G0016", "G0034", "S0154", "C0024", "C0063"],
        "post_objects": {"C0063": {"kind": "campaign", "created": "2025-09-01", "name": "New Campaign X"}},
        "new_since_171": {}, "post_names": {}, "post_technique_ids": ["T1685"],
        "description_snippets": {}, "post_cves": ["CVE-2025-0001"], "pre_cves": ["CVE-2018-17908"],
    }
    (idx / "names_dictionary.json").write_text(json.dumps(names))
    (idx / "context.json").write_text(json.dumps(ctx))
    data = tmp / "data"
    data.mkdir()
    specs = []
    for name, role, rows in (("train_a", "training", train_rows), ("frozen_test", "frozen", frozen_test_rows)):
        p = data / f"{name}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        specs.append({"name": name, "role": role, "paths": [str(p)], "used_by": "test"})
    (idx / "sets.json").write_text(json.dumps({"sets": specs}))
    subj.index_sets(idx, idx / "sets.json", None, 1)
    return idx


@pytest.fixture()
def index(tmp_path):
    train = [
        {"messages": [{"role": "user", "content": "APT29 used Cobalt Strike against CVE 2018 17908."}]},
        {"messages": [{"role": "assistant", "content": "Sandworm and the Old Campaign; rule 1a2b3c4d-0000-1111-2222-333344445555"}]},
        {"text": "We discuss the sandworm novel here."},
    ]
    test = [{"id": "t04_test_CVE-2025-0001", "text": "CVE-2025-0001"}]
    idx = _write_index(tmp_path, train, test)
    return subj.Index(idx)


def _row(rid, keys, **kw):
    return {"id": rid, "track": "X", "task": "t15", "source": "test", "error": None,
            "keys": subj.subject_keys(keys, rid), **kw}


def test_extraction_rules():
    k = subj.extract_content(subj.row_text({"id": "t01_train_CVE-2018-17908", "a": "cve_2021_44228 G0016 XG0016"}),
                             {"G0016"})
    assert k["cve"] == {"CVE-2018-17908", "CVE-2021-44228"}
    assert k["attack_id"] == {"G0016"}
    assert subj.canon("capec", "66") == ("capec", "CAPEC-66")
    assert subj.canon("strings", "1A2B3C4D-0000-1111-2222-333344445555")[0] == "uuid"


def test_malformed_subject_raises():
    with pytest.raises(ValueError):
        subj.subject_keys({"cve": "CVE-2020-1"}, "x")
    with pytest.raises(ValueError):
        subj.subject_keys({"actor": ["x"]}, "x")


def test_strict_rule(index, tmp_path):
    rows = [
        _row("known_cve", {"cve": ["cve-2018-17908"]}),
        _row("new_cve", {"cve": ["CVE-2099-99999"]}),
        _row("group_id_only", {"attack_id": ["G0016"]}),  # aliases come from the dictionary
        _row("ambiguous_cs", {"names": ["Sandworm"]}),
        _row("no_keys", {}),
        _row("test_only_cve", {"cve": ["CVE-2025-0001"]}),
        {"id": "bad", "error": "malformed_row: x", "keys": set()},
    ]
    res, _ = subj.run_join(rows, index, "strict", 1, tmp_path)
    by = {r["item_id"]: r for r in res}
    assert not by["known_cve"]["pass"]
    assert by["new_cve"]["pass"] and not by["new_cve"]["reasons"]
    assert not by["group_id_only"]["pass"]
    assert any(x.get("key") == "apt29" for x in by["group_id_only"]["reasons"])
    assert not by["ambiguous_cs"]["pass"]  # case-sensitive hit of an ambiguous name counts
    assert by["ambiguous_cs"]["phase1"]["survivor"] and not by["ambiguous_cs"]["phase1"]["survivor_strict"]
    assert not by["no_keys"]["pass"]
    assert by["test_only_cve"]["pass"]  # frozen test is reported, not counted
    assert any(x.get("set") == "frozen_test" and not x["counted"] for x in by["test_only_cve"]["reasons"])
    assert not by["bad"]["pass"] and by["bad"]["reasons"][0]["check"] == "input"


def test_content_rule_generic(index, tmp_path):
    rows = [
        _row("answer_group_only", {"attack_id": ["G0016"], "names": ["APT29", "Cozy Bear"],
                                   "advisory": ["AA99-001A"]}, answer_groups={"G0016"}),
        _row("software_in_training", {"attack_id": ["G0016", "S0154"], "names": ["APT29", "Cobalt Strike"]},
             answer_groups={"G0016"}),
        _row("old_campaign_name", {"names": ["Old Campaign"], "advisory": ["AA99-002A"]}),
        _row("groups_only", {"attack_id": ["G0016"], "names": ["APT29"]}, answer_groups={"G0016"}),
    ]
    res, _ = subj.run_join(rows, index, "content", 1, tmp_path)
    by = {r["item_id"]: r for r in res}
    assert by["answer_group_only"]["pass"]
    assert "names:apt29" in by["answer_group_only"]["keys_dropped_by_rule"]
    assert not by["software_in_training"]["pass"]
    assert by["old_campaign_name"]["pass"]  # pre-cutoff campaign names are dropped by the generic rule
    assert not by["groups_only"]["pass"]  # nothing left to check fails closed
    assert by["groups_only"]["reasons"][0]["reason"] == "no_subject_keys_under_rule"


def test_content_keys_contract(index, tmp_path):
    content = {"answer_group_ids": ["G0016"], "answer_names": ["APT29", "Cozy Bear"],
               "campaign_ids": ["C0063"], "campaign_names": ["Old Campaign"], "software_ids": [],
               "rel_ids": ["relationship--1a2b3c4d-0000-1111-2222-333344445555"], "sentence_sha1": []}
    rows = [_row("tb", {"attack_id": ["G0016"], "names": ["APT29"]}, content=content, answer_groups={"G0016"})]
    res, _ = subj.run_join(rows, index, "content", 1, tmp_path)
    r = res[0]
    assert "attack_id:G0016" in r["keys_dropped_by_rule"]
    assert "names:old campaign" in r["keys_checked"]  # listed campaign names are kept as given
    assert not r["pass"]
    hit_keys = {x.get("key") for x in r["reasons"] if x["counted"]}
    assert {"old campaign", "1a2b3c4d-0000-1111-2222-333344445555"} <= hit_keys


def test_sentence_keys_match_track_b(tmp_path):
    text = "1. The group used a custom loader to stage the second payload on hosts. Short one."
    ps = list(pieces(text))
    assert ps == ["the group used a custom loader to stage the second payload on hosts"]
    assert text_keys(text) == {sentence_hash(ps[0])}
    d = tmp_path / "sentences"
    d.mkdir()
    k = int(sentence_hash(ps[0]), 16)
    np.save(d / "train_a.npy", np.array([k], dtype=np.uint64))
    np.save(d / "_pre_cutoff.npy", np.array([], dtype=np.uint64))
    look = SentenceLookup(tmp_path, ["train_a"])
    assert look(text_keys(text)) == {"train_a": {sentence_hash(ps[0])}}
    np.save(d / "_pre_cutoff.npy", np.array([k], dtype=np.uint64))
    assert SentenceLookup(tmp_path, ["train_a"])(text_keys(text)) == {}
    assert "_error" in SentenceLookup(tmp_path, ["missing_set"])(text_keys(text))


def test_stale_detection(index):
    assert index.stale_files() == []
    p = index.paths["train_a"][0]
    with open(p, "a") as f:
        f.write(json.dumps({"text": "more"}) + "\n")
    assert index.stale_files()


def test_bare_post_cutoff_id_rule(tmp_path):
    train = [
        {"messages": [{"role": "assistant", "content": "C0061? C0062? C0063? C0064? No."}]},
        {"text": "Old Campaign C0024 was seen; Cobalt Strike S0154."},
    ]
    idx_dir = _write_index(tmp_path, train, [{"id": "x", "text": "nothing"}])
    content = {"answer_group_ids": [], "answer_names": [], "campaign_ids": ["C0063"], "campaign_names": [],
               "sentence_sha1": []}
    rows = [_row("bare", {"attack_id": ["C0063"]}, content=content)]
    index = subj.Index(idx_dir)
    res, _ = subj.run_join([dict(r) for r in rows], index, "content", 1, tmp_path)
    assert not res[0]["pass"] and res[0]["reasons"][0]["reason"] == "cooccur_index_missing"
    counts = subj.build_cooccur(idx_dir, 1)
    assert counts == {"C0063": {"rows": 1, "rows_with_name": 0}}
    index = subj.Index(idx_dir)
    res, _ = subj.run_join([dict(r) for r in rows], index, "content", 1, tmp_path)
    assert res[0]["pass"]
    assert [x["class"] for x in res[0]["reasons"]] == ["attack_id_bare"]
    res, _ = subj.run_join([dict(r) for r in rows], index, "strict", 1, tmp_path)
    assert not res[0]["pass"]  # the strict rule still counts the bare ID
    with open(index.paths["train_a"][0], "a") as f:
        f.write(json.dumps({"text": "New Campaign X (C0063) used a loader."}) + "\n")
    subj.index_sets(idx_dir, idx_dir / "sets.json", None, 1)
    assert any("post_cutoff_id_rows" in s for s in subj.Index(idx_dir).stale_files())
    subj.build_cooccur(idx_dir, 1)
    res, _ = subj.run_join([dict(r) for r in rows], subj.Index(idx_dir), "content", 1, tmp_path)
    assert not res[0]["pass"]
    assert any(x["class"] == "attack_id_with_name_or_sentence" and x["counted"] for x in res[0]["reasons"])
