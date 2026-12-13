"""Text check of the benchmark gate on a synthetic tree (training set, benchmarks, frozen splits)."""

from __future__ import annotations

import json
from pathlib import Path

from cybercti.benchgate import text as tg
from cybercti.schema import Item

SECRET = ("the operators staged a custom loader named quietfox inside a signed updater package and "
          "used it to reach domain controllers across three subsidiaries in late autumn")
OTHER = ("a phishing wave used invoice lures with password protected archives that dropped a small "
         "downloader which contacted a hard coded server over https every ten minutes")
FILLER = ("analysts compared the telemetry from several sensors and wrote a short note about the "
          "timeline and the affected hosts for the incident response team to review later")


def _item(iid: str, task: str, text: str, split: str = "test") -> dict:
    return {"id": iid, "task": task, "split": split,
            "prompt": [{"role": "system", "content": "You are an analyst."}, {"role": "user", "content": text}],
            "answer": json.dumps({"answer": "x"}),
            "meta": {"source": "s", "source_id": iid, "license": "l", "generator_version": "g"}}


def _write(p: Path, rows: list[dict]) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(p)


def _gate(tmp_path, monkeypatch, extra_rows=()):
    frozen = tmp_path / "tasks"
    bench = tmp_path / "benchmarks"
    _write(frozen / "t01_train.clean.jsonl", [_item(f"t01_train_{i}", "t01", FILLER + f" item {i}", "train")
                                              for i in range(5)])
    _write(frozen / "t01_test.jsonl", [_item("t01_test_a", "t01", OTHER + " first test item")])
    _write(frozen / "t02_test.jsonl", [_item("t02_test_a", "t02", SECRET.replace("quietfox", "loudfox"))])
    _write(bench / "pubbench.jsonl", [_item("pub_1", "pub", "unrelated public benchmark question about dns")])
    _write(bench / "t18_test.jsonl", [_item("t18_test_a", "t18", OTHER)])
    train = _write(tmp_path / "train" / "sft.jsonl",
                   [{"messages": [{"role": "user", "content": "summarise"},
                                  {"role": "assistant", "content": "In short, " + SECRET + "."}]},
                    {"messages": [{"role": "assistant", "content": FILLER}]}, *extra_rows])
    idx = tmp_path / "subject_index"
    idx.mkdir()
    (idx / "training_sets.json").write_text(json.dumps(
        [{"name": "sft_x", "role": "training", "paths": [train]}]))
    monkeypatch.setattr(tg, "FROZEN_TASKS", str(frozen))
    monkeypatch.setattr(tg, "BENCHMARKS", str(bench))
    monkeypatch.setattr(tg, "post_cutoff_technique_ids", lambda *a, **k: {})
    tg.build_text_index(tmp_path, 1)
    return tg.TextGate(tmp_path / "index")


def _check(gate, rows):
    return gate.check_items([Item.model_validate(r) for r in rows])


def test_text_gate_policy(tmp_path, monkeypatch):
    gate = _gate(tmp_path, monkeypatch)
    res = _check(gate, [
        _item("v2p-t01_leak", "t01", SECRET),                    # 13-grams shared with a training row
        _item("v2p-t01_clean", "t01", "a fresh description of a router flaw in the web console login form"),
        _item("t01_test_a", "t01", OTHER + " first test item"),  # the frozen item itself: self-match excluded
        _item("v2p-t01_dup", "t01", OTHER + " first test item"),  # duplicate of a same-task frozen test item
        _item("v2p-t15_x", "t15", OTHER),                         # only overlaps test sets of other tasks
    ])
    counted = [[r for r in x["reasons"] if r["counted"]] for x in res]
    assert {r["set"] for r in counted[0]} == {"sft_x"}
    assert counted[1] == [] and res[1]["reasons"] == []
    assert counted[2] == []
    assert any(r["set"] == "frozen_test:t01" and r["kind"] in ("exact", "minhash", "ngram") for r in counted[3])
    # t18_test among the benchmarks is CyberCTI's own test set: cross-task overlap is reported only.
    assert counted[4] == []
    assert any(r["role"] == "frozen_test" and r["set"] == "benchmark:t18_test" for r in res[4]["reasons"])
    # A different task's frozen test that shares 13-grams with the leak is reported, not counted.
    assert any(r["set"] == "frozen_test:t02" and not r["counted"] for r in res[0]["reasons"])


def test_text_gate_stale(tmp_path, monkeypatch):
    gate = _gate(tmp_path, monkeypatch)
    assert gate.stale_files() == []
    with open(tmp_path / "train" / "sft.jsonl", "a") as f:
        f.write(json.dumps({"text": "new row"}) + "\n")
    assert any("sft.jsonl" in s for s in tg.TextGate(tmp_path / "index").stale_files())


def test_text_gate_ngram_floor(tmp_path, monkeypatch):
    gate = _gate(tmp_path, monkeypatch)
    # One 13-gram window of the training row inside a long new text: containment far below 0.2.
    long_text = " ".join(f"word{i}" for i in range(200)) + " " + " ".join(SECRET.split()[:14])
    res = _check(gate, [_item("v2p-t01_minor", "t01", long_text)])[0]
    hits = [r for r in res["reasons"] if r["set"] == "sft_x"]
    assert hits and all(not r["counted"] and r["counted_any_13gram"] and r["minor"] for r in hits)
    assert res["summary"]["fails_any_13gram_rule"] and res["summary"]["counted_text_reasons"] == 0
    assert res["text_overlap_minor"][0]["set"] == "sft_x"
    assert res["text_overlap_minor"][0]["containment"] < tg.NGRAM_MIN_CONTAINMENT
    assert len(res["text_overlap_minor"][0]["shared_13gram_hashes"]) == 2


def test_text_gate_rechecks_rows_after_a_chunked_copy(tmp_path, monkeypatch):
    # The index keeps the first row of each 13-gram. Overlapping chunks of a text come first, the
    # whole text later inside a longer row: every 13-gram is first seen in a chunk, so the first-row
    # containment is low, while the later row holds the whole item.
    words = [f"leak{i}" for i in range(120)]
    chunks = [{"messages": [{"role": "assistant", "content": " ".join(words[s:s + 30])}]} for s in range(0, 91, 15)]
    full = {"messages": [{"role": "assistant",
                          "content": " ".join(f"pad{j}" for j in range(400)) + " " + " ".join(words)}]}
    gate = _gate(tmp_path, monkeypatch, extra_rows=[*chunks, full])
    res = _check(gate, [_item("v2p-t01_chunked", "t01", " ".join(words))])[0]
    hits = [r for r in res["reasons"] if r["set"] == "sft_x" and r["kind"] == "ngram"]
    assert len(hits) == 1
    hit = hits[0]
    assert hit["rows_rechecked"] and hit["first_row_ratio"] < tg.NGRAM_MIN_CONTAINMENT
    assert hit["ratio"] >= tg.NGRAM_MIN_CONTAINMENT and hit["counted"] and not hit["minor"]
    assert hit["row_id"] == "line:10"  # the full copy, the last of the 10 rows
    assert res["summary"]["counted_text_reasons"] >= 1 and not res["text_overlap_minor"]
    # No exact or MinHash reason: only the recheck makes this item fail.
    assert {r["kind"] for r in res["reasons"] if r["counted"]} == {"ngram"}


def test_text_gate_refuses_an_unknown_role(tmp_path, monkeypatch):
    gate = _gate(tmp_path, monkeypatch)
    import pytest

    with pytest.raises(ValueError, match="unknown source role"):
        gate._counted_any_13gram({"role": "mystery", "path": "x"}, "t01", "ngram", 0.5)
