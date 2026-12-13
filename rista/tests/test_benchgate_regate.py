"""Row matching and family naming of scripts/benchmark_scaleup_regate.py."""

import importlib.util
from pathlib import Path

import numpy as np

from cybercti.benchgate import subject as subj

SPEC = importlib.util.spec_from_file_location(
    "regate", Path(__file__).resolve().parents[1] / "scripts" / "benchmark_scaleup_regate.py")
regate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(regate)


def row(rid, content, source="teacher_v5_fast", task="v5_knowledge_mcq"):
    return {"id": rid, "task": task, "source": source, "messages": [{"role": "user", "content": content}]}


def test_family_uses_id_and_messages():
    a = row("x", "first text")
    families = {regate.row_hash(a): "mcq"}
    assert regate.family_of(a, families) == "mcq"
    assert regate.family_of(row("x", "other text"), families) == "v4_or_older"


def test_finer_source():
    assert regate.finer_source("mcq", row("v5mcq::cisa:icsa-20-042-02::q2", "")) == "cisa"
    assert regate.finer_source("misp_mcq", row("v5mcq::misp:threat-actor:ab::q0", "")) == "misp"
    assert regate.finer_source("tool", row("v5tool::tool:0::i0", "")) == "teacher_v5_fast"
    assert regate.finer_source("v4_or_older", row("t04_train_x", "", task="t04")) == "t04"


def test_key_matches_follows_gate_rules():
    names = {"havoc": {"ambiguous": True, "forms": ["Havoc"], "refs": ["S1"]},
             "muddywater": {"ambiguous": False, "forms": ["MuddyWater"], "refs": ["G0069"]}}
    keys = {("cve", "CVE-2025-1234"), ("names", "havoc"), ("names", "muddywater"), ("strings", "acme gateway")}
    matcher = subj.TermMatcher(["havoc", "muddywater", "acme gateway"])
    forms = {k: set(v["forms"]) for k, v in names.items()}

    def match(text):
        return regate.key_matches(row("x", text), keys, names, set(), matcher, forms)

    assert match("muddywater used CVE 2025 1234 on the Acme  Gateway") == {
        ("cve", "CVE-2025-1234"), ("names", "muddywater"), ("strings", "acme gateway")}
    assert match("the storm caused havoc") == set()
    assert match("the Havoc framework") == {("names", "havoc")}


def test_present_keeps_grams_found_in_the_index():
    index = np.array([2, 5, 9], dtype=np.uint64)
    assert regate._present(np.array([1, 5, 9, 11], dtype=np.uint64), index).tolist() == [5, 9]
    assert regate._present(np.array([], dtype=np.uint64), index).tolist() == []
