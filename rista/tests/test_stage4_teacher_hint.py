"""Stage 4 hinted teacher run (scripts/stage4_teacher_hint.py): keep rule, stop rule, answer match."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("stage4_teacher_hint", ROOT / "scripts" / "stage4_teacher_hint.py")
th = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(th)

KEYS = {"t14": "mitigations", "t01": "technique", "t06": "vector"}
CFG = {"hint": {"id_suffix": "th1"}}


def test_keep_rewrite_reasons():
    assert th.keep_rewrite(True, True, False, False, 0) == []
    assert th.keep_rewrite(False, False, True, True, 2) == [
        "fails_pass_rule", "answer_changed", "names_suggestion", "names_draft", "catalog_check"]


def test_stop_rule_needs_40_decoys_and_more_than_20_percent():
    rule = {"max_adoption": 0.20, "min_decoys": 40}
    assert not th.stop_rule(39, 39, rule)
    assert not th.stop_rule(40, 8, rule)  # exactly 20% does not stop
    assert th.stop_rule(40, 9, rule)


def test_answer_norm_ignores_order_spacing_and_extra_keys():
    a = th.answer_norm("t14", '{"mitigations":["M1040","M1017"]}', KEYS)
    b = th.answer_norm("t14", 'Derivation.\n```json\n{"mitigations": ["M1017", "M1040"], "x": 1}\n```', KEYS)
    assert a == b == '{"mitigations": ["M1017", "M1040"]}'
    assert th.answer_norm("t14", '{"technique": "T1059"}', KEYS) is None
    assert th.answer_norm("t01", "no json", KEYS) is None


def test_row_ids():
    rid = th.row_id("t14_train_relationship--x", CFG, "gold")
    assert rid == "t14_train_relationship--x::th1_gold"
    assert th.base_of(rid) == "t14_train_relationship--x"
    assert th.unit_task("t06u") == "t06"
