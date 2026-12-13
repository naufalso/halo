"""Stage 4 decoy-control pilot (scripts/stage4_hint_pilot.py): the two arms differ only in the suggestion."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("stage4_hint_pilot", ROOT / "scripts" / "stage4_hint_pilot.py")
hp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hp)

KEYS = {"t14": "mitigations", "t01": "technique", "t15": "groups"}


def test_render_reply_key_only_and_sorted():
    assert hp.render("t14", {"mitigations": ["M1040", "M1017"], "extra": 1}, KEYS) == '{"mitigations": ["M1017", "M1040"]}'
    assert hp.render("t01", {"technique": "T1190"}, KEYS) == '{"technique": "T1190"}'


def test_hint_prompt_appends_to_last_user_turn_only():
    prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "input"}]
    out = hp.hint_prompt(prompt, '{"technique": "T1190"}', "Suggested answer: {suggestion}")
    assert out[0] == prompt[0]
    assert out[1]["content"] == 'input\n\nSuggested answer: {"technique": "T1190"}'
    assert prompt[1]["content"] == "input"  # the original is not changed


def test_arm_ids_differ_per_arm():
    assert hp.arm_id("t01_train_x", "hp1", "gold") != hp.arm_id("t01_train_x", "hp1", "decoy")


def test_split_rewrite_takes_the_last_json_object():
    text = 'The input names {curly} things.\nSo the answer is T1059.\n```json\n{"technique": "T1059.001"}\n```'
    deriv, ans = hp.split_rewrite(text)
    assert ans == '{"technique": "T1059.001"}'
    assert deriv == "The input names {curly} things.\nSo the answer is T1059."
    deriv, ans = hp.split_rewrite('Steps.\nAnswer: {"tactics": ["TA0002"]}')
    assert (deriv, ans) == ("Steps.", '{"tactics": ["TA0002"]}')
    assert hp.split_rewrite("no json here") == ("no json here", None)


def test_elements_and_wilson():
    assert hp.elements({"mitigations": ["m1017", "M1040"]}) == {"M1017", "M1040"}
    lo, hi = hp.wilson(0, 20)
    assert lo == 0.0 and 0.1 < hi < 0.2
    lo, hi = hp.wilson(10, 20)
    assert lo < 0.5 < hi
