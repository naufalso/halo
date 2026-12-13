"""Standard-prompt MATH-500 builder and last-boxed scorer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BUILD = _load("math500_std_build", REPO / "scripts/build_math500_std.py")
SCORE = _load("math500_std_score", REPO / "scripts/math500_std_score.py")


def test_prompt_swaps_the_json_line_for_the_boxed_instruction():
    p = BUILD.std_prompt("Compute $1+1$.\n\nOutput JSON format: {\"answer\": \"<final_answer>\"}")
    assert p == "Compute $1+1$.\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def test_last_boxed_with_nested_braces():
    assert SCORE.boxed_last("so \\boxed{1} then \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"
    assert SCORE.boxed_last("no box") is None
    assert SCORE.boxed_last("\\boxed{unclosed") is None


def test_score_counts_missing_box_as_wrong():
    def item(i, gold):
        return {"id": i, "task": "math500", "split": "test", "prompt": [{"role": "user", "content": "q"}],
                "answer": json.dumps({"answer": gold}),
                "meta": {"source": "s", "source_id": "1", "license": "MIT", "generator_version": "0.1.0",
                         "train_ok": False, "extra": {}}}
    items = [item("a", "\\frac{1}{2}"), item("b", "3"), item("c", "7")]
    preds = {"a": {"id": "a", "completion": "x \\boxed{\\dfrac12}", "usage": {"completion_tokens": 4}, "finish_reason": "stop"},
             "b": {"id": "b", "completion": "the answer is 3", "reasoning": "so \\boxed{3}", "usage": {"completion_tokens": 8}, "finish_reason": "length"},
             "c": {"id": "c", "completion": "\\boxed{7}", "usage": {"completion_tokens": 6}, "finish_reason": "stop"}}
    res, _ = SCORE.score(items, preds)
    assert (res["strict"], res["with_reasoning"]) == (2 / 3, 1.0)
    assert res["extraction_failures"] == 1 and res["truncated"] == 1 and res["tokens_mean"] == 6


def test_empty_last_box_falls_back_and_bare_box_is_read():
    assert SCORE.boxed_last("so \\boxed{3} and then \\boxed{}") == "3"
    assert SCORE.boxed_last("\\boxed{ }") is None
    assert SCORE.boxed_last("so $\\boxed 5$.") == "5"
    assert SCORE.boxed_last("first \\boxed 5 then \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert SCORE.boxed_last("\\boxed {7}") == "7"


def test_like_for_like_difference_reads_reasoning_on_both_sides():
    def item(i, gold):
        return {"id": i, "task": "math500", "split": "test", "prompt": [{"role": "user", "content": "q"}],
                "answer": json.dumps({"answer": gold}),
                "meta": {"source": "s", "source_id": "1", "license": "MIT", "generator_version": "0.1.0",
                         "train_ok": False, "extra": {}}}
    items = [item("a", "3"), item("b", "4")]
    preds = {"a": {"id": "a", "completion": "", "reasoning": "\\boxed{3}", "usage": {"completion_tokens": 4}},
             "b": {"id": "b", "completion": "\\boxed{4}", "usage": {"completion_tokens": 4}}}
    res, _ = SCORE.score(items, preds, {"a": 1.0, "b": 1.0})
    assert res["json_prompt"]["diff"] == -0.5 and res["json_prompt"]["diff_with_reasoning"] == 0.0
