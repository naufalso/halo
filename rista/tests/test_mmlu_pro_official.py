"""Official-form MMLU-Pro prompt builder and the official answer extraction."""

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


BUILD = _load("mmlu_official_build", REPO / "scripts/build_mmlu_pro_official.py")
SCORE = _load("mmlu_official_score", REPO / "scripts/mmlu_official_score.py")


def test_extraction_rules_in_official_order():
    assert SCORE.extract_answer("so the answer is (C).") == ("C", "first")
    assert SCORE.extract_answer("The answer is D") == ("D", "first")
    assert SCORE.extract_answer("Answer: B\nthe rest") == ("B", "answer_colon")
    assert SCORE.extract_answer("I pick E or maybe F at the end F.") == ("F", "last_letter")
    assert SCORE.extract_answer("no letters here") == (None, "none")
    # a capital "The Answer is" is not rule 1; rule 2 needs "answer:"
    assert SCORE.extract_answer("The Answer is (B)")[0] == "B"


def test_reply_is_cut_at_the_official_stop_string():
    assert SCORE.cut_at_stop("the answer is (A).\n\nQuestion:\nnext") == "the answer is (A).\n\n"
    assert SCORE.cut_at_stop("no stop") == "no stop"


def test_prompt_layout_and_shot_reduction():
    initial = "Intro about {$}.\n\n\n"
    val = [{"question": f"v{i}", "options": ["x", "y"], "category": "law",
            "cot_content": f"A: Let's think step by step. step {i} The answer is (A)."} for i in range(6)]
    cur = {"question": "q", "options": ["p", "q"], "category": "law"}
    p = BUILD.generate_cot_prompt(initial, val, cur, 2)
    assert p.startswith("Intro about law.\n\n\n\nQuestion:\nv0\nOptions:\nA. x\nB. y\nAnswer: Let's think step by step. step 0")
    assert p.count("Question:\n") == 3 and p.endswith("B. q\nAnswer: Let's think step by step.")
    prompt, k = BUILD.fit_prompt(initial, val, cur, lambda t: 100 * t.count("Question:"), ntrain=5)
    assert (k, prompt.count("Question:")) == (5, 6)  # 600 tokens, all shots fit
    prompt, k = BUILD.fit_prompt(initial, val, cur, lambda t: 800 * t.count("Question:"), ntrain=5)
    assert k == 1  # 2 questions = 1600 tokens, 3 questions = 2400 do not fit


def test_n_options_and_scoring_counts_failures_as_wrong():
    prompt = "Question:\nold\nOptions:\nA. a\nB. b\nQuestion:\nq\nOptions:\nA. a\nB. b\nC. c\nAnswer: Let's think step by step."
    assert SCORE.n_options(prompt) == 3
    items = [{"id": f"i{i}", "prompt": [{"role": "user", "content": prompt}], "answer": json.dumps({"choice": "B"}),
              "meta": {"extra": {"category": "law"}}} for i in range(3)]
    preds = {"i0": {"id": "i0", "completion": "the answer is (B)", "usage": {"completion_tokens": 5}, "finish_reason": "stop"},
             "i1": {"id": "i1", "completion": "the answer is (A)", "usage": {"completion_tokens": 7}, "finish_reason": "stop"},
             "i2": {"id": "i2", "completion": "", "usage": {"completion_tokens": 9}, "finish_reason": "length"}}
    r, _ = SCORE.score(items, preds)
    assert r["strict"] == 1 / 3 and r["extraction_failures"] == 1 and r["truncated"] == 1
    assert r["tokens_mean"] == 7


def test_written_lines_survive_splitlines(tmp_path):
    class It:
        def to_jsonl_line(self):
            return json.dumps({"x": "a b\x85c"}, ensure_ascii=False)

    out = tmp_path / "f.jsonl"
    assert BUILD.write_items([It(), It()], out) == 2
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and json.loads(lines[0]) == {"x": "a b\x85c"}


def test_cap_2048_and_reasoning_fallback():
    prompt = "Question:\nq\nOptions:\nA. a\nB. b\nC. c\nAnswer: Let's think step by step."
    items = [{"id": f"i{i}", "prompt": [{"role": "user", "content": prompt}], "answer": json.dumps({"choice": "B"}),
              "meta": {"extra": {"category": "law"}}} for i in range(4)]
    preds = {"i0": {"id": "i0", "completion": "the answer is (B)", "usage": {"completion_tokens": 2048}},
             "i1": {"id": "i1", "completion": "the answer is (B)", "usage": {"completion_tokens": 2049}},
             "i2": {"id": "i2", "completion": "", "reasoning": "so the answer is (B)", "usage": {"completion_tokens": 9}},
             "i3": {"id": "i3", "completion": "the answer is (A)", "reasoning": "the answer is (B)",
                    "usage": {"completion_tokens": 9}}}
    js = {"i0": 1.0, "i1": 1.0, "i2": 1.0, "i3": 0.0}
    r, rows = SCORE.score(items, preds, js)
    assert r["strict"] == 0.5 and r["cap2048"] == 0.25
    assert (r["over_2048"], r["over_2048_correct"]) == (1, 1)
    # the reasoning text is read only when the reply has no extractable answer (i2), not to overrule a reply (i3)
    assert r["with_reasoning"] == 0.75 and r["reasoning_fallback_rules"] == {"first": 1}
    assert r["json_prompt"]["diff_strict_vs_json"] == -0.25 and r["json_prompt"]["diff_with_reasoning_vs_json"] == 0.0
