"""Tests for the RLVR v2 builder (scripts/scaleup_build_rlvr_v2.py) and the reward paths it relies on.

Synthetic rows only. The Halo accuracy tests load Halo's box extractor from the Halo checkout and skip without it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

from cybercti import rl_reward
from cybercti.data.stage4 import passes
from cybercti.rl_reward import (
    GENERAL_KIND,
    IFEVAL_KIND,
    MCQ_FORMATS,
    MCQ_KIND,
    PASS_CFG,
    ReplyScorer,
    detect_mcq_format,
    general_ref,
    make_general_reward_ref,
    make_reward_ref,
    mcq_letter,
    patch_sdpg_hint,
    sdpg_hint_answer,
)
from cybercti.schema import Item

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
HALO_ROOT = Path(os.environ.get("HALO_ROOT", rl_reward.HALO_ROOT_DEFAULT))
needs_halo = pytest.mark.skipif(not (HALO_ROOT / "halo/rewards/graders/matching.py").exists(),
                                reason="Halo checkout not present")


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


B = _load_script("scaleup_build_rlvr_v2")

# One prompt sentence per answer format, as worded in the general pool (nano_v3_sft_profiled_stem_mcqa).
POOL_FORMAT_PROMPTS = {
    "answer_slash": "The last line of your response should be in the following format: 'Answer: A/B/C/D' "
                    "(e.g. 'Answer: B').",
    "selected_answer_bold": 'Conclude with the final answer in bold markdown, using the exact format '
                            '"**Selected answer is: X**", where X is the option identifier.',
    "bold": "Conclude your response by placing the correct option within double asterisks, for example: **X** "
            "with the bold formatting.",
    "answer_italic": "Put your final answer at the end as: Answer: *X* with the correct option in italics.",
    "answer_angle": "Put your final answer at the end of the response like this: <Answer: X>, where X is the "
                    "correct option letter.",
    "paren_answer": 'End your response with "(Answer: X)", where X is the option identifier.',
    "answer_bracket": "Provide the final answer in the format: [Answer: X].",
    "hash_answer": "Provide the final answer in the format: ## Answer: X ##, where X is the option identifier.",
    "answer_choice_curly": "Please end your answer by writing the correct option inside curly braces as: "
                           "Answer Choice: {X}.",
    "curly": "Choose the right answer and put your final answer as {X} at the end.",
    "final_answer_tag": "Place your final answer at the end, wrapped in XML-style tags as follows: "
                        "`<final_answer>X</final_answer>`.",
    "double_angle": "End your response with the correct choice wrapped like this: <<X>>.",
    "angle": "Provide your final answer at the end of the response, enclosed in single angle brackets: <X>.",
    "double_square": "End with your answer wrapped like this: [[X]].",
    "correct_option_bracket": "Indicate the correct option at the end, formatted as `Correct Option: [X]`.",
    "correct_answer_chevron": "Conclude your response with: Correct Answer >> [X].",
    "answer_is_bracket": "Put the final answer at the end like this: Answer is [X].",
    "correct_option": 'Conclude your response with the phrase "Correct Option: X", where X is the option identifier.',
    "pipe": "you must use the exact format 'The answer is: |X|'",
    "double_paren": "provide the final answer by placing the selected option within double parentheses: ((X)).",
    "final_answer_paren": "provide the final answer in the format: Final answer: (X), where X is the correct option.",
    "chosen_answer": "Conclude your response with the final answer in the format: Chosen Answer = X",
    "answer_is_caps": 'End with "ANSWER IS X" on a new line, where X is the option identifier.',
    "option_selected": "At the end, choose one option and state: Option Selected: X",
    "correct_choice": "Your final answer should be on a new line as `The correct choice is: X`.",
    "selected_option_arrow": "provide the selected option exactly like this: Selected Option -> X.",
    "correct_answer_choice_is": 'state the correct answer choice in the following format: "Correct answer choice is '
                                'X", where X is the corresponding option identifier.',
    "response_colon": "End your response with the final answer on a new line in the format: Response: X, where X is "
                      "the option identifier.",
}


def item(iid: str, task: str, user: str, answer: str) -> dict:
    return {"id": iid, "task": task, "split": "train",
            "prompt": [{"role": "system", "content": "sys"}, {"role": "user", "content": user}],
            "answer": answer,
            "meta": {"source": "s", "source_id": iid, "date": None, "license": "MIT", "generator_version": "1",
                     "train_ok": True, "extra": {}}}


def v2(iid: str, task: str, user: str, answer: str) -> dict:
    it = item(iid, task, user, answer)
    return {"id": iid, "task": task, "prompt": it["prompt"], "reward_ref": make_reward_ref(it),
            "base_n_pass": 1, "base_n": 4}


def pool(gid: str, bucket: str, user: str, gold: str | None, **kw) -> dict:
    return {"id": gid, "bucket": bucket, "dataset": "d", "source": "src", "license": "odc-by",
            "prompt": user, "messages": [{"role": "user", "content": user}], "expected_answer": gold, **kw}


def bare_scorer() -> ReplyScorer:
    sc = object.__new__(ReplyScorer)
    sc.catalogs = None
    sc._items = {}
    return sc


OPTS = [{"A": "x"}, {"B": "y"}, {"C": "z"}, {"D": "w"}]


def test_pass_rule_has_t20_threshold() -> None:
    row = {"task": "t20", "finish_reason": "stop", "reasoning": "r", "completion": "{}", "score": 1.0,
           "parse_failed": False, "details": {}}
    assert passes(row, PASS_CFG) is True
    assert passes({**row, "score": 0.5}, PASS_CFG) is False


def test_t20_t21_gold_scores_full_through_reward_path() -> None:
    ner = item("t20_x", "t20", "Entity types: MALWARE\n\nText:\nBabuk spread.",
               json.dumps({"entities": [{"text": "Babuk", "type": "MALWARE"}]}))
    mcq = item("t21_x", "t21", "Q?\n\nA) a\nB) b\nC) c\nD) d", json.dumps({"choice": "C"}))
    sc = bare_scorer()
    for it in (ner, mcq):
        obj = Item.model_validate(json.loads(make_reward_ref(it)))
        res = sc.score_reply(obj, "gold check", obj.answer, "stop")
        assert res["score"] == 1.0 and res["passed"] and res["scorer_error"] is None


def test_general_ref_roundtrip_and_item_refs_are_not_general() -> None:
    ref = make_general_reward_ref("g1", "general_math", "42", bucket="math_rl")
    obj = general_ref(ref)
    assert obj is not None and obj["kind"] == GENERAL_KIND and obj["answer"] == "42" and obj["id"] == "g1"
    assert general_ref(make_reward_ref(item("i", "t21", "boxed_exact? mcq_letter ifeval", '{"choice": "A"}'))) is None
    with pytest.raises(ValueError):
        make_general_reward_ref("g2", "math", "1")
    with pytest.raises(ValueError):
        make_general_reward_ref("g3", "general_math", " ")
    with pytest.raises(ValueError):
        make_general_reward_ref("g4", "general_mcq", "A", kind=MCQ_KIND, format="nope")
    with pytest.raises(ValueError):
        make_general_reward_ref("g5", "general_if", "", kind=IFEVAL_KIND, instruction_id_list=["a"], kwargs=[])


@needs_halo
def test_halo_boxed_accuracy_rule() -> None:
    extract = rl_reward._load_extract_last_boxed(HALO_ROOT)
    acc = rl_reward.halo_boxed_accuracy
    assert acc("so \\boxed{1,000}", "1000", extract) == 1.0
    assert acc("7 \\boxed{42}", "42", extract) == 1.0
    assert acc("\\boxed{0.5}", ".5", extract) == 0.0
    assert acc("\\boxed{3} then \\boxed{4}", "4", extract) == 1.0
    assert acc("no box", "4", extract) == 0.0
    assert acc("\\boxed{}", "", extract) == 0.0
    assert acc("\\boxed{5}", "work #### 5", extract) == 1.0
    assert acc("\\boxed{C}", "C", extract) == 1.0


@needs_halo
def test_score_general_uses_answer_part_and_stop() -> None:
    sc = bare_scorer()
    ref = general_ref(make_general_reward_ref("g", "general_mcq", "B"))
    ok = sc.score_general(ref, "think", "The answer is \\boxed{B}", "stop")
    assert ok["score"] == 1.0 and ok["passed"]
    assert sc.score_general(ref, "think", "\\boxed{B}", "length")["score"] == 0.0
    assert not sc.score_general(ref, "", "\\boxed{B}", "stop")["passed"]
    assert sc.score_general(ref, "think", "\\boxed{A}", "stop")["score"] == 0.0


def test_every_mcq_format_is_detected_and_reads_its_own_letter() -> None:
    assert set(POOL_FORMAT_PROMPTS) == set(MCQ_FORMATS)
    for fmt, sentence in POOL_FORMAT_PROMPTS.items():
        prompt = f"Q: which?\n\nA) x\nB) y\nC) z\nD) w\n\n{sentence}"
        assert detect_mcq_format(prompt) == fmt, fmt
        tpl = MCQ_FORMATS[fmt][2]
        reply = f"Option A looks wrong; maybe D.\n\n{tpl.format(L='C')}"
        assert mcq_letter(reply, fmt) == "C", fmt
        assert mcq_letter(f"{tpl.format(L='A')}\nOn reflection:\n{tpl.format(L='B')}", fmt) == "B", fmt
        assert mcq_letter("I cannot decide.", fmt) is None, fmt


def test_mcq_format_detection_refuses_none_or_two() -> None:
    assert detect_mcq_format("Which option is correct?\nA) x\nB) y") is None
    two = POOL_FORMAT_PROMPTS["double_paren"] + " " + POOL_FORMAT_PROMPTS["chosen_answer"]
    assert detect_mcq_format(two) is None
    assert detect_mcq_format(POOL_FORMAT_PROMPTS["answer_choice_curly"]) == "answer_choice_curly"
    assert detect_mcq_format(POOL_FORMAT_PROMPTS["double_angle"]) == "double_angle"


def test_mcq_letter_reward_ignores_reasoning_and_other_shapes() -> None:
    sc = bare_scorer()
    ref = general_ref(make_general_reward_ref("q", "general_mcq", "C", kind=MCQ_KIND, format="option_selected"))
    assert sc.score_general(ref, "Option Selected: C", "Option Selected: C", "stop")["score"] == 1.0
    assert sc.score_general(ref, "Option Selected: C", "I pick A.", "stop")["score"] == 0.0  # reasoning not read
    assert sc.score_general(ref, "r", "Answer: C", "stop")["score"] == 0.0  # not the stated format
    assert sc.score_general(ref, "r", "Option Selected: Cat", "stop")["score"] == 0.0
    # No separated reasoning: the eval's strip_reasoning runs first.
    assert sc.score_general(ref, None, "<think>Option Selected: A</think>Option Selected: C", "stop")["score"] == 1.0
    bold = general_ref(make_general_reward_ref("q2", "general_mcq", "B", kind=MCQ_KIND, format="bold"))
    assert sc.score_general(bold, "r", "**Key point** ... so **B**", "stop")["score"] == 1.0


def test_ifeval_reward_needs_every_instruction() -> None:
    sc = bare_scorer()
    ref = general_ref(make_general_reward_ref(
        "i", "general_if", "", kind=IFEVAL_KIND,
        instruction_id_list=["punctuation:no_comma", "change_case:english_lowercase", "startend:end_checker"],
        kwargs=[{}, {}, {"end_phrase": "Is there anything else I can help with?"}]))
    good = "all lowercase here. is there anything else i can help with?"
    assert sc.score_general(ref, "r", good, "stop")["score"] == 1.0
    assert sc.score_general(ref, "r", "all lowercase, here. is there anything else i can help with?",
                            "stop")["score"] == 0.0
    assert sc.score_general(ref, "r", "Mixed Case. is there anything else i can help with?", "stop")["score"] == 0.0
    assert sc.score_general(ref, "r", "", "stop")["score"] == 0.0
    assert sc.score_general(ref, "r", good, "length")["score"] == 0.0


def test_ifeval_kwargs_problem() -> None:
    ok = B.ifeval_kwargs_problem(["keywords:frequency"], [{"keyword": "x", "frequency": 2, "relation": "at least"}])
    assert ok is None
    assert B.ifeval_kwargs_problem(["letters:letter_counting"], [{}]) == "general_if_rl_id_not_in_checker"
    assert B.ifeval_kwargs_problem(["keywords:frequency"], [{"keyword": "x", "frequency": 2}]) == \
        "general_if_rl_kwargs_not_read_by_checker"
    assert B.ifeval_kwargs_problem(["punctuation:no_comma"], [{"extra": 1}]) == \
        "general_if_rl_kwargs_not_read_by_checker"
    assert B.ifeval_kwargs_problem(["punctuation:no_comma"], [None]) is None
    assert B.ifeval_kwargs_problem(["language:response_language"], [{"language": "en"}]) == \
        "general_if_rl_language_needs_langdetect"
    assert B.ifeval_kwargs_problem(["length_constraints:number_words"], [{"num_words": 5, "relation": "at most"}]) \
        == "general_if_rl_unknown_relation"
    assert B.ifeval_kwargs_problem(["length_constraints:nth_paragraph_first_word"],
                                   [{"nth_paragraph": 2, "first_word": "so", "num_paragraphs": None}]) is None


def test_sdpg_hint_answer_and_patch() -> None:
    it = item("t21_x", "t21", "Q?", '{"choice": "C"}')
    assert sdpg_hint_answer(make_reward_ref(it)) == '{"choice": "C"}'
    assert sdpg_hint_answer(make_general_reward_ref("g", "general_math", "42")) == "42"
    ifr = make_general_reward_ref("i", "general_if", "", kind=IFEVAL_KIND, instruction_id_list=["x"], kwargs=[{}])
    assert sdpg_hint_answer(ifr) == ""
    assert sdpg_hint_answer("5") == "5" and sdpg_hint_answer('{"a": 1}') == '{"a": 1}'

    def privileged_hint(template, **slots):  # Halo's contract: None when a named slot is blank
        named = {"answer": slots["answer"]}
        return None if not str(named["answer"]).strip() else template.format(**named)

    mod = types.SimpleNamespace(privileged_hint=privileged_hint)
    patch_sdpg_hint(mod)
    patch_sdpg_hint(mod)  # idempotent
    tpl = "\n[Hint] The correct answer is: {answer}.\n"
    assert mod.privileged_hint(tpl, answer=make_reward_ref(it)) == '\n[Hint] The correct answer is: {"choice": "C"}.\n'
    assert mod.privileged_hint(tpl, answer=make_general_reward_ref("g", "general_math", "42")) == \
        "\n[Hint] The correct answer is: 42.\n"
    assert mod.privileged_hint(tpl, answer=ifr) is None
    assert "prompt" not in mod.privileged_hint(tpl, answer=make_reward_ref(it))


def test_general_row_filters() -> None:
    row, why = B.general_row(pool("m1", "math_rl", "Compute 6*7.", " 42 "))
    assert why is None and row["answer"] == "42" and row["task"] == "general_math"
    assert row["prompt"][-1]["content"].endswith(B.BOXED_SUFFIX)
    assert json.loads(row["reward_ref"])["answer"] == "42"
    row, _ = B.general_row(pool("m2", "math_rl", "Put it in \\boxed{}. 2+2?", "4"))
    assert row["prompt"][-1]["content"] == "Put it in \\boxed{}. 2+2?"
    assert B.general_row(pool("m3", "math_rl", "Solve.", "n = 3"))[1] == "general_math_gold_not_plain_number"
    for gold in ("9,11,25", "1,042", "$5"):
        assert B.general_row(pool("m4", "math_rl", "Solve.", gold))[1] == "general_math_gold_list_or_comma"
    opts = [{"A": "x"}, {"B": "y"}]
    row, why = B.general_row(pool("q1", "mcqa_structured", "Answer in \\boxed{}. Q? A. x B. y", "B", options=opts))
    assert why is None and json.loads(row["reward_ref"])["kind"] == GENERAL_KIND
    row, why = B.general_row(pool("q2", "mcqa_structured", "Q? End with Option Selected: X", "B", options=opts))
    ref = json.loads(row["reward_ref"])
    assert why is None and ref["kind"] == MCQ_KIND and ref["format"] == "option_selected" and row["answer"] == "B"
    assert B.general_row(pool("q3", "mcqa_structured", "Q? Pick one.", "B", options=opts))[1] == \
        "general_mcq_format_unknown_or_ambiguous"
    assert B.general_row(pool("q4", "mcqa_structured", "\\boxed{} Q?", "A", options=[{"A": "x"}]))[1] == \
        "general_mcq_under_two_options"
    assert B.general_row(pool("q5", "mcqa_structured", "\\boxed{} Q?", "C", options=opts))[1] == \
        "general_mcq_gold_not_an_option"
    row, why = B.general_row(pool("i1", "if_rl", "Write.", None, instruction_id_list=["punctuation:no_comma"],
                                  kwargs=[None]))
    ref = json.loads(row["reward_ref"])
    assert why is None and row["task"] == "general_if" and ref["kind"] == IFEVAL_KIND and ref["kwargs"] == [{}]
    assert row["answer"] == ""
    assert B.general_row(pool("i2", "if_rl", "Write.", None, instruction_id_list=["copy:repeat_phrase"],
                              kwargs=[{}]))[1] == "general_if_rl_id_not_in_checker"
    assert B.general_row(pool("s1", "mcqa_structured", "JSON.", None, schema_str="{}"))[1] == \
        "general_structured_output_no_reward"


def test_build_dedups_before_cap_excludes_and_shuffles() -> None:
    v2_rows = [v2("a1", "t01", "Prompt A", json.dumps({"technique": "T1059"}))]
    res = [item("r_dup", "t04", "  prompt   a ", '{"tactics": ["TA0001"]}')]  # same normalized prompt as a1
    res += [item(f"r{i}", "t04", f"Prompt t04 {i}", '{"tactics": ["TA0001"]}') for i in range(5)]
    res += [item("r_t21", "t21", "MCQ 1", '{"choice": "A"}'), item("r_ex", "t21", "Excluded text", '{"choice": "A"}')]
    gen = [pool("m1", "math_rl", "Compute.", "5"), pool("m_dup", "math_rl", "Prompt A", "5")]
    ex_prompts = {"excluded text"}
    rows, dropped, stats = B.build(iter(v2_rows), res, iter(gen), {"t04": 2}, 42, {"zzz"}, ex_prompts)
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    by_task = {t: sum(r["task"] == t for r in rows) for t in {r["task"] for r in rows}}
    assert by_task["t04"] == 2 and by_task["t21"] == 1 and by_task["general_math"] == 1
    reasons = {d["id"]: d["reason"] for d in dropped}
    assert reasons["r_ex"] == "prompt_in_exclude_file" and reasons["m_dup"] == "duplicate_prompt"
    assert stats["reserve_taken_capped_tasks"] == {"t04": 2}
    assert all(list(r) == list(B.ROW_KEYS) for r in rows)
    rows2, _, _ = B.build(iter(v2_rows), list(reversed(res)), iter(gen), {"t04": 2}, 42, set(), ex_prompts)
    assert [r["id"] for r in rows2] == ids  # input order does not matter
    v2_out = next(r for r in rows if r["id"] == "a1")
    assert v2_out["reward_ref"] == v2_rows[0]["reward_ref"] and v2_out["base_n"] == 4


def test_build_drops_long_prompts_before_the_cap() -> None:
    res = [item(f"r{i}", "t04", f"Prompt t04 {i}", '{"tactics": ["TA0001"]}') for i in range(4)]
    tokens = {f"r{i}": 10 for i in range(4)}
    first = min(res, key=lambda it: B.hkey(42, "rlvr_v2_cap", it["id"]))["id"]
    tokens[first] = 5000
    rows, dropped, _ = B.build(iter([]), res, iter([]), {"t04": 3}, 42, set(), set(), tokens, 4096)
    assert len(rows) == 3 and first not in {r["id"] for r in rows}
    assert dropped == [{"id": first, "task": "t04", "source": "rlvr_v2_reserve", "reason": "prompt_over_4096_tokens"}]
    with pytest.raises(SystemExit):
        B.build(iter([]), res, iter([]), {}, 42, set(), set(), {"r0": 1}, 4096)


@needs_halo
def test_gold_check_covers_every_general_kind() -> None:
    gen = [pool("m1", "math_rl", "Compute.", "5"),
           pool("q1", "mcqa_structured", "Q? \\boxed{} A) x B) y", "B", options=[{"A": "x"}, {"B": "y"}]),
           pool("q2", "mcqa_structured", "Q? A) x B) y " + POOL_FORMAT_PROMPTS["pipe"], "A",
                options=[{"A": "x"}, {"B": "y"}]),
           pool("i1", "if_rl", "Write.", None, instruction_id_list=["punctuation:no_comma"], kwargs=[None])]
    rows, _, _ = B.build(iter([]), [], iter(gen), {}, 42, set(), set())
    per, bad = B.gold_check(rows, bare_scorer())
    assert bad == []
    assert per["general_math"]["score_1"] == 1 and per["general_mcq"]["score_1"] == 2
    assert per["general_mcq"]["wrong_scores_0"] == 2
    assert per["general_if"]["ifeval_empty_reply_scores_0"] == 1
