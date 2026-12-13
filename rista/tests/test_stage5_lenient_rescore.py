"""stage5_lenient_rescore.py: reply fallback unchanged, reasoning fallback level, several seeds, table."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("lr_under_test", REPO / "scripts/stage5_lenient_rescore.py")
LR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LR)

KEYS = {"mmlu_pro": "choice", "math500": "answer", "ifeval": "instruction_id_list"}


def item(iid: str, task: str, answer: dict) -> dict:
    return {"id": iid, "task": task, "split": "test",
            "prompt": [{"role": "user", "content": "q"}], "answer": json.dumps(answer),
            "meta": {"source": "t", "source_id": iid, "license": "x", "generator_version": "0"}}


ITEMS = {
    "m1": item("m1", "mmlu_pro", {"choice": "B"}),
    "m2": item("m2", "mmlu_pro", {"choice": "C"}),
    "m3": item("m3", "mmlu_pro", {"choice": "D"}),
    "x1": item("x1", "math500", {"answer": "7"}),
}


def row(iid: str, task: str, completion: str, reasoning: str | None, score: float = 0.0,
        parse_failed: bool = True, seed: int = 42) -> dict:
    return {"id": iid, "task": task, "seed": seed, "completion": completion, "reasoning": reasoning,
            "score": score, "parse_failed": parse_failed}


def write(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def rescore(tmp_path: Path, rows: list[dict], reasoning: bool) -> dict:
    return LR.rescore_part(write(tmp_path / "p.jsonl", rows), ITEMS, None, KEYS, reasoning=reasoning)


def test_reasoning_level_rescues_empty_reply_only_when_on(tmp_path):
    rows = [row("m1", "mmlu_pro", "", 'Thinking... so the output is {"choice": "B"}.')]
    off = rescore(tmp_path, rows, False)["mmlu_pro"]
    assert off["lenient"] == 0.0 and off["rescued"] == 0 and "lenient_reasoning" not in off
    on = rescore(tmp_path, rows, True)["mmlu_pro"]
    assert on["strict"] == 0.0 and on["lenient"] == 0.0  # reply level unchanged
    assert on["lenient_reasoning"] == 1.0
    assert on["rescued"] == 0 and on["rescued_reasoning"] == 1
    assert on["parse_fail"] == 1.0 and on["parse_fail_lenient"] == 1.0 and on["parse_fail_lenient_reasoning"] == 0.0


def test_reasoning_with_several_letters_and_no_explicit_answer_is_not_rescued(tmp_path):
    rows = [row("m1", "mmlu_pro", "", "Option A is wrong, B looks fine but C also, and D fails. I think B maybe.")]
    on = rescore(tmp_path, rows, True)["mmlu_pro"]
    assert on["rescued_reasoning"] == 0 and on["lenient_reasoning"] == 0.0
    assert on["parse_fail_lenient_reasoning"] == 1.0
    # the reply level would take a bare letter, the reasoning level never does
    assert LR.lenient_completion("choice", "so B") == '{"choice": "B"}'
    assert LR.reasoning_completion("choice", "so B") is None


def test_strict_parsed_reply_keeps_strict_score_and_reply_level_comes_first(tmp_path):
    rows = [
        row("m1", "mmlu_pro", '{"choice": "A"}', "the answer is B", score=0.0, parse_failed=False),
        row("m2", "mmlu_pro", "Fine, answer C", 'draft {"choice": "A"}'),  # reply level rescues, reasoning ignored
        row("m3", "mmlu_pro", "", "Answer: D"),
    ]
    on = rescore(tmp_path, rows, True)["mmlu_pro"]
    assert on["item_strict"] == {"m1": 0.0, "m2": 0.0, "m3": 0.0}
    assert on["item_lenient"] == {"m1": 0.0, "m2": 1.0, "m3": 0.0}
    assert on["item_lenient_reasoning"] == {"m1": 0.0, "m2": 1.0, "m3": 1.0}
    assert (on["rescued"], on["rescued_reasoning"]) == (1, 1)
    assert on["parse_fail"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("text,letter", [
    ("so the answer is B.", "B"), ("Answer: **C**", "C"), ("The correct choice is E", "E"),
    ("answer is D) because", "D"), ("first Answer: A then later the final answer is F.", "F"),
    ('output {"choice": "G"} now', "G"),
])
def test_explicit_letter_patterns(text, letter):
    assert json.loads(LR.reasoning_completion("choice", text)) == {"choice": letter}


@pytest.mark.parametrize("text", [
    "the answer is I think B", "answer is a bit unclear", "A, B and C remain", "choice: none", "",
])
def test_not_explicit_letter(text):
    assert LR.reasoning_completion("choice", text) is None


def test_reasoning_json_needs_the_task_key_and_last_match_wins():
    text = 'format {"choice": "A"} then {"other": 1} finally {"choice": "C"} and {"note": 2}'
    assert json.loads(LR.reasoning_completion("choice", text)) == {"choice": "C"}
    assert LR.reasoning_completion("choice", '{"other": 1}') is None
    assert LR.reasoning_completion("instruction_id_list", '{"instruction_id_list": []}') is None  # free-text task
    assert LR.reasoning_completion("should_refuse", "answer: yes") is None


def test_math_reasoning_takes_last_boxed(tmp_path):
    rows = [row("x1", "math500", "", r"try \boxed{5}, recheck, so \boxed{7}.")]
    on = rescore(tmp_path, rows, True)["math500"]
    assert on["lenient"] == 0.0 and on["lenient_reasoning"] == 1.0 and on["rescued_reasoning"] == 1


def test_no_reasoning_field_means_no_second_level(tmp_path):
    rows = [row("m1", "mmlu_pro", "", None)]
    on = rescore(tmp_path, rows, True)["mmlu_pro"]
    assert on["rescued_reasoning"] == 0 and on["lenient_reasoning"] == 0.0


def test_flag_off_output_keeps_original_fields(tmp_path):
    off = rescore(tmp_path, [row("m1", "mmlu_pro", "B", None)], False)["mmlu_pro"]
    assert set(off) == {"items", "rows", "strict", "lenient", "parse_fail", "parse_fail_lenient", "rescued",
                        "item_strict", "item_lenient"}
    assert off["lenient"] == 1.0 and off["rescued"] == 1


def test_seeds_are_averaged_per_item_and_duplicate_seed_is_an_error(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a / "final/predictions_seed42.jsonl", [row("m1", "mmlu_pro", "", "answer is B", seed=42),
                                                  row("m2", "mmlu_pro", '{"choice": "C"}', None, 1.0, False, 42)])
    write(b / "final/predictions_seed43.jsonl", [row("m1", "mmlu_pro", '{"choice": "B"}', None, 1.0, False, 43),
                                                  row("m2", "mmlu_pro", "", "nothing clear", seed=43)])
    files = LR.seed_files(f"{a}+{b}", "final")
    assert [f.name for f in files] == ["predictions_seed42.jsonl", "predictions_seed43.jsonl"]
    r = LR.rescore_part(files, ITEMS, None, KEYS, reasoning=True)["mmlu_pro"]
    assert r["rows"] == 4 and r["items"] == 2
    assert r["item_strict"] == {"m1": 0.5, "m2": 0.5}
    assert r["item_lenient_reasoning"] == {"m1": 1.0, "m2": 0.5}
    assert r["strict"] == 0.5 and r["lenient_reasoning"] == 0.75
    write(tmp_path / "c/final/predictions_seed42.jsonl", [row("m1", "mmlu_pro", "", None)])
    with pytest.raises(SystemExit):
        LR.seed_files(f"{a}+{tmp_path / 'c'}", "final")


def test_benchmark_lists_match_final_full():
    spec = importlib.util.spec_from_file_location("ff_for_lists", REPO / "scripts/stage5_final_full.py")
    ff = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ff)
    assert set(LR.GENERAL) == {b for b in ff.ORDER if ff.GROUP_OF[b] == "General"}
    assert set(LR.CTI15) == {b for b in ff.ORDER if ff.GROUP_OF[b] not in ff.NOT_CTI}
    assert len(LR.CTI15) == 15


def test_table_has_three_levels_and_missing_group_is_na(tmp_path):
    e = {"items": 2, "rows": 2, "strict": 0.5, "lenient": 0.5, "lenient_reasoning": 1.0, "parse_fail": 0.5,
         "parse_fail_lenient": 0.5, "parse_fail_lenient_reasoning": 0.0, "rescued": 0, "rescued_reasoning": 1}
    res = {b: dict(e) for b in LR.GENERAL}
    md = LR.table_md({"M": res}, True)
    assert "General (5 benchmarks) lenient reply + reasoning" in md
    assert "| M | 50.0 | 50.0 | 100.0 | n/a | n/a | n/a |" in md
    assert "| M | mmlu_pro | 2 | 50.0 | 50.0 | 100.0 | 50.0 | 50.0 | 0.0 | 0 | 1 |" in md
    assert "lenient reply + reasoning" not in LR.table_md({"M": res}, False)


def test_reply_keys_cover_benchmarks_section_unless_old_behaviour():
    import yaml

    spec = yaml.safe_load((REPO / "configs/tasks.yaml").read_text())
    new, old = LR.reply_keys(spec), LR.reply_keys(spec, benchmarks=False)
    assert new["mmlu_pro"] == "choice" and new["math500"] == "answer" and new["ctibench_mcq"] == "choice"
    assert "mmlu_pro" not in old and old.items() <= new.items()
