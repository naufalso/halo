"""mmlu_pro_loglik.py: prompt text, letter selection, valid-letter mass and paired statistics."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("loglik_under_test", REPO / "scripts/mmlu_pro_loglik.py")
LL = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LL)

IDS = {L: 100 + i for i, L in enumerate(LL.LETTERS)}


def test_argmax_over_valid_letters_only():
    # J is the most likely token overall but the item has 4 options, so only A-D count.
    top = {IDS["J"]: -0.1, IDS["C"]: -2.0, IDS["A"]: -3.0, 7: -4.0}
    s = LL.score_item(top, IDS, 4)
    assert s["pred"] == "C"
    assert s["n_valid_listed"] == 2
    assert s["letter_logprobs"] == {"A": -3.0, "B": None, "C": -2.0, "D": None}
    assert s["valid_mass"] == pytest.approx(math.exp(-2.0) + math.exp(-3.0))


def test_no_valid_letter_listed_gives_no_prediction():
    s = LL.score_item({5: -0.01, IDS["E"]: -5.0}, IDS, 4)
    assert s["pred"] is None and s["valid_mass"] == 0.0 and s["n_valid_listed"] == 0


def test_tie_goes_to_earlier_letter():
    assert LL.score_item({IDS["B"]: -1.0, IDS["D"]: -1.0}, IDS, 10)["pred"] == "B"


def test_paired_difference_uses_shared_items():
    base = {"q1": 1, "q2": 0, "q3": 1, "q4": 0}
    other = {"q1": 1, "q2": 1, "q3": 0, "q4": 1, "q5": 1}
    m, se, n = LL.paired(base, other)
    diffs = [0, 1, -1, 1]
    assert n == 4
    assert m == pytest.approx(sum(diffs) / 4)
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / 3)
    assert se == pytest.approx(sd / 2)


def test_user_message_format():
    builder = LL.load_builder()
    msgs = LL.build_messages(builder, "  What is 2+2? ", ["3", "4", 5])
    assert msgs[0] == {"role": "system", "content": builder.MCQ_SYSTEM_PROMPT}
    assert msgs[1]["content"] == (
        'What is 2+2?\n\nA) 3\nB) 4\nC) 5\n\nOutput JSON format: {"choice": "<LETTER>"}'
    )


def test_rebuilt_prompts_match_frozen_subset():
    """Every item of the frozen 500 subset is rebuilt byte for byte from the pinned parquet."""
    pd = pytest.importorskip("pandas")
    builder = LL.load_builder()
    parquet = LL.HUB_CACHE / builder.MMLU_PRO_REVISION / "data/test-00000-of-00001.parquet"
    if not parquet.exists():
        pytest.skip("MMLU-Pro parquet not cached")
    df = pd.read_parquet(parquet)
    assert len(df) == LL.FULL_SIZE
    rows = {str(r["question_id"]): r for r in df.to_dict("records")}
    frozen = [json.loads(x) for x in LL.SUBSET.read_text().splitlines()]
    assert len(frozen) == 500
    for it in frozen:
        row = rows[str(it["meta"]["source_id"])]
        assert it["prompt"] == LL.build_messages(builder, row["question"], row["options"]), it["id"]
        assert json.loads(it["answer"])["choice"] == str(row["answer"]).strip().upper()


def test_gemma_letter_tokens_and_prompt_tail():
    """Real tokenizer (runs only where transformers is installed, e.g. .venv-vllm)."""
    transformers = pytest.importorskip("transformers")
    if not Path(LL.BASE_SNAPSHOT).exists():
        pytest.skip("base snapshot missing")
    tok = transformers.AutoTokenizer.from_pretrained(LL.BASE_SNAPSHOT)
    ids = LL.letter_token_ids(tok)
    assert [tok.decode([ids[L]]) for L in LL.LETTERS] == list(LL.LETTERS)
    builder = LL.load_builder()
    p = LL.render_prompt_ids(tok, LL.build_messages(builder, "Q?", ["x", "y"]))
    assert tok.decode(p).endswith("<|turn>model\n<|channel>thought\n<channel|>" + LL.PREFILL)
