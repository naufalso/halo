"""Stage 4 teacher runner (scripts/stage4_teacher.py): reply parsing, request fields, slot choice."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_spec = importlib.util.spec_from_file_location("stage4_teacher", ROOT / "scripts" / "stage4_teacher.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)

GEN = {"temperature": 1.0, "top_p": 0.95}


def test_split_message_nebius_reasoning_field():
    msg = SimpleNamespace(content='{"technique": "T1190"}', model_extra={"reasoning_content": "think"})
    assert st.split_message(msg) == ('{"technique": "T1190"}', "think")


def test_split_message_mistral_thinking_chunks():
    content = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "step 1. "}, {"type": "text", "text": "step 2."}]},
        {"type": "text", "text": '{"cwe": '},
        {"type": "text", "text": '["CWE-79"]}'},
    ]
    msg = SimpleNamespace(content=content, model_extra={})
    assert st.split_message(msg) == ('{"cwe": ["CWE-79"]}', "step 1. step 2.")


def test_split_message_no_reasoning():
    msg = SimpleNamespace(content="x", model_extra={})
    assert st.split_message(msg) == ("x", None)


def test_request_kwargs_seed_field_per_provider():
    kw = st.request_kwargs({}, {}, GEN, 43, None)
    assert kw["seed"] == 43 and "extra_body" not in kw
    kw = st.request_kwargs({"seed_param": "random_seed"}, {"extra_body": {"reasoning_effort": "high"}}, GEN, 44, None)
    assert "seed" not in kw
    assert kw["extra_body"] == {"reasoning_effort": "high", "random_seed": 44}
    assert kw["temperature"] == 1.0 and kw["top_p"] == 0.95


def test_best_rows_prefers_success_over_error():
    calls = [
        {"id": "a", "sample_idx": 0, "api_error": None, "n": 1},
        {"id": "a", "sample_idx": 0, "api_error": "x", "n": 2},  # a later failed retry does not replace it
        {"id": "b", "sample_idx": 0, "api_error": "x", "n": 3},
        {"id": "b", "sample_idx": 0, "api_error": None, "n": 4},
        {"id": "b", "sample_idx": 1, "api_error": "x", "n": 5},
    ]
    best = st.best_rows(calls)
    assert best[("a", 0)]["n"] == 1
    assert best[("b", 0)]["n"] == 4
    assert best[("b", 1)]["n"] == 5


def test_passes_drops_template_marker():
    row = {"task": "t01", "finish_reason": "stop", "parse_failed": False, "api_error": None, "scorer_error": None,
           "reasoning": "r", "completion": "c", "score": 1.0, "details": {}}
    cfg = {"set_min_recall": 0.5, "t18_min_precision": 0.9}
    assert st.passes(row, cfg)
    assert not st.passes({**row, "reasoning": "a <|channel> b"}, cfg)
    assert not st.passes({**row, "score": 0.2}, cfg)
