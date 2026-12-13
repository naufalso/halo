import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "gen_rows", ROOT / "scripts" / "scaleup_stage2_general_rows.py"
)
gen_rows = importlib.util.module_from_spec(spec)
sys.modules["gen_rows"] = gen_rows
spec.loader.exec_module(gen_rows)

sys.path.insert(0, str(ROOT / "scripts"))
from stage4_assemble_sft import check_row


def raw(**kw):
    r = {
        "id": "sft_stage2_science_000001",
        "domain": "science",
        "dataset": "nvidia/Nemotron-Cascade-2-SFT-Data:science",
        "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Q?"}],
        "content": "A.",
        "reasoning": "Think.",
        "finish_reason": "stop",
        "error": None,
    }
    r.update(kw)
    return r


def test_kept_row_passes_assembler_schema():
    row, why = gen_rows.to_row(raw())
    assert why == "kept"
    assert row["task"] == "general_stem"
    assert check_row(row) is None


def test_task_mapping():
    assert gen_rows.to_row(raw(domain="math_notool"))[0]["task"] == "general_math"
    assert gen_rows.to_row(raw(domain="safety"))[0]["task"] == "general_chat"


def test_drops():
    assert gen_rows.to_row(raw(finish_reason="length"))[1] == "finish_length"
    assert gen_rows.to_row(raw(error="boom"))[1].startswith("finish_")
    assert gen_rows.to_row(raw(reasoning=""))[1] == "empty_reasoning"
    assert gen_rows.to_row(raw(content="  "))[1] == "empty_reply"
    multi = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"},
    ]
    assert gen_rows.to_row(raw(messages=multi))[1] == "multi_turn_or_other_role"


def test_main_writes_rows_and_report(tmp_path):
    src = tmp_path / "shard_0"
    src.mkdir()
    lines = [raw(), raw(id="x2", finish_reason="length"), raw()]
    (src / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    out = tmp_path / "out" / "rows.jsonl"
    gen_rows.main(["--raw", str(tmp_path / "shard_*" / "raw.jsonl"), "--out", str(out)])
    assert len(out.read_text().splitlines()) == 1
    rep = json.loads(out.with_suffix(".report.json").read_text())
    assert rep["reasons"] == {"kept": 1, "finish_length": 1, "duplicate_id": 1}
