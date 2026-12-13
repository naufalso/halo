"""Build MATH-500 (500 items, same ids and gold) in the standard prompt form of most model reports.

One user turn "<problem>\n\nPlease reason step by step, and put your final answer within \\boxed{}.", no system
prompt, 0-shot. Problems, ids, task, gold answer and meta are those of data/processed/benchmarks/math500.jsonl
(the harness JSON form: a system prompt asking for {"answer": ...} plus an "Output JSON format" line, which is cut
off here). The harness JSON scorer is not meaningful for these replies; scripts/math500_std_score.py scores the saved
replies with the last \\boxed{...} and the same math_exact equivalence checker.

Usage (CPU node, .venv, PYTHONPATH=src):
  python scripts/build_math500_std.py [--out FILE] [--manifest FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")
SRC = MAIN_REPO / "data/processed/benchmarks/math500.jsonl"
DEFAULT_OUT = MAIN_REPO / "outputs/coordinator/math500_std/math500_std.jsonl"
DEFAULT_MANIFEST = REPO / "configs/eval/math500_std.manifest.json"
SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."
JSON_TAIL = '\n\nOutput JSON format: {"answer": "<final_answer>"}'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def std_prompt(json_user_turn: str) -> str:
    if not json_user_turn.endswith(JSON_TAIL):
        raise ValueError("user turn does not end with the JSON format line")
    return json_user_turn[: -len(JSON_TAIL)] + "\n\n" + SUFFIX


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()

    from cybercti.provenance import git_info
    from cybercti.schema import ChatMessage, load_items

    spec = importlib.util.spec_from_file_location("mmlu_off_build", REPO / "scripts/build_mmlu_pro_official.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    items = load_items(SRC)
    if len(items) != 500:
        raise SystemExit(f"expected 500 items, got {len(items)}")
    for it in items:
        it.prompt = [ChatMessage(role="user", content=std_prompt(it.prompt[-1].content))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = mod.write_items(items, args.out)
    commit, dirty = git_info()
    manifest = {
        "path": str(args.out),
        "sha256": sha256_file(args.out),
        "rows": n,
        "task": "math500",
        "form": "standard 0-shot: one user turn, problem + 'Please reason step by step, and put your final answer within \\boxed{}.', no system prompt",
        "source": str(SRC.relative_to(MAIN_REPO)),
        "source_sha256": sha256_file(SRC),
        "builder": "scripts/build_math500_std.py",
        "git_commit": commit,
        "git_dirty": dirty,
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
