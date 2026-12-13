"""Build the full MMLU-Pro test split (12,032 items, same ids) in the official TIGER-Lab 5-shot CoT form.

The official script is evaluate_from_local.py of github.com/TIGER-AI-Lab/MMLU-Pro (copy and sha256 in
outputs/coordinator/mmlu_official/official_ref/). This file rebuilds its prompt, per test item:
  - the text of cot_prompt_lib/initial_prompt.txt (kept as configs/eval/mmlu_pro_official_initial_prompt.txt) with
    {$} replaced by the item's category, then "\\n";
  - the first k validation items of the same category (dataset order), each as
    "Question:\\n<question>\\nOptions:\\nA. <opt>\\n...<cot_content with 'A: Let's think step by step.' replaced
    by 'Answer: Let's think step by step.'>\\n\\n";
  - the test item as "Question:\\n<question>\\nOptions:\\nA. <opt>\\n...Answer: Let's think step by step.".
Options equal to "N/A" are dropped (the official preprocess). k starts at 5 and drops by one until the prompt is
shorter than 4096 - 2048 = 2048 tokens (the official max_model_length minus max_new_tokens), counted with the
Gemma tokenizer in place of the official model's tokenizer.
The prompt is one user message, no system prompt. Ids, task, split, gold answer and meta are those of
outputs/coordinator/mmlu_full/mmlu_pro_full.jsonl (checked row by row against the parquet), so the harness scorer
still finds the gold letter; its JSON reply scorer is not meaningful for this form (replies are free text), the saved
replies are scored by scripts/mmlu_official_score.py.

Usage (CPU node, .venv-vllm for transformers and pyarrow, PYTHONPATH=src):
  .venv-vllm/bin/python scripts/build_mmlu_pro_official.py [--out FILE] [--manifest FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")
FULL = MAIN_REPO / "outputs/coordinator/mmlu_full/mmlu_pro_full.jsonl"
FULL_MANIFEST = REPO / "configs/eval/mmlu_pro_full.manifest.json"
INITIAL_PROMPT = REPO / "configs/eval/mmlu_pro_official_initial_prompt.txt"
INITIAL_PROMPT_SHA256 = "d7337806b4d84eef7a86bcb20bf3d64b65e72736c1603e16d08cadebac436f0a"
HUB_CACHE = MAIN_REPO / ".cache/huggingface/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
TOKENIZER = "$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DEFAULT_OUT = MAIN_REPO / "outputs/coordinator/mmlu_official/mmlu_pro_official_full.jsonl"
DEFAULT_MANIFEST = REPO / "configs/eval/mmlu_pro_official.manifest.json"
CHOICES = list("ABCDEFGHIJKLMNOP")
MAX_MODEL_LENGTH, MAX_NEW_TOKENS, NTRAIN = 4096, 2048, 5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# str.splitlines (used by the harness subset builder) also splits at these characters, which pydantic leaves
# unescaped inside JSON strings; they are written as \uXXXX escapes, which json.loads reads back unchanged.
SPLITLINES_CHARS = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]


def write_items(items, path: Path) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            line = it.to_jsonl_line()
            for ch in SPLITLINES_CHARS:
                line = line.replace(ch, "\\u%04x" % ord(ch))
            fh.write(line + "\n")
            n += 1
    return n


def preprocess(row: dict) -> dict:
    """The official preprocess: drop N/A options."""
    out = dict(row)
    out["options"] = [str(o) for o in row["options"] if str(o) != "N/A"]
    return out


def format_cot_example(example: dict, including_answer: bool = True) -> str:
    prompt = "Question:\n" + example["question"] + "\n" + "Options:\n"
    for i, opt in enumerate(example["options"]):
        prompt += "{}. {}\n".format(CHOICES[i], opt)
    if including_answer:
        cot = example["cot_content"].replace("A: Let's think step by step.", "Answer: Let's think step by step.")
        prompt += cot + "\n\n"
    else:
        prompt += "Answer: Let's think step by step."
    return prompt


def generate_cot_prompt(initial: str, val_rows: list[dict], curr: dict, k: int) -> str:
    """val_rows: the validation rows of curr's category in dataset order (official: val_df[:k], which for k<0 would
    be a slice from the end; k stays at 0 or more here)."""
    prompt = initial.replace("{$}", curr["category"]) + "\n"
    for ex in val_rows[:k]:
        prompt += format_cot_example(ex, True)
    return prompt + format_cot_example(curr, False)


def fit_prompt(initial: str, val_rows: list[dict], curr: dict, count_tokens, ntrain: int = NTRAIN) -> tuple[str, int]:
    """Official loop: lower k until the prompt is shorter than max_model_length - max_new_tokens tokens."""
    k = ntrain
    while True:
        prompt = generate_cot_prompt(initial, val_rows, curr, k)
        if count_tokens(prompt) < MAX_MODEL_LENGTH - MAX_NEW_TOKENS or k == 0:
            return prompt, k
        k -= 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from cybercti.provenance import git_info
    from cybercti.schema import ChatMessage, load_items

    if sha256_file(INITIAL_PROMPT) != INITIAL_PROMPT_SHA256:
        raise SystemExit("initial prompt file changed")
    initial = INITIAL_PROMPT.read_text(encoding="utf-8")
    full_manifest = json.loads(FULL_MANIFEST.read_text())
    if sha256_file(FULL) != full_manifest["sha256"]:
        raise SystemExit("mmlu_pro_full.jsonl does not match its manifest")
    items = load_items(FULL)
    snap = HUB_CACHE / REVISION / "data"
    test_rows = [preprocess(r) for r in pq.read_table(snap / "test-00000-of-00001.parquet").to_pylist()]
    val_rows = [preprocess(r) for r in pq.read_table(snap / "validation-00000-of-00001.parquet").to_pylist()]
    if len(test_rows) != len(items):
        raise SystemExit("row count differs from the full file")
    val_by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in val_rows:
        val_by_cat[r["category"]].append(r)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)

    def count_tokens(text: str) -> int:
        return len(tok(text)["input_ids"])

    shots: dict[int, int] = defaultdict(int)
    for it, row in zip(items, test_rows, strict=True):
        if str(row["question_id"]) != it.meta.source_id or it.meta.extra["category"] != row["category"]:
            raise SystemExit(f"{it.id}: full file and parquet disagree")
        if json.loads(it.answer)["choice"] != str(row["answer"]).strip().upper():
            raise SystemExit(f"{it.id}: gold letter differs")
        prompt, k = fit_prompt(initial, val_by_cat[row["category"]], row, count_tokens)
        shots[k] += 1
        it.prompt = [ChatMessage(role="user", content=prompt)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = write_items(items, args.out)
    commit, dirty = git_info()
    manifest = {
        "path": str(args.out),
        "sha256": sha256_file(args.out),
        "rows": n,
        "task": "mmlu_pro",
        "dataset": "TIGER-Lab/MMLU-Pro",
        "split": "test",
        "revision": REVISION,
        "form": "official TIGER-Lab 5-shot CoT, one user message, no system prompt",
        "official_script": "https://github.com/TIGER-AI-Lab/MMLU-Pro/blob/main/evaluate_from_local.py",
        "official_script_sha256": "d0a4ae51b80efa8f99713a21253ad5542913ef2ac9915e95d40c8a62174e9401",
        "initial_prompt": str(INITIAL_PROMPT.relative_to(REPO)),
        "initial_prompt_sha256": INITIAL_PROMPT_SHA256,
        "source_full_file_sha256": full_manifest["sha256"],
        "shots_by_k": {str(k): v for k, v in sorted(shots.items())},
        "builder": "scripts/build_mmlu_pro_official.py",
        "git_commit": commit,
        "git_dirty": dirty,
    }
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
