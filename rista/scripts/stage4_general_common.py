"""Shared helpers for the Stage 4 general SFT data (Task D).

Used by stage4_general_stream.py, stage4_general_generate.py and stage4_general_build.py.
Prompt templates, answer extraction and the reuse of the MATH-500 scorer live here so
the three steps agree on them.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any

from cybercti.schema import ChatMessage, Item, ItemMeta
from cybercti.scoring.benchmarks import score_math_exact
from cybercti.scoring.parsing import parse_json_text
from cybercti.scoring.scorers import _math_answer_fallback

DATASETS = {
    "v1": {
        "repo": "nvidia/Nemotron-Post-Training-Dataset-v1",
        "license": "CC-BY-4.0",
    },
    "ifc_v4": {
        "repo": "nvidia/Nemotron-SFT-Instruction-Following-Chat-v4",
        "license": "OpenMDW-1.1 (prompts from WildChat-1M, ODC-By 1.0, and LMArena, CC-BY-4.0)",
    },
}

# Math prompt in the MATH-500 benchmark format (data/processed/benchmarks/math500.jsonl),
# so the reply is scored by the same parser, fallback and comparator as the benchmark.
MATH_JSON_SYSTEM = (
    "Solve the math problem and return only the final answer in a single JSON object "
    'with format {"answer": "<final_answer>"}.'
)
MATH_JSON_SUFFIX = '\n\nOutput JSON format: {"answer": "<final_answer>"}'
# Math prompt from the dataset card ("Recommended Training Formats").
MATH_BOXED_PREFIX = (
    "Solve the following math problem. Explain your reasoning and put the final answer "
    "in \\boxed{}.\n"
)
# Stem prompt from the dataset card, plus a request for a boxed final answer so the
# reply can be checked against the reference.
STEM_PREFIX = (
    "Read the following problem carefully and provide a detailed, step-by-step answer. "
    "Put the final answer in \\boxed{} (for a multiple-choice question, only the letter).\n"
)

_LETTER_REF_RE = re.compile(r"^\s*\(?\s*([A-J])\s*\)?\s*$")
_TEXT_RE = re.compile(r"\\(?:text|textbf|mathrm|mathbf)\{([^{}]*)\}")
_OPTION_LINE_RE = re.compile(r"(?m)^\s*\(?([A-J])[\):.]\s+\S")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def norm_prompt(text: str) -> str:
    """Normalized text for exact-duplicate checks: lowercase, collapsed whitespace."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def git_state(repo: Path) -> dict[str, Any]:
    """HEAD commit and dirty flag, without taking the index lock."""
    def _run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", "--no-optional-locks", "-C", str(repo), *args],
                stderr=subprocess.DEVNULL,
            ).decode().strip()
        except Exception:  # noqa: BLE001
            return "unknown"

    status = _run("status", "--porcelain", "--", "src", "scripts", "configs")
    return {
        "commit": _run("rev-parse", "HEAD"),
        "dirty_paths": [] if status in ("", "unknown") else status.splitlines(),
    }


def script_hashes(paths: list[Path]) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.exists()}


def strip_text_wrappers(s: str) -> str:
    prev = None
    while prev != s:
        prev = s
        s = _TEXT_RE.sub(r"\1", s)
    return s.strip()


def letter_reference(ref: str) -> str | None:
    """The option letter when a stem reference is a bare letter such as ``\\text{A}``."""
    s = strip_text_wrappers(ref.strip().strip("$").strip())
    m = _LETTER_REF_RE.match(s)
    return m.group(1).upper() if m else None


def has_options(problem: str) -> bool:
    letters = {m.group(1) for m in _OPTION_LINE_RE.finditer(problem)}
    return {"A", "B"} <= letters


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` (or ``\\fbox{...}``) with balanced braces."""
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not starts:
        return None
    start = starts[-1]
    depth = 1
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def _math_item(reference: str) -> Item:
    return Item(
        id="general_ref",
        task="math500",
        split="train",
        prompt=[ChatMessage(role="user", content="ref")],
        answer=json.dumps({"answer": reference}),
        meta=ItemMeta(
            source="nemotron", source_id="ref", license="CC-BY-4.0", generator_version="0"
        ),
    )


_SPACING_RE = re.compile(r"\\[,;:! ]|\\displaystyle|\\quad")


def math_surface_pre(s: str) -> str:
    """Delimiter and spacing cleanup before the MATH-500 comparator.

    Nemotron references often carry ``\\( ... \\)`` or ``\\[ ... \\]`` delimiters and a
    trailing period (845 of 3,113 streamed math references use ``\\(``), which
    ``score_math_exact`` does not strip, so a correct ``r^2`` failed against
    ``\\( r^2 \\)``. Only typography is removed: delimiters, a trailing period,
    ``\\dfrac``/``\\tfrac`` and LaTeX spacing commands. Values are never changed.
    """
    s = s.strip()
    for _ in range(2):
        s = s.rstrip(".").strip()
        for a, b in (("\\(", "\\)"), ("\\[", "\\]"), ("$$", "$$"), ("$", "$")):
            if s.startswith(a) and s.endswith(b) and len(s) >= len(a) + len(b):
                s = s[len(a) : len(s) - len(b)].strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = _SPACING_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def compare_math(pred: str, reference: str) -> tuple[bool, dict[str, Any]]:
    """The MATH-500 comparator (``score_math_exact``) after ``math_surface_pre`` on both sides."""
    _, _, correct, details = score_math_exact(
        _math_item(math_surface_pre(reference)), {"answer": math_surface_pre(pred)}
    )
    return bool(correct), details


_THOUSANDS_RE = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")


def _top_level_parts(s: str) -> list[str] | None:
    """Split on commas outside braces, after removing one outer pair of brackets.

    Returns None when there is no such comma, or when the commas are thousands
    separators (1,000).
    """
    s = s.replace("\\left", "").replace("\\right", "").strip()
    if _THOUSANDS_RE.match(s.replace(" ", "")):
        return None
    if len(s) >= 2 and s[0] in "([" and s[-1] in ")]":
        s = s[1:-1].strip()
    parts, depth, cur = [], 0, []
    for ch in s:
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur).strip())
    return parts if len(parts) > 1 else None


def compare_math_strict_commas(pred: str, reference: str) -> tuple[bool, dict[str, Any]]:
    """Build-step comparator: like ``compare_math``, but a reference that is a list or
    tuple (a comma outside braces) is compared part by part, in order, so the comma
    stripping in ``_canonical_math`` cannot make 12 match (1,2). ``score_math_exact``
    itself is unchanged (it is shared with eval).
    """
    ref_parts = _top_level_parts(math_surface_pre(reference))
    if ref_parts is None:
        correct, details = compare_math(pred, reference)
        return correct, {**details, "comma_rule": False}
    pred_parts = _top_level_parts(math_surface_pre(pred)) or [math_surface_pre(pred)]
    ok = len(pred_parts) == len(ref_parts) and all(
        compare_math(p, r)[0] for p, r in zip(pred_parts, ref_parts)
    )
    loose, details = compare_math(pred, reference)
    return ok, {**details, "comma_rule": True, "comma_rule_changed": ok != loose}


def extract_math_json(content: str) -> tuple[str | None, str | None]:
    """The MATH-500 path: ``parse_json_text`` then ``_math_answer_fallback``."""
    parsed, err = parse_json_text(content)
    parsed, err = _math_answer_fallback(content, parsed, err)
    if parsed is None:
        return None, err or "parse failed"
    value = parsed.get("answer")
    if not isinstance(value, str) or not value.strip():
        return None, "no string answer"
    return value, None


def check_answer(
    content: str, reference: str, *, fmt: str, ref_kind: str, strict_commas: bool = False
) -> dict[str, Any]:
    """Extract the final answer from a reply and compare it with the reference.

    ``fmt`` is ``json`` (MATH-500 format) or ``boxed``. ``ref_kind`` is ``letter``
    (stem multiple choice), ``math`` (compare with the MATH-500 comparator) or ``none``.
    """
    if ref_kind == "none":
        return {"checked": False, "correct": None, "pred": None, "error": None}
    if fmt == "json":
        pred, err = extract_math_json(content)
    else:
        pred = last_boxed(content)
        err = None if pred is not None else "no \\boxed{}"
    if pred is None:
        return {"checked": True, "correct": False, "pred": None, "error": err}
    if ref_kind == "letter":
        got = letter_reference(pred)
        want = letter_reference(reference)
        return {
            "checked": True,
            "correct": got is not None and got == want,
            "pred": pred,
            "error": None if got else "no letter in answer",
        }
    if strict_commas:
        correct, details = compare_math_strict_commas(pred, reference)
    else:
        correct, details = compare_math(pred, reference)
    return {
        "checked": True,
        "correct": correct,
        "pred": pred,
        "error": None,
        "pred_norm": details.get("pred"),
        "gold_norm": details.get("gold"),
        "comma_rule": details.get("comma_rule", False),
        "comma_rule_changed": details.get("comma_rule_changed", False),
    }


def build_messages(row: dict[str, Any], *, math_format: str, chat_mode: str) -> list[dict]:
    """Prompt turns for one selected source row, as sent to Gemma and stored in SFT."""
    task = row["task"]
    if task == "general_math":
        if math_format == "json":
            return [
                {"role": "system", "content": MATH_JSON_SYSTEM},
                {"role": "user", "content": row["problem"] + MATH_JSON_SUFFIX},
            ]
        return [{"role": "user", "content": MATH_BOXED_PREFIX + row["problem"]}]
    if task == "general_stem":
        return [{"role": "user", "content": STEM_PREFIX + row["problem"]}]
    if task == "general_chat":
        turns = row["turns_to_last_user"] if chat_mode == "to_last_user" else row["turns_first"]
        return [{"role": t["role"], "content": t["content"]} for t in turns]
    raise ValueError(f"unknown task {task}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
