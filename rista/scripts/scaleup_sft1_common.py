"""Shared helpers of the SFT Stage 1 builder (scripts/scaleup_build_sft_stage1.py) and its
source modules (scripts/scaleup_sft1_*.py).

Stage 1 rows are thinking-off rows in the SFT row format of scripts/stage4_assemble_sft.py
plus the key ``reasoning_effort: "off"`` that the t14 label arm (scripts/stage4_label_arm.py)
introduced: every message has role, content and reasoning, and reasoning is null on every
turn. The label arm's row helper is reused through ``la``; the assembler's 13-gram helpers
through ``asm``. Pure functions only (no file reads), so tests import this module directly.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(SCRIPTS))

from cybercti.data import stage4 as s4
from cybercti.data.dedup import normalize_exact


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


asm = _load("assemble", "stage4_assemble_sft.py")
la = _load("label_arm", "stage4_label_arm.py")

ROW_KEYS = frozenset({"messages", "id", "task", "source", "sample_idx", "reasoning_effort"})
MSG_KEYS = frozenset({"role", "content", "reasoning"})
# Prompt roles of task rows (single-turn, as in the assembler) and of general replay rows,
# which may hold earlier assistant and tool turns of a conversation.
TASK_PROMPT_ROLES = frozenset({"system", "user"})
GENERAL_PROMPT_ROLES = frozenset({"system", "user", "assistant", "tool"})
CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
GHSA_RE = re.compile(r"\bGHSA-[\w-]{14}\b", re.IGNORECASE)


def msg(role: str, content: str) -> dict:
    return {"role": role, "content": content, "reasoning": None}


def label_row(messages: list[dict], rid: str, task: str, source: str, k: int = 0) -> dict:
    """One thinking-off row (the label arm's row helper)."""
    return la.label_row(messages, rid, task, source, k)


def check_row(r: dict, multi_turn: bool = False) -> str | None:
    """Why a Stage 1 row breaks the row format, or None. Same checks as
    stage4_assemble_sft.check_row, for thinking-off rows: reasoning null on every turn and
    reasoning_effort "off". multi_turn allows earlier assistant and tool turns (general replay)."""
    if set(r) != ROW_KEYS:
        return f"columns {sorted(r)}"
    if r["reasoning_effort"] != "off":
        return "reasoning_effort must be off"
    if not all(isinstance(r[k], str) for k in ("id", "task", "source")):
        return "id, task and source must be strings"
    if not isinstance(r["sample_idx"], int) or isinstance(r["sample_idx"], bool):
        return "sample_idx must be an int"
    msgs = r["messages"]
    if not isinstance(msgs, list) or len(msgs) < 2:
        return "messages must hold at least a prompt turn and a reply"
    allowed = GENERAL_PROMPT_ROLES if multi_turn else TASK_PROMPT_ROLES
    for m in msgs:
        if not isinstance(m, dict) or set(m) != MSG_KEYS:
            return f"message keys {sorted(m) if isinstance(m, dict) else type(m).__name__}"
        if not isinstance(m["content"], str):
            return "content must be a string"
        if m["reasoning"] is not None:
            return "reasoning must be null (thinking off)"
        if s4.has_template_marker(m["content"]):
            return "chat-template marker in a turn"
    for m in msgs[:-1]:
        if m["role"] not in allowed:
            return f"prompt turn role {m['role']}"
    if not any(m["role"] == "user" for m in msgs[:-1]):
        return "no user turn"
    last = msgs[-1]
    if last["role"] != "assistant" or not last["content"].strip():
        return "last turn must be an assistant turn with content"
    return None


def user_text(r: dict) -> str:
    """The user turns of a row (Stage 1 row: messages; item: prompt)."""
    turns = r.get("messages") or r.get("prompt") or []
    if isinstance(turns, str):
        return turns
    return "\n".join(m.get("content") or "" for m in turns if m.get("role") == "user")


def prompt_key(r: dict) -> str:
    """Exact normalised prompt (user turns), the key of the cross-stage prompt exclusion."""
    return normalize_exact(user_text(r))


def pick(seed: int, purpose: str, key: str, n: int, k: int) -> list[int]:
    """k of n phrasing indices for one entry, by a seeded sha256 ranking (as la.pick_phrasings)."""
    order = sorted(range(n), key=lambda i: hashlib.sha256(f"{seed}:{purpose}:{key}:{i}".encode()).hexdigest())
    return order[: min(k, n)]


def first_sentences(text: str, max_chars: int = 320) -> str:
    """The leading sentences of a description, at most max_chars (cut at a sentence end)."""
    text = " ".join((text or "").split())
    if len(text) <= max_chars:
        return text
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", text)
    out = ""
    for p in parts:
        if out and len(out) + 1 + len(p) > max_chars:
            break
        out = f"{out} {p}".strip()
    if len(out) > max_chars or not out:
        out = text[:max_chars].rsplit(" ", 1)[0] + " ..."
    return out


def reply_format(item: dict) -> Any:
    """The JSON template the item's prompt asks for ("Output JSON format:" or "Reply format:"
    line of the last user turn), parsed, or None."""
    for line in reversed(user_text(item).splitlines()):
        m = re.match(r"\s*(?:Output JSON format|Reply format):\s*(\{.*\})\s*$", line)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                return None
    return None


def shape(v: Any) -> Any:
    """Type shape of a JSON value: dict keys with their value shapes, list element shape."""
    if isinstance(v, dict):
        return {k: shape(x) for k, x in sorted(v.items())}
    if isinstance(v, list):
        return [shape(v[0])] if v else []
    return type(v).__name__


def same_shape(template: Any, answer: Any) -> bool:
    """True when the answer has the template's keys and value types (empty lists match any)."""
    if isinstance(template, dict):
        return isinstance(answer, dict) and set(template) == set(answer) and all(
            same_shape(template[k], answer[k]) for k in template)
    if isinstance(template, list):
        return isinstance(answer, list) and all(same_shape(template[0], a) for a in answer) if template else isinstance(answer, list)
    return type(template) is type(answer)


def gold_reply(item: dict, answer: str | None = None) -> str:
    """The reply of a gold row: exactly the gold answer string, after checking that it is the
    JSON object the prompt's reply format asks for. Raises ValueError otherwise."""
    ans = item["answer"] if answer is None else answer
    if not isinstance(ans, str):
        ans = json.dumps(ans, sort_keys=True, ensure_ascii=False)
    tpl = reply_format(item)
    if tpl is None:
        raise ValueError(f"{item['id']}: no reply format line in the prompt")
    try:
        parsed = json.loads(ans)
    except json.JSONDecodeError as e:
        raise ValueError(f"{item['id']}: gold answer is not JSON") from e
    if not same_shape(tpl, parsed):
        raise ValueError(f"{item['id']}: gold answer {shape(parsed)} does not fit the reply format {shape(tpl)}")
    return ans


def gold_row(item: dict, answer: str | None = None, source: str = "stage3_gold") -> dict:
    """One thinking-off row: the item's original prompt and the gold answer as the reply."""
    msgs = [msg(m["role"], m["content"]) for m in item["prompt"]]
    msgs.append(msg("assistant", gold_reply(item, answer)))
    return label_row(msgs, item["id"], item["task"], source, 0)


def cap_answers(task: str, rows: list[dict], share: float, seed: int, limit: int | None = None,
                assigner_of: dict[str, str] | None = None, assigner_share: float = 1.0) -> list[dict]:
    """Rows of one task kept under the D10 answer cap: no reply above share of the kept rows
    (s4.fill, the SFT builder's water-filling at the final size, hash order), and at most
    limit rows when given. assigner_of (row id -> t06 CVSS assigner) adds the t06 assigner cap."""
    cfg = {"answer_share_budgeted": share, "answer_share_whole": share, "sft_only_tasks": [task],
           "t06_assigner_share": assigner_share}
    traces = [{"rank": 0, "hash": s4.h(seed, "anscap", r["source"], r["id"], r["sample_idx"]),
               "gold": normalize_exact(r["messages"][-1]["content"]),
               "assigner": (assigner_of or {}).get(r["id"]), "row": r} for r in rows]
    size = len(traces) if limit is None else min(limit, len(traces))
    return [x["row"] for x in s4.fill(task, traces, size, cfg)]


def rlvr_reserve(items_by_task: dict[str, list[dict]], share: float, seed: int) -> set[str]:
    """IDs held out for RLVR v2: round(share * n) items of each task, lowest seeded hash first.
    Depends only on (seed, item IDs), not on file order."""
    out: set[str] = set()
    for _task, items in sorted(items_by_task.items()):
        order = sorted(items, key=lambda it: s4.h(seed, "rlvr_v2_reserve", it["id"]))
        out.update(it["id"] for it in order[: round(share * len(order))])
    return out


def token_estimate(rows: list[dict]) -> dict:
    """Characters and an estimated token count (characters / 4) of all turns and of replies."""
    chars = sum(len(m["content"]) for r in rows for m in r["messages"])
    reply = sum(len(r["messages"][-1]["content"]) for r in rows)
    return {"chars_all_turns": chars, "chars_replies": reply, "tokens_est_all_turns": chars // 4,
            "tokens_est_replies": reply // 4,
            "method": "characters / 4 over message contents, no chat template (an estimate, not a tokenizer count)"}
