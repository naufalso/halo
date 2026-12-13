"""Reasoning-channel stripping and strict JSON reply parsing.

The preferred path is a server-side reasoning parser (vLLM or SGLang
``--reasoning-parser``), which returns the answer in ``message.content`` and the
reasoning in a separate field; the eval runner then scores ``content`` with
``parse_json_text`` and no stripping. ``strip_reasoning`` is the fallback for
servers without a parser, hosted APIs and old prediction files. Its rule is
fixed by the table test in tests/test_scoring.py:

1. Remove gpt-oss analysis channels and Gemma thinking blocks.
2. Remove role prefixes such as ``<|start|>assistant``.
3. If the reply does not start with ``<think>`` but contains ``</think>``, the
   chat template opened the reasoning in the prompt: drop the text through the
   first ``</think>``.
4. Remove ``<think>...</think>`` blocks that start the reply. A leading block
   that is never closed means the reply was cut off inside reasoning: the
   answer is empty.
5. Remove end-of-turn tokens and closed ``<think>...</think>`` blocks that end
   the reply.

Tags elsewhere are answer content. ``parse_json_text`` also accepts a JSON
object followed by a ``<think>`` that is never closed.
"""

from __future__ import annotations

import json
import re
from typing import Any

_LEADING_THINK_OPEN_RE = re.compile(r"^\s*<(?:think|thought)>", re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<(?:think|thought)>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</(?:think|thought)>", re.IGNORECASE)
_TRAILING_THINK_CLOSE_RE = re.compile(r"</(?:think|thought)>\s*$", re.IGNORECASE)
_GEMMA_THINK_RE = re.compile(r"<unused94>thought.*?<unused95>", re.DOTALL)
_GEMMA_UNCLOSED_RE = re.compile(r"<unused94>thought.*$", re.DOTALL)
_GPTOSS_FINAL_MARKER = "<|channel|>final<|message|>"
_GPTOSS_ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>.*?(?:<\|end\|>|<\|return\|>|$)",
    re.DOTALL,
)
_TRAILING_TOKENS_RE = re.compile(
    r"(?:<\|return\|>|<\|end\|>|<\|im_end\|>|<\|eot_id\|>|<eos>)\s*$"
)
_LEADING_ROLE_RE = re.compile(r"^\s*(?:<\|start\|>assistant|<\|message\|>)\s*")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.IGNORECASE | re.DOTALL)


def _strip_channel_reasoning(text: str) -> str:
    if _GPTOSS_FINAL_MARKER in text:
        text = text.rsplit(_GPTOSS_FINAL_MARKER, 1)[-1]
    else:
        text = _GPTOSS_ANALYSIS_RE.sub("", text)
    text = _GEMMA_THINK_RE.sub("", text)
    return _GEMMA_UNCLOSED_RE.sub("", text)


def _strip_role_prefixes(text: str) -> str:
    while True:
        cleaned = _LEADING_ROLE_RE.sub("", text)
        if cleaned == text:
            return text
        text = cleaned


def _strip_trailing_tokens(text: str) -> str:
    while True:
        cleaned = _TRAILING_TOKENS_RE.sub("", text)
        if cleaned == text:
            return text
        text = cleaned


def _strip_leading_reasoning(text: str) -> str | None:
    """Steps 2 to 4 of the module rule. Returns None for a reply cut off in reasoning."""
    text = _strip_role_prefixes(text)
    if _LEADING_THINK_OPEN_RE.match(text) is None:
        close = _THINK_CLOSE_RE.search(text)
        if close is None:
            return text
        text = _strip_role_prefixes(text[close.end() :])
    while (opened := _LEADING_THINK_OPEN_RE.match(text)) is not None:
        close = _THINK_CLOSE_RE.search(text, opened.end())
        if close is None:
            return None
        text = _strip_role_prefixes(text[close.end() :])
    return text


def _strip_trailing_think(text: str) -> str:
    """Remove closed ``<think>...</think>`` blocks that end the text."""
    while True:
        text = _strip_trailing_tokens(text).rstrip()
        if not _TRAILING_THINK_CLOSE_RE.search(text):
            return text
        opens = list(_THINK_OPEN_RE.finditer(text))
        if not opens:
            return text
        text = text[: opens[-1].start()]


def strip_reasoning(completion: str) -> str:
    """Fallback reasoning removal for replies the server did not separate (module rule)."""
    text = _strip_leading_reasoning(_strip_channel_reasoning(completion or ""))
    if text is None:
        return ""
    return _strip_trailing_think(text).strip()


def _close_one_brace(candidate: str, exc: json.JSONDecodeError) -> Any:
    """Parse an object whose only defect is a missing final ``}``, else return None.

    Some models (Muse Glimmer) end a complete answer such as ``{"groups": ["APT28"]``
    without the closing brace. The repair applies only when the text starts with ``{``,
    the decoder failed at the very end of the text, and adding one ``}`` gives valid JSON.
    """
    if not candidate.startswith("{") or exc.pos < len(candidate):
        return None
    try:
        return json.loads(candidate + "}")
    except json.JSONDecodeError:
        return None


def _loads_object(text: str) -> tuple[dict[str, Any] | None, str | None]:
    candidate = text
    fence_match = _CODE_FENCE_RE.match(text)
    if fence_match:
        candidate = fence_match.group(1).strip()
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        parsed = _close_one_brace(candidate, exc)
        if parsed is None:
            return None, f"invalid JSON: {exc.msg}"
    if not isinstance(parsed, dict):
        return None, f"expected JSON object, got {type(parsed).__name__}"
    return parsed, None


def parse_json_text(text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse answer text (reasoning already removed) as one JSON object.

    Also accepts a complete object followed by a ``<think>`` that is never closed
    (the model kept thinking and hit the token limit). A closed block followed by
    more text may hold a revised answer, so that is a parse failure.
    """
    text = text.strip()
    if not text:
        return None, "empty completion after stripping reasoning"
    parsed, err = _loads_object(text)
    if parsed is not None:
        return parsed, None
    opens = list(_THINK_OPEN_RE.finditer(text))
    if opens and _THINK_CLOSE_RE.search(text, opens[-1].end()) is None:
        head = _strip_trailing_think(text[: opens[-1].start()])
        if head:
            alt, _ = _loads_object(head)
            if alt is not None:
                return alt, None
    return None, err


def parse_json_reply(completion: str) -> tuple[dict[str, Any] | None, str | None]:
    """Strip reasoning with the fallback rule and parse a JSON object reply.

    Returns ``(parsed_dict, error_reason)``.
    """
    return parse_json_text(strip_reasoning(completion))
