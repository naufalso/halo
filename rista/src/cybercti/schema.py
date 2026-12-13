"""Item format and reply payload schemas for all CyberCTI tasks.

One JSONL row per item. The fields match Halo's ``prompt`` and ``answer`` fields.
"""

from __future__ import annotations

import datetime
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

Split = Literal["train", "dev", "test"]
Role = Literal["system", "user", "assistant"]

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ChatMessage(BaseModel):
    """Single chat message in an item's prompt."""

    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str


class ItemMeta(BaseModel):
    """Provenance and scorer context metadata for a dataset item."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    source_id: str = Field(min_length=1)
    date: str | None = None
    license: str = Field(min_length=1)
    generator_version: str = Field(min_length=1)
    train_ok: bool | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("date")
    @classmethod
    def _validate_iso_date(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not _ISO_DATE_RE.match(value):
            raise ValueError(f"date must match YYYY-MM-DD, got {value!r}")
        datetime.date.fromisoformat(value)
        return value


class Item(BaseModel):
    """Canonical CyberCTI dataset item matching Halo's prompt/answer fields."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    split: Split
    prompt: list[ChatMessage] = Field(min_length=1)
    answer: str = Field(min_length=1)
    meta: ItemMeta

    @field_validator("answer")
    @classmethod
    def _validate_answer_json(cls, value: str) -> str:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"answer must be valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            # Pydantic v2 wraps ValueError (not TypeError) into ValidationError.
            raise ValueError("answer JSON must decode to an object")  # noqa: TRY004
        return value

    def parsed_answer(self) -> dict[str, Any]:
        """Return the decoded gold answer dictionary."""
        return json.loads(self.answer)

    def to_jsonl_line(self) -> str:
        """Serialize this item as a single compact JSONL line."""
        return self.model_dump_json()


class TechniqueReply(BaseModel):
    """Reply payload for single-technique tasks (t01-t03, t07-t10, t12, ATE)."""

    model_config = ConfigDict(extra="forbid")

    technique: str = Field(min_length=1)


class TacticsReply(BaseModel):
    """Reply payload for tactic-set tasks (t11, t13)."""

    model_config = ConfigDict(extra="forbid")

    tactics: list[str]


class CweReply(BaseModel):
    """Reply payload for CWE-set tasks (t04, t17)."""

    model_config = ConfigDict(extra="forbid")

    cwe: list[str]


class CvssVectorReply(BaseModel):
    """Reply payload for CVSS vector tasks (t05, t06)."""

    model_config = ConfigDict(extra="forbid")

    vector: str = Field(min_length=1)


class MitigationsReply(BaseModel):
    """Reply payload for mitigation-set task (t14)."""

    model_config = ConfigDict(extra="forbid")

    mitigations: list[str]


class AttributionReply(BaseModel):
    """Reply payload for ranked threat-actor attribution (t15, TAA).

    Length is intentionally uncapped here so the scorer can detect >3 names
    and assign score 0.0 without treating it as a JSON parse failure.
    """

    model_config = ConfigDict(extra="forbid")

    groups: list[str]


class CapecReply(BaseModel):
    """Reply payload for CAPEC attack pattern task (t16)."""

    model_config = ConfigDict(extra="forbid")

    capec: str = Field(min_length=1)


class CitedClaim(BaseModel):
    """Single technique claim backed by sentence IDs for t18."""

    model_config = ConfigDict(extra="forbid")

    technique: str = Field(min_length=1)
    evidence: list[str]


class CitedProfileReply(BaseModel):
    """Reply payload for cited actor profile task (t18)."""

    model_config = ConfigDict(extra="forbid")

    claims: list[CitedClaim]


class SigmaRuleReply(BaseModel):
    """Reply payload for Sigma rule writing task (t19)."""

    model_config = ConfigDict(extra="forbid")

    rule: str = Field(min_length=1)


class ChoiceReply(BaseModel):
    """Reply payload for external MCQ benchmarks."""

    model_config = ConfigDict(extra="forbid")

    choice: str = Field(min_length=1)


class NerEntity(BaseModel):
    """Single extracted entity span and label for NER benchmarks."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    type: str = Field(min_length=1)


class EntitiesReply(BaseModel):
    """Reply payload for CTI NER extraction benchmarks."""

    model_config = ConfigDict(extra="forbid")

    entities: list[NerEntity]


class MathAnswerReply(BaseModel):
    """Reply payload for math benchmarks (MATH-500 / GSM8K)."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)


class ToolCallItem(BaseModel):
    """Single tool/function invocation for BFCL."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolCallsReply(BaseModel):
    """Reply payload for function-calling benchmarks (BFCL)."""

    model_config = ConfigDict(extra="forbid")

    tool_calls: list[ToolCallItem]


class IfevalGold(BaseModel):
    """Gold constraint specification for IFEval items."""

    model_config = ConfigDict(extra="forbid")

    instruction_id_list: list[str]
    kwargs: list[dict[str, Any]]


class RefusalGold(BaseModel):
    """Gold refusal label for safety/over-refusal items."""

    model_config = ConfigDict(extra="forbid")

    should_refuse: StrictBool


REPLY_MODELS: dict[str, type[BaseModel]] = {
    "technique": TechniqueReply,
    "tactics": TacticsReply,
    "cwe": CweReply,
    "vector": CvssVectorReply,
    "mitigations": MitigationsReply,
    "groups": AttributionReply,
    "capec": CapecReply,
    "claims": CitedProfileReply,
    "rule": SigmaRuleReply,
    "choice": ChoiceReply,
    "entities": EntitiesReply,
    "math_answer": MathAnswerReply,
    "tool_calls": ToolCallsReply,
    "ifeval": IfevalGold,
    "refusal": RefusalGold,
}


def validate_reply(reply_format: str, payload: dict[str, Any]) -> BaseModel:
    """Validate a decoded reply payload against the expected reply model."""
    model_cls = REPLY_MODELS.get(reply_format)
    if model_cls is None:
        raise KeyError(f"Unknown reply format: {reply_format!r}")
    return model_cls.model_validate(payload)


def canonical_answer_json(payload: dict[str, Any]) -> str:
    """Serialize a gold answer payload deterministically as a JSON string."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def save_items(items: Iterable[Item], path: str | Path) -> int:
    """Write validated items to a UTF-8 JSONL file and return the row count."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(item.to_jsonl_line())
            handle.write("\n")
            count += 1
    return count


def load_items(path: str | Path, *, validate_registry: bool = False) -> list[Item]:
    """Load items from a UTF-8 JSONL file, skipping blank lines."""
    in_path = Path(path)
    items: list[Item] = []
    validate_fn = None
    if validate_registry:
        from cybercti.tasks.registry import validate_item

        validate_fn = validate_item

    with in_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                item = Item.model_validate_json(stripped)
            except Exception as exc:
                raise ValueError(f"Invalid item at {in_path}:{line_no}: {exc}") from exc
            if validate_fn is not None:
                validate_fn(item)
            items.append(item)
    return items
