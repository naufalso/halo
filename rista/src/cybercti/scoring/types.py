"""Result types for CyberCTI scorers."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ScoreResult(BaseModel):
    """Output returned by ``cybercti.scoring.score`` for one completion."""

    model_config = ConfigDict(extra="forbid")

    score: float = Field(ge=0.0, le=1.0)
    minerva_score: float | None = Field(default=None, ge=0.0, le=1.0)
    correct: bool
    parse_failed: bool
    parsed: dict[str, Any] | None = None
    details: dict[str, Any] = Field(default_factory=dict)
