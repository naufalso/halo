"""Task and benchmark registry backed by configs/tasks.yaml."""

from __future__ import annotations

import os
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from cybercti.schema import Item, Split, validate_reply

ScorerName = Literal[
    "technique",
    "set_f1",
    "cwe_soft_f1",
    "mitigation_soft_f1",
    "cvss_v31",
    "cvss_v40",
    "attribution",
    "capec",
    "cited_profile",
    "sigma_exec",
    "mcq",
    "ner_f1",
    "math_exact",
    "tool_call_exact",
    "ifeval",
    "refusal",
]

ReplyFormatName = Literal[
    "technique",
    "tactics",
    "cwe",
    "vector",
    "mitigations",
    "groups",
    "capec",
    "claims",
    "rule",
    "choice",
    "entities",
    "math_answer",
    "tool_calls",
    "ifeval",
    "refusal",
]


class TaskSpec(BaseModel):
    """Metadata and validation constraints for one CyberCTI task or benchmark."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    scorer: ScorerName
    reply_format: ReplyFormatName
    reply_key: str = Field(min_length=1)
    allowed_splits: tuple[Split, ...] = Field(min_length=1)
    has_minerva_score: bool
    is_benchmark: bool = False
    # "parent": score ATT&CK technique IDs at the main-technique level (source benchmark rule).
    technique_level: Literal["exact", "parent"] = "exact"

    @property
    def is_test_only(self) -> bool:
        """Return True if this task or benchmark is restricted to test splits."""
        return self.allowed_splits == ("test",)


class TaskRegistry:
    """In-memory lookup and split/reply validator for registered tasks."""

    def __init__(self, specs: Iterable[TaskSpec]) -> None:
        self._specs: dict[str, TaskSpec] = {}
        for spec in specs:
            if spec.id in self._specs:
                raise ValueError(f"Duplicate task/benchmark ID in registry: {spec.id!r}")
            self._specs[spec.id] = spec

    def __contains__(self, task_id: str) -> bool:
        return task_id in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def get(self, task_id: str) -> TaskSpec:
        """Return the TaskSpec for ``task_id`` or raise KeyError."""
        if task_id not in self._specs:
            raise KeyError(f"Unknown task or benchmark ID: {task_id!r}")
        return self._specs[task_id]

    def all_ids(self) -> list[str]:
        """Return all registered task and benchmark IDs in config order."""
        return list(self._specs.keys())

    def task_ids(self) -> list[str]:
        """Return core task IDs (excluding external test-only benchmarks)."""
        return [spec.id for spec in self._specs.values() if not spec.is_benchmark]

    def benchmark_ids(self) -> list[str]:
        """Return external benchmark IDs."""
        return [spec.id for spec in self._specs.values() if spec.is_benchmark]

    def test_only_ids(self) -> list[str]:
        """Return IDs restricted solely to the test split."""
        return [spec.id for spec in self._specs.values() if spec.is_test_only]

    def validate_item(self, item: Item) -> TaskSpec:
        """Validate an Item's task registration, split permission, and answer format."""
        if item.task not in self._specs:
            raise ValueError(f"Unregistered task {item.task!r} on item {item.id!r}")
        spec = self._specs[item.task]
        if item.split not in spec.allowed_splits:
            raise ValueError(
                f"Split {item.split!r} is not allowed for {item.task!r}; "
                f"allowed splits: {spec.allowed_splits}"
            )
        if item.split in ("train", "dev") and item.meta.train_ok is False:
            raise ValueError(
                f"Item {item.id!r} has meta.train_ok=False and cannot be in split {item.split!r}"
            )
        validate_reply(spec.reply_format, item.parsed_answer())
        if spec.scorer == "sigma_exec":
            # The Sigma rule needs both event sets: without normal events the false
            # alarm rate is undefined and a match-everything rule scores 1.0 (D-b).
            for key in ("attack_events", "normal_events"):
                events = item.meta.extra.get(key)
                if not isinstance(events, list) or not events:
                    raise ValueError(f"Item {item.id!r} needs a non-empty meta.extra.{key}")
        return spec


TASKS_CONFIG_ENV = "CYBERCTI_TASKS_CONFIG"


def default_tasks_config_path() -> Path:
    """Resolve the default task registry path.

    ``$CYBERCTI_TASKS_CONFIG`` wins when set. Otherwise the registry is the
    checkout's ``configs/tasks.yaml``, which is not packaged into a wheel.
    """
    override = os.environ.get(TASKS_CONFIG_ENV)
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[3] / "configs" / "tasks.yaml"


def load_task_registry(config_path: str | Path | None = None) -> TaskRegistry:
    """Load a TaskRegistry from YAML (defaults to ``default_tasks_config_path()``)."""
    path = Path(config_path) if config_path is not None else default_tasks_config_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Task registry not found at {path}. cybercti reads configs/tasks.yaml from "
            f"the repository checkout (run with PYTHONPATH=src or an editable install), "
            f"or set {TASKS_CONFIG_ENV} to the file's path."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"Expected mapping in task config {path}")

    specs: list[TaskSpec] = []
    for section, is_benchmark in (("tasks", False), ("benchmarks", True)):
        entries = raw.get(section, []) or []
        if not isinstance(entries, list):
            raise TypeError(f"Expected list for {section!r} in {path}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise TypeError(f"Expected mapping entry in {section!r} of {path}")
            specs.append(TaskSpec.model_validate({**entry, "is_benchmark": is_benchmark}))

    return TaskRegistry(specs)


@lru_cache(maxsize=1)
def get_default_registry() -> TaskRegistry:
    """Return a cached TaskRegistry loaded from ``configs/tasks.yaml``."""
    return load_task_registry()


def get_task(task_id: str) -> TaskSpec:
    """Look up a task or benchmark specification from the default registry."""
    return get_default_registry().get(task_id)


def validate_item(item: Item) -> TaskSpec:
    """Validate an Item against the default task registry."""
    return get_default_registry().validate_item(item)
