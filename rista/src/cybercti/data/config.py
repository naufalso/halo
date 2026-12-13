"""Stage 3 data settings and the context every task generator receives."""

from __future__ import annotations

import datetime
import hashlib
import os
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cybercti.schema import Split

DATA_CONFIG_ENV = "CYBERCTI_DATA_CONFIG"
RAW_DIR_ENV = "CYBERCTI_RAW_DIR"
REPO_ROOT = Path(__file__).resolve().parents[3]


class DataConfig(BaseModel):
    """Contents of ``configs/data.yaml``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cutoff_date: str
    seed: int = 42
    dev_fraction: float = Field(default=0.05, ge=0.0, lt=1.0)
    undated_test_fraction: float = Field(default=0.10, ge=0.0, lt=1.0)
    raw_dir: str = "data/raw"
    out_dir: str = "data/processed/tasks"

    @field_validator("cutoff_date")
    @classmethod
    def _iso(cls, value: str) -> str:
        datetime.date.fromisoformat(value)
        if len(value) != 10:
            raise ValueError(f"cutoff_date must be YYYY-MM-DD, got {value!r}")
        return value


def default_data_config_path() -> Path:
    override = os.environ.get(DATA_CONFIG_ENV)
    return Path(override) if override else REPO_ROOT / "configs" / "data.yaml"


def load_data_config(path: str | Path | None = None) -> DataConfig:
    """Load the data config; ``$CYBERCTI_RAW_DIR`` overrides ``raw_dir``."""
    cfg_path = Path(path) if path is not None else default_data_config_path()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    cfg = DataConfig.model_validate(raw)
    raw_override = os.environ.get(RAW_DIR_ENV)
    if raw_override:
        cfg = cfg.model_copy(update={"raw_dir": raw_override})
    return cfg


def stable_unit(key: str, seed: int) -> float:
    """Map ``key`` to a number in [0, 1) that depends only on ``(seed, key)``."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


@dataclass(frozen=True)
class GenContext:
    """Everything a generator may depend on. Generators must not read other state.

    ``split_for`` is the only way generators assign splits, so every task follows
    the same rule:

    * dated record: ``date >= cutoff_date`` is test; otherwise dev for a stable
      ``dev_fraction`` of keys, else train.
    * undated record (``date is None``): test for a stable ``undated_test_fraction``
      of keys, dev for the next ``dev_fraction``, else train.

    ``key`` must identify the source record (for example a CVE ID or CAPEC ID), not
    the item, so that every item built from one record lands in the same split.
    ``split_seed`` is fixed by the config and does not change with ``seed``: a new
    sampling seed makes new items without moving records between splits.
    """

    cutoff_date: str
    seed: int
    split_seed: int
    dev_fraction: float
    undated_test_fraction: float
    raw_dir: Path
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls,
        cfg: DataConfig | None = None,
        *,
        cutoff_date: str | None = None,
        seed: int | None = None,
        raw_dir: str | Path | None = None,
    ) -> GenContext:
        cfg = cfg or load_data_config()
        raw = Path(raw_dir) if raw_dir is not None else Path(cfg.raw_dir)
        if not raw.is_absolute():
            raw = REPO_ROOT / raw
        ctx = cls(
            cutoff_date=cutoff_date or cfg.cutoff_date,
            seed=cfg.seed if seed is None else seed,
            split_seed=cfg.seed,
            dev_fraction=cfg.dev_fraction,
            undated_test_fraction=cfg.undated_test_fraction,
            raw_dir=raw,
        )
        DataConfig.model_validate({**cfg.model_dump(), "cutoff_date": ctx.cutoff_date})
        return ctx

    def with_seed(self, seed: int) -> GenContext:
        return replace(self, seed=seed)

    # Paths -----------------------------------------------------------------
    @property
    def catalog_dir(self) -> Path:
        return self.raw_dir / "catalogs"

    def source_dir(self, name: str) -> Path:
        """Return ``raw_dir/sources/<name>`` (as fetched by stage3_fetch_sources)."""
        return self.raw_dir / "sources" / name

    @cached_property
    def catalogs(self):  # -> CatalogBundle (lazy import keeps this module light)
        from cybercti.catalogs import CatalogBundle

        return CatalogBundle.load_default(self.catalog_dir)

    # Splits ----------------------------------------------------------------
    def is_post_cutoff(self, date: str | None) -> bool:
        return date is not None and date[:10] >= self.cutoff_date

    def split_for(self, key: str, date: str | None) -> Split:
        unit = stable_unit(key, self.split_seed)
        if date is not None:
            if date[:10] >= self.cutoff_date:
                return "test"
            return "dev" if unit < self.dev_fraction else "train"
        if unit < self.undated_test_fraction:
            return "test"
        if unit < self.undated_test_fraction + self.dev_fraction:
            return "dev"
        return "train"

    def meta_extra(self, **kwargs: Any) -> dict[str, Any]:
        """Standard ``meta.extra`` fields plus task-specific ones."""
        return {"cutoff_date": self.cutoff_date, "seed": self.seed, **kwargs}
