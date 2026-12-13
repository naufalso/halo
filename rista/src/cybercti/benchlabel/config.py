"""The judges config (configs/benchmark_scaleup_judges.yaml) and the judge model rules.

Never a judge: a Meta ``-contributor`` model (Contributor mode lets Meta train on the content),
a Gemma model, a CyberCTI checkpoint, or an OpenAI model on any host but api.openai.com
(never through OpenRouter). The check runs at config load and again before every call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "benchmark_scaleup_judges.yaml"
BANNED_SUBSTRINGS = ("contributor", "gemma", "cybercti", "risys-lab", "naufalso", "rista", "redsage")
OPENAI_MODEL_PREFIXES = ("gpt-", "o1", "o3", "o4", "o5", "chatgpt", "openai/")
BANNED_HOSTS = ("openrouter.ai",)


class BannedModel(ValueError):
    """A model or provider that may never be a judge."""


def check_model_allowed(model: str, base_url: str, extra_banned: tuple[str, ...] = ()) -> None:
    m = (model or "").lower()
    for s in (*BANNED_SUBSTRINGS, *extra_banned):
        if s and s.lower() in m:
            raise BannedModel(f"model {model!r} is never a judge (matches {s!r})")
    host = (urlparse(base_url).hostname or "").lower()
    if any(host == h or host.endswith("." + h) for h in BANNED_HOSTS):
        raise BannedModel(f"host {host} is not a judge provider in this phase")
    if m.startswith(OPENAI_MODEL_PREFIXES) and host != "api.openai.com":
        raise BannedModel(f"OpenAI model {model!r} only through api.openai.com, not {host}")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    p = Path(path or DEFAULT_CONFIG)
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["_path"] = str(p)
    extra = tuple(cfg.get("banned_model_substrings") or ())
    for name, v in {**(cfg.get("voters") or {}), **(cfg.get("alternates") or {})}.items():
        prov = cfg["providers"][v["provider"]]
        check_model_allowed(v["model"], prov["base_url"], extra)
        if v["model"] not in (cfg.get("models") or {}):
            raise ValueError(f"voter {name}: model {v['model']} has no price entry under models")
        if cfg["models"][v["model"]]["provider"] != v["provider"]:
            raise ValueError(f"voter {name}: model {v['model']} is priced for another provider")
    for name, v in (cfg.get("alternates") or {}).items():
        if v.get("slot") not in (cfg.get("voters") or {}):
            raise ValueError(f"alternate {name} needs a slot among the voters")
    for slot, names in (cfg.get("substitutes") or {}).items():
        for n in names:
            alt = (cfg.get("alternates") or {}).get(n)
            if alt is None or alt.get("slot") != slot:
                raise ValueError(f"substitute {n} for {slot} must be an alternate with slot {slot}")
    for name, prov in cfg["providers"].items():
        caps = prov.get("track_caps") or {}
        if sum(float(x) for x in caps.values()) > float(prov["cap_usd"]) + 1e-9:
            raise ValueError(f"provider {name}: track sub-caps add up to more than the cap")
    return cfg


def voter_spec(cfg: dict, voter: str) -> dict[str, Any]:
    """The voter entry (V1, V2, V3, or an alternate name), with its provider and price merged in."""
    v = (cfg.get("voters") or {}).get(voter) or (cfg.get("alternates") or {}).get(voter)
    if v is None:
        raise KeyError(f"unknown voter {voter!r}")
    spec = dict(v)
    spec["name"] = voter
    # The vote slot (V1, V2 or V3) the voter fills: its own name, or the slot of an alternate.
    spec["slot"] = v.get("slot") or voter
    spec["provider_cfg"] = cfg["providers"][v["provider"]]
    spec["price"] = cfg["models"][v["model"]]
    return spec


def active_voters(cfg: dict) -> list[str]:
    return list(cfg.get("active_voters") or sorted(cfg.get("voters") or {}))
