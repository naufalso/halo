"""Parsers for the saved price pages (USD per million tokens).

The pages are fetched with curl into ``kit/prices_<date>/`` (``fetch_log.jsonl`` has the URL,
HTTP status and fetch time of each file). Direct provider pages are the price source;
OpenRouter's keyless model list is a reference only.
"""

from __future__ import annotations

import html as htmllib
import json
import re
from pathlib import Path

_TAG = re.compile(r"<[^>]*>")
_MONEY = re.compile(r"^\$([0-9]+(?:\.[0-9]+)?)$")


def html_lines(text: str) -> list[str]:
    """Visible text lines of an HTML page (tags become line breaks; scripts kept out)."""
    text = re.sub(r"<script\b.*?</script>", "\n", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style\b.*?</style>", "\n", text, flags=re.DOTALL | re.IGNORECASE)
    lines = (htmllib.unescape(x).strip() for x in _TAG.sub("\n", text).split("\n"))
    return [x for x in lines if x]


def _money(s: str) -> float | None:
    m = _MONEY.match(s.strip())
    return float(m.group(1)) if m else None


def parse_openrouter(data: dict) -> dict[str, dict]:
    """OpenRouter /api/v1/models: per-token prices as strings -> per million tokens."""
    out = {}
    for m in data.get("data", []):
        p = m.get("pricing") or {}
        try:
            row = {"input": round(float(p["prompt"]) * 1e6, 6), "output": round(float(p["completion"]) * 1e6, 6)}
        except (KeyError, TypeError, ValueError):
            continue
        if p.get("input_cache_read") not in (None, ""):
            row["cached_input"] = round(float(p["input_cache_read"]) * 1e6, 6)
        out[m["id"]] = row
    return out


def parse_openai(lines: list[str]) -> dict[str, dict]:
    """The Standard table of platform.openai.com/docs/pricing: the first table whose header is
    Model, Input, Output, Cached input (Batch, Flex, Fast and Ultrafast tables follow it)."""
    out: dict[str, dict] = {}
    for i in range(len(lines) - 4):
        if lines[i : i + 4] == ["Model", "Input", "Output", "Cached input"]:
            j = i + 4
            while j < len(lines) and not lines[j].startswith("gpt-"):
                j += 1
            while j + 3 < len(lines) and lines[j].startswith("gpt-"):
                vals = [_money(x) for x in lines[j + 1 : j + 6]]
                nums = []
                for v in vals:
                    if v is None:
                        break
                    nums.append(v)
                if len(nums) >= 3:
                    out[lines[j]] = {"input": nums[0], "output": nums[1], "cached_input": nums[2], "table": "Standard"}
                j += 1 + len(nums)
            break
    return out


def parse_openai_model_page(lines: list[str]) -> dict[str, float]:
    """A model page of developers.openai.com: the Text tokens table (Input, Cached input, Cache
    writes, Output per 1M tokens, Standard)."""
    names = {"Input": "input", "Cached input": "cached_input", "Cache writes": "cache_write_input", "Output": "output"}
    for i in range(len(lines) - 1):
        if lines[i] == "Text tokens" and lines[i + 1] == "Per 1M tokens":
            row: dict[str, float] = {}
            j = i + 2
            while j + 1 < len(lines) and lines[j] in names:
                v = _money(lines[j + 1])
                if v is None:
                    break
                row[names[lines[j]]] = v
                j += 2
            return row
    return {}


def parse_meta(lines: list[str]) -> dict[str, dict]:
    """developer.meta.ai/docs/pricing-rate-limits: per family, rows Cached input, Input, Output
    with a Contributor and a Standard column (Muse Wonder: Contributor 'Not available').
    Standard prices are returned for every Standard-mode model ID listed in the family."""
    out: dict[str, dict] = {}
    for i, ln in enumerate(lines):
        if ln != "Standard mode (per 1M tokens)" or i < 1 or lines[i - 1] != "Contributor mode (per 1M tokens)":
            continue
        # model IDs listed above the table, back to the previous family heading
        ids = []
        k = i - 2
        while k >= 0 and k > i - 30:
            if re.fullmatch(r"muse-[a-z]+-[0-9.]+", lines[k]):
                ids.append(lines[k])
            if lines[k].startswith("Muse ") and not lines[k].startswith("Muse Ember 1") and lines[k] in (
                    "Muse Wonder", "Muse Spark", "Muse Ember"):
                break
            k -= 1
        row: dict[str, float] = {}
        j = i + 1
        names = {"Cached input": "cached_input", "Input": "input", "Output": "output"}
        while j + 2 < len(lines) and lines[j] in names:
            std = _money(lines[j + 2])
            if std is not None:
                row[names[lines[j]]] = std
            j += 3
        for mid in ids:
            if "contributor" not in mid and row:
                out[mid] = dict(row, table="Standard mode")
    return out


def _bt_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", name.lower()).strip("-")


def parse_baseten(lines: list[str]) -> dict[str, dict]:
    """baseten.co/pricing Model APIs: 'Model', name, 'Input', $, 'Cache input', $, 'Output', $.
    Keys are slugs of the display name (for example deepseek-v4-pro-0813)."""
    out: dict[str, dict] = {}
    for i in range(len(lines) - 7):
        if lines[i] == "Model" and lines[i + 2] == "Input" and lines[i + 4] == "Cache input" and lines[i + 6] == "Output":
            vals = [_money(lines[i + 3]), _money(lines[i + 5]), _money(lines[i + 7])]
            if None not in vals:
                out.setdefault(_bt_slug(lines[i + 1]), {"input": vals[0], "cached_input": vals[1], "output": vals[2],
                                                         "name": lines[i + 1]})
    return out


BASETEN_IDS = {
    "deepseek-ai/DeepSeek-V4-Pro-0813": "deepseek-v4-pro-0813",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": "deepseek-v4.1-flash-1017",
}


def parse_price_dir(d: Path) -> dict:
    """All prices from a prices_<date>/ folder: direct (by our model ID) and the OpenRouter reference."""
    fetch = {}
    log = d / "fetch_log.jsonl"
    if log.exists():
        for ln in log.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                fetch[r["file"]] = {"url": r["url"], "fetched_utc": r["fetched_utc"], "http": r.get("http")}
    direct: dict[str, dict] = {}
    p = d / "openai_pricing_platform.html"
    if p.exists():
        for k, v in parse_openai(html_lines(p.read_text(encoding="utf-8", errors="replace"))).items():
            direct[k] = {**v, "file": p.name, **fetch.get(p.name, {})}
    for p in sorted(d.glob("openai_model_*.html")):
        row = parse_openai_model_page(html_lines(p.read_text(encoding="utf-8", errors="replace")))
        if row:
            direct[p.stem.removeprefix("openai_model_")] = {**row, "table": "model page", "file": p.name,
                                                            **fetch.get(p.name, {})}
    p = d / "meta_pricing_rate_limits.html"
    if p.exists():
        for k, v in parse_meta(html_lines(p.read_text(encoding="utf-8", errors="replace"))).items():
            direct[k] = {**v, "file": p.name, **fetch.get(p.name, {})}
    p = d / "baseten_pricing.html"
    if p.exists():
        bt = parse_baseten(html_lines(p.read_text(encoding="utf-8", errors="replace")))
        for mid, slug in BASETEN_IDS.items():
            if slug in bt:
                direct[mid] = {**bt[slug], "file": p.name, **fetch.get(p.name, {})}
    ref = {}
    p = d / "openrouter_models.json"
    if p.exists():
        ref = parse_openrouter(json.loads(p.read_text(encoding="utf-8")))
    return {"direct": direct, "openrouter_reference": {k: v for k, v in ref.items() if any(
        s in k for s in ("gpt-6.2-sol", "muse-spark-1.3", "muse-wonder", "deepseek-v4-pro", "deepseek-v4.1-flash-1017"))}}
