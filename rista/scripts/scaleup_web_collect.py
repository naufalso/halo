"""Scale-up v2, Track 3: web CTI collection with Firecrawl, Tavily and Linkup.

``--mode full`` is the capped, resumable collection (see ``run_full`` below for the five
stages: discover, url filter, extract, page checks, seeds). ``--mode full --dry-run`` builds
the query list and prints the planned calls and cost without any network call.

``--mode pilot`` runs a small, capped probe of all three providers and decides whether
the full collection may start:

* Module A (Firecrawl, Tier-1): ``/v2/map`` on CISA ICS advisories, then ``/v2/scrape`` of
  a few pre-cutoff advisories.
* Module B (Tavily, Tier-2): ``/search`` restricted to whitelisted CTI vendor domains with
  ``end_date`` before the cutoff, then ``/extract`` of the result URLs.
* Module C (Linkup, Tier-2): ``/v1/search`` with ``outputType=structured`` and a CTI JSON
  schema, ``toDate`` before the cutoff.

Spend control: every call debits ``credits_ledger.jsonl`` before it is sent and stops hard
at the cap; the real cost is then recorded. Provider balances are read before and after,
and the gate fails if a balance cannot be read or the provider delta disagrees with the
ledger. Raw text is saved local only under the output directory (Tier-2 raw text is never
published). Every document is checked against the benchmark and CTI test 13-gram index.

API keys come from the environment (``FIRECRAWL_API_KEY``, ``TAVILY_API_KEY``,
``LINKUP_API_KEY``) and are never printed or logged. Run only through Slurm.
"""

from __future__ import annotations

import argparse
import datetime
import email.utils
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scaleup_fetch_open_cti import POST_TACTIC_RE, clean_ws, norm_key, stable_int

CUTOFF = "2025-07-01"
TO_DATE = "2025-06-30"
USER_AGENT = "research-client/1.0"

FC_MAP = "https://api.firecrawl.dev/v2/map"
FC_SCRAPE = "https://api.firecrawl.dev/v2/scrape"
FC_BALANCE = ("https://api.firecrawl.dev/v2/team/credit-usage", "https://api.firecrawl.dev/v1/team/credit-usage")
TV_SEARCH = "https://api.tavily.com/search"
TV_EXTRACT = "https://api.tavily.com/extract"
TV_USAGE = "https://api.tavily.com/usage"
LU_SEARCH = "https://api.linkup.so/v1/search"
LU_BALANCE = "https://api.linkup.so/v1/credits/balance"

CTI_DOMAINS = [
    "cloud.google.com", "unit42.paloaltonetworks.com", "microsoft.com", "blog.talosintelligence.com",
    "crowdstrike.com", "redcanary.com", "thedfirreport.com", "securelist.com", "welivesecurity.com",
    "sentinelone.com", "research.checkpoint.com", "proofpoint.com", "recordedfuture.com", "dragos.com",
    "rapid7.com", "news.sophos.com", "huntress.com",
]

PILOT_QUERIES = [
    "APT29 intrusion analysis persistence techniques",
    "Cobalt Strike beacon detection network indicators",
    "ransomware incident lateral movement RDP DFIR",
]

LINKUP_SCHEMAS: dict[str, dict[str, Any]] = {
    "threat_group_dossier": {
        "type": "object",
        "properties": {
            "group_name": {"type": "string"},
            "aliases": {"type": "array", "items": {"type": "string"}},
            "suspected_origin": {"type": "string"},
            "target_sectors": {"type": "array", "items": {"type": "string"}},
            "attack_techniques": {"type": "array", "items": {"type": "object", "properties": {
                "technique_id": {"type": "string"}, "name": {"type": "string"},
                "observed_use": {"type": "string"}}}},
            "malware_and_tools": {"type": "array", "items": {"type": "string"}},
            "detection_guidance": {"type": "array", "items": {"type": "string"}},
            "entities_mentioned": {"type": "array", "items": {"type": "object", "properties": {
                "text": {"type": "string"}, "type": {"type": "string"}}}},
        },
        "required": ["group_name", "aliases", "attack_techniques", "malware_and_tools"],
    },
    "cve_analysis_dossier": {
        "type": "object",
        "properties": {
            "cve_id": {"type": "string"},
            "product": {"type": "string"},
            "weakness_cwe": {"type": "string"},
            "impact_summary": {"type": "string"},
            "observed_exploitation": {"type": "string"},
            "attack_techniques": {"type": "array", "items": {"type": "string"}},
            "mitigations": {"type": "array", "items": {"type": "string"}},
            "detection_guidance": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["cve_id", "product", "impact_summary", "mitigations"],
    },
}
LINKUP_PILOT = [
    ("threat_group_dossier", ("Profile of the threat group APT29 (also known as Cozy Bear): aliases, targets, "
                              "ATT&CK techniques, malware and tools, and detection guidance, from public reports.")),
    ("cve_analysis_dossier", ("Analysis of CVE-2021-44228 (Log4Shell): affected product, weakness, impact, "
                              "observed exploitation, ATT&CK techniques, mitigations and detection guidance.")),
]

DATE_RE = re.compile(
    r"\b(20\d{2})-(0[1-9]|1[0-2])-([0-2]\d|3[01])\b|"
    r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+(20\d{2})\b"
)
_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
     "November", "December"], 1)}


class BudgetExceeded(RuntimeError):
    pass


class HttpError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def now_utc() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def first_date(text: str) -> str | None:
    """First date found in the text, as YYYY-MM-DD (used to check pre-cutoff pages)."""
    m = DATE_RE.search(text)
    if not m:
        return None
    if m.group(1):
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return f"{m.group(5)}-{_MONTHS[m.group(4)]:02d}-01"


def validate_schema(obj: Any, schema: dict[str, Any]) -> list[str]:
    """Minimal check: object with the required keys and the declared top-level types."""
    if not isinstance(obj, dict):
        return ["not_an_object"]
    errs = [f"missing:{k}" for k in schema.get("required", []) if k not in obj]
    for k, spec in schema.get("properties", {}).items():
        if k in obj and obj[k] is not None:
            want = spec.get("type")
            if want == "array" and not isinstance(obj[k], list):
                errs.append(f"type:{k}")
            if want == "string" and not isinstance(obj[k], str):
                errs.append(f"type:{k}")
    return errs


class Ledger:
    """Persistent spend ledger: reserve before a call, record the actual cost after it."""

    def __init__(self, path: Path, caps: dict[str, float]) -> None:
        self.path = path
        self.caps = caps
        self.used: dict[str, float] = {k: 0.0 for k in caps}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    if e.get("provider") in self.used:
                        self.used[e["provider"]] += float(e.get("cost", 0))

    def reserve(self, provider: str, est: float) -> None:
        if self.used[provider] + est > self.caps[provider] + 1e-9:
            raise BudgetExceeded(f"{provider}: used {self.used[provider]} + {est} > cap {self.caps[provider]}")

    def record(self, provider: str, endpoint: str, cost: float, status: int, note: str = "") -> None:
        e = {"ts": now_utc(), "provider": provider, "endpoint": endpoint, "cost": cost, "http_status": status,
             "note": note[:200]}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(e) + "\n")
        self.used[provider] += cost


def http(method: str, url: str, key: str, payload: dict[str, Any] | None = None, timeout: int = 120,
         retries: int = 2) -> tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=body, method=method, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json",
            "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), (json.loads(raw) if raw.strip() else {})
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise HttpError(int(exc.code), msg) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt < retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise HttpError(0, type(exc).__name__) from exc
    raise HttpError(0, "retries_exhausted")


def _num_fields(obj: Any, prefix: str = "") -> dict[str, float]:
    """Flatten numeric fields of a balance response (no strings, so nothing sensitive)."""
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(_num_fields(v, f"{prefix}{k}."))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix.rstrip(".")] = float(obj)
    return out


def read_balances(keys: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for url in FC_BALANCE:
        try:
            st, r = http("GET", url, keys["firecrawl"], timeout=30, retries=1)
            out["firecrawl"] = {"endpoint": url.split(".dev")[1], "status": st, "fields": _num_fields(r)}
            break
        except HttpError as exc:
            out["firecrawl"] = {"endpoint": url.split(".dev")[1], "status": exc.status, "fields": {}}
    for prov, url in (("tavily", TV_USAGE), ("linkup", LU_BALANCE)):
        try:
            st, r = http("GET", url, keys[prov], timeout=30, retries=1)
            out[prov] = {"status": st, "fields": _num_fields(r)}
        except HttpError as exc:
            out[prov] = {"status": exc.status, "fields": {}}
    return out


def pick_remaining(fields: dict[str, float], provider: str) -> float | None:
    """The field that holds the remaining balance (Firecrawl, Linkup) or used credits (Tavily)."""
    if provider == "firecrawl":
        for k in ("data.remainingCredits", "data.remaining_credits"):
            if k in fields:
                return fields[k]
    if provider == "linkup":
        for k in ("balance", "data.balance", "credits"):
            if k in fields:
                return fields[k]
    if provider == "tavily":
        for k in ("key.usage", "account.plan_usage"):
            if k in fields:
                return fields[k]
    return None


def run_pilot(args: argparse.Namespace) -> int:
    from stage4_midtrain_lib import NgramIndex, against_paths, catalog_label_ngrams

    from cybercti.data.config import GenContext, load_data_config

    keys = {p: os.environ.get(v, "") for p, v in
            (("firecrawl", "FIRECRAWL_API_KEY"), ("tavily", "TAVILY_API_KEY"), ("linkup", "LINKUP_API_KEY"))}
    missing = [p for p, k in keys.items() if not k]
    out = args.out_dir
    raw_dir = out / "raw_local_never_publish"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(out / "credits_ledger.jsonl",
                    {"firecrawl": args.firecrawl_cap, "tavily": args.tavily_cap, "linkup": args.linkup_usd_cap})
    rep: dict[str, Any] = {"mode": "pilot", "started_utc": now_utc(), "caps": ledger.caps, "missing_keys": missing,
                           "ledger_used_at_start": dict(ledger.used)}
    if missing:
        rep["gate"] = {"pass": False, "reasons": [f"missing_key:{p}" for p in missing]}
        (out / "pilot_report.json").write_text(json.dumps(rep, indent=1))
        return 2

    print("building 13-gram index", flush=True)
    cfg = load_data_config()
    ctx = GenContext.from_config(cfg, cutoff_date=CUTOFF, seed=42)
    index = NgramIndex(against_paths(args.benchmarks_dir, args.tasks_dir), workers=args.workers,
                       exclude=catalog_label_ngrams(ctx.catalog_dir))

    rep["balance_before"] = read_balances(keys)
    t0 = time.time()
    docs: list[dict[str, Any]] = []
    errors: list[str] = []

    # Module A: Firecrawl map + scrape on CISA ICS advisories (US-gov, Tier-1).
    mod_a: dict[str, Any] = {"calls": []}
    try:
        ledger.reserve("firecrawl", 1)
        st, r = http("POST", FC_MAP, keys["firecrawl"],
                     {"url": "https://www.cisa.gov/news-events/ics-advisories", "search": "icsa-24", "limit": 100})
        cost = float(r.get("creditsUsed", 1) or 1)
        ledger.record("firecrawl", "/v2/map", cost, st, "cisa ics-advisories icsa-24")
        links = r.get("links") or r.get("data", {}).get("links") or []
        urls = [x if isinstance(x, str) else x.get("url", "") for x in links]
        urls = sorted({u for u in urls if re.search(r"/ics-advisories/icsa-2[0-4]-", u)})
        mod_a["calls"].append({"endpoint": "/v2/map", "status": st, "credits": cost, "urls_found": len(urls)})
        for u in urls[: args.pilot_scrapes]:
            ledger.reserve("firecrawl", 1)
            st, r = http("POST", FC_SCRAPE, keys["firecrawl"],
                         {"url": u, "formats": ["markdown"], "onlyMainContent": True, "timeout": 30000})
            data = r.get("data") or {}
            meta = data.get("metadata") or {}
            cost = float(meta.get("creditsUsed", r.get("creditsUsed", 1)) or 1)
            ledger.record("firecrawl", "/v2/scrape", cost, st, u)
            md = str(data.get("markdown") or "")
            mod_a["calls"].append({"endpoint": "/v2/scrape", "status": st, "credits": cost, "chars": len(md)})
            docs.append({"module": "A", "tier": "tier1_us_gov", "url": u, "text": md})
    except (HttpError, BudgetExceeded) as exc:
        errors.append(f"A:{exc}")
    rep["module_a"] = mod_a

    # Module B: Tavily search on whitelisted CTI domains, then extract (Tier-2).
    mod_b: dict[str, Any] = {"calls": []}
    try:
        found: list[str] = []
        for q in PILOT_QUERIES:
            ledger.reserve("tavily", 1)
            st, r = http("POST", TV_SEARCH, keys["tavily"], {
                "query": q, "search_depth": "basic", "max_results": 5, "include_domains": CTI_DOMAINS,
                "end_date": TO_DATE, "include_usage": True})
            cost = float((r.get("usage") or {}).get("credits", 1))
            ledger.record("tavily", "/search", cost, st, q)
            res = r.get("results") or []
            mod_b["calls"].append({"endpoint": "/search", "status": st, "credits": cost, "results": len(res)})
            found += [x.get("url", "") for x in res if x.get("url")]
        found = list(dict.fromkeys(found))[: args.pilot_extracts]
        if found:
            est = max(1, -(-len(found) // 5))
            ledger.reserve("tavily", est)
            st, r = http("POST", TV_EXTRACT, keys["tavily"], {
                "urls": found, "extract_depth": "basic", "format": "markdown", "include_usage": True})
            res = r.get("results") or []
            cost = float((r.get("usage") or {}).get("credits", -(-len(res) // 5) if res else 0))
            ledger.record("tavily", "/extract", cost, st, f"{len(found)} urls")
            mod_b["calls"].append({"endpoint": "/extract", "status": st, "credits": cost, "requested": len(found),
                                   "results": len(res), "failed": len(r.get("failed_results") or [])})
            for x in res:
                docs.append({"module": "B", "tier": "tier2_local_raw_never_publish", "url": x.get("url", ""),
                             "text": str(x.get("raw_content") or "")})
    except (HttpError, BudgetExceeded) as exc:
        errors.append(f"B:{exc}")
    rep["module_b"] = mod_b

    # Module C: Linkup structured dossiers (Tier-2 synthesized).
    mod_c: dict[str, Any] = {"calls": []}
    try:
        for schema_name, q in LINKUP_PILOT:
            ledger.reserve("linkup", args.linkup_est_usd)
            st, r = http("POST", LU_SEARCH, keys["linkup"], {
                "q": q, "depth": "standard", "outputType": "structured",
                "structuredOutputSchema": json.dumps(LINKUP_SCHEMAS[schema_name]), "includeSources": True,
                "toDate": TO_DATE}, timeout=180)
            ledger.record("linkup", "/v1/search", args.linkup_est_usd, st, schema_name)
            data = r.get("data", r) if isinstance(r, dict) else r
            srcs = r.get("sources") or [] if isinstance(r, dict) else []
            errs = validate_schema(data, LINKUP_SCHEMAS[schema_name])
            mod_c["calls"].append({"endpoint": "/v1/search", "schema": schema_name, "status": st,
                                   "schema_errors": errs, "n_sources": len(srcs),
                                   "keys": sorted(data.keys()) if isinstance(data, dict) else None})
            (raw_dir / f"linkup_{schema_name}.json").write_text(json.dumps(r, indent=1, ensure_ascii=False))
            docs.append({"module": "C", "tier": "tier2_synthesized", "url": "", "text": json.dumps(data)})
    except (HttpError, BudgetExceeded) as exc:
        errors.append(f"C:{exc}")
    rep["module_c"] = mod_c
    rep["seconds_api"] = round(time.time() - t0, 1)
    rep["balance_after"] = read_balances(keys)

    # Document checks: length, pre-cutoff date, 13-gram overlap. Raw text stays local.
    checks = []
    with (raw_dir / "docs.jsonl").open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
            fd = first_date(d["text"][:3000])
            checks.append({"module": d["module"], "url": d["url"], "chars": len(d["text"]), "first_date": fd,
                           "after_cutoff": bool(fd and fd >= CUTOFF), "overlap_files": index.matches(d["text"])})
    rep["doc_checks"] = checks

    # Spend: ledger vs provider deltas.
    spend = {}
    for p in ("firecrawl", "tavily", "linkup"):
        b0 = pick_remaining(rep["balance_before"].get(p, {}).get("fields", {}), p)
        b1 = pick_remaining(rep["balance_after"].get(p, {}).get("fields", {}), p)
        led = round(ledger.used[p] - rep["ledger_used_at_start"][p], 4)
        delta = None if b0 is None or b1 is None else round((b1 - b0) if p == "tavily" else (b0 - b1), 4)
        spend[p] = {"ledger": led, "provider_delta": delta, "before": b0, "after": b1}
    rep["spend"] = spend

    reasons = []
    if errors:
        reasons += errors
    for p, s in spend.items():
        if s["provider_delta"] is None:
            reasons.append(f"{p}:balance_unreadable")
        elif p == "linkup":
            if s["provider_delta"] > s["ledger"] + 0.05:
                reasons.append(f"linkup:provider_delta_{s['provider_delta']}_above_ledger_{s['ledger']}")
        elif abs(s["provider_delta"] - s["ledger"]) > 1.0:
            reasons.append(f"{p}:provider_delta_{s['provider_delta']}_vs_ledger_{s['ledger']}")
    b_docs = [c for c in checks if c["module"] == "B"]
    if not b_docs or sum(c["chars"] > 1000 for c in b_docs) < max(1, len(b_docs) // 2):
        reasons.append("tavily:fewer_than_half_extractions_over_1000_chars")
    if any(c["schema_errors"] for c in mod_c["calls"]) or len(mod_c["calls"]) < len(LINKUP_PILOT):
        reasons.append("linkup:structured_schema_invalid_or_missing")
    if not any(c["module"] == "A" and c["chars"] > 1000 for c in checks):
        reasons.append("firecrawl:no_scrape_over_1000_chars")
    rep["after_cutoff_docs"] = sum(c["after_cutoff"] for c in checks)
    rep["overlap_docs"] = sum(bool(c["overlap_files"]) for c in checks)
    rep["gate"] = {"pass": not reasons, "reasons": reasons,
                   "notes": "after_cutoff and overlap docs are dropped by rule in the full run; counts reported"}
    rep["finished_utc"] = now_utc()
    (out / "pilot_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps({"gate": rep["gate"], "spend": spend, "after_cutoff_docs": rep["after_cutoff_docs"],
                      "overlap_docs": rep["overlap_docs"]}, indent=1), flush=True)
    return 0 if not reasons else 3




# ===========================================================================
# Full mode
# ===========================================================================
#
# Stages, in this order inside one run (each resumable; state lives in --out-dir):
#
# 1. discover: Firecrawl /v2/map on Tier-1 listing pages, Tavily /search and Linkup
#    /v1/search (searchResults, never structured answers) with queries built only from
#    train-side catalog entries.
# 2. url filter (no paid call): normalise, dedupe across modules and runs, whitelist,
#    URL date rule, listing and tag pages.
# 3. extract: Tavily /extract in batches of 20; Firecrawl /v2/scrape only as fallback for
#    high-priority pages under 600 characters; long Linkup content is used directly.
# 4. page checks: date, length, boilerplate, 13-gram overlap, held-out CVEs, post-cutoff
#    ATT&CK IDs, Tier-1 authorship.
# 5. seeds: about 1,500-word chunks, kinds web_tier1 and web_tier2.
#
# Layout of --out-dir. Every file that holds Tier-2 text (search snippets, Linkup content,
# extracted pages, Tier-2 seeds) is under raw_local_never_publish/ and is never published:
#   credits_ledger.jsonl            spend ledger (hold before each call, settle after)
#   queries.jsonl                   the deterministic query list (catalog names only)
#   urls.jsonl                      every URL key with its filter status (no page text)
#   page_checks.jsonl               per-page check result (no page text)
#   undated_pages.jsonl             pages without a usable date (no page text)
#   seeds_tier1.jsonl               web_tier1 seeds only (US government text)
#   report.json, report.md, runs.jsonl, dry_run_plan.json
#   raw_local_never_publish/discovery.jsonl, pages.jsonl, extract_attempts.jsonl,
#   raw_local_never_publish/seeds.jsonl (both kinds; the generator input),
#   raw_local_never_publish/seeds_tier2.jsonl

RAW_DIR = "raw_local_never_publish"
EPS = 1e-9
MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")

# Worst-case cost of one call, reserved before the call is sent.
FC_MAP_EST = 1.0
FC_SCRAPE_EST = 1.0
TV_SEARCH_EST = 1.0  # basic search
TV_EXTRACT_BATCH = 20
TV_EXTRACT_URLS_PER_CREDIT = 5  # basic extract: 1 credit per 5 URLs, rounded up
# Linkup standard search: list price EUR 5 per 1,000 calls; the pilot balance fell by
# 0.012 USD over 2 standard calls. 0.01 USD is a conservative figure, reserved and recorded
# when a response states no cost.
LU_USD_PER_SEARCH = 0.01

FULL_DEFAULT_CAPS = {"firecrawl": 9500.0, "tavily": 65000.0, "linkup": 75.0}
PILOT_DEFAULT_CAPS = {"firecrawl": 50.0, "tavily": 100.0, "linkup": 1.50}

MIN_PAGE_CHARS = 600
MIN_LATIN_SHARE = 0.85
CHUNK_WORDS = 1500
CHUNK_MAX_WORDS = 2000
CHUNK_MIN_TAIL_WORDS = 300
MIN_SEED_WORDS = 100

TIER1_DOMAINS = ["cisa.gov", "nsa.gov", "media.defense.gov", "hhs.gov", "ic3.gov"]
TIER2_DOMAINS = list(CTI_DOMAINS)

# Tier-1: only advisory, report and PSA pages with an ID-like path (lowercased, no locale).
TIER1_PATHS: dict[str, re.Pattern[str]] = {
    "cisa.gov": re.compile(
        r"^/news-events/(?:ics-advisories/icsa-\d{2}-\d{3}-\d{2}[a-z]?|"
        r"ics-medical-advisories/icsma-\d{2}-\d{3}-\d{2}[a-z]?|"
        r"cybersecurity-advisories/aa\d{2}-\d{3}[a-z]|"
        r"analysis-reports/(?:ar\d{2}-\d{3}[a-z]?|mar-[\w.-]+))$"),
    "nsa.gov": re.compile(r"^/press-room/[\w-]+/(?:[\w-]+/)?article/\d+(?:/[\w.-]+)?$"),
    "media.defense.gov": re.compile(r"^/20\d{2}/[a-z]{3}/\d{1,2}/\d+/.+\.pdf$"),
    "hhs.gov": re.compile(
        r"^/(?:about/agencies/asa/ocio/hc3/(?!products(?:/index\.html)?$).+|"
        r"sites/default/files/[^/]*(?:hc3|tlpclear|tlp-clear|sector-alert|analyst-note|threat-brief|"
        r"threat-profile)[^/]*\.pdf)$"),
    "ic3.gov": re.compile(r"^/(?:psa/20\d{2}/psa\d{6}|media/y20\d{2}/psa\d{6})(?:\.aspx)?$"),
}
# Tier-2: vendor CTI blogs. None means any article path on the host; a pattern restricts
# large hosts to their threat research section.
TIER2_PATHS: dict[str, re.Pattern[str] | None] = {
    "cloud.google.com": re.compile(r"^/blog/topics/threat-intelligence/[\w.-]+$"),
    "unit42.paloaltonetworks.com": None,
    "microsoft.com": re.compile(r"^/security/blog/20\d{2}/\d{2}/\d{2}/[\w.-]+$"),
    "blog.talosintelligence.com": None,
    "crowdstrike.com": re.compile(r"^/blog/[\w.-]+$"),
    "redcanary.com": re.compile(
        r"^/(?:blog/(?:[\w-]+/)?[\w.-]+|threat-detection-report/(?:threats|techniques|trends)/[\w.-]+)$"),
    "thedfirreport.com": re.compile(r"^/20\d{2}/\d{2}/\d{2}/[\w.-]+$"),
    "securelist.com": None,
    "welivesecurity.com": None,
    "sentinelone.com": re.compile(r"^/(?:labs|blog)/[\w.-]+$"),
    "research.checkpoint.com": None,
    "proofpoint.com": re.compile(r"^/(?:us/)?blog/threat-insight/[\w.-]+$"),
    "recordedfuture.com": re.compile(r"^/(?:research|blog)/[\w.-]+$"),
    "dragos.com": re.compile(r"^/blog/[\w.-]+$"),
    "rapid7.com": re.compile(r"^/blog/post/[\w./-]+$"),
    "news.sophos.com": re.compile(r"^/20\d{2}/\d{2}/\d{2}/[\w.-]+$"),
    "huntress.com": re.compile(r"^/blog/[\w.-]+$"),
}
assert set(TIER2_PATHS) == set(TIER2_DOMAINS)

# Firecrawl /v2/map jobs: (listing page, search term). Each map call costs 1 credit.
MAP_JOBS: list[tuple[str, str]] = (
    [("https://www.cisa.gov/news-events/ics-advisories", f"icsa-{y}") for y in range(20, 26)]
    + [("https://www.cisa.gov/news-events/ics-medical-advisories", "icsma")]
    + [("https://www.cisa.gov/news-events/cybersecurity-advisories", f"aa{y}") for y in range(20, 26)]
    + [("https://www.cisa.gov/news-events/analysis-reports", "ar2"),
       ("https://www.cisa.gov/news-events/analysis-reports", "mar-"),
       ("https://www.nsa.gov/Press-Room/Cybersecurity-Advisories-Guidance/", "cybersecurity advisory"),
       ("https://media.defense.gov/", "CSA"),
       ("https://www.hhs.gov/about/agencies/asa/ocio/hc3/products/index.html", "hc3"),
       ("https://www.ic3.gov/PSA", "psa")]
)

# Which discovery calls each query kind gets: (provider, domain set).
QUERY_TARGETS: dict[str, list[tuple[str, str]]] = {
    "group": [("tavily", "tier2"), ("tavily", "tier1"), ("linkup", "tier2"), ("linkup", "tier1")],
    "technique": [("tavily", "tier2"), ("linkup", "tier2")],
    "cve": [("tavily", "tier2"), ("tavily", "tier1"), ("linkup", "tier2"), ("linkup", "tier1")],
    "capec": [("tavily", "tier2")],
    "cwe": [("tavily", "tier2")],
    # Second block (added after the first block was searched): Tavily only, so the Linkup
    # cap is not drawn on. Software and campaigns are mostly vendor reports; CISA malware
    # analysis reports and advisories make Tier-1 worth one call each. Train-side CVEs: cve_cti
    # has an NVD reference to a whitelisted page (in the Dec 10 dry run 783 of 1,033 had a
    # Tier-1 one, mostly ICS advisories); cve_top has none, so it gets the Tier-2 call only.
    "software": [("tavily", "tier2"), ("tavily", "tier1")],
    "campaign": [("tavily", "tier2"), ("tavily", "tier1")],
    "cve_cti": [("tavily", "tier2"), ("tavily", "tier1")],
    "cve_top": [("tavily", "tier2")],
}
# Weighted round robin over kinds, so any --max-queries prefix covers every kind. The second
# block is ranked after the whole first block, so the first block's qid, text and rank stay
# the same as when it was searched.
QUERY_WEIGHTS = {"group": 3, "technique": 3, "cve": 3, "capec": 1, "cwe": 1,
                 "software": 3, "cve_cti": 3, "campaign": 1, "cve_top": 2}
QUERY_KIND_BLOCKS = [["group", "technique", "cve", "capec", "cwe"], ["software", "cve_cti", "campaign", "cve_top"]]
QUERY_KIND_ORDER = [k for block in QUERY_KIND_BLOCKS for k in block]
CVE_KINDS = ("cve", "cve_cti", "cve_top")
EXTRA_CVE_CAP = 3000

TRACKING_PARAM_RE = re.compile(r"^(?:utm_\w+|hl|lang|ref|source|fbclid|gclid|mc_cid|mc_eid|_ga|cmp|campaign)$",
                               re.IGNORECASE)
LOCALE_SEG_RE = re.compile(r"^([a-z]{2})(?:[-_][a-z]{2,4})?$")
NON_EN_LANGS = {"ja", "jp", "de", "fr", "es", "it", "ko", "kr", "zh", "cn", "tw", "pt", "br", "ru", "nl", "pl",
                "tr", "ar", "he", "sv", "da", "fi", "cs", "hu", "ro", "th", "vi"}
FILE_EXT_RE = re.compile(r"\.(?:jpe?g|png|gif|svg|webp|ico|zip|gz|7z|rar|xml|json|css|js|mp4|mp3|ics|exe|"
                         r"docx?|xlsx?|pptx?|csv|txt)$")
LISTING_RE = re.compile(r"/(?:tag|tags|category|categories|author|authors|page/\d+|feed|rss|search|archive|"
                        r"archives|label|labels)(?:/|$)")
LISTING_PATHS = {"/", "/blog", "/research", "/news", "/labs", "/threat-intelligence", "/threat-research",
                 "/reports", "/en", "/blog/topics/threat-intelligence", "/security/blog", "/blog/post",
                 "/blog/threat-insight", "/us/blog/threat-insight", "/threat-detection-report"}
LISTING_FIRST_SEGS = {"tag", "tags", "category", "categories", "author", "authors", "page", "search", "about",
                      "contact", "careers", "feed", "archive", "archives", "subscribe", "newsletter", "events",
                      "webinars", "podcasts", "products", "solutions", "services", "partners", "platform",
                      "pricing", "company", "legal", "privacy"}

_MON3 = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON_ALT = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
URL_DATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("doy", re.compile(r"icsm?a-(\d{2})-(\d{3})-\d{2}")),
    ("doy", re.compile(r"(?:^|/)(?:aa|ar)(\d{2})-(\d{3})[a-z]?(?=$|[/.-])")),
    ("yymmdd", re.compile(r"psa(\d{2})(\d{2})(\d{2})")),
    ("ymd", re.compile(rf"/(20\d{{2}})/(\d{{1,2}}|{_MON_ALT})/(\d{{1,2}})(?=/|$)")),
    ("ymd", re.compile(r"(?<!\d)(20\d{2})[-_](\d{2})[-_](\d{2})(?!\d)")),
    ("ym", re.compile(rf"/(20\d{{2}})/(\d{{1,2}}|{_MON_ALT})(?=/|$)")),
    ("y", re.compile(r"/(20\d{2})(?=/|$)")),
]

_MONTH_WORD = (r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
               r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
TEXT_DATE_RES: list[tuple[str, re.Pattern[str]]] = [
    ("iso", re.compile(r"(?<![\d.])(20\d{2})-(\d{2})-(\d{2})(?![\d])")),
    ("mdy", re.compile(rf"\b{_MONTH_WORD}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(20\d{{2}})\b")),
    ("dmy", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH_WORD}\.?,?\s+(20\d{{2}})\b")),
    ("my", re.compile(rf"\b{_MONTH_WORD}\.?,?\s+(20\d{{2}})\b")),
]
DATE_LABEL_RE = re.compile(
    r"\b(?:published(?:\s+on)?|posted(?:\s+on)?|release\s+date|released(?:\s+on)?|publication\s+date|"
    r"date\s+published|originally\s+(?:published|released)(?:\s+on)?|first\s+published)\b\s*[:|\-\u2013]?\s*",
    re.IGNORECASE)
FC_DATE_KEYS = ("publishedTime", "article:published_time", "og:published_time", "og:article:published_time",
                "datePublished", "date", "dc.date", "DC.date", "dcterms.date", "dcterms.created", "DC.date.issued",
                "citation_publication_date", "parsely-pub-date", "sailthru.date", "pubdate", "publish-date",
                "article.published")

IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK_RE = re.compile(r"\[([^\]]*)\]\((?:[^()\s]|\([^)]*\))*(?:\s+\"[^\"]*\")?\)")
FOOTER_HEAD_RE = re.compile(
    r"^(?:related (?:posts?|articles?|content|advisories|reading|resources|blogs?|research|stories|news)|"
    r"recent (?:posts|articles|news)|latest (?:posts|news|research|articles|blogs?)|more from\b|"
    r"more (?:posts|articles|research|stories)\b|you (?:may|might) also\b|read (?:more|next)\b|"
    r"share (?:this|on)\b|subscribe\b|sign up\b|newsletter|about the authors?\b|please share your thoughts|"
    r"leave a (?:comment|reply)|\d+\s+comments?\b|comments\s*$|popular posts|explore more|tags?:|categories:|"
    r"back to top|footer\b)",
    re.IGNORECASE)
BOILER_LINE_RE = re.compile(
    r"^(?:skip to (?:main )?content|skip navigation|official websites use \.gov|a \.gov website belongs|"
    r"secure \.gov websites use https|a lock \(|share sensitive information only|here.s how you know|"
    r"we use cookies|this (?:web)?site uses cookies|cookie (?:settings|policy|preferences)|accept all|"
    r"privacy policy|terms of (?:use|service)|all rights reserved|\u00a9|copyright \d{4}|back to top|"
    r"get a demo|request a demo|contact us|subscribe|share:?$|print$|tweet$|email$|linkedin$|facebook$|"
    r"twitter$|menu$|search$|close$)",
    re.IGNORECASE)
# A short line with a copyright notice anywhere ("Copyright (c) 2026 Vendor") is footer text; it
# is removed so its year is not read as post-cutoff evidence.
COPYRIGHT_LINE_RE = re.compile(
    r"©|\(c\)\s*\d{4}|\bcopyright\s*(?:©|\(c\))?\s*\d{4}|\ball rights reserved\b", re.IGNORECASE)
# Bare years; one after the cutoff year ("2026" for a 2025-07-01 cutoff) is post-cutoff evidence.
# Bounded at 2035 so sizes such as 2048 are not read as years; "2030-byte" and "2030 bytes" style
# forms are skipped, and CVE IDs and "port 2030" are blanked before the scan.
BARE_YEAR_RE = re.compile(
    r"(?<![\w.])(20[0-2]\d|203[0-5])(?![\w]|-[A-Za-z]|\s*(?:bytes?|bits?|[kKmMgG]i?[bB]|ms|px)\b)")
NOT_YEAR_RE = re.compile(r"\bCVE-\d{4}-\d+\b|\bports?\s+\d+|\b(?:tcp|udp)[/: ]\s*\d+|:\d{2,5}\b", re.IGNORECASE)
# Loose CVE spellings ("CVE 2021 44228", en dash, non-breaking hyphen) rewritten to the canonical
# form before the CVE checks, so the scrub and the checks see every spelling.
CVE_LOOSE_RE = re.compile(r"(?<![A-Za-z0-9])CVE[\s‐‑‒–—_-]{1,3}(\d{4})"
                          r"[\s‐‑‒–—_-]{1,3}(\d{4,7})(?![0-9])", re.IGNORECASE)
FENCE_RE = re.compile(r"```.*?```", re.DOTALL)
WEB_HEADING_RE = re.compile(r"^\s*(#{1,6}\s+.*|\*\*[^*]{2,80}\*\*:?\s*)$")
WEB_POC_HEAD_RE = re.compile(r"\bpoc\b|proof[- ]of[- ]concept|exploit (?:code|script)|payload|attack script",
                             re.IGNORECASE)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


class ProviderStopped(RuntimeError):
    pass


def usage_credits(resp: Any) -> float | None:
    """Tavily ``usage.credits`` when the response carries it, else None."""
    u = resp.get("usage") if isinstance(resp, dict) else None
    c = u.get("credits") if isinstance(u, dict) else None
    if isinstance(c, (int, float)) and not isinstance(c, bool):
        return float(c)
    return None


def linkup_cost(resp: Any) -> float | None:
    """USD cost of a Linkup call when the response states it (field names vary), else None."""
    if not isinstance(resp, dict):
        return None
    for holder in (resp, resp.get("usage"), resp.get("metadata"), resp.get("cost")):
        if not isinstance(holder, dict):
            continue
        for k in ("costUsd", "costUSD", "cost_usd", "usd", "cost", "price", "amount"):
            v = holder.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
    return None


def firecrawl_cost(resp: Any) -> float | None:
    if not isinstance(resp, dict):
        return None
    data = resp.get("data") if isinstance(resp.get("data"), dict) else {}
    meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    for v in (meta.get("creditsUsed"), data.get("creditsUsed"), resp.get("creditsUsed")):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def tavily_extract_est(n_urls: int) -> float:
    return float(math.ceil(n_urls / TV_EXTRACT_URLS_PER_CREDIT)) if n_urls > 0 else 0.0


class SpendLedger:
    """Crash-safe spend ledger with a lifetime cap and a per-run tranche cap per provider.

    ``hold`` checks both caps and writes the worst-case estimate to the ledger before the
    call is sent; ``settle`` writes the difference to the real cost after it. A call that
    never settles (timeout, kill) stays counted at its estimate when the ledger is read
    again. The file is shared with the pilot format (every line has provider and cost).
    """

    def __init__(self, path: Path, caps: dict[str, float], run_caps: dict[str, float]) -> None:
        self.path = path
        self.caps = dict(caps)
        self.run_caps = dict(run_caps)
        self.used: dict[str, float] = {k: 0.0 for k in caps}
        self.run_used: dict[str, float] = {k: 0.0 for k in caps}
        self.flags: dict[str, Counter[str]] = defaultdict(Counter)
        self.run_id = f"{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%S}-{os.getpid()}"
        self._n = 0
        self._lock = threading.Lock()
        if path.exists():
            for e in read_jsonl(path):
                p = e.get("provider")
                if p in self.used:
                    self.used[p] += float(e.get("cost", 0) or 0)
                    if e.get("usage_missing"):
                        self.flags[p]["usage_missing"] += 1
        self.used_at_start = dict(self.used)

    def headroom(self, provider: str) -> float:
        return max(0.0, min(self.caps[provider] - self.used[provider],
                            self.run_caps[provider] - self.run_used[provider]))

    def _write(self, entry: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def hold(self, provider: str, est: float, endpoint: str, note: str = "",
             run_limit: float | None = None) -> dict[str, Any]:
        with self._lock:
            if self.used[provider] + est > self.caps[provider] + EPS:
                raise BudgetExceeded(f"{provider}: provider cap {self.caps[provider]} "
                                     f"(used {round(self.used[provider], 4)}, next {est})")
            if self.run_used[provider] + est > self.run_caps[provider] + EPS:
                raise BudgetExceeded(f"{provider}: tranche cap {self.run_caps[provider]} "
                                     f"(run used {round(self.run_used[provider], 4)}, next {est})")
            if run_limit is not None and self.run_used[provider] + est > run_limit + EPS:
                raise BudgetExceeded(f"{provider}: stage limit {round(run_limit, 4)} "
                                     f"(run used {round(self.run_used[provider], 4)}, next {est})")
            self._n += 1
            hid = f"{self.run_id}:{self._n}"
            self._write({"ts": now_utc(), "run": self.run_id, "hold_id": hid, "phase": "hold",
                         "provider": provider, "endpoint": endpoint, "cost": est, "note": note[:200]})
            self.used[provider] += est
            self.run_used[provider] += est
        return {"id": hid, "provider": provider, "est": est, "endpoint": endpoint}

    def settle(self, hold: dict[str, Any], actual: float, status: int, note: str = "",
               usage_missing: bool = False) -> None:
        p = hold["provider"]
        with self._lock:
            delta = float(actual) - hold["est"]
            self._write({"ts": now_utc(), "run": self.run_id, "hold_id": hold["id"], "phase": "settle",
                         "provider": p, "endpoint": hold["endpoint"], "cost": delta, "actual": float(actual),
                         "http_status": status, "usage_missing": usage_missing, "note": note[:200]})
            self.used[p] += delta
            self.run_used[p] += delta
            if usage_missing:
                self.flags[p]["usage_missing"] += 1


class Run:
    """Shared state of one full run: ledger, keys and which provider scopes are stopped.

    A scope is ``provider`` (all calls) or ``provider:stage`` (for example ``tavily:search``).
    """

    def __init__(self, ledger: SpendLedger, keys: dict[str, str], concurrency: int = 1,
                 max_consecutive_errors: int = 5) -> None:
        self.ledger = ledger
        self.keys = keys
        self.concurrency = max(1, concurrency)
        self.max_consecutive_errors = max_consecutive_errors
        self.stopped: dict[str, str] = {}
        self.calls: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()
        self._consecutive: Counter[str] = Counter()
        self._lock = threading.Lock()

    def note_status(self, provider: str, status: int) -> None:
        """Stop a provider on an auth or plan-limit status, or after N errors in a row
        (a request field the API rejects would otherwise spend the tranche on errors)."""
        with self._lock:
            if _ok(status):
                self._consecutive[provider] = 0
                return
            self.errors[f"{provider}:{status}"] += 1
            self._consecutive[provider] += 1
            if status in AUTH_STOP:
                self.stopped.setdefault(provider, f"http_{status}")
            elif self._consecutive[provider] >= self.max_consecutive_errors:
                self.stopped.setdefault(provider, f"consecutive_errors (last status {status})")

    def stop(self, scope: str, reason: str) -> None:
        with self._lock:
            self.stopped.setdefault(scope, reason)

    def active(self, scope: str) -> bool:
        return scope not in self.stopped and scope.split(":")[0] not in self.stopped

    def count(self, name: str) -> None:
        with self._lock:
            self.calls[name] += 1


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSONL file; a torn last line (killed writer) is skipped."""
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Queries (pure)
# ---------------------------------------------------------------------------


def _q(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace('"', "")).strip()


def build_queries(
    groups: list[tuple[str, str, list[str]]],
    techniques: list[tuple[str, str, str | None]],
    cves: list[tuple[str, bool]],
    capecs: list[tuple[str, str]],
    cwes: list[tuple[str, str]],
    held_out: set[str],
    seed: int,
    max_queries: int | None = None,
    *,
    software: Iterable[tuple[str, str, list[str], str]] = (),
    campaigns: Iterable[tuple[str, str, list[str]]] = (),
    cves_train: Iterable[tuple[str, int, int]] = (),
    kinds: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministic, prioritised query list from train-side catalog entries.

    ``groups``: (ATT&CK ID, name, aliases); ``techniques``: (ID, name, parent name or None);
    ``cves``: (CVE ID, listed in KEV before the cutoff); ``capecs`` and ``cwes``: (ID, name).
    Second block: ``software``: (ATT&CK ID, name, aliases, "malware" or "tool");
    ``campaigns``: (ATT&CK ID, name, aliases); ``cves_train``: (CVE ID, NVD references that
    pass the URL filter, all NVD references), train-side CVEs outside ``cves``, of kind
    ``cve_cti`` when the first count is above 0 and ``cve_top`` otherwise.
    Held-out CVEs never become a query. Inside a kind, the order is a priority class
    (parent techniques before sub-techniques, KEV CVEs before CTID-only ones, CVEs with
    more whitelisted references first) and then a seeded hash; kinds are interleaved by
    ``QUERY_WEIGHTS`` inside each block of ``QUERY_KIND_BLOCKS``, and the second block is
    ranked after the first. ``kinds`` keeps only those kinds (ranks are assigned first).
    """
    held = {c.upper() for c in held_out}
    per_kind: dict[str, list[tuple[tuple[int, int], dict[str, Any]]]] = defaultdict(list)

    def add(kind: str, eid: str, text: str, pclass: int) -> None:
        q = {"qid": f"{kind}:{eid}", "kind": kind, "entity_id": eid, "text": _q(text)[:380]}
        per_kind[kind].append(((pclass, stable_int(f"{seed}:{kind}:{eid}")), q))

    for gid, name, aliases in groups:
        alts = [a for a in dict.fromkeys(aliases) if a and a != name][:3]
        alias_part = f" (also known as {', '.join(alts)})" if alts else ""
        add("group", gid, f"{name}{alias_part} threat group intrusion activity, malware, tools and techniques", 0)
    for tid, name, parent in techniques:
        full = f"{parent}: {name}" if parent else name
        add("technique", tid, f"{full} ({tid}) adversary use observed in intrusions and how defenders detect it",
            1 if parent else 0)
    for cve, is_kev in cves:
        c = cve.upper()
        if c in held:
            continue
        add("cve", c, f"{c} vulnerability exploitation in the wild, affected product and mitigation", 0 if is_kev else 1)
    for cid, name in capecs:
        add("capec", cid, f"{name} attack pattern ({cid}) observed in real attacks and defenses", 0)
    for cid, name in cwes:
        add("cwe", cid, f"{name} weakness ({cid}) exploited in real-world attacks", 0)
    for sid, name, aliases, stype in software:
        alts = [a for a in dict.fromkeys(aliases) if a and a != name][:3]
        alias_part = f" (also known as {', '.join(alts)})" if alts else ""
        if stype == "tool":
            add("software", sid, f"{name}{alias_part} tool used by threat actors, intrusion analysis and detection", 0)
        else:
            add("software", sid, f"{name}{alias_part} malware analysis, capabilities, and campaigns", 0)
    for cid, name, aliases in campaigns:
        alts = [a for a in dict.fromkeys(aliases) if a and a != name][:3]
        alias_part = f" (also known as {', '.join(alts)})" if alts else ""
        add("campaign", cid, f"{name}{alias_part} campaign intrusion activity, malware, tools and techniques", 0)
    base_cves = {c.upper() for c, _ in cves}
    for cve, n_wl, n_all in cves_train:
        c = cve.upper()
        if c in held or c in base_cves:
            continue
        kind, pclass = ("cve_cti", -int(n_wl)) if n_wl > 0 else ("cve_top", -int(n_all))
        add(kind, c, f"{c} vulnerability analysis, affected product, exploitation and mitigation", pclass)

    queues = {k: [q for _, q in sorted(v, key=lambda t: (t[0], t[1]["qid"]))] for k, v in per_kind.items()}
    out: list[dict[str, Any]] = []
    for block in QUERY_KIND_BLOCKS:
        while any(queues.get(k) for k in block):
            for kind in block:
                qk = queues.get(kind) or []
                take, queues[kind] = qk[: QUERY_WEIGHTS[kind]], qk[QUERY_WEIGHTS[kind]:]
                out.extend(take)
    for rank, q in enumerate(out):
        q["rank"] = rank
    if kinds is not None:
        keep = set(kinds)
        out = [q for q in out if q["kind"] in keep]
    if max_queries is not None:
        out = out[:max_queries]
    return out


def discovery_tasks(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    tasks = []
    for q in queries:
        for provider, target in QUERY_TARGETS[q["kind"]]:
            tasks.append({"call_key": f"{provider}:{target}:{q['qid']}", "provider": provider, "target": target,
                          "query_id": q["qid"], "query_rank": q["rank"], "text": q["text"]})
    return tasks


def map_tasks() -> list[dict[str, Any]]:
    return [{"call_key": f"firecrawl:map:{u}|{s}", "provider": "firecrawl", "target": "tier1", "listing": u,
             "search": s, "query_id": f"map:{s}", "query_rank": -1} for u, s in MAP_JOBS]


# ---------------------------------------------------------------------------
# URLs (pure)
# ---------------------------------------------------------------------------


@dataclass
class NormUrl:
    key: str
    url: str
    host: str
    path: str
    non_english: bool


def normalise_url(url: str) -> NormUrl | None:
    """Dedupe key (host without www, lowercased path without locale, query, fragment or
    trailing slash) and the URL to fetch (tracking parameters and fragment removed)."""
    try:
        u = urllib.parse.urlsplit(str(url).strip())
    except ValueError:
        return None
    if u.scheme.lower() not in ("http", "https") or not u.hostname:
        return None
    host = u.hostname.lower().rstrip(".").removeprefix("www.")
    segs = [s for s in urllib.parse.unquote(u.path or "/").split("/") if s]
    non_en = False
    kept: list[str] = []
    for i, s in enumerate(segs):
        m = LOCALE_SEG_RE.fullmatch(s.lower()) if i < 2 else None
        if m and m.group(1) == "en":
            continue
        if m and m.group(1) in NON_EN_LANGS:
            non_en = True
            continue
        kept.append(s)
    query = urllib.parse.parse_qsl(u.query, keep_blank_values=False)
    for k, v in query:
        if k.lower() == "hl" and v and not v.lower().startswith("en"):
            non_en = True
    keep_q = [(k, v) for k, v in query if not TRACKING_PARAM_RE.match(k)]
    path = ("/" + "/".join(kept)).lower()
    fetch = urllib.parse.urlunsplit(("https", u.netloc.lower(), u.path or "/", urllib.parse.urlencode(keep_q), ""))
    return NormUrl(key=(host + path).rstrip("/"), url=fetch, host=host, path=path, non_english=non_en)


def domain_of(host: str) -> tuple[str | None, str | None]:
    for d in sorted(TIER1_DOMAINS + TIER2_DOMAINS, key=len, reverse=True):
        if host == d or host.endswith("." + d):
            return d, ("tier1" if d in TIER1_DOMAINS else "tier2")
    return None, None


def _iso(y: int, m: int, d: int) -> str | None:
    try:
        return datetime.date(y, m, d).isoformat()
    except ValueError:
        return None


def _month_range(y: int, m: int) -> tuple[str, str] | None:
    if not 1 <= m <= 12:
        return None
    nxt = datetime.date(y + (m == 12), m % 12 + 1, 1)
    return datetime.date(y, m, 1).isoformat(), (nxt - datetime.timedelta(days=1)).isoformat()


def _mon(tok: str) -> int:
    return int(tok) if tok.isdigit() else _MON3.get(tok[:3].lower(), 0)


def url_date_ranges(path: str) -> list[tuple[str, str]]:
    """Date ranges (earliest, latest) carried by a URL path, most specific pattern first."""
    p = path.lower()
    out: list[tuple[str, str]] = []
    for kind, rx in URL_DATE_PATTERNS:
        for m in rx.finditer(p):
            r: tuple[str, str] | None = None
            if kind == "doy":
                y, doy = 2000 + int(m.group(1)), int(m.group(2))
                if 1 <= doy <= 366:
                    d = datetime.date(y, 1, 1) + datetime.timedelta(days=doy - 1)
                    if d.year == y:
                        r = (d.isoformat(), d.isoformat())
            elif kind == "yymmdd":
                s = _iso(2000 + int(m.group(1)), int(m.group(2)), int(m.group(3)))
                r = (s, s) if s else None
            elif kind == "ymd":
                s = _iso(int(m.group(1)), _mon(m.group(2)), int(m.group(3)))
                r = (s, s) if s else None
            elif kind == "ym":
                r = _month_range(int(m.group(1)), _mon(m.group(2)))
            else:
                r = (f"{m.group(1)}-01-01", f"{m.group(1)}-12-31")
            if r and r not in out:
                out.append(r)
    return out


def url_on_or_after_cutoff(url_or_path: str, cutoff: str = CUTOFF) -> bool:
    """True when the URL path carries a date on or after the cutoff (2025/07, 2026, 2025-08-15)."""
    path = urllib.parse.urlsplit(url_or_path).path if "://" in url_or_path else url_or_path
    return any(r[0] >= cutoff for r in url_date_ranges(path))


def is_listing(path: str, rule: re.Pattern[str] | None) -> bool:
    if path in LISTING_PATHS or LISTING_RE.search(path):
        return True
    segs = [s for s in path.split("/") if s]
    if not segs or segs[0] in LISTING_FIRST_SEGS:
        return True
    if path.endswith(("/index.html", "/index.htm")):
        return True
    return rule is None and len(segs) == 1 and segs[0] in {"blog", "research", "news", "labs"}


def classify_url(url: str, exclude_keys: set[str] | frozenset[str] = frozenset(),
                 cutoff: str = CUTOFF) -> dict[str, Any]:
    """URL filter for one candidate: keep, or the first drop reason."""
    nu = normalise_url(url)
    if nu is None:
        return {"key": str(url), "url": str(url), "domain": None, "tier": None, "keep": False,
                "reason": "unparsable"}
    dom, tier = domain_of(nu.host)
    rec: dict[str, Any] = {"key": nu.key, "url": nu.url, "domain": dom, "tier": tier, "keep": False}
    path = nu.path
    if dom is None:
        reason = "off_whitelist_domain"
    elif nu.key in exclude_keys:
        reason = "already_fetched_cisa_aa"
    elif nu.non_english:
        reason = "non_english_locale"
    elif FILE_EXT_RE.search(path):
        reason = "file_type"
    elif url_on_or_after_cutoff(path, cutoff):
        reason = "url_date_on_or_after_cutoff"
    elif tier == "tier1" and not TIER1_PATHS[dom].match(path):
        reason = "listing_or_off_whitelist_path"
    elif tier == "tier2" and is_listing(path, TIER2_PATHS[dom]):
        reason = "listing_tag_or_author_page"
    elif tier == "tier2" and TIER2_PATHS[dom] is not None and not TIER2_PATHS[dom].match(path):
        reason = "off_whitelist_path"
    else:
        reason = "kept"
    rec["keep"] = reason == "kept"
    rec["reason"] = reason
    return rec


def is_high_priority(rec: dict[str, Any]) -> bool:
    """Pages that get a Firecrawl fallback: Tier-1, DFIR Report, or top results of ATT&CK queries."""
    if rec.get("tier") == "tier1" or rec.get("domain") == "thedfirreport.com":
        return True
    return any(k in ("group", "technique") and r < 5 for k, r in rec.get("hits", []))


# ---------------------------------------------------------------------------
# Page dates, cleaning and chunking (pure)
# ---------------------------------------------------------------------------


def text_date_ranges(text: str) -> list[tuple[str, str, int]]:
    """Every full date and month-year in the text as (earliest, latest, position)."""
    out: list[tuple[str, str, int]] = []
    for kind, rx in TEXT_DATE_RES:
        for m in rx.finditer(text):
            r: tuple[str, str] | None = None
            if kind == "iso":
                s = _iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                r = (s, s) if s else None
            elif kind == "mdy":
                s = _iso(int(m.group(3)), _mon(m.group(1)), int(m.group(2)))
                r = (s, s) if s else None
            elif kind == "dmy":
                s = _iso(int(m.group(3)), _mon(m.group(2)), int(m.group(1)))
                r = (s, s) if s else None
            else:
                r = _month_range(int(m.group(2)), _mon(m.group(1)))
            if r:
                out.append((r[0], r[1], m.start()))
    out.sort(key=lambda t: t[2])
    return out


def labeled_date(text: str) -> tuple[str, str] | None:
    """A date right after a publication label (Published, Posted, Release Date, ...)."""
    plain = text.replace("**", "").replace("__", "")
    for m in DATE_LABEL_RE.finditer(plain):
        window = plain[m.end(): m.end() + 48]
        for e, la, pos in text_date_ranges(window):
            if pos <= 6:
                return e, la
    return None


def parse_provider_date(value: Any) -> tuple[str, str] | None:
    s = str(value or "").strip()
    if not s:
        return None
    m = re.match(r"(20\d{2})-(\d{2})-(\d{2})", s)
    if m:
        d = _iso(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return (d, d) if d else None
    m = re.fullmatch(r"(20\d{2})-(\d{2})", s)
    if m:
        return _month_range(int(m.group(1)), int(m.group(2)))
    try:
        dt = email.utils.parsedate_to_datetime(s)
        if dt is not None:
            d = dt.date().isoformat()
            return d, d
    except (TypeError, ValueError, IndexError):
        pass
    r = text_date_ranges(s)
    return (r[0][0], r[0][1]) if r else None


def range_label(r: tuple[str, str]) -> str:
    e, la = r
    if e == la:
        return e
    if e[:7] == la[:7]:
        return e[:7]
    if e[:4] == la[:4] and e[5:] == "01-01" and la[5:] == "12-31":
        return e[:4]
    return e


def decide_date(provider_dates: list[Any], url_path: str, text: str, cutoff: str = CUTOFF) -> dict[str, Any]:
    """Publication date from provider metadata, then the URL, then a labelled date in the text.

    Any source that shows a date on or after the cutoff drops the page: every date match in
    the whole text is checked (full dates and month-year such as "July 2025"), and so is any
    bare year after the cutoff year ("2026"). An unlabelled text date can prove "after",
    never "before". A range that straddles the cutoff (a /2025/ path) is ambiguous and
    falls through.
    """
    prov = [r for r in (parse_provider_date(v) for v in provider_dates) if r]
    urls = url_date_ranges(url_path)
    textual = text_date_ranges(text)
    late_years = [y for y in BARE_YEAR_RE.findall(NOT_YEAR_RE.sub(" ", text)) if int(y) > int(cutoff[:4])]
    post = None
    if any(r[0] >= cutoff for r in prov):
        post = "provider_date_on_or_after_cutoff"
    elif any(r[0] >= cutoff for r in urls):
        post = "url_date_on_or_after_cutoff"
    elif any(r[0] >= cutoff for r in textual):
        post = "text_date_on_or_after_cutoff"
    elif late_years:
        post = "text_year_after_cutoff_year"
    lab = labeled_date(text)
    date, source = None, None
    for src, cands in (("provider", prov), ("url", urls[:1]), ("text_label", [lab] if lab else [])):
        for r in cands:
            if r[1] < cutoff:
                date, source = range_label(r), src
                break
        if date:
            break
    return {"post_reason": post, "date": date, "date_source": source,
            "n_text_dates": len(textual)}


def latin_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c.isascii() for c in letters) / len(letters)


def strip_code_sections(md: str) -> str:
    """Remove fenced code and any section whose heading names a PoC, exploit code or payload."""
    md = FENCE_RE.sub("", md)
    out: list[str] = []
    skipping = False
    for ln in md.split("\n"):
        if WEB_HEADING_RE.match(ln):
            skipping = bool(WEB_POC_HEAD_RE.search(ln))
            if skipping:
                continue
        if not skipping:
            out.append(ln)
    return "\n".join(out)


def strip_boilerplate(md: str) -> str:
    """Main text of a scraped page: navigation, banners, share and footer sections removed,
    links reduced to their text, images, code blocks and PoC sections removed."""
    md = FENCE_RE.sub("", md.replace("\r\n", "\n"))
    md = re.sub(r"<[^>\n]{1,200}>", " ", md)
    md = re.sub(r"\\?\[contact-form-7[^\]]*\]", "", md)
    lines = md.split("\n")
    total = sum(len(x) + 1 for x in lines) or 1
    pos = 0
    out: list[str] = []
    for ln in lines:
        pos += len(ln) + 1
        no_img = IMG_RE.sub("", ln.strip()).strip()
        links = LINK_RE.findall(no_img)
        with_text = LINK_RE.sub(lambda m: m.group(1), no_img)
        plain = re.sub(r"^[#>*+\-\s|]+", "", with_text).strip().strip("*_ ").strip()
        if not plain or re.fullmatch(r"[\W_]+", plain):
            out.append("")
            continue
        if FOOTER_HEAD_RE.match(plain) and pos > 0.3 * total and len(plain) < 120:
            break
        if (BOILER_LINE_RE.match(plain) or COPYRIGHT_LINE_RE.search(plain)) and len(plain) < 200:
            continue
        link_chars = sum(len(t) for t in links)
        if links and link_chars >= 0.6 * len(plain) and len(plain.split()) <= 12:
            continue
        out.append(with_text)
    return clean_ws(strip_code_sections("\n".join(out)))


def page_title(page: dict[str, Any]) -> str:
    t = str(page.get("title") or "").strip()
    if t:
        return t[:300]
    for ln in str(page.get("text") or "").split("\n")[:80]:
        if ln.startswith("# "):
            return LINK_RE.sub(lambda m: m.group(1), ln[2:]).strip()[:300]
    return ""


def chunk_words(text: str, target: int = CHUNK_WORDS, max_words: int = CHUNK_MAX_WORDS,
                min_tail: int = CHUNK_MIN_TAIL_WORDS) -> list[str]:
    """Split on paragraphs into chunks of about ``target`` words; a paragraph longer than
    ``target`` is split on sentences (and a sentence longer than that on words). A short
    last chunk is merged into the previous one when the sum stays within ``max_words``."""
    units: list[tuple[str, int]] = []
    for p in (p.strip() for p in re.split(r"\n\s*\n", text)):
        if not p:
            continue
        n = len(p.split())
        if n <= target:
            units.append((p, n))
            continue
        buf: list[str] = []
        bn = 0
        for s in SENT_SPLIT_RE.split(p):
            sw = s.split()
            while len(sw) > target:
                if buf:
                    units.append((" ".join(buf), bn))
                    buf, bn = [], 0
                units.append((" ".join(sw[:target]), target))
                sw = sw[target:]
            if buf and bn + len(sw) > target:
                units.append((" ".join(buf), bn))
                buf, bn = [], 0
            if sw:
                buf.append(" ".join(sw))
                bn += len(sw)
        if buf:
            units.append((" ".join(buf), bn))
    chunks: list[tuple[str, int]] = []
    cur: list[str] = []
    cn = 0
    for u, n in units:
        if cur and cn + n > target:
            chunks.append(("\n\n".join(cur), cn))
            cur, cn = [], 0
        cur.append(u)
        cn += n
    if cur:
        chunks.append(("\n\n".join(cur), cn))
    if len(chunks) >= 2 and chunks[-1][1] < min_tail and chunks[-2][1] + chunks[-1][1] <= max_words:
        last = chunks.pop()
        prev = chunks.pop()
        chunks.append((prev[0] + "\n\n" + last[0], prev[1] + last[1]))
    return [c for c, _ in chunks]


def tier1_authorship(markdown: str) -> tuple[bool, str]:
    """Reuses the CISA authorship filter: only pages by a US agency alone pass."""
    from fetch_cisa_advisories import classify_license, parse_co_authoring_agencies

    agencies, cats = parse_co_authoring_agencies(markdown)
    note, reason = classify_license(markdown, agencies, cats)
    return note == "us_gov", f"{note}:{reason}"


@dataclass
class CheckContext:
    cutoff: str
    held_out: set[str]
    cve_ok: Callable[[str], bool]
    post_attack_ids: set[str]
    index: Any  # object with .matches(text) -> list[str]
    keep_undated_tier1: bool = False  # keep every undated Tier-1 page
    keep_undated_tier2: bool = False  # keep every undated Tier-2 page
    strict_undated: bool = False  # old rule: drop undated pages even from date-bounded discovery
    authorship: Callable[[str], tuple[bool, str]] | None = tier1_authorship
    min_chars: int = MIN_PAGE_CHARS


def canon_cves(text: str) -> str:
    """Rewrite loose CVE spellings to CVE-YYYY-NNNN."""
    return CVE_LOOSE_RE.sub(lambda m: f"CVE-{m.group(1)}-{m.group(2)}", text)


def cve_ids(text: str) -> set[str]:
    from stage4_midtrain_lib import CVE_RE

    return {re.sub(r"[‐‑ ]", "-", m.group(0).upper()) for m in CVE_RE.finditer(canon_cves(text))}


def scrub_held_out_cves(text: str, held_out: set[str]) -> tuple[str, int]:
    """Remove every sentence that names a held-out CVE (the CveFilter scrub of
    stage4_midtrain_seeds.py, also used by scaleup_fetch_open_cti.py)."""
    from stage4_midtrain_seeds import CveFilter

    f = CveFilter(lambda c: re.sub(r"[‐‑ ]", "-", c.upper()) not in held_out)
    out = f(canon_cves(text))
    return clean_ws(out), f.sentences_removed


def check_page(page: dict[str, Any], cc: CheckContext) -> dict[str, Any]:
    """Page checks in a fixed order; the first failing check is the drop reason.

    Held-out CVEs are scrubbed sentence by sentence (the page is dropped only if less than
    ``min_chars`` of main text remains); the 13-gram whole-page drop runs after the scrub.
    An undated page is kept when it came from a discovery query bounded by the pre-cutoff
    end date (``page["date_bounded"]``) and no post-cutoff date appears in its text or URL.
    """
    from stage4_midtrain_lib import extract_ids

    tier = page["tier"]
    raw = str(page.get("text") or "")
    res: dict[str, Any] = {"key": page["key"], "url": page.get("url"), "tier": tier, "domain": page.get("domain"),
                           "provider": page.get("provider"), "raw_chars": len(raw), "ok": False, "reason": "",
                           "undated": False}

    def drop(reason: str) -> dict[str, Any]:
        res["reason"] = reason
        return res

    if tier == "tier1" and cc.authorship is not None:
        ok, note = cc.authorship(raw)
        res["authorship"] = note
        if not ok:
            return drop("tier1_not_us_gov_only")
    text = canon_cves(strip_boilerplate(raw))
    res["chars"] = len(text)
    if latin_share(text) < MIN_LATIN_SHARE:
        return drop("non_english")
    if len(text) < cc.min_chars:
        return drop("short_main_text")
    path = urllib.parse.urlsplit(str(page.get("url") or "")).path
    d = decide_date(list(page.get("provider_dates") or []), path, text, cc.cutoff)
    res.update({"date": d["date"], "date_source": d["date_source"]})
    if d["post_reason"]:
        return drop(d["post_reason"])
    if d["date"] is None:
        res["undated"] = True
        forced = cc.keep_undated_tier1 if tier == "tier1" else cc.keep_undated_tier2
        bounded = bool(page.get("date_bounded")) and not cc.strict_undated
        if not (forced or bounded):
            return drop(f"undated_{tier}")
        res["undated_kept_by"] = "flag" if forced else "date_bounded_discovery"
    if POST_TACTIC_RE.search(text) or (extract_ids(text) & cc.post_attack_ids):
        return drop("post_cutoff_attack_id")
    title = page_title(page)
    cves = cve_ids(text) | cve_ids(title)
    # A CVE that is not held out but fails cve_ok was published after the cutoff: the page
    # itself is likely post-cutoff, so it is dropped whole.
    if any(c not in cc.held_out and not cc.cve_ok(c) for c in cves):
        return drop("post_cutoff_cve")
    if cves & cc.held_out:
        text, n_rm = scrub_held_out_cves(text, cc.held_out)
        title, _ = scrub_held_out_cves(title, cc.held_out)
        res["held_out_cve_sentences_removed"] = n_rm
        res["chars"] = len(text)
        # Fail closed: any held-out ID the scrub missed drops the page.
        if (cve_ids(text) | cve_ids(title)) & cc.held_out:
            return drop("held_out_cve_residual")
        if len(text) < cc.min_chars:
            return drop("short_after_held_out_cve_scrub")
    res["title"] = title
    hits = cc.index.matches(text)
    if hits:
        res["overlap_files"] = list(hits)
        return drop("ngram_overlap_benchmark_or_test")
    res["ok"] = True
    res["reason"] = "kept"
    res["text"] = text
    return res


def make_seeds(page: dict[str, Any], chk: dict[str, Any], pre_tactics: set[str],
               post_attack_ids: set[str]) -> list[dict[str, Any]]:
    from stage4_midtrain_lib import expand_allowed, extract_ids

    tier1 = page["tier"] == "tier1"
    kind = "web_tier1" if tier1 else "web_tier2"
    pid = hashlib.sha256(page["key"].encode("utf-8")).hexdigest()[:16]
    title = chk["title"] if "title" in chk else page_title(page)  # held-out CVEs already scrubbed
    out = []
    for ci, ch in enumerate(chunk_words(chk["text"])):
        if len(ch.split()) < MIN_SEED_WORDS:
            continue
        text = f"{title}\n\n{ch}" if title else ch
        record_ids = sorted(extract_ids(text))
        allowed = expand_allowed(set(record_ids))
        allowed = {i for i in allowed if not (re.fullmatch(r"TA\d{4}", i) and i not in pre_tactics)}
        allowed -= post_attack_ids
        out.append({
            "seed_id": f"{kind}:{pid}-{ci}",
            "kind": kind,
            "source": f"web:{page.get('domain')}",
            "source_id": f"{pid}-{ci}",
            "title": title,
            "text": text,
            "own_ids": [],
            "record_ids": record_ids,
            "related_ids": [],
            "date": chk.get("date") or "",
            "license": "us_gov" if tier1 else "tier2_local_synthesis_only",
            "allowed_ids": sorted(allowed),
            "n_words": len(text.split()),
            "source_tier": "tier1" if tier1 else "tier2_synthesized",
            "url": page.get("url"),
            "provider": page.get("provider"),
        })
    return out


# ---------------------------------------------------------------------------
# Provider calls (network; tests replace ``http``)
# ---------------------------------------------------------------------------


AUTH_STOP = (401, 402, 403, 432, 433)


def _guarded(run: Run, scope: str, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    def wrapped(task: Any) -> Any:
        if not run.active(scope):
            return None
        try:
            return fn(task)
        except BudgetExceeded as exc:
            run.stop(scope, f"budget: {exc}")
            return None
    return wrapped


def run_tasks(run: Run, scope: str, tasks: list[Any], fn: Callable[[Any], Any],
              on_result: Callable[[Any], None]) -> None:
    """Run tasks in order, ``run.concurrency`` at a time; results reach ``on_result`` in the
    main thread. Stops submitting when the scope is stopped (budget, usage_missing, auth)."""
    g = _guarded(run, scope, fn)
    if run.concurrency <= 1:
        for t in tasks:
            if not run.active(scope):
                break
            r = g(t)
            if r is not None:
                on_result(r)
        return
    with ThreadPoolExecutor(max_workers=run.concurrency) as ex:
        for i in range(0, len(tasks), run.concurrency):
            if not run.active(scope):
                break
            for r in ex.map(g, tasks[i: i + run.concurrency]):
                if r is not None:
                    on_result(r)


def _ok(st: int) -> bool:
    return 200 <= st < 300


def _post(run: Run, provider: str, url: str, payload: dict[str, Any], timeout: int) -> tuple[int, Any, str]:
    """One POST under one hold. No automatic retry: a resent request could be charged again
    under the same hold. A failed call is retried by the next run (it is not marked done)."""
    try:
        st, r = http("POST", url, run.keys[provider], payload, timeout=timeout, retries=0)
        return st, r, ""
    except HttpError as exc:
        return exc.status, {}, f"http_{exc.status}"
    except (ValueError, OSError, HTTPException) as exc:  # non-JSON body, dropped connection
        return -1, {}, type(exc).__name__


def _failed(run: Run, provider: str, h: dict[str, Any], est: float, st: int, err: str) -> tuple[int, dict[str, Any]]:
    """Settle a failed call at its estimate (it may have been charged) and count the error."""
    run.ledger.settle(h, est, st, note=f"error {err or st}; estimate kept")
    run.note_status(provider, st)
    return st, {}


def tavily_call(run: Run, url: str, endpoint: str, payload: dict[str, Any], est: float, note: str,
                run_limit: float | None = None, timeout: int = 120) -> tuple[int, dict[str, Any]]:
    h = run.ledger.hold("tavily", est, endpoint, note, run_limit=run_limit)
    run.count(f"tavily{endpoint}")
    st, r, err = _post(run, "tavily", url, payload, timeout)
    if not _ok(st):
        return _failed(run, "tavily", h, est, st, err)
    run.note_status("tavily", st)
    cost = usage_credits(r)
    if cost is None:
        run.ledger.settle(h, est, st, note="usage_missing; conservative estimate recorded", usage_missing=True)
        run.stop("tavily", "usage_missing")
    else:
        run.ledger.settle(h, cost, st)
        if cost > est + EPS:
            run.stop("tavily", f"cost_above_estimate {cost} > {est}")
    return st, r if isinstance(r, dict) else {}


def firecrawl_call(run: Run, url: str, endpoint: str, payload: dict[str, Any], est: float, note: str,
                   timeout: int = 120) -> tuple[int, dict[str, Any]]:
    h = run.ledger.hold("firecrawl", est, endpoint, note)
    run.count(f"firecrawl{endpoint}")
    st, r, err = _post(run, "firecrawl", url, payload, timeout)
    if not _ok(st):
        return _failed(run, "firecrawl", h, est, st, err)
    run.note_status("firecrawl", st)
    cost = firecrawl_cost(r)
    run.ledger.settle(h, est if cost is None else cost, st, note="cost_from_estimate" if cost is None else "")
    if cost is not None and cost > est + EPS:
        run.stop("firecrawl", f"cost_above_estimate {cost} > {est}")
    return st, r if isinstance(r, dict) else {}


def linkup_call(run: Run, payload: dict[str, Any], price: float, note: str) -> tuple[int, dict[str, Any]]:
    h = run.ledger.hold("linkup", price, "/v1/search", note)
    run.count("linkup/v1/search")
    st, r, err = _post(run, "linkup", LU_SEARCH, payload, 180)
    if not _ok(st):
        return _failed(run, "linkup", h, price, st, err)
    run.note_status("linkup", st)
    cost = linkup_cost(r)
    run.ledger.settle(h, price if cost is None else cost, st, note="list_price" if cost is None else "")
    if cost is not None and cost > price + EPS:
        run.stop("linkup", f"cost_above_estimate {cost} > {price}")
    return st, r if isinstance(r, dict) else {}


def _done_status(st: int) -> bool:
    """Only a successful call is done; any error is retried by a later run."""
    return _ok(st)


def discover_maps(run: Run, tasks: list[dict[str, Any]], limit: int,
                  on_row: Callable[[dict[str, Any]], None]) -> None:
    def fn(t: dict[str, Any]) -> dict[str, Any]:
        st, r = firecrawl_call(run, FC_MAP, "/v2/map", {"url": t["listing"], "search": t["search"], "limit": limit,
                                                         "includeSubdomains": False, "sitemap": "include"},
                               FC_MAP_EST, t["call_key"])
        links = r.get("links") or (r.get("data") or {}).get("links") or [] if isinstance(r, dict) else []
        res = []
        for i, x in enumerate(links):
            u = x if isinstance(x, str) else (x.get("url") if isinstance(x, dict) else None)
            if u:
                res.append({"url": str(u), "title": str(x.get("title") or "")[:300] if isinstance(x, dict) else "",
                            "rank": i})
        return {**{k: t[k] for k in ("call_key", "provider", "target", "query_id", "query_rank")},
                "status": st, "done": _done_status(st), "results": res, "ts": now_utc()}
    run_tasks(run, "firecrawl:map", tasks, fn, on_row)


def discover_tavily(run: Run, tasks: list[dict[str, Any]], run_limit: float,
                    on_row: Callable[[dict[str, Any]], None], max_results: int = 20) -> None:
    def fn(t: dict[str, Any]) -> dict[str, Any]:
        domains = TIER1_DOMAINS if t["target"] == "tier1" else TIER2_DOMAINS
        st, r = tavily_call(run, TV_SEARCH, "/search", {
            "query": t["text"], "search_depth": "basic", "topic": "general", "max_results": max_results,
            "include_domains": domains, "end_date": TO_DATE, "include_usage": True}, TV_SEARCH_EST,
            t["call_key"], run_limit=run_limit)
        res = []
        for i, x in enumerate(r.get("results") or []):
            if isinstance(x, dict) and x.get("url"):
                res.append({"url": str(x["url"]), "title": str(x.get("title") or "")[:300],
                            "published_date": x.get("published_date"), "rank": i})
        return {**{k: t[k] for k in ("call_key", "provider", "target", "query_id", "query_rank")},
                "status": st, "done": _done_status(st), "results": res, "ts": now_utc()}
    run_tasks(run, "tavily:search", tasks, fn, on_row)


def discover_linkup(run: Run, tasks: list[dict[str, Any]], price: float,
                    on_row: Callable[[dict[str, Any]], None]) -> None:
    def fn(t: dict[str, Any]) -> dict[str, Any]:
        domains = TIER1_DOMAINS if t["target"] == "tier1" else TIER2_DOMAINS
        st, r = linkup_call(run, {"q": t["text"], "depth": "standard", "outputType": "searchResults",
                                  "toDate": TO_DATE, "includeDomains": domains}, price, t["call_key"])
        res = []
        for i, x in enumerate(r.get("results") or []):
            if isinstance(x, dict) and x.get("url") and x.get("type", "text") == "text":
                content = str(x.get("content") or "")
                res.append({"url": str(x["url"]), "title": str(x.get("name") or "")[:300], "rank": i,
                            "content": content, "content_chars": len(content)})
        return {**{k: t[k] for k in ("call_key", "provider", "target", "query_id", "query_rank")},
                "status": st, "done": _done_status(st), "results": res, "ts": now_utc()}
    run_tasks(run, "linkup:search", tasks, fn, on_row)


def fc_meta_dates(meta: dict[str, Any]) -> list[str]:
    out = []
    for k in FC_DATE_KEYS:
        v = meta.get(k)
        for x in (v if isinstance(v, list) else [v]):
            if isinstance(x, str) and x.strip():
                out.append(x.strip())
    return out


def extract_tavily(run: Run, recs: list[dict[str, Any]], on_pages: Callable[[list[dict[str, Any]],
                   list[dict[str, Any]]], None], batch: int = TV_EXTRACT_BATCH) -> None:
    batches = [recs[i: i + batch] for i in range(0, len(recs), batch)]

    def fn(b: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
        st, r = tavily_call(run, TV_EXTRACT, "/extract", {
            "urls": [x["url"] for x in b], "extract_depth": "basic", "format": "markdown", "include_usage": True},
            tavily_extract_est(len(b)), f"{len(b)} urls", timeout=180)
        return b, st, r

    def handle(res: tuple[list[dict[str, Any]], int, dict[str, Any]]) -> None:
        b, st, r = res
        if not _ok(st):
            return  # the whole call failed: no attempt is recorded, the batch stays queued
        by_key = {x["key"]: x for x in b}
        got: dict[str, dict[str, Any]] = {}
        for x in r.get("results") or []:
            if not isinstance(x, dict):
                continue
            nu = normalise_url(str(x.get("url") or ""))
            k = nu.key if nu else None
            if k not in by_key:
                left = [kk for kk in by_key if kk not in got]
                k = left[0] if len(left) == 1 else None
            if k is None:
                continue
            got[k] = x
        pages, attempts = [], []
        for k, rec in by_key.items():
            x = got.get(k)
            text = str((x or {}).get("raw_content") or "")
            if text:
                pages.append(page_record(rec, "tavily_extract", text, []))
            attempts.append({"key": k, "provider": "tavily_extract", "status": st,
                             "result": "ok" if len(text) >= MIN_PAGE_CHARS else ("short" if text else "failed"),
                             "chars": len(text), "ts": now_utc()})
        on_pages(pages, attempts)
    run_tasks(run, "tavily:extract", batches, fn, handle)


def extract_firecrawl(run: Run, recs: list[dict[str, Any]],
                      on_pages: Callable[[list[dict[str, Any]], list[dict[str, Any]]], None]) -> None:
    def fn(rec: dict[str, Any]) -> tuple[dict[str, Any], int, dict[str, Any]]:
        st, r = firecrawl_call(run, FC_SCRAPE, "/v2/scrape", {"url": rec["url"], "formats": ["markdown"],
                                                               "onlyMainContent": True, "timeout": 30000},
                               FC_SCRAPE_EST, rec["url"])
        return rec, st, r

    def handle(res: tuple[dict[str, Any], int, dict[str, Any]]) -> None:
        rec, st, r = res
        if not _ok(st):
            return  # failed call: no attempt recorded, the page stays eligible
        data = r.get("data") if isinstance(r.get("data"), dict) else {}
        meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
        text = str(data.get("markdown") or "")
        pages = [page_record(rec, "firecrawl_scrape", text, fc_meta_dates(meta),
                             title=str(meta.get("title") or ""))] if text else []
        on_pages(pages, [{"key": rec["key"], "provider": "firecrawl_scrape", "status": st,
                          "result": "ok" if len(text) >= MIN_PAGE_CHARS else ("short" if text else "failed"),
                          "chars": len(text), "ts": now_utc()}])
    run_tasks(run, "firecrawl:scrape", recs, fn, handle)


def page_record(rec: dict[str, Any], provider: str, text: str, extra_dates: list[str],
                title: str = "") -> dict[str, Any]:
    return {"key": rec["key"], "url": rec["url"], "tier": rec["tier"], "domain": rec["domain"],
            "provider": provider, "title": title or rec.get("title") or "", "text": text, "chars": len(text),
            "provider_dates": [d for d in (rec.get("published_dates") or []) if d] + extra_dates,
            "fetched_utc": now_utc()}


# ---------------------------------------------------------------------------
# Catalog loading (local files, no network)
# ---------------------------------------------------------------------------


def attack_ids(path: Path) -> tuple[set[str], set[str]]:
    """(all ATT&CK IDs, tactic IDs) of one bundle, revoked and deprecated objects included."""
    ids: set[str] = set()
    tactics: set[str] = set()
    for o in json.loads(path.read_text(encoding="utf-8"))["objects"]:
        for ref in o.get("external_references", []) or []:
            if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
                eid = str(ref["external_id"]).upper()
                ids.add(eid)
                if o.get("type") == "x-mitre-tactic":
                    tactics.add(eid)
    return ids, tactics


def load_context(args: argparse.Namespace) -> dict[str, Any]:
    """Held-out CVE union, cve_ok, ATT&CK ID sets and train-side catalog entries, found the
    way scaleup_fetch_open_cti.py and stage4_midtrain_seeds.py find them."""
    import xml.etree.ElementTree as ET

    from stage4_midtrain_seeds import inactive, mitre_id, scan_frozen, submission_date

    from cybercti.catalogs.capec import _local_tag
    from cybercti.data.config import GenContext, load_data_config
    from cybercti.data.nvd import load_corpus

    t0 = time.time()
    cfg = load_data_config()
    ctx = GenContext.from_config(cfg, cutoff_date=CUTOFF, seed=args.seed)
    print(f"[{time.time() - t0:.0f}s] scanning frozen Stage 3 files", flush=True)
    frozen = scan_frozen(args.tasks_dir, args.benchmarks_dir)
    corpus = load_corpus(ctx)
    deny = frozen["deny"]
    deny_cves = {k[4:] for k in deny if k.startswith("cve:")}
    held_out = {c.upper() for c in deny_cves | frozen["named_cves_test"] | frozen["named_cves_bench"]}

    def cve_ok(cve: str) -> bool:
        cve = re.sub(r"[\u2010\u2011 ]", "-", cve.upper())
        parts = cve.split("-")
        if len(parts) != 3 or not parts[1].isdigit():
            return False
        if cve in held_out:
            return False
        rec = corpus.nvd.records.get(cve)
        if rec is not None:
            return rec.published < CUTOFF
        return int(parts[1]) < int(CUTOFF[:4])

    cat = ctx.catalog_dir
    pre_bundle = args.pre_bundle or cat / "attack" / "enterprise-attack-17.1.json"
    pre_ids, pre_tactics = attack_ids(pre_bundle)
    later: set[str] = set()
    for p in sorted((cat / "attack").glob("enterprise-attack*.json")):
        if p.resolve() != pre_bundle.resolve():
            later |= attack_ids(p)[0]
    post_ids = later - pre_ids

    objs = json.loads(pre_bundle.read_text(encoding="utf-8"))["objects"]
    groups, techniques, software, campaigns = [], [], [], []
    tech_names = {}
    for o in objs:
        if o.get("type") == "attack-pattern" and not inactive(o):
            tid = mitre_id(o)
            if tid and tid.startswith("T"):
                tech_names[tid] = str(o.get("name") or "")
    for o in objs:
        if inactive(o):
            continue
        oid = mitre_id(o)
        if not oid:
            continue
        if o.get("type") == "intrusion-set":
            groups.append((oid, str(o.get("name") or ""), [str(a) for a in o.get("aliases") or []]))
        elif o.get("type") == "attack-pattern" and oid in tech_names:
            parent = tech_names.get(oid.split(".")[0]) if "." in oid else None
            techniques.append((oid, tech_names[oid], parent))
        elif o.get("type") in ("malware", "tool") and oid.startswith("S"):
            software.append((oid, str(o.get("name") or ""), [str(a) for a in o.get("x_mitre_aliases") or []],
                             str(o["type"])))
        elif o.get("type") == "campaign" and oid.startswith("C"):
            campaigns.append((oid, str(o.get("name") or ""), [str(a) for a in o.get("aliases") or []]))

    # CAPEC entries used for training: the four conditions of build_cwe_capec.
    capecs = []
    for e in ET.parse(cat / "capec" / "capec_latest.xml").getroot().iter():
        if _local_tag(e.tag) != "Attack_Pattern" or not e.attrib.get("ID"):
            continue
        cid = f"CAPEC-{int(e.attrib['ID'])}"
        if e.attrib.get("Status", "") in ("Deprecated", "Obsolete"):
            continue
        if ctx.split_for(cid, None) != "train" or f"capec:{cid}" in deny:
            continue
        sd = submission_date(e)
        if sd and sd >= CUTOFF:
            continue
        capecs.append((cid, e.attrib.get("Name", "")))
    # CWE weaknesses used for training (cwe_weakness seeds of build_cwe_capec).
    cwes = []
    for e in ET.parse(cat / "cwe" / "cwec_latest.xml").getroot().iter():
        if _local_tag(e.tag) != "Weakness" or not e.attrib.get("ID"):
            continue
        if e.attrib.get("Status", "") in ("Deprecated", "Obsolete"):
            continue
        sd = submission_date(e)
        if not sd or sd >= CUTOFF:
            continue
        cwes.append((f"CWE-{int(e.attrib['ID'])}", e.attrib.get("Name", "")))
    # Pre-cutoff KEV or CTID CVEs, minus the held-out union.
    kev = {c.upper(): d for c, d in corpus.kev.items()}
    cand = {c for c, d in kev.items() if d and d < CUTOFF} | {c.upper() for c in corpus.ctid.labels}
    cves = []
    for c in sorted(cand):
        if c not in corpus.nvd.records or not cve_ok(c):
            continue
        if corpus.cve_date(c) >= CUTOFF:
            continue
        cves.append((c, bool(kev.get(c)) and kev[c] < CUTOFF))
    # Why pre-cutoff KEV CVEs are not in ``cves`` (all of them are already candidates).
    kev_why: Counter[str] = Counter()
    base = {c for c, _ in cves}
    for c, d in kev.items():
        if not d or d >= CUTOFF:
            kev_why["added_on_or_after_cutoff"] += 1
        elif c in base:
            kev_why["in_cve_queries"] += 1
        elif c in held_out:
            kev_why["held_out"] += 1
        elif c not in corpus.nvd.records:
            kev_why["not_in_nvd_records"] += 1
        else:
            kev_why["other_gate"] += 1
    # Second block: train-side CVEs (keys of the clean train files of the CVE tasks) outside
    # ``cves``, through the same gates. First the CVEs with NVD references that pass the URL
    # filter (a whitelisted vendor CTI or US government page; kind cve_cti), most first, then
    # the CVEs with the most NVD references (kind cve_top), up to --extra-cve-cap in all.
    train_cves = {k[4:].upper() for keys in frozen["train"].values() for k in keys if k.startswith("cve:")}
    pool = sorted(c for c in train_cves - base
                  if c in corpus.nvd.records and cve_ok(c) and corpus.cve_date(c) < CUTOFF)
    refs = nvd_reference_counts(ctx.source_dir("nvd"), set(pool))
    counts = {c: (refs.get(c, (0, 0, 0))[0] + refs.get(c, (0, 0, 0))[1], refs.get(c, (0, 0, 0))[2]) for c in pool}
    ranked = sorted(pool, key=lambda c: (-counts[c][0], -counts[c][1], stable_int(f"{args.seed}:cve_train:{c}")))
    cves_train = [(c, *counts[c]) for c in ranked[: max(0, args.extra_cve_cap)]]
    cve_train_stats = {
        "train_side_cves": len(train_cves), "pool_after_gates": len(pool),
        "pool_with_whitelisted_ref": sum(1 for c in pool if counts[c][0] > 0),
        "pool_with_tier1_ref": sum(1 for c in pool if refs.get(c, (0, 0, 0))[0] > 0),
        "selected": len(cves_train), "selected_cve_cti": sum(1 for x in cves_train if x[1] > 0),
        "selected_cve_top": sum(1 for x in cves_train if x[1] == 0),
        "all_refs_at_cap": cves_train[-1][2] if cves_train else None,
        "kev_pre_cutoff_not_in_cve_queries": dict(kev_why),
    }
    print(f"[{time.time() - t0:.0f}s] catalogs: {len(groups)} groups, {len(techniques)} techniques, "
          f"{len(cves)} CVEs, {len(capecs)} CAPEC, {len(cwes)} CWE, {len(software)} software, "
          f"{len(campaigns)} campaigns, {len(cves_train)} train-side CVEs; held-out CVEs {len(held_out)}; "
          f"cve_train {json.dumps(cve_train_stats)}", flush=True)
    return {"ctx": ctx, "held_out": held_out, "cve_ok": cve_ok, "pre_tactics": pre_tactics,
            "post_attack_ids": post_ids, "pre_bundle": str(pre_bundle), "cve_train_stats": cve_train_stats,
            "entries": {"groups": groups, "techniques": techniques, "cves": cves, "capecs": capecs, "cwes": cwes,
                        "software": software, "campaigns": campaigns, "cves_train": cves_train}}


def nvd_reference_counts(nvd_dir: Path, wanted: set[str]) -> dict[str, tuple[int, int, int]]:
    """(Tier-1 references, Tier-2 references, all references) per wanted CVE, read from the
    NVD feeds. A Tier-1 or Tier-2 reference is a distinct URL key that passes ``classify_url``."""
    import gzip

    from cybercti.data.nvd import nvd_feed_paths

    out: dict[str, tuple[int, int, int]] = {}
    for path in nvd_feed_paths(nvd_dir):
        data = json.loads(gzip.decompress(path.read_bytes()))
        for vuln in data.get("vulnerabilities", []):
            cve = vuln.get("cve", {})
            cid = str(cve.get("id", "")).upper()
            if cid not in wanted:
                continue
            keys: dict[str, str | None] = {}
            for ref in cve.get("references", []) or []:
                cls = classify_url(str(ref.get("url") or ""))
                keys.setdefault(cls["key"], cls["tier"] if cls["keep"] else None)
            tiers = Counter(keys.values())
            out[cid] = (tiers["tier1"], tiers["tier2"], len(keys))
        del data
    return out


def cisa_aa_keys(path: Path) -> set[str]:
    keys = set()
    for a in read_jsonl(path):
        nu = normalise_url(str(a.get("url") or ""))
        if nu:
            keys.add(nu.key)
    return keys


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


# Discovery calls that carry the pre-cutoff end date (Tavily end_date, Linkup toDate). The
# pilot's module B used Tavily search with end_date too; Firecrawl map has no date bound.
DATE_BOUNDED_PROVIDERS = {"tavily", "linkup"}


def collect_candidates(discovery: list[dict[str, Any]], pilot_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in discovery:
        for x in row.get("results") or []:
            out.append({"url": x["url"], "provider": row["provider"], "target": row.get("target"),
                        "query_id": row.get("query_id"), "query_rank": row.get("query_rank", 0),
                        "rank": x.get("rank", 0), "title": x.get("title") or "",
                        "published_date": x.get("published_date"), "content_chars": x.get("content_chars", 0),
                        "date_bounded": row["provider"] in DATE_BOUNDED_PROVIDERS})
    for i, d in enumerate(pilot_docs):
        if d.get("url"):
            out.append({"url": d["url"], "provider": "pilot", "target": None, "query_id": "pilot",
                        "query_rank": -2, "rank": i, "title": "", "published_date": None, "content_chars": 0,
                        "date_bounded": d.get("module") == "B"})
    return out


def url_filter(candidates: list[dict[str, Any]], exclude_keys: set[str],
               cutoff: str = CUTOFF) -> tuple[dict[str, dict[str, Any]], Counter[str]]:
    """Normalise, dedupe and filter candidate URLs (no paid call). Returns one record per key."""
    stats: Counter[str] = Counter()
    by_key: dict[str, dict[str, Any]] = {}
    for c in sorted(candidates, key=lambda c: (c["query_rank"], c["rank"], c["url"])):
        stats["candidates"] += 1
        stats[f"candidates_from:{c['provider']}"] += 1
        cls = classify_url(c["url"], exclude_keys, cutoff)
        key = cls["key"]
        kind = str(c.get("query_id") or "").split(":")[0]
        if key in by_key:
            stats["duplicate_url"] += 1
            rec = by_key[key]
            rec["providers"] = sorted(set(rec["providers"]) | {c["provider"]})
            rec["hits"].append((kind, c["rank"]))
            if c.get("published_date") and c["published_date"] not in rec["published_dates"]:
                rec["published_dates"].append(c["published_date"])
            if not rec.get("title") and c.get("title"):
                rec["title"] = c["title"]
            rec["date_bounded"] = rec["date_bounded"] or bool(c.get("date_bounded"))
            continue
        cls.update({"priority": [c["query_rank"], c["rank"]], "providers": [c["provider"]],
                    "first_query": c.get("query_id"), "hits": [(kind, c["rank"])],
                    "published_dates": [c["published_date"]] if c.get("published_date") else [],
                    "title": c.get("title") or "", "date_bounded": bool(c.get("date_bounded"))})
        by_key[key] = cls
        stats[f"url_{cls['reason']}"] += 1
    stats["unique_urls"] = len(by_key)
    stats["kept_urls"] = sum(1 for r in by_key.values() if r["keep"])
    return by_key, stats


def best_pages(pages: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for p in pages:
        k = p["key"]
        if k not in best or len(p.get("text") or "") > len(best[k].get("text") or ""):
            best[k] = p
    return best


def plan_calls(n_maps: int, n_tv: int, n_lu: int, queued_urls: int, ledger: SpendLedger,
               args: argparse.Namespace) -> dict[str, Any]:
    """Planned calls and cost for this run, from the tranche caps and what is still pending."""
    fc = ledger.headroom("firecrawl")
    tv = ledger.headroom("tavily")
    lu = ledger.headroom("linkup")
    maps = min(n_maps, int(fc // FC_MAP_EST))
    tv_search = min(n_tv, math.floor(args.tv_discovery_share * tv / TV_SEARCH_EST + EPS))
    tv_left = tv - tv_search * TV_SEARCH_EST
    batch_cost = tavily_extract_est(TV_EXTRACT_BATCH)
    tv_batches = int(tv_left // batch_cost)
    lu_search = min(n_lu, math.floor(lu / args.linkup_usd_per_search + EPS))
    return {
        "headroom": {"firecrawl": fc, "tavily": tv, "linkup_usd": round(lu, 4)},
        "pending_discovery_calls": {"firecrawl_map": n_maps, "tavily_search": n_tv, "linkup_search": n_lu},
        "urls_already_queued_for_extraction": queued_urls,
        "planned": {
            "firecrawl_map_calls": maps,
            "firecrawl_map_credits": maps * FC_MAP_EST,
            "firecrawl_fallback_scrapes_max": int((fc - maps * FC_MAP_EST) // FC_SCRAPE_EST),
            "tavily_search_calls": tv_search,
            "tavily_search_credits": tv_search * TV_SEARCH_EST,
            "tavily_extract_batches_max": tv_batches,
            "tavily_extract_urls_max": tv_batches * TV_EXTRACT_BATCH,
            "tavily_extract_credits_max": tv_batches * batch_cost,
            "linkup_search_calls": lu_search,
            "linkup_usd": round(lu_search * args.linkup_usd_per_search, 4),
        },
        "assumptions": {
            "tavily_search_credits_per_call": TV_SEARCH_EST,
            "tavily_extract_credits_per_20_urls": batch_cost,
            "tavily_discovery_share_of_tranche": args.tv_discovery_share,
            "linkup_usd_per_search": args.linkup_usd_per_search,
            "firecrawl_credits_per_map_or_scrape": FC_MAP_EST,
            "note": ("extraction counts are upper bounds: they assume discovery yields enough new "
                     "whitelisted URLs; the Firecrawl fallback only runs for high-priority pages under "
                     f"{MIN_PAGE_CHARS} characters"),
        },
    }


def run_full(args: argparse.Namespace) -> int:
    t0 = time.time()
    out: Path = args.out_dir
    raw = out / RAW_DIR
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    for s in stages:
        if s not in ("discover", "filter", "extract", "check", "seeds"):
            raise SystemExit(f"unknown stage {s}")
    for name in ("fc_cap", "tv_cap", "lu_cap_usd"):
        if getattr(args, name) is None:
            raise SystemExit("--mode full needs the tranche caps --fc-cap, --tv-cap and --lu-cap-usd")
    caps = {"firecrawl": args.firecrawl_cap, "tavily": args.tavily_cap, "linkup": args.linkup_usd_cap}
    run_caps = {"firecrawl": args.fc_cap, "tavily": args.tv_cap, "linkup": args.lu_cap_usd}
    ledger = SpendLedger(out / "credits_ledger.jsonl", caps, run_caps)

    kinds = None if args.query_kinds == "all" else [k.strip() for k in args.query_kinds.split(",") if k.strip()]
    if kinds is not None and (not kinds or set(kinds) - set(QUERY_KIND_ORDER)):
        raise SystemExit(f"--query-kinds: 'all' or a comma list of {','.join(QUERY_KIND_ORDER)}")
    lc = load_context(args)
    queries = build_queries(**lc["entries"], held_out=lc["held_out"], seed=args.seed, max_queries=args.max_queries,
                            kinds=kinds)
    assert not any(q["kind"] in CVE_KINDS and q["entity_id"] in lc["held_out"] for q in queries)
    write_jsonl(out / "queries.jsonl", queries)
    disc_rows = read_jsonl(raw / "discovery.jsonl")
    done = {r["call_key"] for r in disc_rows if r.get("done")}
    tasks = [t for t in discovery_tasks(queries) if t["call_key"] not in done]
    maps = [t for t in map_tasks() if t["call_key"] not in done]
    tv_tasks = [t for t in tasks if t["provider"] == "tavily"]
    lu_tasks = [t for t in tasks if t["provider"] == "linkup"]
    pages_all = read_jsonl(raw / "pages.jsonl")
    attempts = read_jsonl(raw / "extract_attempts.jsonl")
    queued = 0
    if disc_rows:
        urls0, _ = url_filter(collect_candidates(disc_rows, []), set())
        have = {p["key"] for p in pages_all} | {a["key"] for a in attempts}
        queued = sum(1 for r in urls0.values() if r["keep"] and r["key"] not in have)
    plan = plan_calls(len(maps), len(tv_tasks), len(lu_tasks), queued, ledger, args)
    plan.update({"queries": len(queries), "queries_by_kind": dict(Counter(q["kind"] for q in queries)),
                 "pending_tavily_search_by_kind_target": dict(sorted(Counter(
                     f"{t['query_id'].split(':')[0]}:{t['target']}" for t in tv_tasks).items())),
                 "query_kinds": args.query_kinds,
                 "cve_train_selection": lc.get("cve_train_stats"),
                 "catalog_entries": {k: len(v) for k, v in lc["entries"].items()},
                 "held_out_cves": len(lc["held_out"]), "tranche_caps": run_caps, "provider_caps": caps,
                 "ledger_used": {k: round(v, 4) for k, v in ledger.used.items()}})
    if args.dry_run:
        (out / "dry_run_plan.json").write_text(json.dumps(plan, indent=1))
        print(json.dumps(plan, indent=1), flush=True)
        return 0

    raw.mkdir(parents=True, exist_ok=True)
    env = {"firecrawl": "FIRECRAWL_API_KEY", "tavily": "TAVILY_API_KEY", "linkup": "LINKUP_API_KEY"}
    keys = {p: os.environ.get(v, "") for p, v in env.items()}
    run = Run(ledger, keys, concurrency=args.concurrency, max_consecutive_errors=args.max_consecutive_errors)
    for p, k in keys.items():
        if not k:
            run.stop(p, "missing_key")
    if ledger.flags["tavily"]["usage_missing"] and not args.ack_tavily_usage_missing:
        run.stop("tavily", "usage_missing_in_ledger (pass --ack-tavily-usage-missing after checking)")
    rep: dict[str, Any] = {"mode": "full", "run_id": ledger.run_id, "started_utc": now_utc(), "stages": stages,
                           "plan": plan, "args": {k: str(v) for k, v in vars(args).items()}}

    def on_disc(row: dict[str, Any]) -> None:
        append_jsonl(raw / "discovery.jsonl", [row])
        disc_rows.append(row)

    # 1. discover
    if "discover" in stages:
        discover_maps(run, maps, args.map_limit, on_disc)
        tv_limit = args.tv_discovery_share * min(run_caps["tavily"], caps["tavily"] - ledger.used_at_start["tavily"])
        discover_tavily(run, tv_tasks, tv_limit, on_disc)
        discover_linkup(run, lu_tasks, args.linkup_usd_per_search, on_disc)
        print(f"[{time.time() - t0:.0f}s] discovery done; calls {dict(run.calls)}", flush=True)

    # 2. url filter (no paid call)
    pilot_docs = [d for d in read_jsonl(args.pilot_docs) if d.get("module") in ("A", "B")] \
        if args.pilot_docs and args.pilot_docs.exists() else []
    aa_path = args.cisa_advisories or lc["ctx"].raw_dir / "sources" / "cisa_advisories" / "advisories.jsonl"
    exclude = cisa_aa_keys(aa_path)
    urls, ustats = url_filter(collect_candidates(disc_rows, pilot_docs), exclude)
    rep["url_filter"] = dict(sorted(ustats.items()))
    rep["cisa_aa_excluded_keys"] = len(exclude)
    if "filter" in stages or "extract" in stages:
        write_jsonl(out / "urls.jsonl", ({k: v for k, v in r.items() if k != "title"} for r in
                                         sorted(urls.values(), key=lambda r: r["key"])))

    # Pilot pages are imported once (no new spend).
    have = {p["key"] for p in pages_all}
    imp = []
    for d in pilot_docs:
        cls = classify_url(d["url"], exclude)
        if cls["keep"] and cls["key"] not in have and cls["key"] in urls:
            prov = "pilot_firecrawl" if d.get("module") == "A" else "pilot_tavily"
            imp.append(page_record(urls[cls["key"]], prov, str(d.get("text") or ""), []))
            have.add(cls["key"])
    if imp:
        append_jsonl(raw / "pages.jsonl", imp)
        pages_all += imp

    # 3. extract
    ext: Counter[str] = Counter()
    if "extract" in stages:
        tried = {(a["key"], a["provider"]) for a in attempts}
        lu_content: dict[str, str] = {}
        for row in disc_rows:
            if row["provider"] != "linkup":
                continue
            for x in row.get("results") or []:
                nu = normalise_url(x["url"])
                if nu and len(x.get("content") or "") > len(lu_content.get(nu.key, "")):
                    lu_content[nu.key] = x["content"]
        queue = sorted((r for r in urls.values() if r["keep"] and r["key"] not in have),
                       key=lambda r: (r["priority"], r["key"]))
        direct = []
        for r in queue:
            c = lu_content.get(r["key"], "")
            if len(c) >= args.linkup_direct_min_chars:
                direct.append(page_record(r, "linkup_content", c, []))
        if direct:
            append_jsonl(raw / "pages.jsonl", direct)
            pages_all += direct
            have |= {p["key"] for p in direct}
            ext["linkup_content_used_directly"] += len(direct)
        tv_queue = [r for r in queue if r["key"] not in have
                    and (args.retry_failed_extracts or (r["key"], "tavily_extract") not in tried)]
        ext["tavily_extract_queue"] = len(tv_queue)

        def on_pages(pages: list[dict[str, Any]], atts: list[dict[str, Any]]) -> None:
            append_jsonl(raw / "pages.jsonl", pages)
            append_jsonl(raw / "extract_attempts.jsonl", atts)
            pages_all.extend(pages)
            attempts.extend(atts)
            for a in atts:
                ext[f"{a['provider']}:{a['result']}"] += 1

        extract_tavily(run, tv_queue, on_pages)
        best = best_pages(pages_all)
        tried = {(a["key"], a["provider"]) for a in attempts}
        fb = [r for r in sorted(urls.values(), key=lambda r: (r["priority"], r["key"]))
              if r["keep"] and is_high_priority(r) and not r["url"].lower().endswith(".pdf")
              and (r["key"], "tavily_extract") in tried and (r["key"], "firecrawl_scrape") not in tried
              and len((best.get(r["key"]) or {}).get("text") or "") < MIN_PAGE_CHARS]
        ext["firecrawl_fallback_queue"] = len(fb)
        extract_firecrawl(run, fb, on_pages)
        print(f"[{time.time() - t0:.0f}s] extraction done; {dict(ext)}", flush=True)
    rep["extract"] = dict(sorted(ext.items()))
    rep["stopped"] = dict(run.stopped)
    rep["calls_this_run"] = dict(run.calls)
    rep["errors_this_run"] = dict(run.errors)

    # 4. page checks and 5. seeds (no paid call)
    if "check" in stages or "seeds" in stages:
        from stage4_midtrain_lib import NgramIndex, against_paths, catalog_label_ngrams

        print(f"[{time.time() - t0:.0f}s] building 13-gram index", flush=True)
        index = NgramIndex(against_paths(args.benchmarks_dir, args.tasks_dir), workers=args.workers,
                           exclude=catalog_label_ngrams(lc["ctx"].catalog_dir))
        cc = CheckContext(cutoff=CUTOFF, held_out=lc["held_out"], cve_ok=lc["cve_ok"],
                          post_attack_ids=lc["post_attack_ids"], index=index,
                          keep_undated_tier1=args.keep_undated_tier1, keep_undated_tier2=args.keep_undated_tier2,
                          strict_undated=args.strict_undated)
        best = best_pages(pages_all)
        checks, undated, seeds = [], [], []
        seen_text: set[str] = set()
        for key in sorted(k for k, r in urls.items() if r["keep"]):
            page = best.get(key)
            if page is None:
                continue
            # Dates found by discovery in any run (Tavily published_date) are merged at check time.
            dates = list(dict.fromkeys(list(page.get("provider_dates") or []) + urls[key]["published_dates"]))
            page = {**page, "tier": urls[key]["tier"], "domain": urls[key]["domain"], "provider_dates": dates,
                    "date_bounded": urls[key].get("date_bounded", False)}
            chk = check_page(page, cc)
            if chk["ok"]:
                h = norm_key(chk["text"])
                if h in seen_text:
                    chk.update({"ok": False, "reason": "duplicate_text"})
                seen_text.add(h)
            if chk["undated"]:
                undated.append({k: chk.get(k) for k in ("key", "url", "tier", "domain", "provider", "chars",
                                                         "reason", "undated_kept_by")})
            if chk["ok"]:
                seeds.extend(make_seeds(page, chk, lc["pre_tactics"], lc["post_attack_ids"]))
            # No page text or title at the top level (Tier-2 text stays in raw_local_never_publish).
            checks.append({k: v for k, v in chk.items() if k not in ("text", "title")})
        write_jsonl(out / "page_checks.jsonl", checks)
        write_jsonl(out / "undated_pages.jsonl", undated)
        seeds.sort(key=lambda r: r["seed_id"])
        assert all(s["kind"] == "web_tier1" or s["source_tier"] == "tier2_synthesized" for s in seeds)
        raw.mkdir(parents=True, exist_ok=True)
        write_jsonl(raw / "seeds.jsonl", seeds)
        write_jsonl(raw / "seeds_tier2.jsonl", (s for s in seeds if s["kind"] == "web_tier2"))
        write_jsonl(out / "seeds_tier1.jsonl", (s for s in seeds if s["kind"] == "web_tier1"))
        rep.update(summarise(urls, pages_all, checks, seeds, ledger))
    rep["spend"] = {p: {"ledger_total": round(ledger.used[p], 4), "this_run": round(ledger.run_used[p], 4),
                        "provider_cap": caps[p], "tranche_cap": run_caps[p]} for p in caps}
    rep["ledger_flags"] = {p: dict(v) for p, v in ledger.flags.items()}
    rep["finished_utc"] = now_utc()
    rep["seconds"] = round(time.time() - t0, 1)
    from stage4_midtrain_lib import git_state

    rep["git"] = git_state(Path(__file__).resolve().parent.parent)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    (out / "report.md").write_text(report_md(rep), encoding="utf-8")
    append_jsonl(out / "runs.jsonl", [{"run_id": ledger.run_id, "finished_utc": rep["finished_utc"],
                                       "stages": stages, "spend": rep["spend"], "stopped": rep["stopped"],
                                       "calls": rep["calls_this_run"], "errors": rep["errors_this_run"]}])
    print(json.dumps({"spend": rep["spend"], "stopped": rep["stopped"], "seeds": rep.get("seeds_by_kind")},
                     indent=1), flush=True)
    return 0


def summarise(urls: dict[str, dict[str, Any]], pages: list[dict[str, Any]], checks: list[dict[str, Any]],
              seeds: list[dict[str, Any]], ledger: SpendLedger) -> dict[str, Any]:
    """Counts per stage, reason, domain and provider (no page text)."""
    dom: dict[str, Counter[str]] = defaultdict(Counter)
    for r in urls.values():
        d = r.get("domain") or "other"
        dom[d]["unique_urls"] += 1
        dom[d]["kept_urls"] += int(r["keep"])
    for p in best_pages(pages).values():
        dom[p.get("domain") or "other"]["extracted_pages"] += 1
    reasons: Counter[str] = Counter(c["reason"] for c in checks)
    by_tier: dict[str, Counter[str]] = defaultdict(Counter)
    by_prov: dict[str, Counter[str]] = defaultdict(Counter)
    overlap_files: Counter[str] = Counter()
    scrub: Counter[str] = Counter()
    kept_undated: dict[str, Counter[str]] = defaultdict(Counter)
    for c in checks:
        d = c.get("domain") or "other"
        by_tier[c["tier"]][c["reason"]] += 1
        by_prov[c.get("provider") or "?"][c["reason"]] += 1
        dom[d]["kept_pages" if c["ok"] else "dropped_pages"] += 1
        for f in c.get("overlap_files") or []:
            overlap_files[f] += 1
        n = c.get("held_out_cve_sentences_removed", 0)
        if n:
            scrub["pages_scrubbed"] += 1
            scrub["sentences_removed"] += n
            scrub["pages_kept_after_scrub"] += int(c["ok"])
            scrub["pages_short_after_scrub"] += int(c["reason"] == "short_after_held_out_cve_scrub")
        scrub["pages_residual_held_out_cve"] += int(c["reason"] == "held_out_cve_residual")
        if c["ok"] and c.get("undated"):
            kept_undated[d][c.get("undated_kept_by") or "?"] += 1
            dom[d]["kept_undated_pages"] += 1
    kept_pages = sum(1 for c in checks if c["ok"])
    kept_t1 = sum(1 for c in checks if c["ok"] and c["tier"] == "tier1")
    kept_t2 = kept_pages - kept_t1
    credits = {p: round(ledger.used[p], 4) for p in ledger.used}
    per_credit = {
        f"kept_pages_per_{p}_{'usd' if p == 'linkup' else 'credit'}":
            (round(kept_pages / credits[p], 4) if credits[p] > 0 else None) for p in credits}
    kinds = Counter(s["kind"] for s in seeds)
    words = Counter()
    for s in seeds:
        words[s["kind"]] += s["n_words"]
    return {
        "pages_checked": len(checks),
        "page_check_reasons": dict(reasons.most_common()),
        "page_check_reasons_by_tier": {k: dict(v) for k, v in sorted(by_tier.items())},
        "page_check_reasons_by_provider": {k: dict(v) for k, v in sorted(by_prov.items())},
        "overlap_files": dict(overlap_files.most_common()),
        "date_sources_of_kept": dict(Counter(c.get("date_source") for c in checks if c["ok"])),
        "undated_pages": sum(1 for c in checks if c["undated"]),
        "kept_undated_pages": sum(1 for c in checks if c["undated"] and c["ok"]),
        "kept_undated_by_domain": {k: dict(v) for k, v in sorted(kept_undated.items())},
        "held_out_cve_scrub": dict(scrub),
        "kept_pages": kept_pages, "kept_pages_tier1": kept_t1, "kept_pages_tier2": kept_t2,
        "per_domain": {k: dict(v) for k, v in sorted(dom.items())},
        "kept_pages_per_credit_lifetime": per_credit,
        "seeds_by_kind": dict(kinds), "seed_words_by_kind": dict(words), "seeds_total": len(seeds),
    }


def report_md(rep: dict[str, Any]) -> str:
    """Counts only. No page text, titles or snippets (Tier-2 text never leaves raw_local_never_publish)."""
    md = ["# Web CTI collection (scale-up v2, Track 3), full mode", "",
          f"Run {rep['run_id']}, stages {', '.join(rep['stages'])}, cutoff {CUTOFF}.", "", "## Spend", "",
          "| Provider | Ledger total | This run | Tranche cap | Provider cap |", "| --- | --- | --- | --- | --- |"]
    for p, s in rep["spend"].items():
        md.append(f"| {p} | {s['ledger_total']} | {s['this_run']} | {s['tranche_cap']} | {s['provider_cap']} |")
    md += ["", f"Stopped scopes: {json.dumps(rep.get('stopped', {}))}", "",
           f"Calls this run: {json.dumps(rep.get('calls_this_run', {}))}", "",
           f"Errors this run: {json.dumps(rep.get('errors_this_run', {}))}", ""]
    for title, key in (("URL filter", "url_filter"), ("Extraction", "extract"),
                       ("Page checks by reason", "page_check_reasons"),
                       ("Page checks by tier", "page_check_reasons_by_tier"),
                       ("Page checks by provider", "page_check_reasons_by_provider"),
                       ("13-gram overlap files", "overlap_files"),
                       ("Date sources of kept pages", "date_sources_of_kept"),
                       ("Held-out CVE sentence scrub", "held_out_cve_scrub"),
                       ("Kept undated pages by domain", "kept_undated_by_domain"),
                       ("Kept pages per credit (lifetime ledger)", "kept_pages_per_credit_lifetime")):
        if key in rep:
            md += [f"## {title}", "", "```", json.dumps(rep[key], indent=1), "```", ""]
    if "per_domain" in rep:
        md += ["## Per domain", "",
               "| Domain | Unique URLs | Kept URLs | Extracted | Kept pages | Kept undated | Dropped pages |",
               "| --- | --- | --- | --- | --- | --- | --- |"]
        for d, c in rep["per_domain"].items():
            md.append(f"| {d} | {c.get('unique_urls', 0)} | {c.get('kept_urls', 0)} | {c.get('extracted_pages', 0)} "
                      f"| {c.get('kept_pages', 0)} | {c.get('kept_undated_pages', 0)} | {c.get('dropped_pages', 0)} |")
        md.append("")
    if "seeds_by_kind" in rep:
        md += ["## Seeds", "", (f"Kept pages {rep['kept_pages']} (Tier-1 {rep['kept_pages_tier1']}, "
                                f"Tier-2 {rep['kept_pages_tier2']}); undated pages {rep['undated_pages']}."), "",
               f"Seeds by kind: {json.dumps(rep['seeds_by_kind'])}; words: {json.dumps(rep['seed_words_by_kind'])}.",
               ""]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--firecrawl-cap", type=float, default=None,
                    help="lifetime cap in the out dir ledger (default pilot 50, full 9500)")
    ap.add_argument("--tavily-cap", type=float, default=None, help="lifetime cap (default pilot 100, full 65000)")
    ap.add_argument("--linkup-usd-cap", type=float, default=None, help="lifetime cap (default pilot 1.50, full 75)")
    ap.add_argument("--linkup-est-usd", type=float, default=0.05, help="pilot: ledger debit per Linkup call")
    ap.add_argument("--pilot-scrapes", type=int, default=3)
    ap.add_argument("--pilot-extracts", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks-dir", type=Path, default=MAIN_REPO / "data/processed/stage3/2025-07-01/tasks")
    ap.add_argument("--benchmarks-dir", type=Path, default=MAIN_REPO / "data/processed/benchmarks")
    # Full mode.
    ap.add_argument("--fc-cap", type=float, default=None, help="full: Firecrawl credits this run (tranche)")
    ap.add_argument("--tv-cap", type=float, default=None, help="full: Tavily credits this run (tranche)")
    ap.add_argument("--lu-cap-usd", type=float, default=None, help="full: Linkup USD this run (tranche)")
    ap.add_argument("--dry-run", action="store_true", help="full: build queries and print the plan, no network")
    ap.add_argument("--stages", default="discover,filter,extract,check,seeds")
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--query-kinds", default="all",
                    help=f"full: 'all' or a comma list of query kinds ({','.join(QUERY_KIND_ORDER)})")
    ap.add_argument("--extra-cve-cap", type=int, default=EXTRA_CVE_CAP,
                    help="full: most train-side CVEs outside the KEV and CTID set (kinds cve_cti, cve_top)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tv-discovery-share", type=float, default=0.35,
                    help="share of the Tavily tranche that discovery may spend; the rest is for extraction")
    ap.add_argument("--linkup-usd-per-search", type=float, default=LU_USD_PER_SEARCH,
                    help="Linkup debit when a response states no cost")
    ap.add_argument("--linkup-direct-min-chars", type=int, default=2000,
                    help="Linkup result content this long is used as the page text without extraction")
    ap.add_argument("--map-limit", type=int, default=5000)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-consecutive-errors", type=int, default=5,
                    help="stop a provider after this many failed calls in a row")
    ap.add_argument("--keep-undated-tier1", action="store_true")
    ap.add_argument("--keep-undated-tier2", action="store_true")
    ap.add_argument("--strict-undated", action="store_true",
                    help="old rule: drop undated pages even when their discovery query had the pre-cutoff end date")
    ap.add_argument("--ack-tavily-usage-missing", action="store_true",
                    help="allow Tavily calls after a usage_missing entry in the ledger")
    ap.add_argument("--retry-failed-extracts", action="store_true")
    ap.add_argument("--pilot-docs", type=Path,
                    default=MAIN_REPO / "outputs/scaleup/web/pilot" / RAW_DIR / "docs.jsonl")
    ap.add_argument("--cisa-advisories", type=Path, default=None,
                    help="existing CISA AA advisories (default <raw_dir>/sources/cisa_advisories/advisories.jsonl)")
    ap.add_argument("--pre-bundle", type=Path, default=None,
                    help="ATT&CK 17.1 bundle (default <catalogs>/attack/enterprise-attack-17.1.json)")
    args = ap.parse_args(argv)
    defaults = FULL_DEFAULT_CAPS if args.mode == "full" else PILOT_DEFAULT_CAPS
    args.firecrawl_cap = defaults["firecrawl"] if args.firecrawl_cap is None else args.firecrawl_cap
    args.tavily_cap = defaults["tavily"] if args.tavily_cap is None else args.tavily_cap
    args.linkup_usd_cap = defaults["linkup"] if args.linkup_usd_cap is None else args.linkup_usd_cap
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "full":
        sys.exit(run_full(args))
    sys.exit(run_pilot(args))


if __name__ == "__main__":
    main()
