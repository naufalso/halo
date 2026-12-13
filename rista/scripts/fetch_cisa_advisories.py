"""Fetch and parse CISA Cybersecurity Advisories via Firecrawl and Tavily."""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_OUT_DIR = Path(
    "$PROJECT_DIR/workspace/CyberCTI-stage3/data/raw/sources/cisa_advisories"
)
CISA_ADVISORIES_INDEX_URL = "https://www.cisa.gov/news-events/cybersecurity-advisories"
CISA_TERMS_URL = "https://www.cisa.gov/terms-use"
CISA_LINKING_POLICY_URL = "https://www.cisa.gov/linking-policy"

FIRECRAWL_MAP_URL = "https://api.firecrawl.dev/v2/map"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"

USER_AGENT = "CyberCTI/0.1 (defensive research)"
DEFAULT_FIRECRAWL_CAP = 1500
DEFAULT_TAVILY_CAP = 1000
MAX_TAVILY_BATCH = 20

ADVISORY_URL_RE = re.compile(
    r"^https?://(?:www\.)?cisa\.gov/news-events/cybersecurity-advisories/"
    r"(aa\d{2}-\d{3}[a-z]?)(?:/|[?#].*)?$",
    re.IGNORECASE,
)
TECHNIQUE_ID_RE = re.compile(r"\b(T\d{4}(?:\.\d{3})?)\b", re.IGNORECASE)
TACTIC_ID_RE = re.compile(r"\b(TA\d{4})\b", re.IGNORECASE)
MD_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
WS_RE = re.compile(r"\s+")

_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_ATTACK_TACTICS = (
    "Reconnaissance",
    "Resource Development",
    "Initial Access",
    "Execution",
    "Persistence",
    "Privilege Escalation",
    "Defense Evasion",
    "Credential Access",
    "Discovery",
    "Lateral Movement",
    "Collection",
    "Command and Control",
    "Exfiltration",
    "Impact",
)
_ATTACK_TACTICS_LOWER = {t.lower(): t for t in _ATTACK_TACTICS}

# Agency patterns: (compiled regex, canonical name, license category)
# Categories: "us_gov", "non_us_gov", "non_gov"
_AGENCY_RULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    # US Government agencies
    (
        re.compile(
            r"\b(?:CISA|Cybersecurity and Infrastructure Security Agency)\b",
            re.IGNORECASE,
        ),
        "CISA",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:FBI|Federal Bureau of Investigation)\b", re.IGNORECASE),
        "FBI",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:NSA|National Security Agency)\b", re.IGNORECASE),
        "NSA",
        "us_gov",
    ),
    (
        re.compile(
            r"\b(?:USCYBERCOM|U\.?S\.?\s+Cyber Command|Cyber National Mission Force|CNMF)\b",
            re.IGNORECASE,
        ),
        "USCYBERCOM",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:U\.?S\.?\s+)?Department of Energy\b|\bDOE\b", re.IGNORECASE),
        "DOE",
        "us_gov",
    ),
    (
        re.compile(
            r"\b(?:DHS|Department of Homeland Security)\b",
            re.IGNORECASE,
        ),
        "DHS",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:DOJ|Department of Justice)\b", re.IGNORECASE),
        "DOJ",
        "us_gov",
    ),
    (
        re.compile(
            r"\b(?:DoD|Department of Defense|U\.?S\.?\s+Department of Defense)\b",
            re.IGNORECASE,
        ),
        "DoD",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:DC3|DoD Cyber Crime Center)\b", re.IGNORECASE),
        "DC3",
        "us_gov",
    ),
    (
        re.compile(
            r"\b(?:HHS|Department of Health and Human Services)\b",
            re.IGNORECASE,
        ),
        "HHS",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:FDA|Food and Drug Administration)\b", re.IGNORECASE),
        "FDA",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:EPA|Environmental Protection Agency)\b", re.IGNORECASE),
        "EPA",
        "us_gov",
    ),
    (
        re.compile(
            r"\b(?:U\.?S\.?\s+)?Department of the Treasury\b",
            re.IGNORECASE,
        ),
        "U.S. Department of the Treasury",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:U\.?S\.?\s+)?Department of State\b", re.IGNORECASE),
        "U.S. Department of State",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:USCG|U\.?S\.?\s+Coast Guard)\b", re.IGNORECASE),
        "USCG",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:USSS|U\.?S\.?\s+Secret Service)\b", re.IGNORECASE),
        "USSS",
        "us_gov",
    ),
    (
        re.compile(r"\b(?:NRC|Nuclear Regulatory Commission)\b", re.IGNORECASE),
        "NRC",
        "us_gov",
    ),
    # Non-US Government / International agencies
    (
        re.compile(
            r"\b(?:ACSC|Australian Cyber Security Centre|"
            r"Australian Signals Directorate|ASD)\b",
            re.IGNORECASE,
        ),
        "ASD-ACSC",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:AFP|Australian Federal Police)\b",
            re.IGNORECASE,
        ),
        "AFP",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:NCSC-UK|UK\s+NCSC|"
            r"United Kingdom(?:'s)?\s+(?:\(UK\)\s+)?National Cyber Security Centre)\b",
            re.IGNORECASE,
        ),
        "NCSC-UK",
        "non_us_gov",
    ),
    (
        re.compile(r"\b(?:GCHQ|Government Communications Headquarters)\b", re.IGNORECASE),
        "GCHQ",
        "non_us_gov",
    ),
    (
        re.compile(r"\b(?:UK\s+)?National Crime Agency\b|\bNCA\b", re.IGNORECASE),
        "UK-NCA",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:CCCS|Canadian Centre for Cyber Security|"
            r"Communications Security Establishment|CSE)\b",
            re.IGNORECASE,
        ),
        "CCCS",
        "non_us_gov",
    ),
    (
        re.compile(r"\b(?:RCMP|Royal Canadian Mounted Police)\b", re.IGNORECASE),
        "RCMP",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:NCSC-NZ|New Zealand National Cyber Security Centre|GCSB|CERT NZ)\b",
            re.IGNORECASE,
        ),
        "NCSC-NZ",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:NCSC-NL|Netherlands National Cyber Security Centre)\b",
            re.IGNORECASE,
        ),
        "NCSC-NL",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:BSI|German Federal Office for Information Security)\b",
            re.IGNORECASE,
        ),
        "BSI",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:ANSSI|National Cybersecurity Agency of France)\b",
            re.IGNORECASE,
        ),
        "ANSSI",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:NISC|National Center of Incident Readiness and Strategy for Cybersecurity|"
            r"National Police Agency of Japan|Japan(?:ese)? National Police Agency)\b",
            re.IGNORECASE,
        ),
        "Japan-NISC/NPA",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:National Intelligence Service|NIS)\b(?=.*Korea)|"
            r"\bKorea\b[^\n]{0,80}\b(?:National Intelligence Service|NIS|Defense Security Agency)\b|"
            r"\b(?:KISA|Korea Internet & Security Agency)\b",
            re.IGNORECASE,
        ),
        "ROK-NIS/KISA",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:Cyber Security Agency of Singapore|Singapore(?:'s)?\s+Cyber Security Agency|"
            r"CSA\s*\(Singapore\))\b",
            re.IGNORECASE,
        ),
        "CSA-Singapore",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:NCSC-EE|Estonian National Cyber Security Centre)\b",
            re.IGNORECASE,
        ),
        "NCSC-EE",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:NÚKIB|Czech Republic National Cyber and Information Security Agency)\b",
            re.IGNORECASE,
        ),
        "NUKIB",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:MIVD|Netherlands Defence Intelligence and Security Service)\b",
            re.IGNORECASE,
        ),
        "MIVD",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:DDIS|Danish Defence Intelligence Service)\b",
            re.IGNORECASE,
        ),
        "DDIS",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:Germany Federal Intelligence Service|Bundesnachrichtendienst)\b",
            re.IGNORECASE,
        ),
        "BND",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:Federal Office for the Protection of the Constitution|"
            r"Bundesamt für Verfassungsschutz)\b",
            re.IGNORECASE,
        ),
        "BfV",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:Poland Internal Security Agency|Agencja Bezpieczeństwa Wewnętrznego)\b",
            re.IGNORECASE,
        ),
        "ABW",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:Poland Military Counterintelligence Service|"
            r"Służba Kontrwywiadu Wojskowego)\b",
            re.IGNORECASE,
        ),
        "SKW",
        "non_us_gov",
    ),
    (
        re.compile(
            r"\b(?:Estonian Foreign Intelligence Service|Välisluureamet)\b",
            re.IGNORECASE,
        ),
        "EFIS",
        "non_us_gov",
    ),
    (
        re.compile(r"\b(?:CERT-EU|ENISA|Europol)\b", re.IGNORECASE),
        "EU-Cyber",
        "non_us_gov",
    ),
    # Non-US generic NCSC mention when UK/international context appears
    (
        re.compile(
            r"\bNational Cyber Security Centre\b",
            re.IGNORECASE,
        ),
        "NCSC",
        "non_us_gov",
    ),
    # Non-government / private or ISAC co-authors
    (
        re.compile(
            r"\b(?:MS-ISAC|Multi-State Information Sharing and Analysis Center|"
            r"Center for Internet Security)\b",
            re.IGNORECASE,
        ),
        "MS-ISAC",
        "non_gov",
    ),
    (
        re.compile(r"\bJPCERT/CC\b", re.IGNORECASE),
        "JPCERT/CC",
        "non_gov",
    ),
)

_AMBIGUOUS_SINGLE_WORDS = frozenset(
    {
        "admin",
        "agent",
        "anchor",
        "aqua",
        "armor",
        "atlas",
        "audit",
        "aurora",
        "beacon",
        "bear",
        "black",
        "blue",
        "bolt",
        "bronze",
        "builder",
        "chaos",
        "charm",
        "cloud",
        "cobra",
        "cobalt",
        "core",
        "coyote",
        "crimson",
        "cube",
        "dark",
        "delta",
        "dragon",
        "dropper",
        "dust",
        "eagle",
        "echo",
        "edge",
        "ember",
        "empire",
        "falcon",
        "fire",
        "flame",
        "flash",
        "flax",
        "flow",
        "fog",
        "fox",
        "gate",
        "ghost",
        "gold",
        "gray",
        "green",
        "grey",
        "grid",
        "group",
        "guard",
        "hammer",
        "hawk",
        "hermes",
        "hidden",
        "hive",
        "hunter",
        "hydra",
        "ice",
        "iron",
        "key",
        "kitten",
        "lace",
        "leaf",
        "link",
        "lion",
        "loader",
        "lock",
        "locker",
        "magic",
        "maker",
        "maze",
        "mesh",
        "miner",
        "mirage",
        "moon",
        "mustang",
        "net",
        "node",
        "oil",
        "omega",
        "orb",
        "owl",
        "page",
        "panda",
        "peak",
        "phoenix",
        "play",
        "proton",
        "pulse",
        "rain",
        "ransom",
        "reaper",
        "red",
        "rider",
        "rock",
        "root",
        "royal",
        "runner",
        "salt",
        "sand",
        "scout",
        "shadow",
        "shield",
        "silver",
        "spark",
        "spider",
        "stalker",
        "star",
        "stealer",
        "stone",
        "storm",
        "sun",
        "swan",
        "team",
        "temp",
        "tiger",
        "titan",
        "trojan",
        "typhoon",
        "unit",
        "vault",
        "viper",
        "volt",
        "walker",
        "watch",
        "water",
        "wave",
        "white",
        "wind",
        "wiper",
        "wolf",
        "worm",
        "zero",
        "zone",
    }
)

_KNOWN_RECENT_GROUPS = (
    "Volt Typhoon",
    "Salt Typhoon",
    "Flax Typhoon",
    "Brass Typhoon",
    "Charcoal Typhoon",
    "Silk Typhoon",
    "Scattered Spider",
    "Midnight Blizzard",
    "Forest Blizzard",
    "Star Blizzard",
    "Emerald Sleet",
    "Diamond Sleet",
    "Jade Sleet",
    "Lazarus Group",
    "Kimsuky",
    "Andariel",
    "APT28",
    "APT29",
    "APT40",
    "APT41",
    "Sandworm",
    "Sandworm Team",
    "Turla",
    "Gamaredon",
    "Gamaredon Group",
    "MuddyWater",
    "OilRig",
    "Charming Kitten",
    "Pioneer Kitten",
    "Fox Kitten",
    "BlackTech",
    "Mustang Panda",
)

_KNOWN_RECENT_MALWARE = (
    "LockBit",
    "BlackCat",
    "ALPHV",
    "BianLian",
    "Akira",
    "Medusa",
    "RansomHub",
    "Qilin",
    "Rhysida",
    "Cl0p",
    "Black Basta",
    "Phobos",
    "8Base",
    "Vice Society",
    "BlackSuit",
    "Cuba",
    "Hive",
    "Conti",
    "REvil",
    "DarkSide",
    "BlackMatter",
    "AvosLocker",
    "Ragnar Locker",
    "HelloKitty",
    "Makop",
    "Fog",
    "Interlock",
    "INC Ransom",
)

_CONTEXTUAL_THREAT_NAMES = (
    "Play",
    "Royal",
    "Ghost",
    "Maze",
    "Cuba",
    "Hive",
    "Fog",
)

_GROUP_ID_RE = re.compile(
    r"\b(?:APT\d{1,3}|UNC\d{3,5}|FIN\d{1,2}|TA(?!00\d{2}\b)\d{3,4}|"
    r"Storm-\d{4}|DEV-\d{4}|UAC-\d{4})\b"
)
_STOP_RANSOMWARE_TITLE_RE = re.compile(
    r"#StopRansomware:\s*([^(\n|]+)", re.IGNORECASE
)
_COAUTHOR_LINE_RE = re.compile(
    r"(?:joint\s+cybersecurity\s+advisory|joint\s+advisory|co-?author(?:ed|ing)?|"
    r"in\s+(?:collaboration|coordination|partnership)\s+with|authored\s+by|"
    r"co-?seal(?:ed)?\s+(?:with|by)|together\s+with|"
    r"authoring\s+(?:and\s+co-?sealing\s+)?agenc|authors?\s+and\s+co-?sealers?|"
    r"co-?sealing\s+agenc|co-?sealers?\b|authorities\s+of\s+\w+\s+nations|"
    r"releasing\s+this\s+joint|contributed\s+to\s+this|"
    r"(?:thank|acknowledge)\w*\b[^.\n]*\bcontributions?\b)",
    re.IGNORECASE,
)
# Content a third party wrote or supplied, used in the page: signatures whose author is not a
# US agency, signatures the page calls third-party or says it took from a blog or
# report or developed with outside researchers, or text the page says it took from or
# was given by someone else.
_US_SIGNATURE_AUTHORS = (
    r"CISA|FBI|NSA|DHS|US-CERT|NCCIC|USCYBERCOM|CNMF|DC3|HHS|DOE|Treasury|CGCYBER"
)
_THIRD_PARTY_CONTENT_RE = re.compile(
    r"\bauthor\s*=\s*\"(?!\s*(?:" + _US_SIGNATURE_AUTHORS + r")\b)[^\"\n]+\"|"
    r"\bhas\s+(?:also\s+)?provided\s+the\s+following\b|"
    r"\bsourced\s+from\s+a\s+(?:\[?\s*)?(?:blog|report|post)\b|"
    r"\bthird[- ]party\s+(?:YARA|Snort|Sigma|Suricata|signatures?|rules?)\b|"
    r"\b(?:rules?|signatures?)\s+(?:were|was)\s+provided\s+in\b[^.\n]*\b(?:blog|report)|"
    r"\bdetection\s+content\s+provided\s+by\b|"
    r"\bworked\s+with\b[^\n]{0,150}?\bto\s+develop\s+the\s+following\b|"
    # Third-party information or wording the page relies on (decided at the PR #4
    # review, conservatively: only pages with no outside input are us_gov):
    # "Based on technical information shared by Mandiant", "trusted third-party
    # reporting", and vendor text quoted word for word ("According to Microsoft, “...").
    r"\btechnical\s+information\s+shared\s+by\b|"
    r"\btrusted\s+third[- ]part(?:y|ies)(?:'s)?\s+(?:reporting|reports?|incident|data|"
    r"information|IOCs?|indicators?|sources?|intelligence|analysis)\b|"
    r"\b(?:according\s+to|in\s+coordination\s+with|from|by)\s+(?:the\s+|a\s+)?"
    r"trusted\s+third[- ]part(?:y|ies)\b|"
    r"\baccording\s+to\s+(?!(?:CISA|FBI|NSA|DHS|the\s+FBI|the\s+NSA)\b)"
    r"[A-Z][\w&.-]*(?:\s+[A-Z][\w&.-]*){0,3},?\s+[“\"]\s*[A-Za-z]",
    re.IGNORECASE,
)
_THIRD_PARTY_NOTICE_RE = re.compile(
    r"(?:©|\bcopyright\b|\ball\s+rights\s+reserved\b|"
    r"\bused\s+with\s+permission\b|\breproduced\s+with\s+permission\b)",
    re.IGNORECASE,
)
_BENIGN_TRADEMARK_RE = re.compile(
    r"MITRE[^\n.]*(?:trademark|registered|copyright)|"
    r"ATT&CK[^\n.]*(?:trademark|registered|copyright)|"
    r"©\s*\d{4}\s+MITRE|"
    r"Subject\s+to\s+standard\s+copyright\s+rules,?\s*TLP:(?:WHITE|CLEAR)",
    re.IGNORECASE,
)
_UK_CROWN_COPYRIGHT_RE = re.compile(r"\bUK\s+Crown\s+Copyright\b", re.IGNORECASE)
# Checked on authorship lines only (see _authorship_lines): a foreign country named there is a
# foreign co-author, and a "contributed to this" line names a non-government contributor.
_AUTHOR_COUNTRY_RE = re.compile(
    r"\b(?:Australia|Canada|New\s+Zealand|United\s+Kingdom|U\.?K\.|Netherlands|Dutch|Germany|German|"
    r"France|French|Japan|Japanese|Korea|Czech|Poland|Polish|Denmark|Danish|"
    r"Estonia|Italy|Italian|Norway|Norwegian|Sweden|Swedish|Finland|Israel|Singapore|Ukraine|"
    r"Spain|Belgium|Ireland|Austria|Lithuania|Latvia)\b"
)
# North Korea is a threat actor in these advisories, never a co-author; removed before the check.
_DPRK_RE = re.compile(
    r"Democratic\s+People['’]s\s+Republic\s+of\s+Korea|North\s+Korean?", re.IGNORECASE
)
_CONTRIBUTOR_RE = re.compile(
    r"\bcontributed\s+to\s+this\b|\b(?:thank|acknowledge)\w*\b[^.\n]*\bcontributions?\b",
    re.IGNORECASE,
)
_AUTHOR_VERB_RE = re.compile(
    r"authorities\s+of|authoring|co-?seal|co-?authored|authored\s+by|released\s+by|"
    r"developed\s+by|hereafter|efforts?\s+(?:among|by)",
    re.IGNORECASE,
)
# A sentence that links or names another advisory describes that one, not this one.
_OTHER_ADVISORY_RE = re.compile(r"\bAA\d{2}-\d{3}[A-Z]\b|\bjoint\s+advisory\s+from\b", re.IGNORECASE)


class BudgetExceededError(RuntimeError):
    """Raised before an API call would exceed the configured credit cap."""


class HttpRequestError(RuntimeError):
    """Raised on failed HTTP requests without exposing auth headers or keys."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class CreditTracker:
    """Persistent credit tracker backed by ``credits_log.jsonl``."""

    def __init__(
        self,
        log_path: Path,
        *,
        firecrawl_cap: int = DEFAULT_FIRECRAWL_CAP,
        tavily_cap: int = DEFAULT_TAVILY_CAP,
    ) -> None:
        self.log_path = log_path
        self.caps = {
            "firecrawl": int(firecrawl_cap),
            "tavily": int(tavily_cap),
        }
        self._used: dict[str, int] = {"firecrawl": 0, "tavily": 0}
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.log_path.exists():
            return
        with self.log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                entry = json.loads(stripped)
                provider = str(entry.get("provider", ""))
                credits = int(entry.get("credits", 0))
                if provider in self._used:
                    self._used[provider] += credits

    def used(self, provider: str) -> int:
        return self._used.get(provider, 0)

    def cap(self, provider: str) -> int:
        if provider not in self.caps:
            raise KeyError(f"Unknown provider: {provider!r}")
        return self.caps[provider]

    def remaining(self, provider: str) -> int:
        return max(0, self.cap(provider) - self.used(provider))

    def check_budget(self, provider: str, needed: int) -> None:
        if needed < 0:
            raise ValueError(f"needed credits must be >= 0, got {needed}")
        projected = self.used(provider) + needed
        if projected > self.cap(provider):
            raise BudgetExceededError(
                f"{provider} budget cap reached: used={self.used(provider)}, "
                f"needed={needed}, cap={self.cap(provider)}"
            )

    def record(
        self,
        provider: str,
        endpoint: str,
        credits: int,
        http_status: int,
        *,
        url_count: int = 1,
        note: str = "",
    ) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(
                timespec="seconds"
            ),
            "provider": provider,
            "endpoint": endpoint,
            "credits": int(credits),
            "http_status": int(http_status),
            "url_count": int(url_count),
            "note": note,
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, sort_keys=True) + "\n")
            handle.flush()
        self._used[provider] = self._used.get(provider, 0) + int(credits)


def post_json_with_retry(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    *,
    timeout: int = 60,
    max_retries: int = 3,
) -> tuple[int, dict[str, Any]]:
    """POST JSON with Bearer auth and backoff retries on transient failures."""
    if not api_key:
        raise RuntimeError(f"Missing API key for request to {url}")
    body = json.dumps(payload).encode("utf-8")
    backoffs = (2.0, 5.0, 15.0)
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw) if raw.strip() else {}
                return int(resp.status), parsed
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            if status in (400, 401, 402, 403, 404, 422):
                raise HttpRequestError(status, err_body) from exc
            last_exc = HttpRequestError(status, err_body)
            if attempt < max_retries and status in (429, 500, 502, 503, 504):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait = backoffs[min(attempt, len(backoffs) - 1)]
                if retry_after and retry_after.isdigit():
                    wait = max(wait, min(60.0, float(retry_after)))
                time.sleep(wait)
                continue
            raise last_exc from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt < max_retries:
                time.sleep(backoffs[min(attempt, len(backoffs) - 1)])
                continue
            raise RuntimeError(f"Request failed for {url}: {exc}") from exc

    raise RuntimeError(f"Exhausted retries for {url}: {last_exc}")


def normalize_advisory_url(url: str) -> tuple[str, str] | None:
    """Return ``(UPPER_ID, canonical_url)`` for CISA ``AAxx-xxx`` advisory URLs."""
    cleaned = url.strip()
    match = ADVISORY_URL_RE.match(cleaned)
    if not match:
        return None
    advisory_id = match.group(1).upper()
    canonical = (
        f"https://www.cisa.gov/news-events/cybersecurity-advisories/"
        f"{advisory_id.lower()}"
    )
    return advisory_id, canonical


def advisory_sort_key(advisory_id: str) -> tuple[int, str]:
    """Deterministic sort key ordering advisories by 2-digit year then ID."""
    match = re.match(r"^AA(\d{2})-", advisory_id.upper())
    year = int(match.group(1)) if match else 99
    return (year, advisory_id.upper())


def extract_links_from_map_response(resp: dict[str, Any]) -> list[str]:
    """Extract URL strings from Firecrawl ``/v2/map`` or Tavily ``/map`` responses."""
    raw_links = resp.get("links")
    if raw_links is None:
        raw_links = resp.get("results", [])
    urls: list[str] = []
    for item in raw_links or []:
        if isinstance(item, str):
            urls.append(item)
        elif isinstance(item, dict) and item.get("url"):
            urls.append(str(item["url"]))
    return urls


def summarize_discovered_paths(urls: list[str]) -> dict[str, int]:
    """Count discovered URLs under ``/news-events/cybersecurity-advisories/``."""
    prefix_counts: Counter[str] = Counter()
    marker = "/news-events/cybersecurity-advisories/"
    for url in urls:
        lower = url.lower()
        idx = lower.find(marker)
        if idx == -1:
            prefix_counts["other"] += 1
            continue
        slug = lower[idx + len(marker) :].split("/", 1)[0].split("?", 1)[0]
        if re.match(r"^aa\d{2}-", slug):
            prefix_counts[f"aa_{slug[2:4]}"] += 1
        elif re.match(r"^ar\d{2}-", slug):
            prefix_counts["ar_analysis_report"] += 1
        elif re.match(r"^icsa-", slug):
            prefix_counts["icsa"] += 1
        elif re.match(r"^icsma-", slug):
            prefix_counts["icsma"] += 1
        elif re.match(r"^ta\d{2}-", slug):
            prefix_counts["ta_alert"] += 1
        elif not slug:
            prefix_counts["index"] += 1
        else:
            prefix_counts["other_advisory_slug"] += 1
    return dict(sorted(prefix_counts.items()))


def _clean_markdown_inline(text: str) -> str:
    cleaned = HTML_BR_RE.sub("; ", text)
    cleaned = MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\(link is external\)|\(link sends email\)", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("\\#", "#").replace("\\_", "_").replace("\\*", "*")
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    return WS_RE.sub(" ", cleaned).strip()


def _strip_footer_sections(markdown: str) -> str:
    """Trim CISA page footer sections like Related Advisories and Feedback."""
    lines = markdown.splitlines()
    for idx, raw_line in enumerate(lines):
        heading = _clean_markdown_inline(raw_line).lower()
        if re.match(
            r"^#{1,4}\s+(?:related advisories|please share your thoughts)\b",
            heading,
        ):
            return "\n".join(lines[:idx])
    return markdown


def parse_title(markdown: str, metadata_title: str | None = None) -> str:
    """Extract the advisory title from markdown H1 or metadata fallback."""
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if line.startswith("# ") and not line.startswith("## "):
            title = _clean_markdown_inline(line[2:])
            if title and title.lower() not in {"skip to main content", "cisa"}:
                return title
    if metadata_title:
        cleaned = re.sub(r"\s*\|\s*CISA\s*$", "", metadata_title.strip())
        return _clean_markdown_inline(cleaned)
    return ""


def _parse_date_string(raw: str) -> str | None:
    text = _clean_markdown_inline(raw)
    text = re.sub(r"^(?:on|:)\s*", "", text, flags=re.IGNORECASE).strip()
    iso_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if iso_match:
        try:
            datetime.date.fromisoformat(iso_match.group(1))
            return iso_match.group(1)
        except ValueError:
            pass

    month_match = re.search(
        r"\b([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\b", text
    )
    if month_match:
        month = _MONTHS.get(month_match.group(1).lower())
        if month is not None:
            day = int(month_match.group(2))
            year = int(month_match.group(3))
            try:
                return datetime.date(year, month, day).isoformat()
            except ValueError:
                pass

    slash_match = re.search(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b", text)
    if slash_match:
        month = int(slash_match.group(1))
        day = int(slash_match.group(2))
        year = int(slash_match.group(3))
        try:
            return datetime.date(year, month, day).isoformat()
        except ValueError:
            pass
    return None


def _next_nonempty_line(lines: list[str], start_idx: int, max_lookahead: int = 3) -> str:
    for offset in range(1, max_lookahead + 1):
        if start_idx + offset >= len(lines):
            break
        cleaned = _clean_markdown_inline(lines[start_idx + offset])
        if cleaned:
            return cleaned
    return ""


def parse_dates(markdown: str) -> tuple[str | None, str | None]:
    """Extract ``(release_date, last_revised_date)`` as ``YYYY-MM-DD``."""
    lines = markdown.splitlines()
    release_date: str | None = None
    revised_date: str | None = None

    for idx, raw_line in enumerate(lines[:140]):
        line = _clean_markdown_inline(raw_line)
        if not line:
            continue
        next_line = _next_nonempty_line(lines, idx)

        if release_date is None and re.search(
            r"\b(?:original\s+)?release\s+date\b", line, re.IGNORECASE
        ):
            after = re.split(
                r"(?:original\s+)?release\s+date\s*:?",
                line,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[-1]
            release_date = _parse_date_string(after) or _parse_date_string(next_line)

        if revised_date is None and re.search(
            r"\b(?:last\s+revised(?:\s+date)?|revised\s+date)\b",
            line,
            re.IGNORECASE,
        ):
            after = re.split(
                r"(?:last\s+revised(?:\s+date)?|revised\s+date)\s*:?",
                line,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[-1]
            revised_date = _parse_date_string(after) or _parse_date_string(next_line)

    if release_date is None:
        for raw_line in lines[:120]:
            line = _clean_markdown_inline(raw_line)
            orig_match = re.search(
                r"\boriginally\s+(?:published|released)(?:\s+on)?\s+(.+)",
                line,
                re.IGNORECASE,
            )
            if orig_match:
                parsed = _parse_date_string(orig_match.group(1))
                if parsed:
                    release_date = parsed
                    break

    if release_date is None:
        in_history = False
        for raw_line in lines:
            line = _clean_markdown_inline(raw_line)
            if re.match(r"^#{1,4}\s+(?:revisions|version history)\b", line, re.IGNORECASE):
                in_history = True
                continue
            if in_history:
                if re.match(r"^#{1,4}\s+", line):
                    break
                if re.search(r"\binitial\s+version\b|\boriginal\s+release\b", line, re.IGNORECASE):
                    parsed = _parse_date_string(line)
                    if parsed:
                        release_date = parsed
                        break

    return release_date, revised_date


def _agency_scan_region(markdown: str) -> str:
    """Return header, About This Document, Co-Sealers tags, and co-authoring sentences."""
    trimmed = _strip_footer_sections(markdown)
    lines = trimmed.splitlines()
    chunks: list[str] = [trimmed[:3500]]
    in_meta_block = False

    for line in lines:
        cleaned = _clean_markdown_inline(line)
        if re.match(
            r"^#{1,4}\s+(?:about this document|summary)\b",
            cleaned,
            re.IGNORECASE,
        ) or re.match(r"^(?:\*\*)?co-?sealers and partners", cleaned, re.IGNORECASE):
            in_meta_block = True
            chunks.append(line)
            continue
        if in_meta_block:
            if re.match(r"^#{1,4}\s+", cleaned) or (
                cleaned.startswith("**") and ":" in cleaned and "co-sealer" not in cleaned.lower()
            ):
                in_meta_block = False
            else:
                chunks.append(line)
                continue
        if _COAUTHOR_LINE_RE.search(line):
            chunks.append(line)
    return "\n".join(chunks + _authorship_lines(trimmed))


def _authorship_lines(trimmed: str, *, lists_only: bool = False) -> list[str]:
    """Lines anywhere in the body that say who wrote or contributed to the advisory.

    A matching line that ends in a colon (\"released by the following authoring and
    co-sealing agencies:\") also brings the list that follows it. With ``lists_only``,
    only those list items are returned.
    """
    out: list[str] = []
    lines = trimmed.splitlines()
    for idx, line in enumerate(lines):
        if not _COAUTHOR_LINE_RE.search(line):
            continue
        if not lists_only:
            out.append(line)
        if _clean_markdown_inline(line).rstrip().endswith(":"):
            for follow in lines[idx + 1 :]:
                text = follow.strip()
                if not text:
                    continue
                if not re.match(r"^(?:[-*+]|\d+[.)])\s+", text):
                    break
                out.append(follow)
    return out


def parse_co_authoring_agencies(markdown: str) -> tuple[list[str], dict[str, str]]:
    """Detect co-authoring agencies and their licensing categories."""
    region = _agency_scan_region(markdown)
    found: dict[str, str] = {"CISA": "us_gov"}
    for pattern, canonical, category in _AGENCY_RULES:
        if pattern.search(region):
            found[canonical] = category
    trimmed = _strip_footer_sections(markdown)
    authorship = "\n".join(_authorship_lines(trimmed))
    sentences = [
        s
        for line in _authorship_lines(trimmed)
        for s in re.split(r"(?<=[.;])\s+(?=[A-Z_*])", line)
        if _AUTHOR_VERB_RE.search(s) and not _OTHER_ADVISORY_RE.search(s)
    ] + _authorship_lines(trimmed, lists_only=True)
    if any(_AUTHOR_COUNTRY_RE.search(_DPRK_RE.sub("", s)) for s in sentences) and not any(
        cat == "non_us_gov" for cat in found.values()
    ):
        found["foreign-partner"] = "non_us_gov"
    if _CONTRIBUTOR_RE.search(authorship):
        found["contributor"] = "non_gov"
    if "NCSC" in found and any(
        specific in found
        for specific in ("NCSC-UK", "NCSC-NZ", "NCSC-NL", "NCSC-EE")
    ):
        found.pop("NCSC")
    agencies = ["CISA"] + sorted(name for name in found if name != "CISA")
    return agencies, found


def classify_license(
    markdown: str, agencies: list[str], categories: dict[str, str]
) -> tuple[str, str]:
    """Classify advisory licensing status without deciding ``train_ok``."""
    non_gov = sorted(name for name, cat in categories.items() if cat == "non_gov")
    if non_gov:
        return "third_party", f"non_gov_coauthor:{','.join(non_gov)}"

    scrubbed = _BENIGN_TRADEMARK_RE.sub("", markdown)
    if _UK_CROWN_COPYRIGHT_RE.search(scrubbed):
        return "joint_review_needed", "uk_crown_copyright"
    if _THIRD_PARTY_NOTICE_RE.search(scrubbed):
        return "third_party", "explicit_copyright_or_permission_notice"
    content = _THIRD_PARTY_CONTENT_RE.search(_strip_footer_sections(markdown))
    if content:
        return "third_party", f"third_party_content:{content.group(0)[:40]}"

    non_us = sorted(name for name, cat in categories.items() if cat == "non_us_gov")
    if non_us:
        return "joint_review_needed", f"non_us_gov_coauthor:{','.join(non_us)}"

    header = markdown[:3500]
    if re.search(
        r"\b(?:joint\s+cybersecurity\s+advisory|international\s+partners|"
        r"co-?sealed)\b",
        header,
        re.IGNORECASE,
    ) and len(agencies) == 1:
        return "joint_review_needed", "joint_header_unmatched_partner"

    return "us_gov", f"us_gov_only:{','.join(agencies)}"


def _split_md_row(line: str) -> list[str]:
    stripped = line.strip().removeprefix("|").removesuffix("|")
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator_row(cells: list[str]) -> bool:
    if not cells:
        return False
    return all(bool(re.match(r"^:?-{2,}:?$", c.strip())) for c in cells if c.strip())


def _match_tactic_heading(line: str) -> str | None:
    heading = re.match(r"^#{2,5}\s+(.+)$", line.strip())
    if not heading:
        return None
    title = _clean_markdown_inline(heading.group(1))
    lower = title.lower()
    for tactic_lower, canonical in _ATTACK_TACTICS_LOWER.items():
        if tactic_lower in lower:
            ta_match = TACTIC_ID_RE.search(title)
            return f"{canonical} ({ta_match.group(1).upper()})" if ta_match else canonical
    return None


def _match_tactic_cell(text: str) -> str | None:
    cleaned = _clean_markdown_inline(text)
    lower = cleaned.lower()
    if "defense escalation" in lower:
        return "Defense Evasion"
    for tactic_lower, canonical in _ATTACK_TACTICS_LOWER.items():
        if tactic_lower == lower or tactic_lower in lower:
            ta_match = TACTIC_ID_RE.search(cleaned)
            return f"{canonical} ({ta_match.group(1).upper()})" if ta_match else canonical
    return None


def _strip_repeated_cell_label(text: str, headers: list[str]) -> str:
    cleaned = text.strip()
    for header in headers:
        if not header:
            continue
        if cleaned.lower() == header.lower():
            return ""
        pat = re.compile(rf"^{re.escape(header)}(?:\s*[:;]\s*|\s+)", re.IGNORECASE)
        cleaned = pat.sub("", cleaned, count=1).strip()
    return cleaned


def _parse_single_table(
    table_lines: list[str], heading_tactic: str
) -> list[dict[str, str]]:
    if len(table_lines) < 3:
        return []
    header_cells = [_clean_markdown_inline(c) for c in _split_md_row(table_lines[0])]
    sep_cells = _split_md_row(table_lines[1])
    if not _is_separator_row(sep_cells):
        return []

    data_start = 2
    if all(not c for c in header_cells):
        header_cells = [
            _clean_markdown_inline(c) for c in _split_md_row(table_lines[2])
        ]
        data_start = 3

    header_lower = [c.lower() for c in header_cells]
    has_attack_header = any(
        any(
            tok in h
            for tok in ("technique", "tactic", "mitre", "att&ck", "use", "procedure")
        )
        for h in header_lower
    )
    if not has_attack_header:
        return []

    tactic_col = next(
        (i for i, h in enumerate(header_lower) if "tactic" in h), None
    )
    id_col = next(
        (
            i
            for i, h in enumerate(header_lower)
            if h in {"id", "technique id", "mitre id", "att&ck id"}
            or (h.endswith(" id") and "tactic" not in h)
        ),
        None,
    )
    use_col = next(
        (
            i
            for i, h in enumerate(header_lower)
            if "use" in h or "description" in h or "activity" in h or "procedure" in h
        ),
        None,
    )
    tech_col = next(
        (
            i
            for i, h in enumerate(header_lower)
            if ("technique" in h or "name" in h or "title" in h) and i != id_col
        ),
        None,
    )

    num_cols = len(header_cells)
    rows_out: list[dict[str, str]] = []
    current_tactic = heading_tactic

    for raw_row in table_lines[data_start:]:
        raw_cells = _split_md_row(raw_row)
        # Handle rowspan-omitted leading tactic column when a row is shorter.
        if (
            tactic_col == 0
            and len(raw_cells) < num_cols
            and raw_cells
            and not _match_tactic_cell(raw_cells[0])
        ):
            raw_cells = [""] * (num_cols - len(raw_cells)) + raw_cells

        cells = [_clean_markdown_inline(c) for c in raw_cells]
        if not cells or all(not c for c in cells):
            continue

        # Handle bold tactic sub-header rows inside a table (e.g. | **Execution** | | |).
        non_empty = [c for c in cells if c]
        if len(non_empty) == 1 and not TECHNIQUE_ID_RE.search(non_empty[0]):
            matched = _match_tactic_cell(non_empty[0])
            if matched:
                current_tactic = matched
                continue

        if (
            tactic_col is not None
            and tactic_col < len(cells)
            and cells[tactic_col]
            and not TECHNIQUE_ID_RE.search(cells[tactic_col])
        ):
            tactic_text = _strip_repeated_cell_label(cells[tactic_col], header_cells)
            if tactic_text:
                matched = _match_tactic_cell(tactic_text)
                current_tactic = matched or tactic_text

        id_candidates: list[str] = []
        if id_col is not None and id_col < len(cells):
            id_candidates = [m.upper() for m in TECHNIQUE_ID_RE.findall(cells[id_col])]
        if not id_candidates and tech_col is not None and tech_col < len(cells):
            id_candidates = [
                m.upper() for m in TECHNIQUE_ID_RE.findall(cells[tech_col])
            ]
        if not id_candidates:
            row_joined = " ".join(cells)
            id_candidates = [m.upper() for m in TECHNIQUE_ID_RE.findall(row_joined)]
        if not id_candidates:
            continue

        use_text = ""
        if use_col is not None and use_col < len(cells):
            use_text = _strip_repeated_cell_label(cells[use_col], header_cells)
        elif len(cells) >= 2:
            last_idx = len(cells) - 1
            if last_idx != id_col and last_idx != tactic_col:
                use_text = _strip_repeated_cell_label(cells[last_idx], header_cells)
        if not use_text and tech_col is not None and tech_col < len(cells):
            use_text = _strip_repeated_cell_label(cells[tech_col], header_cells)
        if not use_text and tactic_col is not None and tactic_col < len(cells) and TECHNIQUE_ID_RE.search(cells[tactic_col]):
            use_text = _strip_repeated_cell_label(cells[tactic_col], header_cells)
        if use_text and use_text.lower() in {h.lower() for h in header_cells if h}:
            use_text = ""

        seen_ids: list[str] = list(dict.fromkeys(id_candidates))
        for tid in seen_ids:
            rows_out.append(
                {
                    "technique_id": tid,
                    "tactic": current_tactic,
                    "use": use_text,
                }
            )

    return rows_out


def _table_caption_tactic(lines: list[str], after_idx: int) -> str | None:
    """Check the line immediately following a markdown table for ``Table N. <Tactic>``."""
    for offset in range(3):
        if after_idx + offset >= len(lines):
            break
        cleaned = _clean_markdown_inline(lines[after_idx + offset])
        if not cleaned:
            continue
        cap_match = re.match(r"^Table\s+\d+\.?\s+(.+)$", cleaned, re.IGNORECASE)
        if cap_match:
            matched = _match_tactic_cell(cap_match.group(1))
            if matched:
                return matched
        break
    return None


def parse_attack_table(markdown: str) -> list[dict[str, str]]:
    """Extract ATT&CK table rows ``{technique_id, tactic, use}`` from markdown."""
    lines = _strip_footer_sections(markdown).splitlines()
    all_rows: list[dict[str, str]] = []
    current_tactic = ""
    idx = 0

    while idx < len(lines):
        line = lines[idx]
        if re.match(
            r"^#{1,4}\s+.*(?:mitre\s+att&ck|att&ck\s+tactics)",
            _clean_markdown_inline(line),
            re.IGNORECASE,
        ):
            current_tactic = ""
            idx += 1
            continue

        heading_tactic = _match_tactic_heading(line)
        if heading_tactic is not None:
            current_tactic = heading_tactic
            idx += 1
            continue

        # Also catch standalone bold tactic lines just above a table.
        bold_line = re.match(r"^\*\*([^*]+)\*\*\s*$", line.strip())
        if bold_line:
            matched = _match_tactic_cell(bold_line.group(1))
            if matched:
                current_tactic = matched
                idx += 1
                continue

        if line.strip().startswith("|") and idx + 1 < len(lines):
            next_stripped = lines[idx + 1].strip()
            if next_stripped.startswith("|") and _is_separator_row(
                _split_md_row(next_stripped)
            ):
                table_lines = [line, lines[idx + 1]]
                idx += 2
                while idx < len(lines) and lines[idx].strip().startswith("|"):
                    table_lines.append(lines[idx])
                    idx += 1
                caption_tactic = _table_caption_tactic(lines, idx)
                table_tactic = caption_tactic or current_tactic
                all_rows.extend(_parse_single_table(table_lines, table_tactic))
                continue

        idx += 1

    return all_rows


def load_attack_entities(
    catalog_path: Path | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load canonical ATT&CK group and malware name lookups from STIX JSON."""
    if catalog_path is None or not catalog_path.exists():
        return {}, {}
    bundle = json.loads(catalog_path.read_text(encoding="utf-8"))
    group_lookup: dict[str, str] = {}
    malware_lookup: dict[str, str] = {}

    for obj in bundle.get("objects", []):
        if obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        obj_type = obj.get("type")
        if obj_type not in {"intrusion-set", "malware"}:
            continue
        canonical = str(obj.get("name", "")).strip()
        if not canonical:
            continue
        names = [canonical]
        for field in ("aliases", "x_mitre_aliases"):
            for alias in obj.get(field, []) or []:
                alias_str = str(alias).strip()
                if alias_str and alias_str not in names:
                    names.append(alias_str)

        target = group_lookup if obj_type == "intrusion-set" else malware_lookup
        for alias_name in names:
            key = alias_name.lower()
            if key in _AMBIGUOUS_SINGLE_WORDS:
                continue
            if len(alias_name) <= 3 and not _GROUP_ID_RE.fullmatch(alias_name):
                continue
            # Prefer exact canonical match over overriding an existing short alias.
            if alias_name == canonical or alias_name not in target:
                target[alias_name] = canonical

    return group_lookup, malware_lookup


def compile_entity_patterns(
    lookup: dict[str, str],
) -> tuple[tuple[re.Pattern[str], str], ...]:
    """Pre-compile word-boundary regexes for entity name lookups."""
    compiled: list[tuple[re.Pattern[str], str]] = []
    for alias, canonical in lookup.items():
        flags = 0 if len(alias) <= 5 else re.IGNORECASE
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])",
            flags,
        )
        compiled.append((pattern, canonical))
    return tuple(compiled)


def _match_compiled_entities(
    text: str, compiled: tuple[tuple[re.Pattern[str], str], ...]
) -> set[str]:
    return {canonical for pattern, canonical in compiled if pattern.search(text)}


_GROUP_CANONICAL_MAP = {
    "Sandworm": "Sandworm Team",
    "Gamaredon": "Gamaredon Group",
}


def parse_groups_and_malware(
    markdown: str,
    title: str,
    group_lookup: dict[str, str] | None = None,
    malware_lookup: dict[str, str] | None = None,
    *,
    compiled_groups: tuple[tuple[re.Pattern[str], str], ...] | None = None,
    compiled_malware: tuple[tuple[re.Pattern[str], str], ...] | None = None,
) -> tuple[list[str], list[str]]:
    """Extract named threat groups and malware mentioned in an advisory."""
    body = _strip_footer_sections(markdown)
    groups: set[str] = set()
    malware: set[str] = set()

    if compiled_groups is not None:
        groups.update(_match_compiled_entities(body, compiled_groups))
    elif group_lookup:
        groups.update(
            _match_compiled_entities(body, compile_entity_patterns(group_lookup))
        )

    if compiled_malware is not None:
        malware.update(_match_compiled_entities(body, compiled_malware))
    elif malware_lookup:
        malware.update(
            _match_compiled_entities(body, compile_entity_patterns(malware_lookup))
        )

    for match in _GROUP_ID_RE.findall(body):
        groups.add(match)

    for known in _KNOWN_RECENT_GROUPS:
        pat = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(known)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        if pat.search(body):
            groups.add(known)

    for known in _KNOWN_RECENT_MALWARE:
        pat = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(known)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        if pat.search(body):
            malware.add(known)

    for ctx_name in _CONTEXTUAL_THREAT_NAMES:
        pat = re.compile(
            rf"\b{re.escape(ctx_name)}\s+(?:variant\s+)?(?:ransomware|group|threat\s+actors?|malware)\b",
            re.IGNORECASE,
        )
        if pat.search(body):
            malware.add(ctx_name)

    stop_match = _STOP_RANSOMWARE_TITLE_RE.search(title)
    if stop_match:
        subject = re.sub(
            r"\b(?:ransomware|data\s+extortion\s+group|extortion\s+group|"
            r"threat\s+actors?|affiliates?|variants?)\b",
            "",
            stop_match.group(1),
            flags=re.IGNORECASE,
        )
        subject = WS_RE.sub(" ", subject).strip(" :-,")
        if subject and len(subject) >= 3:
            malware.add(subject)

    normalized_groups = {_GROUP_CANONICAL_MAP.get(g, g) for g in groups}
    return sorted(normalized_groups), sorted(malware)


def parse_advisory_markdown(
    advisory_id: str,
    url: str,
    markdown: str,
    *,
    metadata_title: str | None = None,
    scraper: str = "",
    scraped_utc: str = "",
    group_lookup: dict[str, str] | None = None,
    malware_lookup: dict[str, str] | None = None,
    compiled_groups: tuple[tuple[re.Pattern[str], str], ...] | None = None,
    compiled_malware: tuple[tuple[re.Pattern[str], str], ...] | None = None,
) -> dict[str, Any]:
    """Parse one CISA advisory markdown document into a structured row."""
    title = parse_title(markdown, metadata_title=metadata_title)
    release_date, last_revised_date = parse_dates(markdown)
    agencies, agency_categories = parse_co_authoring_agencies(markdown)
    license_note, license_reason = classify_license(
        markdown, agencies, agency_categories
    )
    named_groups, named_malware = parse_groups_and_malware(
        markdown,
        title,
        group_lookup=group_lookup,
        malware_lookup=malware_lookup,
        compiled_groups=compiled_groups,
        compiled_malware=compiled_malware,
    )
    attack_table = parse_attack_table(markdown)

    return {
        "id": advisory_id,
        "url": url,
        "title": title,
        "release_date": release_date,
        "last_revised_date": last_revised_date,
        "co_authoring_agencies": agencies,
        "named_groups": named_groups,
        "named_malware": named_malware,
        "attack_table": attack_table,
        "license_note": license_note,
        "license_reason": license_reason,
        "markdown_file": f"{advisory_id}.md",
        "scraper": scraper,
        "scraped_utc": scraped_utc,
    }


def _load_json_or_default(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def discover_advisory_urls(
    out_dir: Path,
    tracker: CreditTracker,
    *,
    firecrawl_key: str,
    tavily_key: str,
    supplement_years: list[str] | None = None,
    force: bool = False,
) -> list[dict[str, str]]:
    """Discover all CISA cybersecurity advisory URLs and persist them deterministically."""
    urls_path = out_dir / "advisory_urls.json"
    raw_path = out_dir / "discovered_raw_urls.json"
    if urls_path.exists() and not force and not supplement_years:
        return list(json.loads(urls_path.read_text(encoding="utf-8")))

    all_raw_urls: list[str] = []
    if raw_path.exists() and not force:
        raw_obj = json.loads(raw_path.read_text(encoding="utf-8"))
        all_raw_urls.extend(raw_obj.get("urls", []))
    else:
        tracker.check_budget("firecrawl", 1)
        payload = {
            "url": CISA_ADVISORIES_INDEX_URL,
            "sitemap": "include",
            "includeSubdomains": False,
            "ignoreQueryParameters": True,
            "limit": 20000,
        }
        status, resp = post_json_with_retry(FIRECRAWL_MAP_URL, payload, firecrawl_key)
        credits_used = int(resp.get("creditsUsed", 1) or 1)
        links = extract_links_from_map_response(resp)
        tracker.record(
            "firecrawl",
            "/v2/map",
            credits_used,
            status,
            url_count=len(links),
            note="discover_cisa_advisories",
        )
        all_raw_urls.extend(links)

    if supplement_years:
        for year_2d in supplement_years:
            search_term = f"aa{year_2d}"
            if tracker.remaining("firecrawl") >= 1 and firecrawl_key:
                tracker.check_budget("firecrawl", 1)
                payload = {
                    "url": CISA_ADVISORIES_INDEX_URL,
                    "search": search_term,
                    "sitemap": "include",
                    "includeSubdomains": False,
                    "ignoreQueryParameters": True,
                    "limit": 5000,
                }
                status, resp = post_json_with_retry(
                    FIRECRAWL_MAP_URL, payload, firecrawl_key
                )
                credits_used = int(resp.get("creditsUsed", 1) or 1)
                links = extract_links_from_map_response(resp)
                tracker.record(
                    "firecrawl",
                    "/v2/map",
                    credits_used,
                    status,
                    url_count=len(links),
                    note=f"supplement_{search_term}",
                )
                all_raw_urls.extend(links)
            elif tracker.remaining("tavily") >= 1 and tavily_key:
                tracker.check_budget("tavily", 1)
                payload = {
                    "query": f"site:cisa.gov/news-events/cybersecurity-advisories/{search_term}",
                    "search_depth": "basic",
                    "max_results": 20,
                    "include_domains": ["cisa.gov"],
                }
                status, resp = post_json_with_retry(
                    TAVILY_SEARCH_URL, payload, tavily_key
                )
                credits_used = int(resp.get("usage", {}).get("credits", 1) or 1)
                links = [
                    str(r["url"])
                    for r in resp.get("results", [])
                    if isinstance(r, dict) and r.get("url")
                ]
                tracker.record(
                    "tavily",
                    "/search",
                    credits_used,
                    status,
                    url_count=len(links),
                    note=f"supplement_{search_term}",
                )
                all_raw_urls.extend(links)

    dedup_raw = sorted(set(all_raw_urls))
    _write_json(
        raw_path,
        {
            "total_raw_urls": len(dedup_raw),
            "prefix_counts": summarize_discovered_paths(dedup_raw),
            "urls": dedup_raw,
        },
    )

    by_id: dict[str, str] = {}
    for raw_url in dedup_raw:
        norm = normalize_advisory_url(raw_url)
        if norm is not None:
            adv_id, canonical = norm
            by_id[adv_id] = canonical

    records = [
        {"id": adv_id, "url": by_id[adv_id]}
        for adv_id in sorted(by_id, key=advisory_sort_key)
    ]
    _write_json(urls_path, records)
    return records


def fetch_site_terms(
    out_dir: Path,
    tracker: CreditTracker,
    *,
    firecrawl_key: str,
    force: bool = False,
) -> Path:
    """Scrape CISA terms-of-use and linking-policy pages into ``site_terms.md``."""
    terms_path = out_dir / "site_terms.md"
    if terms_path.exists() and not force:
        return terms_path

    sections: list[str] = []
    for label, url in (
        ("CISA Terms of Use", CISA_TERMS_URL),
        ("CISA Linking Policy", CISA_LINKING_POLICY_URL),
    ):
        tracker.check_budget("firecrawl", 1)
        payload = {
            "url": url,
            "formats": ["markdown"],
            "onlyMainContent": True,
            "timeout": 30000,
        }
        status, resp = post_json_with_retry(FIRECRAWL_SCRAPE_URL, payload, firecrawl_key)
        data = resp.get("data", {}) if isinstance(resp.get("data"), dict) else {}
        meta = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
        credits_used = int(meta.get("creditsUsed", resp.get("creditsUsed", 1)) or 1)
        tracker.record(
            "firecrawl",
            "/v2/scrape",
            credits_used,
            status,
            url_count=1,
            note=f"site_terms:{url}",
        )
        md = str(data.get("markdown", "")).strip()
        sections.append(f"## {label} ({url})\n\n{md}\n")

    terms_path.write_text("\n---\n\n".join(sections), encoding="utf-8")
    return terms_path


def _scrape_one_firecrawl(
    adv_id: str,
    url: str,
    tracker: CreditTracker,
    firecrawl_key: str,
) -> tuple[str | None, dict[str, Any]]:
    tracker.check_budget("firecrawl", 1)
    payload = {
        "url": url,
        "formats": ["markdown"],
        "onlyMainContent": True,
        "timeout": 30000,
    }
    status, resp = post_json_with_retry(FIRECRAWL_SCRAPE_URL, payload, firecrawl_key)
    data = resp.get("data", {}) if isinstance(resp.get("data"), dict) else {}
    meta = data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {}
    credits_used = int(meta.get("creditsUsed", resp.get("creditsUsed", 1)) or 1)
    tracker.record(
        "firecrawl",
        "/v2/scrape",
        credits_used,
        status,
        url_count=1,
        note=adv_id,
    )
    markdown = str(data.get("markdown", "")).strip()
    status_code = meta.get("statusCode", status)
    now_utc = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    if not markdown or (isinstance(status_code, int) and status_code >= 400):
        return None, {
            "url": url,
            "scraper": "firecrawl",
            "scraped_utc": now_utc,
            "status_code": status_code,
            "error": str(meta.get("error") or "empty_or_error_status"),
        }
    return markdown, {
        "url": url,
        "metadata_title": str(meta.get("title", "")),
        "source_url": str(meta.get("sourceURL", url)),
        "status_code": status_code,
        "scraper": "firecrawl",
        "scraped_utc": now_utc,
        "error": None,
    }


def _scrape_batch_tavily(
    batch: list[dict[str, str]],
    tracker: CreditTracker,
    tavily_key: str,
) -> tuple[dict[str, tuple[str, dict[str, Any]]], dict[str, dict[str, Any]]]:
    needed = max(1, math.ceil(len(batch) / 5))
    tracker.check_budget("tavily", needed)
    urls = [item["url"] for item in batch]
    payload = {
        "urls": urls,
        "extract_depth": "basic",
        "format": "markdown",
    }
    status, resp = post_json_with_retry(
        TAVILY_EXTRACT_URL, payload, tavily_key, timeout=120
    )
    results = resp.get("results", []) or []
    failed = resp.get("failed_results", []) or []
    usage = resp.get("usage", {}) if isinstance(resp.get("usage"), dict) else {}
    default_credits = math.ceil(len(results) / 5) if results else 0
    credits_used = int(usage.get("credits", default_credits))
    tracker.record(
        "tavily",
        "/extract",
        credits_used,
        status,
        url_count=len(urls),
        note=f"batch_{batch[0]['id']}..{batch[-1]['id']}",
    )

    now_utc = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
    url_to_id = {item["url"].rstrip("/").lower(): item["id"] for item in batch}
    successes: dict[str, tuple[str, dict[str, Any]]] = {}
    failures: dict[str, dict[str, Any]] = {}

    for res in results:
        res_url = str(res.get("url", ""))
        adv_id = url_to_id.get(res_url.rstrip("/").lower())
        if adv_id is None:
            norm = normalize_advisory_url(res_url)
            adv_id = norm[0] if norm else None
        if adv_id is None:
            continue
        md = str(res.get("raw_content", "")).strip()
        if md:
            successes[adv_id] = (
                md,
                {
                    "url": res_url,
                    "metadata_title": "",
                    "source_url": res_url,
                    "status_code": 200,
                    "scraper": "tavily",
                    "scraped_utc": now_utc,
                    "error": None,
                },
            )
        else:
            failures[adv_id] = {
                "url": res_url,
                "scraper": "tavily",
                "scraped_utc": now_utc,
                "status_code": 200,
                "error": "empty_raw_content",
            }

    for fail in failed:
        fail_url = str(fail.get("url", ""))
        adv_id = url_to_id.get(fail_url.rstrip("/").lower())
        if adv_id is None:
            norm = normalize_advisory_url(fail_url)
            adv_id = norm[0] if norm else None
        if adv_id is not None:
            failures[adv_id] = {
                "url": fail_url,
                "scraper": "tavily",
                "scraped_utc": now_utc,
                "status_code": None,
                "error": str(fail.get("error", "tavily_extract_failed")),
            }

    for item in batch:
        if item["id"] not in successes and item["id"] not in failures:
            failures[item["id"]] = {
                "url": item["url"],
                "scraper": "tavily",
                "scraped_utc": now_utc,
                "status_code": None,
                "error": "missing_from_tavily_response",
            }

    return successes, failures


def select_dry_run_records(
    records: list[dict[str, str]], count: int, seed: int
) -> list[dict[str, str]]:
    """Deterministically pick ``count`` advisories across the sorted list."""
    if len(records) <= count:
        return list(records)
    rng = random.Random(seed)
    chosen = rng.sample(records, count)
    return sorted(chosen, key=lambda r: advisory_sort_key(r["id"]))


def scrape_advisories(
    records: list[dict[str, str]],
    out_dir: Path,
    tracker: CreditTracker,
    *,
    backend: str,
    firecrawl_key: str,
    tavily_key: str,
    tavily_batch_size: int = 5,
    sleep_sec: float = 0.5,
    force: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Scrape advisory pages to ``<out_dir>/<ID>.md`` with persistent state."""
    meta_path = out_dir / "scrape_meta.json"
    failed_path = out_dir / "failed_urls.json"
    scrape_meta: dict[str, dict[str, Any]] = _load_json_or_default(meta_path, {})
    failed_urls: dict[str, dict[str, Any]] = _load_json_or_default(failed_path, {})

    pending: list[dict[str, str]] = []
    for rec in records:
        md_path = out_dir / f"{rec['id']}.md"
        if md_path.exists() and md_path.stat().st_size > 0 and not force:
            continue
        pending.append(rec)

    if not pending:
        return scrape_meta, failed_urls

    chosen_backend = backend
    if chosen_backend == "auto":
        if firecrawl_key and tracker.remaining("firecrawl") >= len(pending):
            chosen_backend = "firecrawl"
        elif tavily_key and tracker.remaining("tavily") >= math.ceil(len(pending) / 5):
            chosen_backend = "tavily"
        elif firecrawl_key and tracker.remaining("firecrawl") > 0:
            chosen_backend = "firecrawl"
        else:
            chosen_backend = "tavily"

    if chosen_backend == "firecrawl":
        for idx, rec in enumerate(pending):
            adv_id = rec["id"]
            try:
                md, info = _scrape_one_firecrawl(
                    adv_id, rec["url"], tracker, firecrawl_key
                )
            except BudgetExceededError:
                print(f"Stopped at {adv_id}: firecrawl credit cap reached.")
                break
            except (HttpRequestError, RuntimeError) as exc:
                failed_urls[adv_id] = {
                    "url": rec["url"],
                    "scraper": "firecrawl",
                    "error": str(exc),
                }
                _write_json(failed_path, failed_urls)
                if sleep_sec > 0 and idx + 1 < len(pending):
                    time.sleep(sleep_sec)
                continue

            if md is not None:
                (out_dir / f"{adv_id}.md").write_text(md, encoding="utf-8")
                scrape_meta[adv_id] = info
                failed_urls.pop(adv_id, None)
                _write_json(meta_path, scrape_meta)
                _write_json(failed_path, failed_urls)
            else:
                failed_urls[adv_id] = info
                _write_json(failed_path, failed_urls)

            if sleep_sec > 0 and idx + 1 < len(pending):
                time.sleep(sleep_sec)

    elif chosen_backend == "tavily":
        batch_size = max(1, min(MAX_TAVILY_BATCH, tavily_batch_size))
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            try:
                successes, failures = _scrape_batch_tavily(
                    batch, tracker, tavily_key
                )
            except BudgetExceededError:
                print(f"Stopped at batch {start}: tavily credit cap reached.")
                break
            except (HttpRequestError, RuntimeError) as exc:
                for item in batch:
                    failed_urls[item["id"]] = {
                        "url": item["url"],
                        "scraper": "tavily",
                        "error": str(exc),
                    }
                _write_json(failed_path, failed_urls)
                if sleep_sec > 0 and start + batch_size < len(pending):
                    time.sleep(sleep_sec)
                continue

            for adv_id, (md, info) in successes.items():
                (out_dir / f"{adv_id}.md").write_text(md, encoding="utf-8")
                scrape_meta[adv_id] = info
                failed_urls.pop(adv_id, None)

            for adv_id, info in failures.items():
                failed_urls[adv_id] = info

            _write_json(meta_path, scrape_meta)
            _write_json(failed_path, failed_urls)
            if sleep_sec > 0 and start + batch_size < len(pending):
                time.sleep(sleep_sec)
    else:
        raise ValueError(f"Unsupported backend: {chosen_backend!r}")

    return scrape_meta, failed_urls


def compare_tavily_dry_run(
    records: list[dict[str, str]],
    out_dir: Path,
    tracker: CreditTracker,
    tavily_key: str,
) -> None:
    """Extract the dry-run URLs via Tavily into ``dry_run_tavily_compare/``."""
    if not records or not tavily_key:
        return
    compare_dir = out_dir / "dry_run_tavily_compare"
    compare_dir.mkdir(parents=True, exist_ok=True)
    successes, failures = _scrape_batch_tavily(records, tracker, tavily_key)
    for adv_id, (md, _info) in successes.items():
        (compare_dir / f"{adv_id}.md").write_text(md, encoding="utf-8")
    _write_json(
        compare_dir / "compare_summary.json",
        {
            "succeeded": sorted(successes),
            "failed": failures,
        },
    )


def _git_info() -> tuple[str, bool]:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                text=True,
            ).strip()
        )
        return commit, dirty
    except (subprocess.SubprocessError, OSError):
        return "unknown", True


def _extract_site_terms_quote(terms_path: Path) -> str:
    if not terms_path.exists():
        return "site_terms.md not fetched yet"
    text = terms_path.read_text(encoding="utf-8")
    for para in text.split("\n\n"):
        cleaned = WS_RE.sub(" ", para).strip()
        if "public domain" in cleaned.lower() or "copyright" in cleaned.lower():
            return cleaned[:600]
    return WS_RE.sub(" ", text).strip()[:600]


def _dir_size_human(path: Path) -> str:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    for unit in ("B", "K", "M", "G"):
        if total < 1024 or unit == "G":
            return f"{total:.1f}{unit}" if unit != "B" else f"{total}B"
        total /= 1024.0
    return f"{total:.1f}G"


def build_jsonl_and_fetch_txt(
    records: list[dict[str, str]],
    out_dir: Path,
    tracker: CreditTracker,
    *,
    catalog_path: Path | None,
    seed: int,
) -> dict[str, Any]:
    """Parse all downloaded ``<ID>.md`` files into ``advisories.jsonl`` and ``FETCH.txt``."""
    scrape_meta: dict[str, dict[str, Any]] = _load_json_or_default(
        out_dir / "scrape_meta.json", {}
    )
    failed_urls: dict[str, dict[str, Any]] = _load_json_or_default(
        out_dir / "failed_urls.json", {}
    )
    group_lookup, malware_lookup = load_attack_entities(catalog_path)
    compiled_groups = compile_entity_patterns(group_lookup)
    compiled_malware = compile_entity_patterns(malware_lookup)

    url_by_id = {rec["id"]: rec["url"] for rec in records}
    md_files = sorted(
        (
            p
            for p in out_dir.glob("AA*.md")
            if normalize_advisory_url(
                f"https://www.cisa.gov/news-events/cybersecurity-advisories/{p.stem.lower()}"
            )
            is not None
        ),
        key=lambda p: advisory_sort_key(p.stem.upper()),
    )

    rows: list[dict[str, Any]] = []
    for md_path in md_files:
        adv_id = md_path.stem.upper()
        meta = scrape_meta.get(adv_id, {})
        url = url_by_id.get(
            adv_id,
            meta.get(
                "url",
                f"https://www.cisa.gov/news-events/cybersecurity-advisories/{adv_id.lower()}",
            ),
        )
        markdown = md_path.read_text(encoding="utf-8")
        row = parse_advisory_markdown(
            adv_id,
            url,
            markdown,
            metadata_title=meta.get("metadata_title"),
            scraper=str(meta.get("scraper", "")),
            scraped_utc=str(meta.get("scraped_utc", "")),
            compiled_groups=compiled_groups,
            compiled_malware=compiled_malware,
        )
        rows.append(row)

    jsonl_path = out_dir / "advisories.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    license_counts = Counter(row["license_note"] for row in rows)
    release_dates = sorted(
        row["release_date"] for row in rows if row.get("release_date")
    )
    with_attack_table = sum(1 for row in rows if row["attack_table"])
    total_attack_rows = sum(len(row["attack_table"]) for row in rows)
    with_groups = sum(1 for row in rows if row["named_groups"])
    with_malware = sum(1 for row in rows if row["named_malware"])
    with_revised = sum(1 for row in rows if row["last_revised_date"])

    git_commit, git_dirty = _git_info()
    terms_quote = _extract_site_terms_quote(out_dir / "site_terms.md")
    fetched_utc = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")

    stats = {
        "discovered_urls": len(records),
        "markdown_files": len(md_files),
        "parsed_rows": len(rows),
        "failed_urls": len(failed_urls),
        "release_date_count": len(release_dates),
        "release_date_min": release_dates[0] if release_dates else None,
        "release_date_max": release_dates[-1] if release_dates else None,
        "last_revised_count": with_revised,
        "with_named_groups": with_groups,
        "with_named_malware": with_malware,
        "with_attack_table": with_attack_table,
        "total_attack_table_rows": total_attack_rows,
        "license_counts": dict(sorted(license_counts.items())),
        "firecrawl_credits_used": tracker.used("firecrawl"),
        "firecrawl_credits_cap": tracker.cap("firecrawl"),
        "tavily_credits_used": tracker.used("tavily"),
        "tavily_credits_cap": tracker.cap("tavily"),
    }

    fetch_lines = [
        "name: cisa_advisories",
        f"url: {CISA_ADVISORIES_INDEX_URL}",
        f"fetched_utc: {fetched_utc}",
        f"git_commit: {git_commit}",
        f"git_dirty: {str(git_dirty).lower()}",
        f"seed: {seed}",
        f"discovered_urls: {stats['discovered_urls']}",
        f"scraped_markdown_files: {stats['markdown_files']}",
        f"parsed_rows: {stats['parsed_rows']}",
        f"failed_urls: {stats['failed_urls']}",
        f"release_date_min: {stats['release_date_min']}",
        f"release_date_max: {stats['release_date_max']}",
        f"with_attack_table: {stats['with_attack_table']}",
        f"total_attack_table_rows: {stats['total_attack_table_rows']}",
        f"license_us_gov: {license_counts.get('us_gov', 0)}",
        f"license_joint_review_needed: {license_counts.get('joint_review_needed', 0)}",
        f"license_third_party: {license_counts.get('third_party', 0)}",
        f"firecrawl_credits_used: {tracker.used('firecrawl')}/{tracker.cap('firecrawl')}",
        f"tavily_credits_used: {tracker.used('tavily')}/{tracker.cap('tavily')}",
        f"site_terms_url: {CISA_TERMS_URL}",
        f"site_linking_policy_url: {CISA_LINKING_POLICY_URL}",
        f"site_terms_quote: {terms_quote}",
        f"size: {_dir_size_human(out_dir)}",
    ]
    (out_dir / "FETCH.txt").write_text(
        "\n".join(fetch_lines) + "\n", encoding="utf-8"
    )
    return stats


def _default_catalog_path() -> Path | None:
    raw_dir = os.environ.get("CYBERCTI_RAW_DIR")
    candidates = []
    if raw_dir:
        candidates.append(Path(raw_dir) / "catalogs" / "attack" / "enterprise-attack.json")
    candidates.append(Path("data/raw/catalogs/attack/enterprise-attack.json"))
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--catalog-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--firecrawl-cap", type=int, default=DEFAULT_FIRECRAWL_CAP)
    parser.add_argument("--tavily-cap", type=int, default=DEFAULT_TAVILY_CAP)
    parser.add_argument(
        "--backend", choices=("firecrawl", "tavily", "auto"), default="firecrawl"
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "full", "discover-only", "parse-only"),
        default="dry-run",
    )
    parser.add_argument("--dry-run-count", type=int, default=5)
    parser.add_argument("--compare-tavily", action="store_true")
    parser.add_argument("--tavily-batch-size", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--supplement-years", default="")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    catalog_path = args.catalog_path or _default_catalog_path()

    tracker = CreditTracker(
        out_dir / "credits_log.jsonl",
        firecrawl_cap=args.firecrawl_cap,
        tavily_cap=args.tavily_cap,
    )

    firecrawl_key = os.environ.get("FIRECRAWL_API_KEY", "")
    tavily_key = os.environ.get("TAVILY_API_KEY", "")
    supplement_years = [
        y.strip() for y in args.supplement_years.split(",") if y.strip()
    ]

    if args.mode == "parse-only":
        records = _load_json_or_default(out_dir / "advisory_urls.json", [])
        stats = build_jsonl_and_fetch_txt(
            records,
            out_dir,
            tracker,
            catalog_path=catalog_path,
            seed=args.seed,
        )
        print(json.dumps(stats, indent=2, sort_keys=True))
        return 0

    records = discover_advisory_urls(
        out_dir,
        tracker,
        firecrawl_key=firecrawl_key,
        tavily_key=tavily_key,
        supplement_years=supplement_years or None,
        force=args.force,
    )
    fetch_site_terms(
        out_dir,
        tracker,
        firecrawl_key=firecrawl_key,
        force=args.force,
    )

    if args.mode == "discover-only":
        print(
            json.dumps(
                {
                    "discovered_urls": len(records),
                    "firecrawl_credits_used": tracker.used("firecrawl"),
                    "tavily_credits_used": tracker.used("tavily"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    target_records = (
        select_dry_run_records(records, args.dry_run_count, args.seed)
        if args.mode == "dry-run"
        else records
    )

    scrape_advisories(
        target_records,
        out_dir,
        tracker,
        backend=args.backend,
        firecrawl_key=firecrawl_key,
        tavily_key=tavily_key,
        tavily_batch_size=args.tavily_batch_size,
        sleep_sec=args.sleep,
        force=args.force,
    )

    if args.mode == "dry-run" and args.compare_tavily:
        compare_tavily_dry_run(target_records, out_dir, tracker, tavily_key)

    stats = build_jsonl_and_fetch_txt(
        records,
        out_dir,
        tracker,
        catalog_path=catalog_path,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
