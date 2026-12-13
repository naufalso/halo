"""AI judge labels for t01 to t03 (CVE to ATT&CK, CTID method), benchmark v2 track A.

One judge call per CVE returns the three CTID mapping types (exploitation technique,
primary impact, secondary impact), each as an ordered list of ATT&CK 20.1 technique
IDs (empty for "none") and a quoted evidence span from the CVE description. This
module holds the pure parts the labelling kit runner takes: the static prompt prefix,
the request builder, the parser, the evidence checker, the mapping from one vote to
the t01, t02 and t03 labels, the per-task majority and the item builder. Prompts and
answers of the items are those of the existing generators (``cybercti.tasks.t01`` to
``t03`` and ``cybercti.data.nvd.technique_items``).

Label rules (frozen in ``pilot_rules.md`` before the first paid call):

* A vote's label for a mapping type is its first technique after the resolver, or
  ``"none"`` when its list is empty. IDs the resolver cannot map to an active 20.1
  technique are dropped from the list; when that empties a non-empty list the vote
  abstains for that type (label ``None``). A vote that fails to parse abstains for
  every type.
* t03 uses the t02 majority: the primary techniques shown are the t02 gold and its
  ``valid_techniques``. Each vote's secondary list loses every technique equal to a
  shown primary or to the parent of one (as the generator does); its t03 label is the
  first technique left, or ``"none"``.
* Majority: a label given by at least 2 of the 3 votes (``"none"`` counts as a label).
  A ``"none"`` majority means no item. No majority means ``majority: null``: the item
  waits for a person and stays out of the test file.
* ``valid_techniques``: other techniques of the same type (any position) named by at
  least 2 votes, ordered by vote count, then mean position, then ID.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from cybercti.data.nvd import (
    NVD_LICENSE,
    TECHNIQUE_REPLY,
    TechniqueResolver,
    strip_technique_ids,
    user_prompt,
)
from cybercti.schema import ChatMessage, Item, ItemMeta, canonical_answer_json
from cybercti.tasks import t01, t02, t03

PROMPT_V1 = "trackA-ctid-v1"
# v2 (Dec 10, orchestrator decision after Meta refused about half of the v1 calibration
# prompts on content policy): the same method, output and technique list, framed as
# defensive classification of public CVE records for a threat intelligence benchmark.
PROMPT_V2 = "trackA-ctid-v2"
# v3 (Dec 10, orchestrator decision after the v1 pilot missed the calibration bar): the v1
# framing plus the CTID KEV mapping conventions and 9 worked examples from frozen TRAIN rows.
# "trackA-ctid-v3" was a first draft: its prefix was built (prompt/prefix_trackA-ctid-v3.txt)
# but no call used it. v3b replaced it before any v3 call (examples now agree with the
# conventions; no calibration wording).
PROMPT_V3 = "trackA-ctid-v3b"
PROMPT_VERSION = PROMPT_V3
PROMPT_VERSIONS = (PROMPT_V1, PROMPT_V2, PROMPT_V3)
_HEADS = {
    PROMPT_V1: (
        "You are a cyber threat intelligence analyst. You map vulnerabilities to MITRE "
        "ATT&CK Enterprise techniques (ATT&CK v20.1) following the CTID CVE-to-ATT&CK "
        "methodology.\n\n"
    ),
    PROMPT_V3: (
        "You are a cyber threat intelligence analyst. You map vulnerabilities to MITRE "
        "ATT&CK Enterprise techniques (ATT&CK v20.1) following the CTID CVE-to-ATT&CK "
        "methodology.\n\n"
    ),
    PROMPT_V2: (
        "You are a cyber threat intelligence analyst on a defensive team. You label public "
        "vulnerability records (published CVE descriptions) for a threat intelligence "
        "benchmark: each record gets the MITRE ATT&CK Enterprise technique categories "
        "(ATT&CK v20.1) that the CTID CVE-to-ATT&CK methodology assigns, as defenders use "
        "them to prioritise detection and mitigation. This is classification only: you "
        "never write exploit steps, payloads, code or attack instructions, and you never add "
        "detail beyond the published record. You return technique IDs and a short phrase "
        "quoted from the record.\n\n"
    ),
}
_USER = {
    PROMPT_V1: "CVE ID: {cve}\nDescription: {excerpt}\n\nReply with the JSON object for this CVE.",
    PROMPT_V3: "CVE ID: {cve}\nDescription: {excerpt}\n\nReply with the JSON object for this CVE.",
    PROMPT_V2: (
        "Public CVE record to classify for the defensive benchmark.\n"
        "CVE ID: {cve}\nDescription: {excerpt}\n\n"
        "Reply with the JSON object of ATT&CK technique IDs for this record."
    ),
}
BENCHMARK_VERSION = "v2-provisional"
BUILDER_VERSION = "bsu2-trackA-0.1.0"
MAPPING_TYPES = ("exploitation_technique", "primary_impact", "secondary_impact")
TASK_OF = {
    "exploitation_technique": "t01",
    "primary_impact": "t02",
    "secondary_impact": "t03",
}
TASK_SPEC = {
    "t01": (t01.SYSTEM_PROMPT, t01.QUESTION, t01.GENERATOR_VERSION),
    "t02": (t02.SYSTEM_PROMPT, t02.QUESTION, t02.GENERATOR_VERSION),
    "t03": (t03.SYSTEM_PROMPT, t03.QUESTION, t03.GENERATOR_VERSION),
}
MAX_TECHNIQUES = 3
MIN_QUOTE_CHARS = 8

# --------------------------------------------------------------------------------------
# Static prompt prefix
# --------------------------------------------------------------------------------------

# Condensed from the CTID CVE-to-ATT&CK methodology (attack_to_cve methodology.md,
# Apache-2.0). Every ID here must be an active ATT&CK 20.1 Enterprise technique; the
# methodology's mobile IDs (T1446, T1632) and its "T1557 (Adversary-in-the-Browser)"
# for XSS (T1185 in its own example) are replaced by the Enterprise equivalents, and
# T1562 (revoked in 20.1) by T1685.
METHOD_TEXT = """\
## The CTID CVE-to-ATT&CK method

Three mapping types describe how a vulnerability is exploited and what it gives the adversary:
1. Exploitation technique: the method used to exploit the vulnerability (for example exploiting a public-facing application, or getting a user to open a malicious file).
2. Primary impact: the initial benefit the adversary gains directly by exploiting the vulnerability (for example running commands, reading files, escalating privileges).
3. Secondary impact: what the adversary can do next because of the primary impact.
Template: "The vulnerability allows the attacker to use [EXPLOITATION TECHNIQUE] to gain [PRIMARY IMPACT], which leads to [SECONDARY IMPACT]."

Rules:
- Map only what the CVE description supports. ATT&CK will not always have a technique for each type. When the description does not support a technique for a type, give no technique for it (an empty list). Secondary impact is often left empty.
- List the techniques that apply, most fitting first, at most 3 per type. Prefer a sub-technique when the description supports it, else the parent technique.
- A secondary impact must differ from the primary impact techniques and from their parent techniques.
- Prefer a specific technique over the generic exploitation techniques: T1190 (Initial Access), T1203 (Execution), T1068 (Privilege Escalation), T1211 (Defense Evasion), T1212 (Credential Access), T1210 (Lateral Movement). Use a generic one when nothing more specific fits.

Exploitation technique, by the steps needed to exploit the vulnerability:
- The attacker exploits a remotely reachable application or web interface: T1190.
- The attacker exploits an external remote service (VPN, remote access gateway): T1133; a service inside the network: T1210.
- The attacker uses valid, default or hard-coded credentials: T1078 (T1078.001 for default accounts).
- A user opens a malicious file: T1204.002; clicks a malicious link: T1204.001; visits a malicious web page: T1189. Where the file or link arrives by email: T1566.001 (attachment) or T1566.002 (link); by a third-party service: T1566.003; by removable media: T1091.
- The attacker sniffs unencrypted traffic: T1040. A local user or process exploits a local component to gain higher privileges: T1068.

Common mappings by vulnerability type (primary impact; secondary impact; exploitation technique):
- XSS: T1059.007; T1185; stored XSS T1189, other XSS T1204.001.
- OS command injection: T1059 (often T1059.004 on Unix, T1059.003 on Windows); none; T1190 or T1133 for remote services.
- Code injection, deserialization of untrusted data: T1059 (a sub-technique for the language when known).
- SQL injection: T1059; T1005, T1505.003, T1136, T1190 or T1565.001 depending on what the description says.
- XXE: T1059; T1005, T1046. XML entity expansion and infinite loops: T1499.004.
- Path traversal and symlink issues: see the functionality table (file read, write, delete); exploitation T1202 when the application is the proxy for file handling.
- Unrestricted file upload: T1505.003; T1059.
- Untrusted search path, DLL or library loading: T1574 (a sub-technique where it fits).
- Memory corruption (buffer overflow, use after free, type confusion, out-of-bounds write): T1574 and/or T1499.004 for denial of service; when the description says code execution, the execution or privilege escalation technique it gives (for example T1059, T1068, T1203).
- Memory read (out-of-bounds read, information leak): T1005 and/or T1499.004; T1211 or T1212.
- Credential management errors, cleartext transmission: T1552 (a sub-technique where applicable); T1078. Cleartext transmission exploitation: T1040.
- Hard-coded credentials: T1078.001. Weak passwords or hashing: secondary T1078, exploitation T1110. Excessive authentication attempts: primary T1078, exploitation T1110.001. Account lockout: T1531, exploitation T1110. Pass the hash: T1550.002.
- Authentication bypass by capture-replay: exploitation T1040.
- Open redirect: secondary T1036; exploitation T1566.002.
- CSRF: primary T1068; secondary by the functionality reached; exploitation T1204.001.
- Session fixation: T1563. Uncontrolled resource consumption: T1499 (a sub-technique for the resource). SSRF: T1090; T1135, T1005; exploitation T1133.
- Missing authentication, authorization or permission checks: map by the functionality the attacker reaches.

Common mappings by functionality gained (primary impact; secondary impact):
- Modify configuration: T1553 (subvert trust controls) or the technique for the setting changed. Disable protections or security tools: T1685. Restart or reboot: T1529.
- Create account: T1136; T1078. Password reset: T1098.
- Read memory or obtain sensitive data: T1005. Obtain credentials: T1552.
- Read files: T1005; T1003.008, T1552.001. Delete files: T1485; T1499.004.
- Create or upload a file: T1505.003; T1059. Write to an existing file: T1565.001; T1059, T1574, T1554.
- Change ownership or permissions: T1222.
"""

OUTPUT_TEXT = """\
## Your task and output

The user gives one CVE: its ID and its description. Map it with the method above to ATT&CK v20.1 Enterprise technique IDs from the list below. Reply with one JSON object and nothing else, in exactly this form:
{"exploitation_technique": {"techniques": ["Txxxx"], "evidence": "..."}, "primary_impact": {"techniques": ["Txxxx.xxx"], "evidence": "..."}, "secondary_impact": {"techniques": [], "evidence": ""}}

- "techniques": the technique IDs for that mapping type, most fitting first, at most 3. An empty list means none.
- "evidence": a span of the description, copied character for character (same words, case and punctuation), that supports the first technique. Keep it short (a phrase or one clause). Use "" when the list is empty. The same span may support more than one type.
- Use only IDs from the list below. Do not invent IDs.
"""


# Conventions of the CTID KEV mappings (Mappings Explorer kev sets), used from v3 on. They
# take precedence over the general method text. Written in general terms: no test or
# calibration description is quoted.
CONVENTIONS_TEXT = """\
## CTID KEV mapping conventions (they take precedence over the general method above)

Exploitation technique: what the attacker must have or do to trigger the flaw. Apply the first rule that fits, in this order.
1. A local user or process triggers the flaw to gain higher privileges (kernel, driver or local service flaws, local elevation of privilege, code run locally through an operating system component, escape from a sandbox, container or virtual machine): T1068.
2. The attacker must already hold administrative or other high privileges on the product to inject commands or run code: T1068, with T1078 as an alternative.
3. The attacker must be logged in with an ordinary account (an authenticated or authorized remote user): T1078. This rule comes before the injection and memory corruption rule.
4. An unauthenticated attacker injects into a network service or device (SQL injection, OS command injection, code injection), or corrupts memory so that a service or device component runs attacker-controlled code: T1055, with T1190 as an alternative when the service is internet-facing.
5. Other unauthenticated remote attacks on a public-facing web application, API or appliance (authentication bypass, path traversal, deserialization, file upload, file read, information disclosure): T1190. On a VPN or remote access gateway, or over a remote service protocol such as RDP: T1133.
6. A browser, scripting engine or JavaScript engine flaw reached through crafted web content: T1203, with T1189 as an alternative. Cross-site scripting in a web application that a victim views: T1204.001. A user opens a crafted file or document: T1204.002.
7. A flaw in a USB or removable media driver: T1091.

Primary impact: T1059 (or the sub-technique for the shell or language) when commands or code run; T1005 when files or data are read; T1505.003 when a file such as a web shell is written to a web server, or an authentication bypass on a web application leads to code execution; T1105 for client-side exploits (crafted files, documents or web content), which usually fetch a payload; T1611 for a container or virtual machine escape; T1068 when an attacker with an account gains higher privileges.

Secondary impact: give one when the description makes the next step clear (CTID gives one for about 40% of KEV CVEs). Examples: T1005 or T1003 after code execution with file access; T1083 after arbitrary file read; T1185 after script injection in a web application; T1498 or T1499 when the description also names denial of service. Otherwise leave it empty.
"""

# Worked examples, all from frozen t01 to t03 TRAIN rows (CTID Mappings Explorer labels, before
# the cutoff), chosen to agree with the conventions above. None is a test, calibration or
# candidate CVE (checked when the prefix is built). Each evidence span must occur in the
# frozen description.
FEWSHOT = (
    ("CVE-2021-35464", "The exploitation does not require authentication", "remote code execution can be triggered", ""),
    ("CVE-2021-26085", "Pre-Authorization Arbitrary File Read vulnerability", "view restricted resources", ""),
    ("CVE-2021-40539", "REST API authentication bypass", "resultant remote code execution", "resultant remote code execution"),
    ("CVE-2019-0708", "an unauthenticated attacker connects to the target system using RDP", "A remote code execution vulnerability exists", "sends specially crafted requests"),
    ("CVE-2021-22894", "allows a remote authenticated attacker", "execute arbitrary code as the root user", ""),
    ("CVE-2020-0787", "An elevation of privilege vulnerability exists", "improperly handles symbolic links", ""),
    ("CVE-2012-1535", "with SWF content in a Word document", "allows remote attackers to execute arbitrary code", ""),
    ("CVE-2015-5119", "via crafted Flash content that overrides a valueOf function", "allows remote attackers to execute arbitrary code", "execute arbitrary code or cause a denial of service (memory corruption)"),
    ("CVE-2022-24682", "An attacker could place HTML containing executable JavaScript inside element attributes", "executable JavaScript", "arbitrary markup to be injected into the document"),
)


def examples_text(train_items: dict[str, dict[str, dict]]) -> str:
    """The worked examples from frozen TRAIN items: cve -> task -> item (dicts as stored)."""
    parts = ["## Worked examples (CTID labels)\n"]
    for cve, ev_e, ev_p, ev_s in FEWSHOT:
        tasks = train_items[cve]
        desc = next(
            x for x in tasks["t01"]["prompt"][1]["content"].split("\n") if x.startswith("Description: ")
        )[len("Description: ") :]

        def techs(task: str) -> list[str]:
            it = tasks.get(task)
            if it is None:
                return []
            return [json.loads(it["answer"])["technique"], *it["meta"]["extra"].get("valid_techniques", [])][:MAX_TECHNIQUES]

        ans = {
            "exploitation_technique": {"techniques": techs("t01"), "evidence": ev_e},
            "primary_impact": {"techniques": techs("t02"), "evidence": ev_p},
            "secondary_impact": {"techniques": techs("t03"), "evidence": ev_s if techs("t03") else ""},
        }
        for mtype, span in (("exploitation_technique", ev_e), ("primary_impact", ev_p), ("secondary_impact", ev_s)):
            if ans[mtype]["techniques"] and not quote_found(span, desc):
                raise ValueError(f"few-shot evidence for {cve} {mtype} is not in its description")
        parts.append(f"CVE ID: {cve}\nDescription: {desc}\nAnswer: {json.dumps(ans)}\n")
    return "\n".join(parts)


def technique_list_text(resolver: TechniqueResolver) -> str:
    """All active ATT&CK Enterprise techniques as ``ID: name`` lines, sorted by ID."""
    lines = [
        f"{tid}: {resolver.names[tid]}"
        for tid in sorted(resolver.names, key=_tid_key)
        if resolver.status.get(tid) == "active"
    ]
    return "## ATT&CK v20.1 Enterprise techniques (ID: name)\n\n" + "\n".join(lines) + "\n"


def _tid_key(tid: str) -> tuple[int, int]:
    base, _, sub = tid[1:].partition(".")
    return int(base), int(sub) if sub else -1


def method_ids(text: str = METHOD_TEXT) -> list[str]:
    return sorted(set(re.findall(r"\bT\d{4}(?:\.\d{3})?\b", text)), key=_tid_key)


def system_prefix(
    resolver: TechniqueResolver, version: str = PROMPT_VERSION, examples: str | None = None
) -> str:
    """The static system message (cacheable). Raises if the method text has a stale ID."""
    bad = [t for t in method_ids() if resolver.status.get(t) != "active"]
    if bad:
        raise ValueError(f"method text has IDs that are not active in the catalog: {bad}")
    head = _HEADS[version]
    if version == PROMPT_V3:
        bad = [t for t in method_ids(CONVENTIONS_TEXT) if resolver.status.get(t) != "active"]
        if bad or not examples:
            raise ValueError(f"v3 needs examples and active convention IDs (bad: {bad})")
        return (
            head + METHOD_TEXT + "\n" + CONVENTIONS_TEXT + "\n" + OUTPUT_TEXT + "\n" + examples
            + "\n" + technique_list_text(resolver)
        )
    return head + METHOD_TEXT + "\n" + OUTPUT_TEXT + "\n" + technique_list_text(resolver)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def judge_user_message(cve_id: str, excerpt: str, version: str = PROMPT_VERSION) -> str:
    return _USER[version].format(cve=cve_id, excerpt=excerpt)


def build_request(
    *,
    item_id: str,
    cve_id: str,
    excerpt: str,
    prefix: str,
    subset: str,
    prompt_version: str = PROMPT_VERSION,
) -> dict[str, Any]:
    """One kit request row (one call per CVE per voter)."""
    return {
        "item_id": item_id,
        "task": "t01_t03",
        "cve_id": cve_id,
        "subset": subset,
        "prompt_version": prompt_version,
        "excerpt": excerpt,
        "source_excerpt": excerpt,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": judge_user_message(cve_id, excerpt, prompt_version)},
        ],
    }


def item_excerpt(description: str) -> str:
    """The description text the item shows (as ``technique_items`` builds it)."""
    return strip_technique_ids(description)


# --------------------------------------------------------------------------------------
# Parser and evidence checker
# --------------------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)
_NONE_WORDS = {"none", "n/a", "na", "null", ""}


class ParseError(ValueError):
    pass


def _extract_json(text: str) -> Any:
    s = text.strip()
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start, end = s.find("{"), s.rfind("}")
    if start < 0 or end <= start:
        raise ParseError("no JSON object in the reply")
    try:
        return json.loads(s[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ParseError(f"invalid JSON: {exc}") from exc


def parse_reply(text: str, resolver: TechniqueResolver) -> dict[str, Any]:
    """Parse one judge reply into the normalised answer. Raises ParseError.

    Answer per mapping type: ``raw`` (IDs as given, at most MAX_TECHNIQUES kept),
    ``techniques`` (resolved active 20.1 IDs, order kept, duplicates removed),
    ``unresolved`` (raw IDs the resolver rejected) and ``evidence`` (string).
    """
    obj = _extract_json(text)
    if not isinstance(obj, dict):
        raise ParseError("reply JSON is not an object")
    out: dict[str, Any] = {}
    for mtype in MAPPING_TYPES:
        if mtype not in obj:
            raise ParseError(f"missing key {mtype}")
        val = obj[mtype]
        if isinstance(val, str) and val.strip().lower() in _NONE_WORDS:
            val = {"techniques": [], "evidence": ""}
        if val is None:
            val = {"techniques": [], "evidence": ""}
        if not isinstance(val, dict):
            raise ParseError(f"{mtype} is not an object")
        techs = val.get("techniques", val.get("technique"))
        if techs is None:
            raise ParseError(f"{mtype} has no techniques field")
        if isinstance(techs, str):
            techs = [] if techs.strip().lower() in _NONE_WORDS else [techs]
        if not isinstance(techs, list) or not all(isinstance(t, str) for t in techs):
            raise ParseError(f"{mtype}.techniques is not a list of strings")
        raw = [t.strip() for t in techs if t.strip().lower() not in _NONE_WORDS]
        raw = raw[:MAX_TECHNIQUES]
        evidence = val.get("evidence", "")
        if evidence is None:
            evidence = ""
        if isinstance(evidence, list):
            evidence = " ".join(str(e) for e in evidence)
        if not isinstance(evidence, str):
            raise ParseError(f"{mtype}.evidence is not a string")
        resolved: list[str] = []
        unresolved: list[str] = []
        for t in raw:
            tid, _how = resolver.resolve(t)
            if tid is None:
                unresolved.append(t)
            elif tid not in resolved:
                resolved.append(tid)
        out[mtype] = {
            "raw": raw,
            "techniques": resolved,
            "unresolved": unresolved,
            "evidence": evidence,
        }
    return out


_QUOTE_TRANS = str.maketrans(
    {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"}
)


def norm_span(text: str) -> str:
    """NFKC, straight quotes and dashes, collapsed whitespace. Case is kept."""
    t = unicodedata.normalize("NFKC", text).translate(_QUOTE_TRANS)
    return re.sub(r"\s+", " ", t).strip()


def quote_found(quote: str, excerpt: str) -> bool:
    q = norm_span(quote).strip(" \"'")
    q = q.rstrip(".").strip()
    if len(q) < MIN_QUOTE_CHARS:
        return False
    return q in norm_span(excerpt)


def check_evidence(answer: dict[str, Any] | None, excerpt: str) -> tuple[list[dict], bool]:
    """Evidence list (common vote format) and evidence_ok for one parsed vote.

    evidence_ok: the vote parsed, and every mapping type with a non-empty technique
    list has a quote found in the excerpt (whitespace and quote marks normalised,
    case kept, at least MIN_QUOTE_CHARS characters) and no unresolved ID. A type with
    an empty list needs no quote.
    """
    if answer is None:
        return [], False
    evidence: list[dict] = []
    ok = True
    for mtype in MAPPING_TYPES:
        a = answer[mtype]
        if a["raw"]:
            found = quote_found(a["evidence"], excerpt)
            evidence.append(
                {"kind": "quote", "text": a["evidence"], "type": mtype, "found": found}
            )
            for tid in a["techniques"]:
                evidence.append({"kind": "catalog_id", "text": tid, "type": mtype})
            if not found or a["unresolved"]:
                ok = False
    return evidence, ok


# --------------------------------------------------------------------------------------
# Votes to task labels, majority
# --------------------------------------------------------------------------------------


def vote_label(answer: dict[str, Any] | None, mtype: str) -> str | None:
    """First resolved technique, ``"none"`` for an empty list, None to abstain."""
    if answer is None:
        return None
    a = answer[mtype]
    if a["techniques"]:
        return a["techniques"][0]
    if a["raw"]:
        return None  # only unresolvable IDs
    return "none"


def secondary_after_primary(
    answer: dict[str, Any] | None, shown_primary: list[str]
) -> tuple[str | None, list[str]]:
    """t03 label of one vote and its remaining secondary list, given the shown primary."""
    if answer is None:
        return None, []
    a = answer["secondary_impact"]
    if a["raw"] and not a["techniques"]:
        return None, []
    shown = set(shown_primary) | {t.split(".", 1)[0] for t in shown_primary}
    left = [t for t in a["techniques"] if t not in shown]
    return (left[0] if left else "none"), left


@dataclass
class TaskMajority:
    task: str
    labels: list[str | None]  # per vote, in voter order
    majority: str | None  # technique ID, "none", or None (no majority)
    agreement: str  # unanimous | 2_of_3 | split
    valid_techniques: list[str]
    n_votes: int
    shown_primary: list[str] = field(default_factory=list)


def majority_of(labels: list[str | None]) -> tuple[str | None, str]:
    counts = Counter(lab for lab in labels if lab is not None)
    if not counts:
        return None, "split"
    top, n = max(counts.items(), key=lambda kv: (kv[1], kv[0] != "none", kv[0]))
    if n >= 2:
        agree = "unanimous" if n == len(labels) == 3 else "2_of_3"
        return top, agree
    return None, "split"


def valid_alternatives(lists: list[list[str]], gold: str, exclude: set[str]) -> list[str]:
    """Techniques named by at least 2 votes (any position), other than gold."""
    count: Counter[str] = Counter()
    pos: dict[str, list[int]] = {}
    for lst in lists:
        for i, t in enumerate(dict.fromkeys(lst)):
            count[t] += 1
            pos.setdefault(t, []).append(i)
    keep = [t for t, n in count.items() if n >= 2 and t != gold and t not in exclude]
    keep.sort(key=lambda t: (-count[t], sum(pos[t]) / len(pos[t]), _tid_key(t)))
    return keep


def task_majorities(answers: list[dict[str, Any] | None]) -> dict[str, TaskMajority]:
    """t01, t02 and t03 majorities for one CVE from its votes (voter order kept)."""
    out: dict[str, TaskMajority] = {}
    for mtype in ("exploitation_technique", "primary_impact"):
        task = TASK_OF[mtype]
        labels = [vote_label(a, mtype) for a in answers]
        maj, agree = majority_of(labels)
        valid: list[str] = []
        if maj not in (None, "none"):
            lists = [a[mtype]["techniques"] for a in answers if a is not None]
            valid = valid_alternatives(lists, maj, set())
        out[task] = TaskMajority(task, labels, maj, agree, valid, len(answers))
    t02 = out["t02"]
    if t02.majority in (None, "none"):
        out["t03"] = TaskMajority("t03", [], None, "no_primary_majority", [], len(answers))
        return out
    shown = [t02.majority, *t02.valid_techniques]
    labels3: list[str | None] = []
    lists3: list[list[str]] = []
    for a in answers:
        lab, left = secondary_after_primary(a, shown)
        labels3.append(lab)
        lists3.append(left)
    maj3, agree3 = majority_of(labels3)
    valid3: list[str] = []
    if maj3 not in (None, "none"):
        valid3 = valid_alternatives(lists3, maj3, set())
    out["t03"] = TaskMajority("t03", labels3, maj3, agree3, valid3, len(answers), shown)
    return out


# --------------------------------------------------------------------------------------
# Items
# --------------------------------------------------------------------------------------


def task_prompt(
    task: str, cve_id: str, excerpt: str, names: dict[str, str], primary: list[str] | None
) -> list[ChatMessage]:
    """System and user messages exactly as ``technique_items`` builds them."""
    system, question, _ = TASK_SPEC[task]
    extra_line = ""
    if task == "t03":
        if not primary:
            raise ValueError("t03 needs the primary impact techniques")
        extra_line = "Primary impact technique(s): " + "; ".join(
            f"{t} ({names.get(t, t)})" for t in primary
        )
    user = user_prompt(cve_id, excerpt, question, TECHNIQUE_REPLY, extra_line)
    return [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content=user),
    ]


def item_id(task: str, cve_id: str) -> str:
    return f"v2p-{task}_test_{cve_id}"


def build_item(
    *,
    task: str,
    cve_id: str,
    excerpt: str,
    published: str,
    kev_date_added: str | None,
    subset: str,
    gold: str,
    valid_techniques: list[str],
    primary: list[str] | None,
    names: dict[str, str],
    agreement: str,
    drafting_models: list[str],
    gate: dict[str, Any],
    cutoff_date: str,
    seed: int,
    extra: dict[str, Any] | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> Item:
    """A provisional test item in the Stage 3 format with the v2 ``meta.extra`` fields."""
    _, _, gen_version = TASK_SPEC[task]
    mtype = {v: k for k, v in TASK_OF.items()}[task]
    meta_extra: dict[str, Any] = {
        "cutoff_date": cutoff_date,
        "seed": seed,
        "cve_id": cve_id,
        "published": published,
        "input_source": "nvd",
        "mapping_type": mtype,
        "valid_techniques": list(valid_techniques),
        "kev_date_added": kev_date_added,
        "label_method": "ctid_method_ai_majority",
        "benchmark_version": BENCHMARK_VERSION,
        "label_source": "ai_majority_pending_human",
        "subset": subset,
        "subject": {
            "cve": [cve_id],
            "ghsa": [],
            "advisory": [],
            "attack_id": [],
            "capec": [],
            "names": [],
            "strings": [],
        },
        "drafting_models": list(drafting_models),
        "prompt_version": prompt_version,
        "agreement": agreement,
        "human_review": "pending",
        "gate": gate,
        "builder_version": BUILDER_VERSION,
    }
    if task == "t03":
        meta_extra["primary_impact"] = list(primary or [])
        meta_extra["primary_impact_source"] = "t02_ai_majority_pending_human"
    if extra:
        meta_extra.update(extra)
    return Item(
        id=item_id(task, cve_id),
        task=task,
        split="test",
        prompt=task_prompt(task, cve_id, excerpt, names, primary),
        answer=canonical_answer_json({"technique": gold}),
        meta=ItemMeta(
            source="cisa_kev" if subset.startswith("new_kev") else "nvd",
            source_id=cve_id,
            date=published,
            license=NVD_LICENSE,
            generator_version=gen_version,
            train_ok=False,
            extra=meta_extra,
        ),
    )


# --------------------------------------------------------------------------------------
# Kit adapters (cybercti.benchlabel.votes.run_votes)
# --------------------------------------------------------------------------------------


def kit_parser(resolver: TechniqueResolver):
    """``parser(content, request) -> (answer, evidence)``; raises ValueError (ParseError)."""

    def parse(content: str, request: dict) -> tuple[dict[str, Any], list[dict]]:
        answer = parse_reply(content, resolver)
        evidence, _ = check_evidence(answer, request["excerpt"])
        return answer, evidence

    return parse


def kit_checker(request: dict, answer: Any, evidence: list[dict]) -> bool:
    """``evidence_checker(request, answer, evidence) -> evidence_ok`` (rule in check_evidence)."""
    return check_evidence(answer, request["excerpt"])[1]
