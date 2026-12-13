"""Rule-based CTID labeller for t01 to t03 (CVE to ATT&CK), benchmark v2, source-derived labels.

Deterministic rules over NVD fields (CWE, CVSS base metrics, English description) that
encode the CTID CVE-to-ATT&CK method (attack_to_cve ``methodology.md``: vulnerability type,
functionality and exploit technique tables) plus conventions of the CTID KEV mapping sets
read off frozen TRAIN rows only. Each rule carries a tag:

* ``method``: the mapping is in ``methodology.md`` as written (IDs resolved to ATT&CK 20.1).
* ``kev_train``: a KEV-set convention seen in frozen train rows (Mappings Explorer labels),
  with its train support recorded in ``RULE_NOTES``.

The output has the judge answer shape of ``ctid_judge.parse_reply`` (``techniques``, ``raw``,
``unresolved``, ``evidence`` per mapping type), so ``ctid_judge_eval.voter_calibration``
scores it with the same code as the judges. ``evidence`` holds the rule ID, not a quote.

No test CVE (t01 to t03 test split, including the held-out 68 and the 50 tuning CVEs of
Track A) was read while writing these rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from cybercti.data.nvd import clean_description

RULE_VERSION = "ctid-rules-1.0.0"

# Where each rule comes from. Train support (fires and hits per rule on the fit part of the
# frozen train rows) is in outputs/benchmark_scaleup/phase2/srcgt_cve/fit/fit_r2.json.
RULE_NOTES = {
    "E01_xss": "method: XSS exploitation, stored T1189, others T1204.001",
    "E02_csrf": "method: CSRF exploitation T1204.001",
    "E03_open_redirect": "method: open redirect exploitation T1566.002",
    "E04_malicious_file": "method: 'user executes a malicious file' T1204.002 (crafted files, document readers, AV:L with UI:R)",
    "E05_browser_content": "kev_train: crafted web content in a browser; the method says T1189, the fit part's KEV rows say T1204.001 most often",
    "E06_local_account": "kev_train: local attacker with an account (AV:L, PR:L or H); the fit part's KEV rows give T1078 more often than T1068",
    "E07_cleartext_sniffing": "method: cleartext transmission exploitation T1040",
    "E08_password_guessing": "method: excessive authentication attempts T1110.001",
    "E08_brute_force": "method: weak password or hashing T1110",
    "E10_external_remote_service": "method: external remote service T1133, narrowed to RDP after the fit part (VPN products were T1190 in the KEV rows)",
    "E11_physical": "method: removable media T1091; other physical access T1200",
    "E12_remote_application": "method: 'attacker exploits remote system application' T1190 (AV:N or AV:A)",
    "E99_fallback": "fallback: no CVSS vector; T1190",
    "_E_dropped": "the method's 'hard-coded credentials: T1078' exploitation rule was dropped after the fit part (0 of 5 hits)",
    "P01_xss": "method: XSS primary T1059.007",
    "P02_csrf": "method: CSRF primary T1068",
    "P03_file_upload": "method: unrestricted file upload T1505.003",
    "P04_sql_injection": "method: SQL injection T1059",
    "P05_xxe": "method: XXE T1059",
    "P05_xee_or_loop": "method: XML entity expansion or infinite loop T1499.004",
    "P06_ssrf": "method: SSRF T1090",
    "P07_client_file_payload": "kev_train: client-side file exploits are T1105 most often in the fit part's KEV rows",
    "P07_browser_execution": "kev_train: browser content exploits are T1203 most often in the fit part's KEV rows",
    "P08_privilege_escalation": "kev_train: local privilege escalation T1068 (the method's tactic-level technique), most often in the fit part's KEV rows",
    "P09_code_or_command_execution": "method: OS command, code injection and deserialization T1059",
    "P10_search_path": "method: untrusted search path T1574",
    "P11_hardcoded_credentials": "method: hard-coded credentials T1078.001",
    "P12_credentials": "method: credential management errors and cleartext transmission T1552",
    "P13_create_account": "method functionality: create account T1136",
    "P14_password_reset": "method functionality: password reset T1098",
    "P15_session_fixation": "method: session fixation T1563",
    "P16_delete_files": "method functionality: delete files T1485",
    "P17_write_files": "method functionality: write to existing file T1565.001",
    "P18_permissions": "method functionality: change ownership or permissions T1222",
    "P19_read_data": "method functionality: read files or obtain other data T1005",
    "P20_disable_protections": "method functionality: disable protections T1562, revoked in ATT&CK 20.1 and remapped to T1685",
    "P21_resource_consumption": "method: uncontrolled resource consumption T1499",
    "P22_memory_modification": "method functionality: memory modification T1574, T1499.004",
    "P23_denial_of_service": "method: application or system exploitation for denial of service T1499.004",
    "P99_fallback": "fallback: T1059, the most common primary impact of the fit part",
    "S01_ransomware": "kev_train: description names ransomware, T1486 (seen in the fit part's KEV rows)",
    "S02_resource_hijacking": "kev_train: description names cryptocurrency mining, T1496 (seen in the fit part's KEV rows)",
    "S03_xss_browser_session": "method: XSS secondary Adversary-in-the-Browser T1185",
    "S04_injection_data": "method: SQL injection and XXE secondary T1005",
    "S05_ssrf": "method: SSRF secondary T1135, T1005",
    "S06_upload_execution": "method: file upload secondary T1059",
    "S07_valid_accounts": "method: credential errors and create account secondary T1078",
    "S08_read_files": "method functionality: read files secondary T1003.008, T1552.001",
    "S09_delete_files": "method functionality: delete files secondary T1499.004",
    "S10_write_files": "method functionality: write to existing file secondary T1059, T1574, T1554",
    "S11_memory_read": "method functionality: memory read secondary T1211, T1212",
    "S12_after_code_execution": "kev_train: after code execution, T1005 is the most common secondary of the fit part's KEV rows",
    "S00_none": "method: no secondary impact supported (the methodology often has none)",
}

NVD_ANALYST = "nvd@nist.gov"
_CWE_RE = re.compile(r"^CWE-(\d+)$")
# Version preference for the CVSS base metrics the rules read.
CVSS_ORDER = ("3.1", "3.0", "4.0", "2.0")


@dataclass(frozen=True)
class NvdFeatures:
    """The NVD fields the rules read, with a fixed source and version preference."""

    cve_id: str
    description: str
    cwes: tuple[str, ...]  # ordered: NVD analyst, then CNA, then ADP; no NVD-CWE-* placeholders
    cwe_source: str  # nvd | cna | adp | none
    av: str | None  # N A L P
    pr: str | None  # N L H
    ui: str | None  # N R
    scope: str | None  # U C (v3 only)
    cvss_version: str | None
    cvss_source: str | None  # nvd | cna | adp
    published: str = ""

    def cwe_set(self) -> set[int]:
        return {int(c.split("-")[1]) for c in self.cwes}


def _kind(src: str, cna: str) -> str:
    if src == NVD_ANALYST:
        return "nvd"
    if src == cna:
        return "cna"
    return "adp"


_KIND_RANK = {"nvd": 0, "cna": 1, "adp": 2}


def _metrics_from_vector(vector: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in vector.split("/"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _cvss_fields(cve: dict[str, Any], cna: str) -> tuple[dict[str, str] | None, str | None, str | None]:
    metrics = cve.get("metrics", {}) or {}
    keys = {"3.1": "cvssMetricV31", "3.0": "cvssMetricV30", "4.0": "cvssMetricV40", "2.0": "cvssMetricV2"}
    for ver in CVSS_ORDER:
        rows = metrics.get(keys[ver], []) or []
        ranked = sorted(
            rows,
            key=lambda m: (_KIND_RANK[_kind(str(m.get("source", "")), cna)], 0 if m.get("type") == "Primary" else 1),
        )
        for m in ranked:
            data = m.get("cvssData", {}) or {}
            vec = _metrics_from_vector(str(data.get("vectorString", "")))
            kind = _kind(str(m.get("source", "")), cna)
            if ver == "2.0":
                av = vec.get("AV")
                au = vec.get("Au")
                if av not in {"N", "A", "L"} or au not in {"N", "S", "M"}:
                    continue
                uir = m.get("userInteractionRequired")
                return (
                    {"AV": av, "PR": "N" if au == "N" else "L", "UI": "R" if uir else "N", "S": None},
                    ver,
                    kind,
                )
            av, pr, ui = vec.get("AV"), vec.get("PR"), vec.get("UI")
            if av not in {"N", "A", "L", "P"} or pr not in {"N", "L", "H"} or ui is None:
                continue
            if ver == "4.0":
                ui = "N" if ui == "N" else "R"  # P (passive) and A (active) both need a user
            elif ui not in {"N", "R"}:
                continue
            return {"AV": av, "PR": pr, "UI": ui, "S": vec.get("S")}, ver, kind
    return None, None, None


def extract_features(cve: dict[str, Any]) -> NvdFeatures | None:
    """Features of one raw NVD 2.0 ``cve`` object, or None without an English description."""
    cve_id = str(cve.get("id", ""))
    en = [d.get("value", "") for d in cve.get("descriptions", []) or [] if d.get("lang") == "en"]
    raw = re.sub(r"\s+", " ", en[0]).strip() if en else ""
    if not raw:
        return None
    cna = str(cve.get("sourceIdentifier", ""))
    found: list[tuple[int, int, str]] = []
    for i, weak in enumerate(cve.get("weaknesses", []) or []):
        kind = _kind(str(weak.get("source", "")), cna)
        prim = 0 if weak.get("type") == "Primary" else 1
        for desc in weak.get("description", []) or []:
            val = str(desc.get("value", "")).strip()
            if _CWE_RE.match(val):
                found.append((_KIND_RANK[kind] * 10 + prim, i, val))
    found.sort()
    cwes: list[str] = []
    for _, _, val in found:
        if val not in cwes:
            cwes.append(val)
    cwe_source = "none"
    if found:
        cwe_source = {0: "nvd", 1: "cna", 2: "adp"}[found[0][0] // 10]
    vec, ver, kind = _cvss_fields(cve, cna)
    return NvdFeatures(
        cve_id=cve_id,
        description=clean_description(raw),
        cwes=tuple(cwes),
        cwe_source=cwe_source,
        av=vec["AV"] if vec else None,
        pr=vec["PR"] if vec else None,
        ui=vec["UI"] if vec else None,
        scope=vec.get("S") if vec else None,
        cvss_version=ver,
        cvss_source=kind,
        published=str(cve.get("published", ""))[:10],
    )


def features_to_dict(f: NvdFeatures) -> dict[str, Any]:
    return {
        "cve_id": f.cve_id,
        "description": f.description,
        "cwes": list(f.cwes),
        "cwe_source": f.cwe_source,
        "av": f.av,
        "pr": f.pr,
        "ui": f.ui,
        "scope": f.scope,
        "cvss_version": f.cvss_version,
        "cvss_source": f.cvss_source,
        "published": f.published,
    }


def features_from_dict(d: dict[str, Any]) -> NvdFeatures:
    return NvdFeatures(
        cve_id=d["cve_id"],
        description=d["description"],
        cwes=tuple(d["cwes"]),
        cwe_source=d["cwe_source"],
        av=d["av"],
        pr=d["pr"],
        ui=d["ui"],
        scope=d["scope"],
        cvss_version=d["cvss_version"],
        cvss_source=d["cvss_source"],
        published=d.get("published", ""),
    )


# --------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------
#
# Tags: "method" (methodology.md as written), "kev_train" (a KEV-set convention read off the
# fit part of the frozen train rows; where it overrides the method, RULE_NOTES says so) and
# "fallback" (no rule above fired; the most common label of the fit part for the type).


@dataclass
class RuleOutput:
    techniques: list[str] = field(default_factory=list)
    rule: str | None = None  # rule ID that fired, or None (abstain)
    tag: str | None = None  # method | kev_train | fallback


def _re(p: str) -> re.Pattern[str]:
    return re.compile(p, re.I)


KW = {
    "xss": _re(r"cross[- ]site scripting|\bxss\b"),
    "stored": _re(r"\bstored\b|\bpersistent\b"),
    "csrf": _re(r"cross[- ]site request forgery|\bcsrf\b|\bxsrf\b"),
    "redirect": _re(r"open redirect|url redirection"),
    "client_file": _re(
        r"\bpdf\b|\bswf\b|\brtf\b|acrobat|adobe reader|flash player|adobe air\b|microsoft office|"
        r"\b(?:word|excel|powerpoint|outlook|wordpad)\b|winrar|\.docx?\b|crafted (?:file|document|archive|image|font)|"
        r"malicious (?:file|document|archive)|opens? (?:a |an )?(?:specially )?crafted|open a (?:malicious|specially)|"
        r"\bmsdt\b|office document|zip archive"
    ),
    "browser": _re(
        r"crafted html page|web ?page|google chrome|chromium|\bbrowser\b|internet explorer|firefox|safari|webkit|"
        r"\bv8\b|javascript engine|scripting engine|\bmshtml\b"
    ),
    "local_eop": _re(r"elevation of privilege|privilege escalation|escalate (?:their )?privileges|local(?:ly)? (?:authenticated )?(?:attacker|user)|gain (?:root|system|elevated) privileges"),
    "code_exec": _re(
        r"execut(?:e|ion of) (?:arbitrary |remote |os |system |shell )?(?:code|commands?)|remote code execution|code execution|"
        r"run arbitrary (?:code|commands)|command injection|code injection|\brce\b"
    ),
    "read": _re(
        r"read (?:arbitrary |sensitive |local )?files?|file read|arbitrary file (?:read|download)|download arbitrary files|"
        r"obtain sensitive|information disclosure|disclos(?:e|ure of) (?:sensitive )?information|view restricted|"
        r"read (?:sensitive |arbitrary )?(?:data|information|memory)|access (?:sensitive )?(?:files|data)"
    ),
    "upload": _re(r"unrestricted (?:file )?upload|upload (?:arbitrary|malicious) files?|arbitrary file upload|file upload"),
    "dos": _re(r"denial of service|\bcrash\b|\breload\b|\bdos\b"),
    "remote_service": _re(r"remote desktop|\brdp\b"),
    "hardcoded": _re(r"hard[- ]?coded (?:password|credential|key|account)|default (?:password|credential)s?"),
    "create_account": _re(r"create (?:an? )?(?:new )?(?:admin(?:istrator|istrative)? )?(?:user )?accounts?"),
    "password_reset": _re(r"reset (?:the |any |a )?(?:user'?s? )?passwords?|password reset"),
    "delete_files": _re(r"delete (?:arbitrary )?files"),
    "write_files": _re(r"write (?:arbitrary )?files|overwrite (?:arbitrary )?files|file write"),
    "disable_protect": _re(r"disable (?:security|protection|antivirus|logging|the firewall)|bypass (?:security )?(?:protection|feature)"),
    "ransomware": _re(r"ransomware"),
    "mining": _re(r"crypto(?:currency)?[- ]?min(?:ing|er)|cryptojack"),
    "usb": _re(r"\busb\b|removable media"),
    "unauth": _re(r"unauthenticated|without authentication|pre-?auth"),
    "authenticated": _re(r"\bauthenticated\b|with (?:valid )?credentials|low[- ]privileged|privileged (?:user|attacker)|administrat(?:or|ive) (?:access|privileges|credentials)"),
}

CWE = {
    "xss": {79, 80, 83, 87},
    "csrf": {352},
    "redirect": {601},
    "sqli": {89, 564},
    "cmd": {77, 78, 88},
    "code": {94, 95, 96, 917, 1336},
    "deser": {502},
    "xxe": {611},
    "xee": {776},
    "ssrf": {918},
    "traversal": {22, 23, 24, 35, 36, 73},
    "symlink": {59, 61},
    "upload": {434},
    "search_path": {426, 427, 428},
    "hardcoded": {798, 259, 321},
    "cleartext": {319, 311, 523},
    "cred": {255, 256, 257, 260, 312, 522, 532},
    "brute": {307},
    "weak_pass": {521, 916, 328},
    "memory_write": {119, 120, 121, 122, 123, 124, 416, 415, 787, 190, 191, 843, 680, 763, 822, 823, 824},
    "memory_read": {125, 126, 127},
    "resource": {400, 770, 771, 772, 789, 920},
    "loop": {835, 674},
    "perm": {732, 276, 281},
    "session_fix": {384},
}


def _has(f: NvdFeatures, key: str) -> bool:
    return bool(KW[key].search(f.description))


def _cwe(f: NvdFeatures, key: str) -> bool:
    return bool(f.cwe_set() & CWE[key])


def _out(techs: list[str], rule: str, tag: str) -> RuleOutput:
    return RuleOutput(list(techs), rule, tag)


def exploitation(f: NvdFeatures) -> RuleOutput:
    if _cwe(f, "xss") or _has(f, "xss"):
        return _out(["T1189"] if _has(f, "stored") else ["T1204.001"], "E01_xss", "method")
    if _cwe(f, "csrf") or _has(f, "csrf"):
        return _out(["T1204.001"], "E02_csrf", "method")
    if _cwe(f, "redirect") or _has(f, "redirect"):
        return _out(["T1566.002"], "E03_open_redirect", "method")
    if _has(f, "client_file") or (f.av == "L" and f.ui == "R"):
        return _out(["T1204.002"], "E04_malicious_file", "method")
    if _has(f, "browser") and (f.ui == "R" or f.ui is None):
        return _out(["T1204.001"], "E05_browser_content", "kev_train")
    if f.av == "L" and f.pr in {"L", "H"}:
        return _out(["T1078"], "E06_local_account", "kev_train")
    if _cwe(f, "cleartext"):
        return _out(["T1040"], "E07_cleartext_sniffing", "method")
    if _cwe(f, "brute"):
        return _out(["T1110.001"], "E08_password_guessing", "method")
    if _cwe(f, "weak_pass"):
        return _out(["T1110"], "E08_brute_force", "method")
    if _has(f, "remote_service") and f.pr in {"N", None}:
        return _out(["T1133"], "E10_external_remote_service", "method")
    if f.av == "P":
        return _out(["T1091"] if _has(f, "usb") else ["T1200"], "E11_physical", "method")
    if f.av in {"N", "A"}:
        return _out(["T1190"], "E12_remote_application", "method")
    return _out(["T1190"], "E99_fallback", "fallback")


def primary(f: NvdFeatures, expl: RuleOutput) -> RuleOutput:
    code = _has(f, "code_exec")
    if _cwe(f, "xss") or _has(f, "xss"):
        return _out(["T1059.007"], "P01_xss", "method")
    if _cwe(f, "csrf") or _has(f, "csrf"):
        return _out(["T1068"], "P02_csrf", "method")
    if _cwe(f, "upload") or _has(f, "upload"):
        return _out(["T1505.003"], "P03_file_upload", "method")
    if _cwe(f, "sqli"):
        return _out(["T1059"], "P04_sql_injection", "method")
    if _cwe(f, "xxe"):
        return _out(["T1059"], "P05_xxe", "method")
    if _cwe(f, "xee") or _cwe(f, "loop"):
        return _out(["T1499.004"], "P05_xee_or_loop", "method")
    if _cwe(f, "ssrf"):
        return _out(["T1090"], "P06_ssrf", "method")
    if expl.rule in {"E04_malicious_file"}:
        return _out(["T1105"], "P07_client_file_payload", "kev_train")
    if expl.rule in {"E05_browser_content"}:
        return _out(["T1203"], "P07_browser_execution", "kev_train")
    if (f.av == "L" and f.pr in {"L", "H"}) or _has(f, "local_eop"):
        return _out(["T1068"], "P08_privilege_escalation", "kev_train")
    if code or _cwe(f, "cmd") or _cwe(f, "code") or _cwe(f, "deser"):
        return _out(["T1059"], "P09_code_or_command_execution", "method")
    if _cwe(f, "search_path"):
        return _out(["T1574"], "P10_search_path", "method")
    if _cwe(f, "hardcoded") or _has(f, "hardcoded"):
        return _out(["T1078.001"], "P11_hardcoded_credentials", "method")
    if _cwe(f, "cred") or _cwe(f, "cleartext"):
        return _out(["T1552"], "P12_credentials", "method")
    if _has(f, "create_account"):
        return _out(["T1136"], "P13_create_account", "method")
    if _has(f, "password_reset"):
        return _out(["T1098"], "P14_password_reset", "method")
    if _cwe(f, "session_fix"):
        return _out(["T1563"], "P15_session_fixation", "method")
    if _has(f, "delete_files"):
        return _out(["T1485"], "P16_delete_files", "method")
    if _has(f, "write_files"):
        return _out(["T1565.001"], "P17_write_files", "method")
    if _cwe(f, "perm"):
        return _out(["T1222"], "P18_permissions", "method")
    if _has(f, "read") or _cwe(f, "traversal") or _cwe(f, "memory_read"):
        return _out(["T1005"], "P19_read_data", "method")
    if _has(f, "disable_protect"):
        return _out(["T1685"], "P20_disable_protections", "method")
    if _cwe(f, "resource"):
        return _out(["T1499"], "P21_resource_consumption", "method")
    if _cwe(f, "memory_write"):
        return _out(["T1574", "T1499.004"], "P22_memory_modification", "method")
    if _has(f, "dos"):
        return _out(["T1499.004"], "P23_denial_of_service", "method")
    return _out(["T1059"], "P99_fallback", "fallback")


def secondary(f: NvdFeatures, prim: RuleOutput) -> RuleOutput:
    if _has(f, "ransomware"):
        return _out(["T1486"], "S01_ransomware", "kev_train")
    if _has(f, "mining"):
        return _out(["T1496"], "S02_resource_hijacking", "kev_train")
    p = prim.rule or ""
    if p == "P01_xss":
        return _out(["T1185"], "S03_xss_browser_session", "method")
    if p in {"P04_sql_injection", "P05_xxe"}:
        return _out(["T1005"], "S04_injection_data", "method")
    if p == "P06_ssrf":
        return _out(["T1135", "T1005"], "S05_ssrf", "method")
    if p == "P03_file_upload":
        return _out(["T1059"], "S06_upload_execution", "method")
    if p in {"P12_credentials", "P13_create_account"}:
        return _out(["T1078"], "S07_valid_accounts", "method")
    if p == "P19_read_data" and _has(f, "read") and re.search(r"files?", f.description, re.I):
        return _out(["T1003.008", "T1552.001"], "S08_read_files", "method")
    if p == "P16_delete_files":
        return _out(["T1499.004"], "S09_delete_files", "method")
    if p == "P17_write_files":
        return _out(["T1059", "T1574", "T1554"], "S10_write_files", "method")
    if p == "P19_read_data" and _cwe(f, "memory_read"):
        return _out(["T1211", "T1212"], "S11_memory_read", "method")
    if p == "P09_code_or_command_execution":
        return _out(["T1005"], "S12_after_code_execution", "kev_train")
    return _out([], "S00_none", "method")


def label(f: NvdFeatures) -> dict[str, RuleOutput]:
    """Rule outputs per mapping type for one CVE."""
    e = exploitation(f)
    p = primary(f, e)
    s = secondary(f, p)
    return {"exploitation_technique": e, "primary_impact": p, "secondary_impact": s}


def as_answer(out: dict[str, RuleOutput], resolver=None) -> dict[str, Any] | None:
    """Judge answer shape (``ctid_judge.parse_reply``). An abstaining type gets
    ``raw=["abstain"]`` and no techniques, which ``vote_label`` reads as an abstention.
    A type the rules map to "none" (empty list, rule set) gets empty lists."""
    ans: dict[str, Any] = {}
    for mtype, r in out.items():
        techs = list(r.techniques)
        if resolver is not None:
            res: list[str] = []
            for t in techs:
                tid, _ = resolver.resolve(t)
                if tid is None:
                    raise ValueError(f"rule {r.rule} emits {t}, not an active ATT&CK technique")
                if tid not in res:
                    res.append(tid)
            techs = res
        if r.rule is None:
            ans[mtype] = {"raw": ["abstain"], "techniques": [], "unresolved": ["abstain"], "evidence": ""}
        else:
            ans[mtype] = {"raw": list(techs), "techniques": techs, "unresolved": [], "evidence": r.rule}
    return ans
