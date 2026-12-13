"""SFT Stage 1 source: GitHub Advisory Database (github-reviewed) label rows in the style of t04,
t05 and t06.

Licence: CC-BY-4.0 (advisory-database LICENSE.md; attribution in NOTICE). Advisory text may
quote CVE records (CVE Terms of Use).

Advisories are read as scripts/scaleup_fetch_open_cti.py reads them for the mid-training
seeds (clone at the last commit before the cutoff, published before the cutoff, not
withdrawn, code blocks and PoC sections removed). An advisory gives:
  - a t04-style row when it lists CWE IDs the CWE catalog accepts as labels (the t04 rule);
  - a t05-style row for a CVSS 3.1 vector and a t06-style row for a CVSS 4.0 vector (base
    metrics in canonical order, as the NVD tasks).
System prompt and question come from the task's frozen items, so the rows read like t04 to
t06 with an advisory in place of the NVD record. To avoid a second, possibly different label
for a vulnerability that Stage 3 already labels, an advisory gives no row of a task when any
of its CVE IDs has an item of that task in any split. Advisories naming a held-out or
reserved CVE give no row at all. The split rule of Stage 3 (GenContext.split_for, keyed by
the CVE ID, else the GHSA ID) must say train. CWE names and IDs are removed from the text
of t04-style rows and CVSS strings from every row (the t04 and NVD cleaners).
"""

from __future__ import annotations

import collections
import importlib.util
import json
import re
from pathlib import Path

from scaleup_sft1_common import SCRIPTS, label_row, msg

from cybercti.data.nvd import base_vector, clean_description
from cybercti.schema import canonical_answer_json

LICENSES = {"github_advisory_database": "CC-BY-4.0 (GitHub Advisory Database); CVE Terms of Use for quoted CVE text"}
MAX_DETAILS = 3000
CWE_ID_RE = re.compile(r"\bCWE[-\s]?\d+\b", re.IGNORECASE)
POC_CUT_RE = re.compile(r"```|\b(?:proof[- ]of[- ]concept|poc|exploit(?:ation)? (?:code|script|steps)|steps to reproduce|"
                        r"to reproduce|reproduction steps|payload)\b", re.IGNORECASE)


def _ofc():
    spec = importlib.util.spec_from_file_location("open_cti", SCRIPTS / "scaleup_fetch_open_cti.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def advisory_text(adv: dict, ofc) -> str:
    pkgs = []
    for aff in adv.get("affected") or []:
        p = aff.get("package") or {}
        if p.get("name"):
            pkgs.append(f"{p.get('ecosystem', '')}/{p['name']}")
    details = ofc.strip_code_and_poc(adv.get("details") or "")
    # An unclosed code fence or a PoC paragraph without a heading survives strip_code_and_poc:
    # cut the details at the first fence or PoC, exploit or reproduction marker.
    cut = POC_CUT_RE.search(details)
    if cut:
        details = details[: cut.start()].rstrip()
    if len(details) > MAX_DETAILS:
        details = details[:MAX_DETAILS].rsplit(" ", 1)[0] + " ..."
    parts = [f"Summary: {(adv.get('summary') or '').strip()}"]
    if pkgs:
        parts.append("Affected packages: " + "; ".join(dict.fromkeys(pkgs[:6])))
    if details:
        parts.append("Details: " + details)
    lines = (clean_description(ln) for ln in "\n".join(parts).split("\n"))
    return "\n".join(ln for ln in lines if ln)


def build(path: Path, *, corpus, ctx, status, templates, blocked_cves, cutoff, limit=None, **_) -> tuple[list[dict], dict]:
    """path: the open_cti root holding advisory-database/. templates: task -> (system, question, reply format)."""
    ofc = _ofc()
    stripper = None
    base = path / "advisory-database" / "advisories" / "github-reviewed"
    stats: collections.Counter = collections.Counter()
    rows: list[dict] = []
    for f in sorted(base.rglob("*.json")):
        if limit is not None and len(rows) >= limit:
            break
        adv = json.loads(f.read_text(encoding="utf-8"))
        stats["advisories"] += 1
        pub = str(adv.get("published") or "")[:10]
        if not pub or pub >= cutoff or adv.get("withdrawn"):
            stats["skip_after_cutoff_or_withdrawn"] += 1
            continue
        gid = str(adv["id"])
        cves = sorted({a.upper() for a in adv.get("aliases") or [] if a.upper().startswith("CVE-")})
        if set(cves) & blocked_cves:
            stats["skip_held_out_or_reserved_cve"] += 1
            continue
        key = cves[0] if cves else gid
        date = pub
        if cves and cves[0] in corpus.nvd.records:
            date = corpus.cve_date(cves[0])
            if date >= cutoff:
                stats["skip_cve_dated_after_cutoff"] += 1
                continue
        if ctx.split_for(key, date) != "train":
            stats["skip_split_not_train"] += 1
            continue
        text = advisory_text(adv, ofc)
        if len(text.split()) < 10:
            stats["skip_short_text"] += 1
            continue
        head = f"Advisory ID: {gid}" + (f"\nCVE ID: {', '.join(cves)}" if cves else "")
        ds = adv.get("database_specific") or {}
        wanted = []
        cwes = sorted({c.upper() for c in ds.get("cwe_ids") or []}, key=lambda c: int(c.split("-")[1]))
        cwes = [c for c in cwes if ctx.catalogs.cwe is None or ctx.catalogs.cwe.is_usable_label(c)]
        if cwes:
            wanted.append(("t04", {"cwe": cwes}))
        for s in adv.get("severity") or []:
            score = str(s.get("score") or "")
            for task, version in (("t05", "3.1"), ("t06", "4.0")):
                if score.startswith(f"CVSS:{version}/"):
                    v = base_vector(score, version)
                    if v:
                        wanted.append((task, {"vector": v}))
        if not wanted:
            stats["skip_no_label"] += 1
            continue
        for task, ans in dict(wanted).items():
            if any(task in status.get(c, {}) for c in cves):
                stats[f"skip_{task}_cve_has_stage3_item"] += 1
                continue
            body = text
            if task == "t04":
                if stripper is None:
                    from cybercti.tasks.t04 import cwe_stripper

                    stripper = cwe_stripper(ctx)
                body = CWE_ID_RE.sub("[CWE]", stripper.clean(body))
            system, question, fmt = templates[task]
            user = f"{head}\n{body}\n\n{question}\nOutput JSON format: {fmt}"
            rows.append(label_row([msg("system", system), msg("user", user),
                                   msg("assistant", canonical_answer_json(ans))],
                                  f"ghsa_{task}:{gid}", task, "github_advisory_database", 0))
            stats[f"rows_{task}"] += 1
    return rows, {"counts": dict(stats), "licenses": LICENSES}
