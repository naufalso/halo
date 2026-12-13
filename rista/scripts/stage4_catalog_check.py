"""Stage 4 catalog-name check on SFT traces, and the train-test overlap lookup (measurement only).

check:   find every ATT&CK technique, tactic or mitigation ID, CWE ID and CAPEC ID that a trace's
         reasoning or reply pairs with a name, and compare the name with the catalog. Writes
         per-row flags (flags_<name>.jsonl) and report_<name>.md per trace file, and report.md.
overlap: for hinted traces that the 13-gram decontamination dropped, the rows of the hit files
         that share 13-grams with them, and whether the CVE ID is the same.

Pairs are read in three forms (markdown and backticks removed first):
  ID (Name)          T1185 (Browser Session Hijacking)
  ID: Name / ID - Name     CWE-79: Improper Neutralization ...
  Name (ID)          Browser Session Hijacking (T1185)
The name must look like a name: it starts with a capital letter or digit, has at most 10 words,
most words other than small words (of, and, the, ...) are capitalized, acronyms or numbers,
and it holds no words such as e.g., which, this.

Each pair gets one verdict:
  ok          the name matches the ID's catalog entry: equal after normalization (lower case,
              & = and, punctuation and small words dropped), one word set inside the other,
              or difflib ratio >= 0.85. Accepted names of an ID: its catalog name and aliases
              (CWE alternate terms and the quoted short names inside CWE names, CAPEC alternate
              terms, the ATT&CK tactic short name); for a sub-technique also "Parent: Sub" and the
              parent's name; for a parent technique also its sub-techniques' names. Deprecated
              and revoked entries keep their names.
  wrong       not ok, and the name is the name of another entry of the same kind (equal after
              normalization, or its word set, of at least 2 words, inside that entry's name
              with difflib ratio >= 0.6). This is the main count.
  unmatched   not ok and not another entry's name: paraphrases, partial names and invented
              names. Reported separately; it is noisier.
  context     a technique ID next to a tactic name ("T1190 (Initial Access)") or a short
              upper-case abbreviation ("CWE-79 (XSS)"); not counted.
  unknown_id  the ID is not in the catalog at all.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SMALL = {"of", "the", "a", "an", "and", "or", "to", "for", "in", "on", "by", "with", "via", "from", "into",
         "as", "at", "over", "is", "not"}
STOP = {"e.g", "eg", "i.e", "ie", "etc", "which", "this", "that", "these", "those", "see", "because", "maybe",
        "probably", "possibly", "likely", "if", "then", "but", "however", "also", "yes", "no", "it", "its", "or"}
ID_RE = r"(?:T\d{4}(?:\.\d{3})?|TA\d{4}|M1\d{3}|CWE-\d{1,4}|CAPEC-\d{1,4})"
P_AFTER_PAREN = re.compile(r"(?<![\w.\-])(" + ID_RE + r")(?![\w.]*\d)\s*\(\s*([^()\n]{2,100}?)\s*\)")
P_AFTER_SEP = re.compile(r"(?<![\w.\-])(" + ID_RE + r")(?![\w.]*\d)[ \t]*(?::|\s-\s|\s–\s|\s—\s)[ \t]*([^\n]{2,160})")
P_BEFORE = re.compile(r"([A-Z0-9][^\n()]{1,120}?)\s*\(\s*(" + ID_RE + r")\s*\)")
CUT_RE = re.compile(r"\s[-–—]\s|[.,;:()\[\]{}!?\"]|\s(?:is|are|was|which|because|as|that|seems|could|would|"
                    r"might|may|fits|covers|describes|refers|applies|involves|means|for this|in this)\s")


def kind_of(i: str) -> str:
    if i.startswith("TA"):
        return "tactic"
    if i.startswith("T"):
        return "technique"
    if i.startswith("M"):
        return "mitigation"
    if i.startswith("CWE"):
        return "cwe"
    return "capec"


def norm(s: str) -> str:
    s = s.lower().replace("&", " and ").replace("’", "'")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(w for w in s.split() if w not in SMALL)


def toks(s: str) -> frozenset[str]:
    return frozenset(norm(s).split())


def name_like(s: str) -> bool:
    words = re.findall(r"[A-Za-z0-9][\w'/&\-]*", s)
    if not words or len(words) > 10:
        return False
    if not (words[0][0].isupper() or words[0][0].isdigit()):
        return False
    if any(w.lower().rstrip(".") in STOP for w in words):
        return False
    big = [w for w in words if w.lower() not in SMALL]
    if not big:
        return False
    cap = sum(1 for w in big if w[0].isupper() or w[0].isdigit())
    return cap / len(big) >= 0.6


def clean_name(s: str) -> str:
    s = s.strip().strip("'\"` ")
    m = CUT_RE.search(" " + s + " ")
    if m:
        s = (" " + s + " ")[: m.start()].strip()
    words = s.split()
    return " ".join(words[:10]).strip("'\"` ")


def tail_name(s: str) -> str:
    """The capitalized phrase right before '(ID)'."""
    s = re.split(r"[.;:!?\n]|\s[-–—]\s|,", s)[-1].strip().strip("'\"` ")
    words = s.split()
    out: list[str] = []
    for w in reversed(words):
        core = w.strip("'\"`")
        if not core:
            break
        if core[0].isupper() or core[0].isdigit() or (core.lower() in SMALL and out):
            out.insert(0, core)
        else:
            break
        if len(out) >= 10:
            break
    while out and out[0].lower() in SMALL:
        out.pop(0)
    return " ".join(out)


# ---------------------------------------------------------------- catalogs


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def load_catalog(catdir: Path) -> dict:
    names: dict[str, set[str]] = collections.defaultdict(set)   # id -> accepted names
    primary: dict[str, str] = {}
    status: dict[str, str] = {}
    tactic_names: set[str] = set()
    stix = json.loads((catdir / "attack" / "enterprise-attack.json").read_text(encoding="utf-8"))
    for o in stix["objects"]:
        t = o.get("type")
        if t not in ("attack-pattern", "x-mitre-tactic", "course-of-action"):
            continue
        mid = next((r.get("external_id") for r in o.get("external_references", [])
                    if r.get("source_name") == "mitre-attack"), None)
        if not mid or not o.get("name"):
            continue
        st = "revoked" if o.get("revoked") else "deprecated" if o.get("x_mitre_deprecated") else "active"
        if mid in primary and status.get(mid) == "active" and st != "active":
            names[mid].add(o["name"])   # keep the active name as primary
            continue
        primary[mid] = o["name"]
        status[mid] = st
        names[mid].add(o["name"])
        if t == "x-mitre-tactic":
            tactic_names.add(norm(o["name"]))
            if o.get("x_mitre_shortname"):
                names[mid].add(o["x_mitre_shortname"].replace("-", " "))

    def xml_entries(path: Path, prefix: str, tags: tuple[str, ...]) -> None:
        for _, el in ET.iterparse(path, events=("end",)):
            if _local(el.tag) not in tags or not el.get("ID") or not el.get("Name"):
                continue
            i = f"{prefix}-{el.get('ID')}"
            primary[i] = el.get("Name")
            status[i] = (el.get("Status") or "").lower() or "active"
            names[i].add(el.get("Name"))
            for q in re.findall(r"'([^']{3,80})'", el.get("Name")):
                names[i].add(q)
            for sub in el.iter():
                if _local(sub.tag) == "Term" and (sub.text or "").strip():
                    names[i].add(sub.text.strip())
            el.clear()

    xml_entries(catdir / "cwe" / "cwec_latest.xml", "CWE", ("Weakness", "Category", "View"))
    xml_entries(catdir / "capec" / "capec_latest.xml", "CAPEC", ("Attack_Pattern", "Category", "View"))

    # Own names (catalog name, aliases, alternate terms, "Parent: Sub") decide whether a given
    # name belongs to another entry; the borrowed parent and sub-technique names below only
    # make a pair acceptable for its own ID.
    for sid in [i for i in primary if re.fullmatch(r"T\d{4}\.\d{3}", i)]:
        pid = sid.split(".")[0]
        if pid in primary:
            names[sid].add(f"{primary[pid]}: {primary[sid]}")
    own = {i: set(ns) for i, ns in names.items()}
    for sid in [i for i in primary if re.fullmatch(r"T\d{4}\.\d{3}", i)]:
        pid = sid.split(".")[0]
        if pid in primary:
            names[sid].add(primary[pid])
            names[pid].add(primary[sid])
            names[pid].add(f"{primary[pid]}: {primary[sid]}")

    exact: dict[str, dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    by_tok: dict[str, dict[str, set[str]]] = collections.defaultdict(lambda: collections.defaultdict(set))
    for i, ns in own.items():
        k = kind_of(i)
        for n in ns:
            exact[k][norm(n)].add(i)
            for w in toks(n):
                by_tok[k][w].add(i)
    return {"names": names, "primary": primary, "status": status, "tactic_names": tactic_names,
            "exact": exact, "by_tok": by_tok, "own_only": own}


def matches(given: str, accepted: set[str]) -> bool:
    g, gt = norm(given), toks(given)
    if not g:
        return False
    for n in accepted:
        nn, nt = norm(n), toks(n)
        if not nn:
            continue
        if g == nn or (gt and nt and (gt <= nt or nt <= gt)):
            return True
        if difflib.SequenceMatcher(None, g, nn).ratio() >= 0.85:
            return True
    return False


def other_entry(given: str, i: str, cat: dict) -> str | None:
    k, g, gt = kind_of(i), norm(given), toks(given)
    hits = {x for x in cat["exact"][k].get(g, set()) if x != i}
    if hits:
        return min(hits)
    if len(gt) < 2:
        return None
    cand = None
    for w in gt:
        s = cat["by_tok"][k].get(w, set())
        cand = set(s) if cand is None else cand & s
        if not cand:
            return None
    best, br = None, 0.0
    for x in sorted(cand - {i}):
        for n in cat["own_only"][x]:
            if gt <= toks(n):
                r = difflib.SequenceMatcher(None, g, norm(n)).ratio()
                if r > br:
                    best, br = x, r
    return best if br >= 0.6 else None


def verdict(i: str, given: str, cat: dict) -> tuple[str, str | None]:
    if i not in cat["names"]:
        return "unknown_id", None
    if matches(given, cat["names"][i]):
        return "ok", None
    k = kind_of(i)
    if k == "technique" and norm(given) in cat["tactic_names"]:
        return "context", None
    if re.fullmatch(r"[A-Z][A-Za-z0-9/\-]{1,6}", given.strip()) and sum(c.isupper() for c in given) >= 2:
        return "context", None
    o = other_entry(given, i, cat)
    return ("wrong", o) if o else ("unmatched", None)


def pairs_in(text: str) -> list[tuple[str, str, int]]:
    t = text.replace("**", "").replace("__", "").replace("`", "")
    out: dict[tuple[str, int], str] = {}
    for m in P_AFTER_PAREN.finditer(t):
        n = clean_name(m.group(2))
        if name_like(n):
            out[(m.group(1), m.start())] = n
    for m in P_AFTER_SEP.finditer(t):
        if (m.group(1), m.start()) in out:
            continue
        n = clean_name(m.group(2))
        if name_like(n):
            out[(m.group(1), m.start())] = n
    for m in P_BEFORE.finditer(t):
        n = tail_name(m.group(1))
        if n and name_like(n):
            out[(m.group(2), m.start(2))] = n
    return [(i, n, pos) for (i, pos), n in sorted(out.items(), key=lambda kv: kv[0][1])]


def answer_ids(reply: str) -> set[str]:
    return set(re.findall(r"(?<![\w.\-])" + ID_RE + r"(?![\w.]*\d)", reply or ""))


# ---------------------------------------------------------------- check


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def post_cutoff_patterns(pre_stix: Path, cur_stix: Path) -> dict:
    """Patterns of post-cutoff ATT&CK content (scripts/stage4_tactic_audit.py mention_patterns):
    "definite" (new tactic ID or name, the 20.1 tactic name paired with its ID, a 20.1-only
    technique name paired with its ID, joined or tag spellings) and "broad" (the 20.1 tactic name
    as a capitalised word); the pre-cutoff names ("info") are left out."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("tactic_audit", Path(__file__).resolve().parent / "stage4_tactic_audit.py")
    ta = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ta)
    r17, r20 = ta.release(pre_stix), ta.release(cur_stix)
    d = ta.diff(r17, r17, r20)   # the middle release only dates changes; not needed here
    return {k: v for k, v in ta.mention_patterns(d, r17, r20).items() if v[0] != "info"}


def _fact_key(s: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", s.lower()))


def post_cutoff_hits(text_by_where: list[tuple[str, str]], prompt: str, pats: dict) -> list[dict]:
    """Matches of the post-cutoff patterns in the reasoning and reply. A match is exempt when the
    same pattern matches the prompt with the same words, or its text occurs in the prompt in any case
    (a rule title such as "... defense impairment" echoed in the reasoning): stated, not recalled."""
    out, low = [], prompt.lower()
    for pn, (cls, p) in pats.items():
        in_prompt = {_fact_key(m.group(0)) for m in p.finditer(prompt)}
        for where, text in text_by_where:
            for m in p.finditer(text):
                out.append({"pattern": pn, "class": cls, "where": where, "text": m.group(0)[:80],
                            "in_prompt": _fact_key(m.group(0)) in in_prompt or m.group(0).lower() in low})
    return out


def check_file(path: Path, cat: dict, pre_cat: dict | None = None,
               pats: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Flags per row. pre_cat (the pre-cutoff catalog): a pair that is not ok under cat but ok (or
    context) under pre_cat becomes "ok_pre_cutoff" and is not counted. pats: post-cutoff content
    (post_cutoff_patterns); n_post_cutoff counts definite matches not stated in the prompt."""
    flags, all_pairs = [], []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            asst = r["messages"][-1]
            reply, reasoning = asst.get("content") or "", asst.get("reasoning") or ""
            ans = answer_ids(reply)
            row = {"id": r["id"], "sample_idx": r.get("sample_idx"), "task": r["task"], "n_pairs": 0,
                   "n_wrong": 0, "n_unmatched": 0, "wrong": [], "unmatched": [], "unknown_ids": []}
            if pre_cat is not None:
                row["ok_pre_cutoff"] = []
            for where, text in (("reasoning", reasoning), ("reply", reply)):
                for i, n, _ in pairs_in(text):
                    v, o = verdict(i, n, cat)
                    v20 = v
                    if pre_cat is not None and v not in ("ok", "context") and \
                            verdict(i, n, pre_cat)[0] in ("ok", "context"):
                        v = "ok_pre_cutoff"
                    if v == "context":
                        continue
                    row["n_pairs"] += 1
                    rec = {"id": i, "name": n, "catalog_name": cat["primary"].get(i), "where": where,
                           "in_answer": i in ans}
                    if v == "ok_pre_cutoff":
                        rec.update(verdict_current=v20, belongs_to=o)
                        row["ok_pre_cutoff"].append(rec)
                    elif v == "wrong":
                        rec.update(belongs_to=o, belongs_to_name=cat["primary"].get(o))
                        row["wrong"].append(rec)
                    elif v == "unmatched":
                        row["unmatched"].append(rec)
                    elif v == "unknown_id":
                        row["unknown_ids"].append(rec)
                    all_pairs.append({"task": r["task"], "verdict": v, **rec})
            row["n_wrong"], row["n_unmatched"] = len(row["wrong"]), len(row["unmatched"])
            if pats is not None:
                prompt = "\n".join(m.get("content") or "" for m in r["messages"][:-1])
                hits = post_cutoff_hits([("reasoning", reasoning), ("reply", reply)], prompt, pats)
                row["n_post_cutoff"] = sum(1 for x in hits if x["class"] == "definite" and not x["in_prompt"])
                row["n_post_cutoff_exempt"] = sum(1 for x in hits if x["class"] == "definite" and x["in_prompt"])
                row["n_broad"] = sum(1 for x in hits if x["class"] == "broad" and not x["in_prompt"])
                row["post_cutoff"] = hits[:12]
            flags.append(row)
    return flags, all_pairs


def report_pre_cutoff(label: str, flags: list[dict]) -> list[str]:
    """Counts of the v2.2 options: names judged against the pre-cutoff catalog too, and
    post-cutoff content."""
    tasks = sorted({f["task"] for f in flags}, key=lambda t: int(t[1:]))
    L = [f"### {label}: pre-cutoff names and post-cutoff content", "",
         ("| task | rows | rows with an ok_pre_cutoff pair | of which wrong under the current catalog only "
          "(re-admitted: no wrong pair left) | rows with definite post-cutoff content (dropped) | "
          "rows with it only as stated in the prompt (kept) | rows with only broad matches (review) |"),
         "|---|---|---|---|---|---|---|"]
    for t in tasks + ["all"]:
        fs = [f for f in flags if t == "all" or f["task"] == t]
        readm = sum(1 for f in fs if not f["n_wrong"]
                    and any(p.get("verdict_current") == "wrong" for p in f.get("ok_pre_cutoff", [])))
        L.append(f"| {t} | {len(fs)} | {sum(1 for f in fs if f.get('ok_pre_cutoff'))} | {readm} | "
                 f"{sum(1 for f in fs if f.get('n_post_cutoff'))} | "
                 f"{sum(1 for f in fs if f.get('n_post_cutoff_exempt') and not f.get('n_post_cutoff'))} | "
                 f"{sum(1 for f in fs if f.get('n_broad') and not f.get('n_post_cutoff'))} |")
    c = collections.Counter((p["id"], p["name"], p.get("verdict_current")) for f in flags
                            for p in f.get("ok_pre_cutoff", []))
    L += ["", "Most common ok_pre_cutoff pairs: " + "; ".join(f"{i} \"{n}\" ({v}) x{k}" for (i, n, v), k in c.most_common(10))]
    return L


def report(label: str, path: Path, flags: list[dict], pairs: list[dict], cat: dict) -> list[str]:
    tasks = sorted({f["task"] for f in flags}, key=lambda t: int(t[1:]))
    L = [f"## {label}: {path} ({len(flags)} rows)", "",
         ("| task | rows | rows with a pair | pairs | rows with >=1 wrong | wrong pairs | wrong per row | "
         "wrong per row with pairs | wrong: ID in final answer | wrong: in reply text | rows with >=1 unmatched | "
         "unmatched pairs | unknown IDs |"), "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks + ["all"]:
        fs = [f for f in flags if t == "all" or f["task"] == t]
        wp = [w for f in fs for w in f["wrong"]]
        wpr = sum(1 for f in fs if f["n_pairs"])
        L.append(f"| {t} | {len(fs)} | {wpr} | {sum(f['n_pairs'] for f in fs)} | "
                 f"{sum(1 for f in fs if f['n_wrong'])} ({100 * sum(1 for f in fs if f['n_wrong']) / max(1, len(fs)):.1f}%) | "
                 f"{len(wp)} | {len(wp) / max(1, len(fs)):.3f} | {len(wp) / max(1, wpr):.3f} | "
                 f"{sum(w['in_answer'] for w in wp)} | {sum(w['where'] == 'reply' for w in wp)} | "
                 f"{sum(1 for f in fs if f['n_unmatched'])} | {sum(f['n_unmatched'] for f in fs)} | "
                 f"{sum(len(f['unknown_ids']) for f in fs)} |")
    for t in ["all"] + tasks:
        fs = [f for f in flags if t == "all" or f["task"] == t]
        wp = [w for f in fs for w in f["wrong"]]
        if not wp:
            continue
        c = collections.Counter((w["id"], w["name"], w["belongs_to"]) for w in wp)
        L += ["", f"### {t}: most common wrong pairs", "", ("| count | ID | name given | catalog name of ID | "
              "name belongs to |"), "|---|---|---|---|---|"]
        for (i, n, o), k in c.most_common(15):
            L.append(f"| {k} | {i} | {n} | {cat['primary'].get(i)} | {o} ({cat['primary'].get(o)}) |")
        ex = [f for f in fs if f["n_wrong"]][:10]
        L += ["", f"Example rows ({t}): " + "; ".join(f"{f['id']}#{f['sample_idx']}" for f in ex)]
    un = collections.Counter((p["id"], p["name"]) for p in pairs if p["verdict"] == "unmatched")
    L += ["", "### Most common unmatched pairs (all tasks)", "", "| count | ID | name given | catalog name |",
          "|---|---|---|---|"]
    for (i, n), k in un.most_common(15):
        L.append(f"| {k} | {i} | {n} | {cat['primary'].get(i)} |")
    unk = collections.Counter(p["id"] for p in pairs if p["verdict"] == "unknown_id")
    L += ["", "Unknown IDs (most common): " + ", ".join(f"{i} x{k}" for i, k in unk.most_common(15))]
    return L


SELFTEST_TEXTS = [
    "**T1185** (Adversary-in-the-Middle) is the answer.",
    "Browser Session Hijacking (T1185) fits.",
    "CWE-79: Improper Neutralization of Input During Web Page Generation ('Cross-site Scripting').",
    "T1190 (Initial Access) and CWE-79 (XSS) and T1059 (e.g., via PowerShell)",
    "CAPEC-1 (Phishing) or CAPEC-98: Phishing",
    "T1557.002 (LLMNR/NBT-NS Poisoning) and T1557.001 (LLMNR/NBT-NS Poisoning and SMB Relay)",
    "Mitigations: M1018 (User Training), M1017 (User Training), M1035 (Filter Network Traffic).",
    "T1003 (Credential Dumping) then T1566.001 - Phishing: Spearphishing Attachment.",
    "T1588.002 (Acquire Infrastructure: Command and Control)",
]


def cmd_check(a: argparse.Namespace) -> None:
    if a.post_cutoff_content and not a.pre_catalog_dir:
        raise SystemExit("--post-cutoff-content needs --pre-catalog-dir")
    cat = load_catalog(a.catalog_dir)
    for text in SELFTEST_TEXTS:
        print("selftest parse", repr(text), "->", [(i, n, *verdict(i, n, cat)) for i, n, _ in pairs_in(text)])
    a.out_dir.mkdir(parents=True, exist_ok=True)
    head = ["# Catalog-name check on SFT traces", "",
            (f"Catalogs: {a.catalog_dir} (ATT&CK enterprise-attack.json, CWE cwec_latest.xml, CAPEC "
            "capec_latest.xml); deprecated and revoked entries keep their names. git "
            f"{git_commit()}. Matching rule: see the docstring of scripts/stage4_catalog_check.py, summarized below."),
            "", ("- ok: equal after normalization, one word set inside the other, or difflib ratio >= 0.85, against "
            "the catalog name and aliases (CWE alternate terms and quoted short names, CAPEC alternate terms, "
            "tactic short names; Parent: Sub and the parent name for sub-techniques; sub-technique names for "
            "parents)."),
            "- wrong (main count): not ok, and the name is another entry's name of the same kind.",
            "- unmatched: not ok and not another entry's name (paraphrase, partial or invented name).",
            "- not counted: technique ID next to a tactic name, short upper-case abbreviations.",
            ("- in final answer = the ID is one of the IDs in the reply; in reply text = the pair is written in "
            "the reply rather than the reasoning."), ""]
    pre_cat = load_catalog(a.pre_catalog_dir) if a.pre_catalog_dir else None
    pats = (post_cutoff_patterns(a.pre_catalog_dir / "attack" / "enterprise-attack.json",
                                 a.catalog_dir / "attack" / "enterprise-attack.json")
            if a.post_cutoff_content else None)
    if pre_cat is not None or pats is not None:
        head += [f"Options: pre-cutoff catalog {a.pre_catalog_dir} (a pair not ok here but ok or context there "
                 "is ok_pre_cutoff, not counted); post-cutoff content " + ("on" if pats else "off") + ".", ""]
    body: list[str] = []
    for spec in a.traces:
        label, p = spec.split("=", 1)
        flags, pairs = check_file(Path(p), cat, pre_cat, pats)
        if pre_cat is not None or pats is not None:
            body += report_pre_cutoff(label, flags) + [""]
        with open(a.out_dir / f"flags_{label}.jsonl", "w", encoding="utf-8") as fo:
            fo.writelines(json.dumps(f, ensure_ascii=False) + "\n" for f in flags)
        with open(a.out_dir / f"pairs_{label}.jsonl", "w", encoding="utf-8") as fo:
            fo.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in pairs)
        part = report(label, Path(p), flags, pairs, cat)
        body += part + [""]
        print("\n".join(part[:25]), flush=True)
    (a.out_dir / "report.md").write_text("\n".join(head + body) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- overlap


def cmd_overlap(a: argparse.Namespace) -> None:
    import numpy as np

    from cybercti.data import dedup

    def grams(text: str) -> np.ndarray:
        wh = dedup.tokens_to_hashes(dedup.tokenize_for_ngrams(text))
        h1, _ = dedup.compute_ngram_hashes(wh, 13)
        return np.unique(h1)

    scored = [json.loads(x) for x in open(a.hints_dir / "gen_scored.jsonl", encoding="utf-8") if x.strip()]  # noqa: SIM115 - one-shot read in a report script
    gen = {(r["id"], int(r["sample_idx"])): r for r in
           (json.loads(x) for x in open(a.hints_dir / "gen_used.jsonl", encoding="utf-8") if x.strip())}  # noqa: SIM115 - one-shot read in a report script
    items = {r["id"]: r for r in (json.loads(x) for x in open(a.hints_dir / "items.jsonl", encoding="utf-8") if x.strip())}  # noqa: SIM115 - one-shot read in a report script
    hit = [s for s in scored if s.get("decon_files")]
    files = sorted({f for s in hit for f in s["decon_files"]})
    paths = {Path(p).name: Path(p) for g in a.globs for p in sorted(Path("/").glob(g.lstrip("/")))}
    out = []
    for s in hit:
        g = gen[(s["id"], s["sample_idx"])]
        tg = grams((g.get("reasoning") or "") + "\n" + (g.get("completion") or ""))
        it = items[s["id"]]
        cve = (it.get("meta") or {}).get("source_id") or ""
        user = next(m["content"] for m in it["prompt"] if m["role"] == "user")
        ug = grams(user)
        for fn in s["decon_files"]:
            for line in open(paths[fn], encoding="utf-8"):  # noqa: SIM115 - one-shot read in a report script
                if not line.strip():
                    continue
                r = json.loads(line)
                pr = r.get("prompt")
                text = "\n".join(m.get("content", "") for m in pr if m.get("role") == "user") if isinstance(pr, list) else str(pr or "")
                rg = grams(text)
                n_tr = int(np.isin(rg, tg).sum())
                if not n_tr:
                    continue
                cves = sorted(set(re.findall(r"CVE-\d{4}-\d{4,7}", text)))
                out.append({"trace_id": s["id"], "sample_idx": s["sample_idx"], "trace_cve": cve, "file": fn,
                            "row_id": r.get("id"), "row_cves": cves, "same_cve": cve in cves,
                            "shared_13grams_with_trace": n_tr,
                            "shared_13grams_with_train_prompt": int(np.isin(rg, ug).sum()),
                            "train_description": user[:300], "row_text": text[:300]})
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with open(a.out_dir / "overlap_rows.jsonl", "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
    for o in out:
        print(json.dumps({k: o[k] for k in ("trace_id", "sample_idx", "trace_cve", "file", "row_id", "row_cves",
                                            "same_cve", "shared_13grams_with_trace",
                                            "shared_13grams_with_train_prompt")}))
    print(f"{len(out)} matching rows over {len(hit)} dropped traces; files {files}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--traces", nargs="+", required=True, help="label=path ...")
    c.add_argument("--catalog-dir", type=Path, default=Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs"))
    c.add_argument("--out-dir", type=Path, required=True)
    c.add_argument("--seed", type=int, default=42, help="unused; recorded for the pipeline convention")
    c.add_argument("--pre-catalog-dir", type=Path, default=None,
                   help="catalog dir whose attack/enterprise-attack.json is the last pre-cutoff release (17.1): "
                        "names are judged against it as well")
    c.add_argument("--post-cutoff-content", action="store_true",
                   help="with --pre-catalog-dir: count post-cutoff ATT&CK content per row (n_post_cutoff, "
                        "n_post_cutoff_exempt, n_broad)")
    o = sub.add_parser("overlap")
    o.add_argument("--hints-dir", type=Path, required=True)
    o.add_argument("--globs", nargs="+", required=True)
    o.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    {"check": cmd_check, "overlap": cmd_overlap}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
