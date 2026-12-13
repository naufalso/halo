"""Weak-skill v5 teacher rows (Dec 11): prepare request batches and turn teacher replies into rows.

Builds (docs/stages/weak_skill_data_plan.md):
  mcq     knowledge MCQ in the Athena CKT (5 options) and CTIBench MCQ (4 options) styles. The
          teacher (thinking off) writes questions from one catalog or advisory page with an exact
          evidence quote; the quote must occur in the page; then the teacher (thinking on) answers
          each question without the page and a row is kept only when its letter is the key.
  scn     RMS and ATE scenario rows: the teacher (thinking off) writes 2 scenarios per ATT&CK
          Enterprise 17.1 technique or sub-technique; ATE row gold = parent ID, RMS row gold = the
          17.1 direct mitigations of that technique. Traces: thinking on, unhinted first; RMS items
          that fail get one gold-hinted call (hint wording of configs/scaleup_teacher_baseten.yaml);
          a hinted reasoning that mentions the hint is dropped.
  tool    the teacher (thinking off) writes single-turn tool-use items (JSON function declarations
          with nested parameters, a request stating every argument value, the gold calls); a
          script validates each gold call against its declarations; the teacher (thinking on)
          answers in the {"tool_calls": ...} contract; kept on an exact match with the gold.
  math    Nemotron Cascade RL-Math problems (CC-BY-4.0) not in the RLVR v2 pool; thinking on;
          variant boxed (\\boxed{} answer) and variant json ({"answer": ...} reply contract);
          kept when the answer matches the gold under the MATH-500 scorer's equivalence.
  misp    MISP galaxy MCQ (license-usable clusters only), same recipe as mcq.

Every output file is new; a step refuses to overwrite.

    python scripts/v5_teacher_build.py pages
    python scripts/v5_teacher_build.py mcq-gen --name mcq_gen_p --pages 15
    python scripts/v5_teacher_build.py mcq-ans --name mcq_ans_p --gen mcq_gen_p
    python scripts/v5_teacher_build.py scn-gen --name scn_gen_p --n 13
    python scripts/v5_teacher_build.py scn-ans --name scn_ans_p --gen scn_gen_p
    python scripts/v5_teacher_build.py scn-hint --name scn_hint_p --ans scn_ans_p
    python scripts/v5_teacher_build.py tool-gen --name tool_gen_p --n 20
    python scripts/v5_teacher_build.py tool-ans --name tool_ans_p --gen tool_gen_p
    python scripts/v5_teacher_build.py math --name math_p --n 60 --variant boxed
    python scripts/v5_teacher_build.py assemble --tag pilot
    python scripts/v5_teacher_build.py costs
"""

from __future__ import annotations

import argparse
import collections
import datetime
import glob
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_teacher_api as api  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "v5_teacher.yaml"
CUTOFF = "2025-07-01"
# v0 page files (work/pages.jsonl) kept CISA "Recommended Practices" boilerplate notes; v1 drops them.
PAGES, TECHS = "pages_v1.jsonl", "techniques_v1.jsonl"

MCQ_SYSTEM = ('You are a cyber threat intelligence analyst. Answer the multiple-choice question by returning a '
              'single JSON object with format {"choice": "<LETTER>"}.')
MCQ_TAIL = '\n\nOutput JSON format: {"choice": "<LETTER>"}'
ATE_SYSTEM = ("You are a cyber threat intelligence analyst. Identify the MITRE ATT&CK technique described below. "
              "Return a single JSON object.")
ATE_USER = ('Give the main technique ID only (Txxxx), without a sub-technique suffix.\n'
            'Output JSON format: {{"technique": "Txxxx"}}\n\nAttack scenario:\n{s}')
RMS_SYSTEM = ("You are a cyber threat intelligence analyst. Recommend the appropriate MITRE ATT&CK mitigation ID(s) "
              'for the attack scenario. Return JSON with format {"mitigations": ["Mxxxx"]}.')
RMS_USER = 'Output JSON format: {{"mitigations": ["Mxxxx"]}}\n\nAttack scenario:\n{s}'
TOOL_SYSTEM = ("Select the appropriate tool call(s) and arguments for the user request using only the provided "
               'function declarations. Return a single JSON object with format {"tool_calls": [{"name": "<func>", '
               '"arguments": {...}}]}.')
TOOL_TAIL = '\n\nOutput JSON format: {"tool_calls": [{"name": "...", "arguments": {...}}]}'
MATH_JSON_SYSTEM = ('Solve the math problem and return only the final answer in a single JSON object with format '
                    '{"answer": "<final_answer>"}.')
MATH_JSON_TAIL = '\n\nOutput JSON format: {"answer": "<final_answer>"}'
MATH_BOXED_HEAD = "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
HINT = ("A suggested answer is given below. It may be wrong. Check it against the input above: if the input "
        "supports it, give it as your answer; if it does not, give the answer that the input supports. Reply in "
        "the format asked for above.\n\nSuggested answer: {suggestion}")
MENTION = re.compile(r"\bsuggested\b|\bsuggestion\b|\b(proposed|provided|given|offered|supplied) answer\b|\bhint\b|"
                     r"\bmay be wrong\b", re.I)
TEMPLATE_MARKERS = ("<start_of_turn>", "<end_of_turn>", "<|channel|>", "<|im_start|>", "<think>", "</think>",
                    "<｜", "<|turn>", "<turn|>")
MAX_ROW_CHARS = 36000  # about 10k Gemma tokens; rows are trained under a 12,288-token limit

LICENSES = {
    "attack": "MITRE ATT&CK Terms of Use",
    "cwe": "MITRE CWE Terms of Use",
    "capec": "MITRE CAPEC Terms of Use",
    "cisa": "US government work (public domain)",
    "math": "CC-BY-4.0 (nvidia/Nemotron-Cascade-RL-Math)",
    "teacher": "DeepSeek-V4.1-Flash-1017 outputs (MIT model license)",
}


# ---------------------------------------------------------------- helpers


def h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def new_file(path: Path) -> Path:
    if path.exists():
        raise SystemExit(f"{path} exists; outputs are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_jsonl(path: Path, rows: list[dict]) -> None:
    new_file(path)
    with open(path, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return api.read_jsonl(path)


def od(cfg: dict) -> Path:
    return Path(cfg["out_dir"])


def replies(cfg: dict, batches: list[str] | None = None) -> dict[str, dict]:
    """Last reply without an API error per request id (calls of the given batches)."""
    out: dict[str, dict] = {}
    for p in sorted((od(cfg) / "calls").glob("*.jsonl")):
        if not p.name.startswith(("baseten.", "mistral.")):
            continue
        if batches and p.name.split(".")[1] not in batches:
            continue
        for r in read_jsonl(p):
            if not r.get("api_error"):
                out[r["id"]] = r
    return out


def batch_rows(cfg: dict, name: str) -> list[dict]:
    return read_jsonl(od(cfg) / "batches" / f"{name}.jsonl")


def used_keys(cfg: dict, prefix: str) -> set[str]:
    """Subject keys already in any batch whose name starts with prefix (pilot and full never repeat)."""
    keys = set()
    for p in sorted((od(cfg) / "batches").glob(f"{prefix}*.jsonl")):
        keys |= {r["meta"].get("key") for r in read_jsonl(p)}
    return keys


def save_batch(cfg: dict, name: str, rows: list[dict], note: dict) -> None:
    path = od(cfg) / "batches" / f"{name}.jsonl"
    write_jsonl(path, rows)
    meta = {"batch": name, "requests": len(rows), "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "sha256": api.sha256_file(path), **note}
    with open(od(cfg) / "batches" / "batches_meta.jsonl", "a", encoding="utf-8") as fo:
        fo.write(json.dumps(meta) + "\n")
    print(json.dumps(meta))


_CIT = re.compile(r"\(Citation:[^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://)?[^)]*\)")
_WS = re.compile(r"\s+")


def clean(text: str, limit: int = 0) -> str:
    t = _LINK.sub(r"\1", _CIT.sub("", text or ""))
    t = re.sub(r"<code>|</code>", "", t)
    t = re.sub(r"[ \t]+", " ", t).strip()
    if limit and len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0] + " ..."
    return t


def norm(text: str) -> str:
    t = (text or "").lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2013", "-").replace("\u2014", "-")
    return _WS.sub(" ", re.sub(r"[^\w%./:'\"-]+", " ", t)).strip()


def extract_json(text: str) -> Any:
    """The JSON object of a reply (fenced or bare); None when there is not exactly one parse."""
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if i >= 0 and j > i:
            try:
                return json.loads(t[i : j + 1])
            except json.JSONDecodeError:
                return None
    return None


def strict_json(text: str) -> Any:
    """The reply as exactly one JSON object, a markdown fence allowed, nothing else around it."""
    t = (text or "").strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.S)
    if m:
        t = m.group(1)
    try:
        v = json.loads(t)
    except json.JSONDecodeError:
        return None
    return v if isinstance(v, dict) else None


def req(rid: str, build: str, model_key: str, max_tokens: int, messages: list[dict], meta: dict) -> dict:
    return {"id": rid, "build": build, "model_key": model_key, "max_tokens": max_tokens,
            "messages": messages, "meta": meta}


def reasoning_ok(r: dict) -> str | None:
    """Why a thinking-on reply cannot be a row, or None."""
    if r.get("finish_reason") != "stop":
        return "finish_" + str(r.get("finish_reason"))
    rs = (r.get("reasoning") or "").strip()
    if len(rs) < 20:
        return "no_reasoning"
    blob = rs + (r.get("content") or "")
    if any(m in blob for m in TEMPLATE_MARKERS):
        return "template_marker"
    return None


def sft_row(rid: str, task: str, system: str | None, user: str, content: str, reasoning: str, rep: dict) -> dict:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system, "reasoning": None})
    msgs.append({"role": "user", "content": user, "reasoning": None})
    msgs.append({"role": "assistant", "content": content, "reasoning": reasoning.strip()})
    return {"messages": msgs, "id": rid, "task": task,
            "source": "teacher_v5_fast" if rep["provider"] == "baseten" else "teacher_v5_mistral",
            "sample_idx": 0, "source_api": rep["provider"]}


# ---------------------------------------------------------------- catalogs and pages


def stix_id(o: dict) -> str | None:
    for r in o.get("external_references") or []:
        if r.get("source_name") in ("mitre-attack", "mitre-mobile-attack", "mitre-ics-attack") and r.get("external_id"):
            return str(r["external_id"])
    return None


def active(o: dict) -> bool:
    return (not o.get("revoked") and not o.get("x_mitre_deprecated")
            and str(o.get("created", ""))[:10] < CUTOFF)


def attack_pages(path: Path, domain: str, split_of: Any) -> tuple[list[dict], dict]:
    """Technique, software and mitigation pages of one ATT&CK bundle (no groups, campaigns or
    `uses` relationships). Also returns technique records for the scenario build."""
    objs = json.loads(path.read_text(encoding="utf-8"))["objects"]
    by = {o["id"]: o for o in objs}
    tactic_by_short = {o.get("x_mitre_shortname"): o.get("name") for o in objs
                       if o.get("type") == "x-mitre-tactic" and active(o)}
    dc_name = {}
    srcs = {o["id"]: o.get("name") for o in objs if o.get("type") == "x-mitre-data-source"}
    for o in objs:
        if o.get("type") == "x-mitre-data-component" and active(o):
            s = srcs.get(o.get("x_mitre_data_source_ref"))
            dc_name[o["id"]] = f"{s}: {o.get('name')}" if s else o.get("name")
    mit_rel = collections.defaultdict(list)   # technique stix id -> [(mitigation stix id, text)]
    tech_by_mit = collections.defaultdict(list)
    det_rel = collections.defaultdict(list)
    for o in objs:
        if o.get("type") != "relationship" or not active(o):
            continue
        s, t = by.get(o.get("source_ref")), by.get(o.get("target_ref"))
        if not s or not t or not active(s) or not active(t):
            continue
        if o.get("relationship_type") == "mitigates" and s.get("type") == "course-of-action":
            mit_rel[t["id"]].append((s["id"], clean(o.get("description", ""), 500)))
            tech_by_mit[s["id"]].append((t["id"], clean(o.get("description", ""), 300)))
        elif o.get("relationship_type") == "detects" and s["id"] in dc_name:
            det_rel[t["id"]].append(dc_name[s["id"]])
    label = {"enterprise": "ATT&CK Enterprise", "mobile": "ATT&CK for Mobile", "ics": "ATT&CK for ICS"}[domain]
    pages, techs = [], {}
    tech_name = {}
    for o in objs:
        if o.get("type") == "attack-pattern" and active(o) and stix_id(o):
            tech_name[o["id"]] = (stix_id(o), o.get("name"))
    for o in objs:
        typ = o.get("type")
        if not active(o):
            continue
        mid = stix_id(o)
        if not mid:
            continue
        if typ == "attack-pattern":
            parent = mid.split(".")[0] if "." in mid else None
            pname = next((n for i, n in tech_name.values() if i == parent), None) if parent else None
            tactics = [tactic_by_short.get(k.get("phase_name"), k.get("phase_name"))
                       for k in o.get("kill_chain_phases") or []]
            mits = [(stix_id(by[m]), by[m].get("name"), txt) for m, txt in mit_rel.get(o["id"], [])]
            mits = sorted({(a, b, c) for a, b, c in mits if a}, key=lambda x: x[0])
            lines = [f"{label} technique {mid} {o.get('name')}"
                     + (f" (sub-technique of {parent} {pname})" if parent else ""),
                     f"Tactics: {', '.join(t for t in tactics if t)}",
                     f"Platforms: {', '.join(o.get('x_mitre_platforms') or [])}",
                     f"Description: {clean(o.get('description', ''), 2500)}"]
            if o.get("x_mitre_detection"):
                lines.append(f"Detection: {clean(o['x_mitre_detection'], 1200)}")
            if det_rel.get(o["id"]):
                lines.append("Data components that detect it: " + "; ".join(sorted(set(det_rel[o["id"]]))[:10]))
            if mits:
                lines.append("Mitigations:")
                lines += [f"- {a} {b}: {c}" for a, b, c in mits[:10]]
            key = f"attack:{domain}:{mid}"
            pages.append({"key": key, "kind": "technique", "domain": domain, "source": "attack",
                          "split": split_of("attack", mid) if domain == "enterprise" else "train",
                          "text": "\n".join(lines)})
            if domain == "enterprise":
                techs[mid] = {"id": mid, "name": o.get("name"), "parent": parent, "parent_name": pname,
                              "tactics": tactics, "platforms": o.get("x_mitre_platforms") or [],
                              "description": clean(o.get("description", ""), 2500),
                              "mitigations": [a for a, _, _ in mits],
                              "split": split_of("attack", mid)}
        elif typ in ("malware", "tool"):
            aliases = [a for a in (o.get("x_mitre_aliases") or []) if a != o.get("name")]
            lines = [f"{label} software {mid} {o.get('name')} (type: {typ})",
                     f"Aliases: {', '.join(aliases) or 'none'}",
                     f"Platforms: {', '.join(o.get('x_mitre_platforms') or [])}",
                     f"Description: {clean(o.get('description', ''), 2500)}"]
            pages.append({"key": f"attack:{domain}:{mid}", "kind": "software", "domain": domain, "source": "attack",
                          "split": split_of("attack", mid) if domain == "enterprise" else "train",
                          "text": "\n".join(lines)})
        elif typ == "course-of-action" and re.fullmatch(r"M\d{4}", mid):
            rel = sorted(((tech_name.get(t, (None, None)), txt) for t, txt in tech_by_mit.get(o["id"], [])),
                         key=lambda x: str(x[0][0]))
            lines = [f"{label} mitigation {mid} {o.get('name')}",
                     f"Description: {clean(o.get('description', ''), 1500)}",
                     "Techniques it mitigates:"]
            lines += [f"- {a} {b}: {txt}" for (a, b), txt in rel[:14] if a]
            pages.append({"key": f"attack:{domain}:{mid}", "kind": "mitigation", "domain": domain,
                          "source": "attack", "split": "train", "text": "\n".join(lines)})
        elif typ == "x-mitre-asset":
            lines = [f"{label} asset {mid} {o.get('name')}",
                     f"Platforms: {', '.join(o.get('x_mitre_platforms') or [])}",
                     f"Description: {clean(o.get('description', ''), 2000)}"]
            pages.append({"key": f"attack:{domain}:{mid}", "kind": "asset", "domain": domain, "source": "attack",
                          "split": "train", "text": "\n".join(lines)})
    return pages, techs


def cwe_capec_pages(cfg: dict, ctx: Any, b: Any) -> list[dict]:
    from cybercti.tasks import t21

    inp = cfg["inputs"]
    cwe = t21.load_cwe(Path(inp["cwe_dir"]) / "cwec_latest.xml", CUTOFF)
    capec, _ = t21.load_capec(Path(inp["capec_dir"]) / "capec_latest.xml", CUTOFF)
    pages = []
    for cid, e in cwe.items():
        par = ", ".join(f"{p} {cwe[p].name}" for p in e.parents if p in cwe)
        txt = (f"CWE weakness {cid} {e.name} (abstraction: {e.abstraction})\nParents (ChildOf): {par or 'none'}\n"
               f"Description: {clean(e.description, 1500)}")
        if e.extended:
            txt += f"\nExtended description: {clean(e.extended, 1500)}"
        pages.append({"key": f"cwe:{cid}", "kind": "cwe", "domain": "cwe", "source": "cwe",
                      "split": b.own_split("cwe", cid), "text": txt})
    for cid, e in capec.items():
        s = ctx.split_for(cid, None)
        rel = ", ".join(f"{w} {cwe[w].name}" if w in cwe else w for w in e.cwes[:8])
        txt = (f"CAPEC attack pattern {cid} {e.name} (abstraction: {e.abstraction})\n"
               f"Parents: {', '.join(f'{p} {capec[p].name}' for p in e.parents if p in capec) or 'none'}\n"
               f"Related weaknesses: {rel or 'none'}\nDescription: {clean(e.description, 2000)}")
        pages.append({"key": f"capec:{cid}", "kind": "capec", "domain": "capec", "source": "capec",
                      "split": "train" if s == "train" else s, "text": txt})
    return pages


def csaf_page(path: Path) -> dict | None:
    d = json.loads(path.read_text(encoding="utf-8"))
    doc = d.get("document", {})
    tid = doc.get("tracking", {}).get("id") or path.stem.upper()
    lines = [f"CISA ICS advisory {tid}: {doc.get('title', '')}",
             f"Initial release: {str(doc.get('tracking', {}).get('initial_release_date', ''))[:10]}"]
    for n in doc.get("notes") or []:
        if n.get("category") in ("summary", "general", "other", "description") and n.get("text"):
            t = n.get("title") or n.get("category")
            if any(w in str(t).lower() for w in ("legal", "disclaimer", "recommended practice")):
                continue
            lines.append(f"{t}: {clean(n['text'], 700)}")
    prods = []

    def walk(node: dict, path_names: list[str]) -> None:
        name = node.get("name")
        cur = path_names + ([name] if name else [])
        if node.get("product"):
            prods.append(" ".join(cur[-3:]))
        for ch in node.get("branches") or []:
            walk(ch, cur)

    for br in (d.get("product_tree") or {}).get("branches") or []:
        walk(br, [])
    if prods:
        lines.append("Affected products: " + "; ".join(prods[:15]))
    for v in (d.get("vulnerabilities") or [])[:6]:
        parts = [f"Vulnerability {v.get('cve', '')}"]
        if v.get("cwe"):
            parts.append(f"{v['cwe'].get('id')} {v['cwe'].get('name')}")
        for n in v.get("notes") or []:
            if n.get("category") == "summary":
                parts.append(clean(n.get("text", ""), 500))
        for s in v.get("scores") or []:
            c = s.get("cvss_v3") or {}
            if c:
                parts.append(f"CVSS v3 {c.get('baseScore')} {c.get('vectorString')}")
        lines.append(" | ".join(p for p in parts if p))
        rems = [clean(r.get("details", ""), 300) for r in (v.get("remediations") or [])[:3] if r.get("details")]
        if rems:
            lines.append("Remediation: " + " ".join(rems))
    text = "\n".join(lines)
    if len(text) < 300:
        return None
    return {"key": f"cisa:{tid.lower()}", "kind": "advisory", "domain": "cisa", "source": "cisa", "split": "train",
            "text": text[:6000]}


def cmd_pages(a: argparse.Namespace, cfg: dict) -> None:
    from cybercti.data.config import GenContext, load_data_config
    from cybercti.tasks import t21

    ctx = GenContext.from_config(load_data_config(MAIN / "configs" / "data.yaml") if (MAIN / "configs/data.yaml").exists()
                                 else load_data_config(), raw_dir=MAIN / "data" / "raw")
    b = t21.Builder(ctx)
    inp = cfg["inputs"]
    pages, techs = attack_pages(Path(inp["attack_enterprise"]), "enterprise", b.own_split)
    for dom in ("mobile", "ics"):
        p, _ = attack_pages(Path(inp[f"attack_{dom}"]), dom, b.own_split)
        pages += p
    pages += cwe_capec_pages(cfg, ctx, b)
    for f in sorted(Path(inp["cisa_csaf_dir"]).rglob("*.json")):
        pg = csaf_page(f)
        if pg:
            pages.append(pg)
    counts = collections.Counter((p["domain"], p["kind"], p["split"]) for p in pages)
    keep = [p for p in pages if p["split"] == "train" and len(p["text"]) >= 250]
    write_jsonl(od(cfg) / "work" / PAGES, keep)
    write_jsonl(od(cfg) / "work" / TECHS, [techs[k] for k in sorted(techs)])
    rep = {"pages_all": {"|".join(k): v for k, v in sorted(counts.items())}, "pages_kept": len(keep),
           "kept_by_kind": dict(collections.Counter(f"{p['domain']}:{p['kind']}" for p in keep)),
           "techniques": len(techs), "techniques_train_with_mitigations":
               sum(1 for t in techs.values() if t["split"] == "train" and t["mitigations"])}
    (od(cfg) / "work" / "pages_v1_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------- MCQ

KINDS = {
    "technique": "identify the technique from a described adversary behaviour (options are technique IDs with names); "
                 "which mitigation addresses it and how; which data source or detection approach reveals it; which "
                 "tactic or platform it belongs to; how it differs from related techniques or sub-techniques",
    "software": "identify the software from a described capability (options are software names with IDs); which "
                "capability or behaviour it has; whether it is malware or a tool and which platforms it runs on",
    "mitigation": "which technique this mitigation addresses and how; what the mitigation recommends doing",
    "asset": "identify the asset from its description; what role it plays in an industrial control system",
    "cwe": "identify the weakness from a description (options are CWE IDs with names); how the weakness arises; "
           "its consequences; its parent weakness",
    "capec": "identify the attack pattern from a description (options are CAPEC IDs with names); how the attack "
             "works; which weakness it exploits; its parent pattern",
    "misp_actor": "which name is a synonym (alias) of the actor; which country or state sponsor is attributed to it; which sectors, regions or victims it targets; which incident type it is known for; which malware or tool it is linked with (options are names of actors, countries, sectors or tools)",
    "misp_tool": "which name is a synonym of the tool or malware; what kind of software it is and what it does; which actor or campaign it is linked with; which platform it targets",
    "advisory": "the affected vendor and product; the vulnerability type or CWE; affected versions; the impact of "
                "exploitation; CVSS details; the recommended mitigation or fixed version; affected sectors",
}
SOURCE_LABEL = {"attack": "MITRE ATT&CK", "cwe": "MITRE CWE", "capec": "MITRE CAPEC", "cisa": "CISA ICS advisory"}
MCQ_GEN_SYSTEM = ("You write multiple-choice exam questions for cyber threat intelligence analysts. Use only facts "
                  "stated in the reference page. Reply with one JSON object and nothing else.")
MCQ_GEN_USER = """Reference page ({label}):
<<<
{text}
>>>

Write {k} different questions about facts in this page.
Rules:
- Each question tests one fact stated in the page and must be answerable by an expert without seeing the page. Name the subject in the question (its name and ID, and the framework or advisory, such as "ATT&CK for ICS", "CWE" or "CISA advisory ICSA-..."), unless the question asks to identify the subject from a description.
- Vary the question kinds. Kinds for this page: {kinds}.
- Give exactly {n} options per question. Exactly one option is correct. All options are of the same type as the correct one (all techniques with IDs, all mitigations, all weaknesses, all products or versions, all data sources) and similar in length and form. Wrong options are plausible members of the same family, and are clearly wrong given the page. If options carry a reason ("X, because Y"), every reason must sound plausible on its own.
- Do not use "all of the above", "none of the above", "according to the page" or "the reference".
- "evidence" is a short exact quote from the page (copied character for character, at least 6 words) that proves the correct option.
Output format: {{"questions": [{{"question": "...", "options": ["...", "..."], "answer_index": 0, "evidence": "..."}}]}}"""


def mcq_pages_order(pages: list[dict], topup: bool = False) -> list[dict]:
    """Stratified order: Enterprise techniques first in weight, then the gap domains."""
    # About 1,900 pages, 7,000 questions, aimed at 5,000+ kept rows after the answer filter and the
    # benchmark checks. Enterprise near 3,300 questions, Mobile and ICS near 1,100, CWE and CAPEC 1,600,
    # CISA ICS 900.
    quota = {"enterprise:technique": 649, "enterprise:software": 160, "enterprise:mitigation": 44,
             "mobile:technique": 121, "mobile:software": 72, "mobile:mitigation": 13,
             "ics:technique": 83, "ics:software": 20, "ics:mitigation": 51, "ics:asset": 14,
             "cwe:cwe": 260, "capec:capec": 150, "cisa:advisory": 230}
    if topup:  # Dec 11 06:15: first-pass questions (6,139 after page checks) project below 5,000 kept rows
        quota = {"enterprise:software": 160 + 220, "cwe:cwe": 260 + 200, "capec:capec": 150 + 100,
                 "cisa:advisory": 230 + 120}
    by = collections.defaultdict(list)
    for p in pages:
        by[f"{p['domain']}:{p['kind']}"].append(p)
    out = []
    for k, q in quota.items():
        lst = sorted(by.get(k, []), key=lambda p: h("v5mcq:" + p["key"]))[:q]
        out += lst
    # interleave so any prefix is stratified
    return sorted(out, key=lambda p: (h("v5ord:" + p["key"])))


CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)
CAPEC_RE = re.compile(r"\bCAPEC-\d+\b", re.I)


def cmd_heldout(a: argparse.Namespace, cfg: dict) -> None:
    """The SFT Stage 1 / RL v3 held-out CVE set (scaleup_rl_v3.Rules, imported) and the CAPEC IDs of the
    t16/t17 test split, written once to work/heldout.json."""
    import scaleup_rl_v3 as rl3
    from cybercti.data.config import GenContext

    ns = argparse.Namespace(tasks_dir=rl3.TASKS_DIR, benchmarks_dir=rl3.BENCH_DIR, postcutoff=rl3.POSTCUTOFF,
                            pre_bundle=rl3.PRE_BUNDLE)
    rules = rl3.Rules(ns)
    ctx = GenContext.from_config(raw_dir=MAIN / "data" / "raw")
    import xml.etree.ElementTree as ET

    capec_test = set()
    for e in ET.parse(Path(cfg["inputs"]["capec_dir"]) / "capec_latest.xml").getroot().iter():
        if e.tag.endswith("Attack_Pattern") and e.attrib.get("ID"):
            cid = f"CAPEC-{int(e.attrib['ID'])}"
            if ctx.split_for(cid, None) == "test":
                capec_test.add(cid)
    out = {"held_out_cves": sorted(rules.held_out), "named_test_or_bench_cves": sorted(rules.named_test),
           "rule_counts": rules.counts, "capec_test_split": sorted(capec_test)}
    path = new_file(od(cfg) / "work" / "heldout.json")
    path.write_text(json.dumps(out))
    print(json.dumps({"held_out_cves": len(out["held_out_cves"]), "capec_test_split": len(capec_test),
                      "rule_counts": rules.counts}))


def load_heldout(cfg: dict) -> tuple[set[str], set[str]]:
    d = json.loads((od(cfg) / "work" / "heldout.json").read_text())
    return {c.upper() for c in d["held_out_cves"]}, {c.upper() for c in d["capec_test_split"]}


def heldout_hit(text: str, cves: set[str], capecs: set[str]) -> str | None:
    for m in CVE_RE.findall(text or ""):
        if m.upper() in cves:
            return "heldout_cve"
    for m in CAPEC_RE.findall(text or ""):
        if m.upper() in capecs:
            return "capec_test_split"
    return None


MISP_CLUSTERS = {"threat-actor": "misp_actor", "tool": "misp_tool", "rat": "misp_tool", "botnet": "misp_tool"}
MISP_PAGES = "misp_pages_v1.jsonl"


def cmd_misp_pages(a: argparse.Namespace, cfg: dict) -> None:
    """Pages from the MISP galaxy clusters authored by the MISP Project (cluster "source": "MISP
    Project"; repo license CC0-1.0 or BSD-2-Clause, local copy at commit 0f1c0803, 2025-06-30). The
    mitre-*, tidal-*, malpedia, sigma and third-party-sourced clusters are not read. An entry whose
    description shares a word 13-gram with an ATT&CK Enterprise 17.1 group or campaign description, a
    benchmark item or a frozen-test item (Attribution inputs are masked group descriptions) is dropped."""
    import scaleup_build_t20_t21 as tt

    cdir = Path(cfg["inputs"]["misp_clusters"])
    idx = tt.TextIndex()
    for o in json.loads(Path(cfg["inputs"]["attack_enterprise"]).read_text(encoding="utf-8"))["objects"]:
        if o.get("type") in ("intrusion-set", "campaign") and o.get("description"):
            idx.add(clean(o["description"]), f"attack:{o.get('name')}", exact=False)
    for s, text in tt.iter_item_texts([Path(p) for p in sorted(glob.glob(cfg["inputs"]["test_glob"]))]
                                      + [Path(p) for p in sorted(glob.glob(cfg["inputs"]["benchmarks_glob"]))]):
        idx.add(text, s, exact=False)
    idx.freeze()
    pages, drops = [], collections.Counter()
    for cl, kind in MISP_CLUSTERS.items():
        d = json.loads((cdir / f"{cl}.json").read_text(encoding="utf-8"))
        if d.get("source") != "MISP Project":
            drops[f"cluster_source_{cl}"] += 1
            continue
        for v in d.get("values") or []:
            desc = clean(v.get("description") or "", 1500)
            if len(desc) < 200:
                drops["short_description"] += 1
                continue
            if idx.gram_hit(tt.ngram_h1(tt.words(desc))) is not None:
                drops["shares_13gram_with_attack_group_bench_or_test"] += 1
                continue
            meta = v.get("meta") or {}
            syn = [s for s in (meta.get("synonyms") or []) if s != v.get("value")][:12]
            lines = [f"MISP galaxy {cl} entry: {v.get('value')}", f"Synonyms: {', '.join(syn) or 'none'}"]
            for k in ("country", "cfr-suspected-state-sponsor", "cfr-type-of-incident", "cfr-target-category",
                      "cfr-suspected-victims", "attribution-confidence", "type"):
                if meta.get(k):
                    val = meta[k]
                    lines.append(f"{k}: {', '.join(map(str, val[:8])) if isinstance(val, list) else val}")
            lines.append(f"Description: {desc}")
            pages.append({"key": f"misp:{cl}:{v.get('uuid')}", "kind": kind, "domain": "misp", "source": "misp",
                          "split": "train", "text": "\n".join(lines), "cluster": cl,
                          "license": "CC0-1.0 or BSD-2-Clause (MISP galaxy)"})
    write_jsonl(od(cfg) / "work" / MISP_PAGES, pages)
    print(json.dumps({"misp_pages": len(pages), "by_kind": dict(collections.Counter(p["kind"] for p in pages)),
                      "drops": dict(drops)}))


def cmd_mcq_gen(a: argparse.Namespace, cfg: dict) -> None:
    if a.source == "misp":
        cves, capecs = load_heldout(cfg)
        pages = sorted((p for p in read_jsonl(od(cfg) / "work" / MISP_PAGES) if not heldout_hit(p["text"], cves, capecs)),
                       key=lambda p: h("v5misp:" + p["key"]))
        used = used_keys(cfg, "misp_gen")
        pages = [p for p in pages if p["key"] not in used]
        acts = [p for p in pages if p["kind"] == "misp_actor"]
        tools = [p for p in pages if p["kind"] == "misp_tool"]
        pages = acts[: int(a.pages * 0.65)] + tools[: a.pages - int(a.pages * 0.65)]
        rows = []
        for p in pages:
            n = 5 if int(h("v5n:" + p["key"])[:8], 16) % 2 == 0 else 4
            user = MCQ_GEN_USER.format(label="MISP galaxy (MISP Project)", text=p["text"], k=4, kinds=KINDS[p["kind"]], n=n)
            rows.append(req(f"mcqgen::{p['key']}", "mcq", "flash_fast_nothink", 3000,
                            [{"role": "system", "content": MCQ_GEN_SYSTEM}, {"role": "user", "content": user}],
                            {"key": p["key"], "n_options": n, "k": 4, "kind": p["kind"], "domain": "misp",
                             "source": "misp"}))
        save_batch(cfg, a.name, rows, {"build": "misp", "step": "generate"})
        return
    pages = read_jsonl(od(cfg) / "work" / PAGES)
    if a.source:
        pages = [p for p in pages if p["source"] in a.source.split(",")]
    cves, capecs = load_heldout(cfg)
    n0 = len(pages)
    pages = [p for p in pages if not heldout_hit(p["text"], cves, capecs)]
    print(json.dumps({"pages_dropped_heldout": n0 - len(pages)}))
    used = used_keys(cfg, "mcq_gen")
    order = [p for p in mcq_pages_order(pages, a.topup) if p["key"] not in used]
    if a.pages:
        order = order[: a.pages]
    rows = []
    for p in order:
        n = 5 if int(h("v5n:" + p["key"])[:8], 16) % 2 == 0 else 4
        k = 3 if p["kind"] in ("mitigation", "asset") else 4
        user = MCQ_GEN_USER.format(label=SOURCE_LABEL[p["source"]], text=p["text"], k=k, kinds=KINDS[p["kind"]], n=n)
        rows.append(req(f"mcqgen::{p['key']}", "mcq", "flash_fast_nothink", 3000,
                        [{"role": "system", "content": MCQ_GEN_SYSTEM}, {"role": "user", "content": user}],
                        {"key": p["key"], "n_options": n, "k": k, "kind": p["kind"], "domain": p["domain"],
                         "source": p["source"]}))
    save_batch(cfg, a.name, rows, {"build": "mcq", "step": "generate", "by_kind": dict(collections.Counter(
        f"{r['meta']['domain']}:{r['meta']['kind']}" for r in rows))})


def validate_question(q: Any, n: int, page_text: str) -> tuple[str | None, dict]:
    if not isinstance(q, dict):
        return "not_object", {}
    stem, opts, ai, ev = q.get("question"), q.get("options"), q.get("answer_index"), q.get("evidence")
    if not isinstance(stem, str) or not isinstance(opts, list) or not isinstance(ev, str):
        return "fields", {}
    if not isinstance(ai, int) or not 0 <= ai < len(opts):
        return "answer_index", {}
    opts = [re.sub(r"^\s*[A-E][).:]\s+", "", str(o)).strip() for o in opts]
    if len(opts) != n or len({norm(o) for o in opts}) != n or any(not o for o in opts):
        return "options", {}
    low = " ".join(opts).lower()
    if "all of the above" in low or "none of the above" in low or "according to the" in stem.lower():
        return "banned_phrase", {}
    if len(norm(ev).split()) < 5 or norm(ev) not in norm(page_text):
        return "evidence_not_in_page", {}
    key = opts[ai]
    if len(norm(key)) > 6 and norm(key) in norm(stem) and not any(norm(o) in norm(stem) for o in opts if o != key):
        return "answer_in_stem", {}
    return None, {"stem": stem.strip(), "options": opts, "key": key, "evidence": ev.strip()}


def cmd_mcq_ans(a: argparse.Namespace, cfg: dict) -> None:
    pages = {p["key"]: p for p in read_jsonl(od(cfg) / "work" / PAGES)}
    if (od(cfg) / "work" / MISP_PAGES).exists():
        pages.update({p["key"]: p for p in read_jsonl(od(cfg) / "work" / MISP_PAGES)})
    gens = batch_rows(cfg, a.gen)
    reps = replies(cfg, [a.gen])
    drops = collections.Counter()
    rows, qrecs = [], []
    for g in gens:
        rep = reps.get(g["id"])
        if rep is None:
            drops["no_reply"] += 1
            continue
        obj = extract_json(rep.get("content"))
        qs = obj.get("questions") if isinstance(obj, dict) else None
        if not isinstance(qs, list):
            drops["unparsed_generation"] += 1
            continue
        meta = g["meta"]
        for i, q in enumerate(qs[: meta["k"]]):
            why, v = validate_question(q, meta["n_options"], pages[meta["key"]]["text"])
            if why:
                drops[why] += 1
                continue
            rng = random.Random(h(f"v5shuf:{meta['key']}:{i}"))
            opts = v["options"][:]
            rng.shuffle(opts)
            letter = "ABCDE"[opts.index(v["key"])]
            user = v["stem"] + "\n\n" + "\n".join(f"{'ABCDE'[j]}) {o}" for j, o in enumerate(opts)) + MCQ_TAIL
            qid = f"v5mcq::{meta['key']}::q{i}"
            rows.append(req(qid, "mcq", "flash_fast", 6000,
                            [{"role": "system", "content": MCQ_SYSTEM}, {"role": "user", "content": user}],
                            {"key": meta["key"], "gold": letter, "domain": meta["domain"], "kind": meta["kind"],
                             "source": meta["source"], "evidence": v["evidence"], "key_text": v["key"]}))
    if a.slice:  # "a:b" part of the answer requests (same ids as the full batch)
        lo, hi = (int(x) if x else None for x in a.slice.split(":"))
        rows = rows[lo:hi]
    save_batch(cfg, a.name, rows, {"build": "mcq", "step": "answer", "from": a.gen, "generation_drops": dict(drops),
                                   "letters": dict(collections.Counter(r["meta"]["gold"] for r in rows))})


# ---------------------------------------------------------------- scenarios (RMS, ATE)

SCN_SYSTEM = "You write realistic cyber attack scenarios for analyst training. Reply with one JSON object and nothing else."
SCN_USER = """Write 2 different attack scenarios in which an adversary carries out the MITRE ATT&CK technique below.
Rules:
- Each scenario is 60 to 120 words, third person, past tense, with concrete details (hosts, operating systems, commands, files, services or accounts) taken from or consistent with the technique description.
- Do not name the technique, its ID, its parent technique or ATT&CK. Describe what the adversary did so that an analyst can identify the technique.
- Each scenario must fit this technique better than its sibling techniques or sub-techniques.
- The two scenarios differ in setting and procedure.

Technique: {id} {name}
Tactics: {tactics}
Platforms: {platforms}
Description: {desc}

Output format: {{"scenarios": ["...", "..."]}}"""


def cmd_scn_gen(a: argparse.Namespace, cfg: dict) -> None:
    techs = [t for t in read_jsonl(od(cfg) / "work" / TECHS) if t["split"] == "train"]
    used = used_keys(cfg, "scn_gen")
    techs = sorted((t for t in techs if f"scn:{t['id']}" not in used), key=lambda t: h("v5scn:" + t["id"]))
    if a.n:
        techs = techs[: a.n]
    rows = []
    for t in techs:
        name = f"{t['parent_name']}: {t['name']}" if t["parent"] else t["name"]
        user = SCN_USER.format(id=t["id"], name=name, tactics=", ".join(t["tactics"]),
                               platforms=", ".join(t["platforms"]), desc=t["description"][:2000])
        rows.append(req(f"scngen::{t['id']}", "scn", "flash_fast_nothink", 1500,
                        [{"role": "system", "content": SCN_SYSTEM}, {"role": "user", "content": user}],
                        {"key": f"scn:{t['id']}", "technique": t["id"]}))
    save_batch(cfg, a.name, rows, {"build": "scn", "step": "generate"})


def cmd_scn_ans(a: argparse.Namespace, cfg: dict) -> None:
    techs = {t["id"]: t for t in read_jsonl(od(cfg) / "work" / TECHS)}
    reps = replies(cfg, [a.gen])
    drops = collections.Counter()
    rows = []
    for g in batch_rows(cfg, a.gen):
        t = techs[g["meta"]["technique"]]
        rep = reps.get(g["id"])
        obj = extract_json(rep.get("content")) if rep else None
        scs = obj.get("scenarios") if isinstance(obj, dict) else None
        if not isinstance(scs, list):
            drops["unparsed_generation" if rep else "no_reply"] += 1
            continue
        names = [n for n in (t["name"], t.get("parent_name")) if n and len(n) >= 8]
        for i, s in enumerate(scs[:2]):
            if not isinstance(s, str) or not 40 <= len(s.split()) <= 180:
                drops["length"] += 1
                continue
            if re.search(r"\bT\d{4}\b|ATT&CK", s) or any(n.lower() in s.lower() for n in names):
                drops["names_technique"] += 1
                continue
            base = f"v5scn::{t['id']}::s{i}"
            parent = t["parent"] or t["id"]
            rows.append(req(base + "::ate", "scn_ate", "flash_fast", 6000,
                            [{"role": "system", "content": ATE_SYSTEM}, {"role": "user", "content": ATE_USER.format(s=s)}],
                            {"key": f"scn:{t['id']}", "technique": t["id"], "gold": {"technique": parent},
                             "scenario": s}))
            if t["mitigations"]:
                rows.append(req(base + "::rms", "scn_rms", "flash_fast", 6000,
                                [{"role": "system", "content": RMS_SYSTEM},
                                 {"role": "user", "content": RMS_USER.format(s=s)}],
                                {"key": f"scn:{t['id']}", "technique": t["id"],
                                 "gold": {"mitigations": sorted(t["mitigations"])}, "scenario": s}))
            else:
                drops["rms_no_mitigations"] += 1
    if a.ate_only:  # RMS request records go to a batch that is never sent (scn-rms reads it)
        save_batch(cfg, a.name + "_rms_norun", [r for r in rows if r["build"] == "scn_rms"],
                   {"build": "scn", "step": "rms_records_not_sent", "from": a.gen})
        rows = [r for r in rows if r["build"] != "scn_rms"]
    save_batch(cfg, a.name, rows, {"build": "scn", "step": "answer", "from": a.gen, "drops": dict(drops)})


def ate_ok(content: str, gold: dict) -> tuple[bool, dict | None]:
    v = strict_json(content) or extract_json(content)
    if not isinstance(v, dict) or not isinstance(v.get("technique"), str):
        return False, None
    pred = v["technique"].strip().upper().split(".")[0]
    return pred == gold["technique"], {"technique": pred}


def rms_ok(content: str, gold: dict) -> tuple[bool, dict | None]:
    v = strict_json(content) or extract_json(content)
    if not isinstance(v, dict) or not isinstance(v.get("mitigations"), list):
        return False, None
    pred = sorted({str(x).strip().upper() for x in v["mitigations"]})
    return pred == gold["mitigations"], {"mitigations": pred}


RW_TEMPLATE = """Below are a task (its instructions and its input), a draft reasoning for it, and the answer the draft reached. The draft was written while a suggested answer was in view, and it refers to that suggestion.

Rewrite the reasoning as a self-contained derivation from the task input alone. Start from the evidence in the input and reach the answer step by step, using your knowledge of the catalogs. Do not mention, quote or allude to any suggested, given, provided or expected answer, and do not mention the draft or that you are rewriting. Keep only steps that the input supports. If the input does not support the draft's answer, derive the answer it does support.

Write the derivation as plain text. Then give the final answer alone on the last line, as a JSON object in the reply format of the task.

=== Task instructions ===
{instructions}

=== Task input ===
{input}

=== Draft reasoning ===
{reasoning}

=== Draft answer ===
{answer}"""
DRAFT_RE = re.compile(r"\bdraft\b|\brewrit\w*|\b(expected|target) answer\b|\breference list\b|\bcatalog excerpt\b", re.I)


def cmd_scn_rms(a: argparse.Namespace, cfg: dict) -> None:
    """RMS traces by the repo's rewrite template (configs/scaleup_teacher_baseten.yaml pilot.rewrite),
    thinking off. The draft is built from the catalog: the technique the scenario was written for and
    the ATT&CK 17.1 `mitigates` relationship text of each direct mitigation. The pilot showed 0 of 22
    unhinted exact matches and hinted thinking-on replies that adopt the gold all mention the hint."""
    techs = {t["id"]: t for t in read_jsonl(od(cfg) / "work" / TECHS)}
    rel = mitigation_texts(cfg)
    rows = []
    for r in batch_rows(cfg, a.ans):
        if r["build"] != "scn_rms":
            continue
        t = techs[r["meta"]["technique"]]
        name = f"{t['parent_name']}: {t['name']}" if t["parent"] else t["name"]
        lines = [f"The activity in the scenario matches ATT&CK technique {t['id']} {name}"
                 + (f", a sub-technique of {t['parent']} {t['parent_name']}" if t["parent"] else "") + "."]
        lines.append(f"ATT&CK 17.1 lists these mitigations for {t['id']}:")
        for m in r["meta"]["gold"]["mitigations"]:
            mn, txt = rel.get((t["id"], m), (m, ""))
            lines.append(f"- {m} {mn}: {txt}")
        instr = RMS_SYSTEM + "\n" + 'Output JSON format: {"mitigations": ["Mxxxx"]}'
        user = RW_TEMPLATE.format(instructions=instr, input=r["meta"]["scenario"], reasoning="\n".join(lines),
                                  answer=json.dumps(r["meta"]["gold"]))
        rows.append(req(r["id"] + "::rw", "scn_rms_rw", "flash_fast_nothink", 2500,
                        [{"role": "user", "content": user}], {**r["meta"], "rms_id": r["id"]}))
    save_batch(cfg, a.name, rows, {"build": "scn", "step": "rms_rewrite", "from": a.ans})


def mitigation_texts(cfg: dict) -> dict[tuple[str, str], tuple[str, str]]:
    objs = json.loads(Path(cfg["inputs"]["attack_enterprise"]).read_text(encoding="utf-8"))["objects"]
    by = {o["id"]: o for o in objs}
    out = {}
    for o in objs:
        if o.get("type") == "relationship" and o.get("relationship_type") == "mitigates" and active(o):
            s, t = by.get(o["source_ref"]), by.get(o["target_ref"])
            if s and t and active(s) and active(t) and stix_id(s) and stix_id(t):
                out[(stix_id(t), stix_id(s))] = (s.get("name"), clean(o.get("description", ""), 500))
    return out


def cmd_scn_hint(a: argparse.Namespace, cfg: dict) -> None:
    reps = replies(cfg, [a.ans])
    rows = []
    for r in batch_rows(cfg, a.ans):
        if r["build"] != "scn_rms":
            continue
        rep = reps.get(r["id"])
        if rep and rms_ok(rep.get("content") or "", r["meta"]["gold"])[0] and not reasoning_ok(rep):
            continue
        msgs = [dict(m) for m in r["messages"]]
        msgs[-1]["content"] += "\n\n" + HINT.format(suggestion=json.dumps(r["meta"]["gold"]))
        rows.append(req(r["id"] + "::hint", "scn_rms_hint", "flash_fast", 6000, msgs,
                        {**r["meta"], "unhinted_id": r["id"]}))
    save_batch(cfg, a.name, rows, {"build": "scn", "step": "hint", "from": a.ans})


# ---------------------------------------------------------------- tools

TOOL_DOMAINS = [
    "weather and climate data", "flight and train booking", "hotel reservations", "restaurant orders", "banking "
    "transfers", "stock and crypto quotes", "e-commerce carts and orders", "shipping and parcel tracking",
    "calendar and meeting scheduling", "email and messaging", "smart home devices", "fitness and health tracking",
    "medical appointment booking", "recipe and nutrition lookup", "movie and music streaming", "news search",
    "translation and dictionaries", "unit and currency conversion", "geometry and physics calculators",
    "statistics on lists of numbers", "database records (CRM)", "HR and payroll", "inventory management",
    "project and ticket tracking", "cloud infrastructure provisioning", "CI/CD pipelines", "file storage",
    "maps, routing and places", "real estate listings", "car rental", "event ticketing", "education and course "
    "enrolment", "library catalogue", "sports scores and fixtures", "social media posting", "customer support "
    "tickets", "IoT sensor telemetry", "energy usage and billing", "insurance claims", "legal document search",
    "chemistry and molecule data", "astronomy data", "agriculture and crop planning", "logistics fleet routing",
    "game leaderboards", "survey and form creation", "image processing jobs", "network diagnostics",
    "password-free account settings", "charity donations",
]
TOOL_GEN_SYSTEM = ("You design test items for function-calling assistants. Reply with one JSON object and nothing "
                   "else.")
TOOL_GEN_USER = """Write 3 different single-turn function-calling items about: {domain}.
Each item has:
- "functions": a list of {nf} function declarations. Each declaration has "name" (snake_case, invented for this item), "description", and "parameters", a JSON Schema object with "type": "object", "properties" and "required". Use the types string, integer, number, boolean, array (with "items") and object (with its own "properties" and "required"). {nested}
- "request": what a user asks, in natural language. It states every argument value the call needs explicitly (numbers, names, dates, flags, list members, nested fields), so the call follows from the text alone.
- "calls": the correct calls for the request, a list of {{"name": ..., "arguments": {{...}}}}. {ncalls} Arguments match the schema exactly: all required parameters, no parameters that are not declared, the right types. Include an optional parameter only when the request asks for it.
Output format: {{"items": [{{"functions": [...], "request": "...", "calls": [...]}}]}}"""


def cmd_tool_gen(a: argparse.Namespace, cfg: dict) -> None:
    used = used_keys(cfg, "tool_gen")
    rows = []
    i = 0
    while len(rows) < a.n:
        key = f"tool:{i}"
        i += 1
        if key in used:
            continue
        rng = random.Random(h("v5tool:" + key))
        dom = rng.choice(TOOL_DOMAINS)
        nf = rng.choice(["1", "2", "3", "1 to 4", "2 to 4"])
        nested = rng.choice([
            "At least one parameter is an object with nested properties, and one is an array of objects.",
            "At least one parameter is an object whose properties include another object or an array.",
            "At least one parameter is an array of objects with their own required fields.",
            "Use at least one nested object parameter.",
        ])
        ncalls = "Most items need exactly one call; one of the three needs two calls (to the same or different functions)." \
            if rng.random() < 0.3 else "Each item needs exactly one call."
        user = TOOL_GEN_USER.format(domain=dom, nf=nf, nested=nested, ncalls=ncalls)
        rows.append(req(f"toolgen::{key}", "tool", "flash_fast_nothink", 4000,
                        [{"role": "system", "content": TOOL_GEN_SYSTEM}, {"role": "user", "content": user}],
                        {"key": key, "domain": dom}))
    save_batch(cfg, a.name, rows, {"build": "tool", "step": "generate"})


TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list, "object": dict,
         "dict": dict}


def check_value(v: Any, sch: dict, depth: int = 0) -> str | None:
    t = sch.get("type")
    if t not in TYPES:
        return f"type {t}"
    if t in ("integer", "number") and isinstance(v, bool):
        return "bool as number"
    if not isinstance(v, TYPES[t]):
        return f"value not {t}"
    if "enum" in sch and v not in sch["enum"]:
        return "enum"
    if t == "array":
        it = sch.get("items")
        if not isinstance(it, dict):
            return "array without items"
        for x in v:
            e = check_value(x, it, depth + 1)
            if e:
                return e
    if t in ("object", "dict"):
        return check_object(v, sch, depth + 1)
    return None


def check_object(v: dict, sch: dict, depth: int = 0) -> str | None:
    props = sch.get("properties")
    if not isinstance(props, dict):
        return "object without properties"
    req_ = sch.get("required") or []
    if not isinstance(req_, list) or any(r not in props for r in req_):
        return "required not in properties"
    for r in req_:
        if r not in v:
            return f"missing {r}"
    for k, x in v.items():
        if k not in props:
            return f"undeclared {k}"
        e = check_value(x, props[k], depth)
        if e:
            return e
    return None


def leaves(v: Any) -> list[Any]:
    if isinstance(v, dict):
        return [x for y in v.values() for x in leaves(y)]
    if isinstance(v, list):
        return [x for y in v for x in leaves(y)]
    return [v]


def depth_of(v: Any) -> int:
    if isinstance(v, dict):
        return 1 + max([depth_of(x) for x in v.values()] or [0])
    if isinstance(v, list):
        return max([depth_of(x) for x in v] or [0])
    return 0


def validate_tool_item(it: Any, bfcl_names: set[str]) -> tuple[str | None, dict]:
    if not isinstance(it, dict):
        return "not_object", {}
    fns, rq, calls = it.get("functions"), it.get("request"), it.get("calls")
    if not isinstance(fns, list) or not fns or len(fns) > 4 or not isinstance(rq, str) or not isinstance(calls, list):
        return "fields", {}
    if not 1 <= len(calls) <= 3:
        return "n_calls", {}
    decl = {}
    for f in fns:
        if not isinstance(f, dict) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.]*", str(f.get("name", ""))):
            return "bad_function", {}
        p = f.get("parameters")
        if not isinstance(p, dict) or p.get("type") not in ("object", "dict") or not isinstance(f.get("description"), str):
            return "bad_parameters", {}
        if f["name"] in decl:
            return "duplicate_function", {}
        if f["name"].lower() in bfcl_names:
            return "bfcl_function_name", {}
        decl[f["name"]] = f
    for c in calls:
        if not isinstance(c, dict) or c.get("name") not in decl or not isinstance(c.get("arguments"), dict):
            return "call_unknown_function", {}
        e = check_object(c["arguments"], decl[c["name"]]["parameters"])
        if e:
            return "schema:" + e.split(" ")[0], {}
        for x in leaves(c["arguments"]):
            if isinstance(x, bool) or x is None:
                continue
            s = str(x)
            if isinstance(x, float) and x.is_integer():
                s = str(int(x))
            if s.lower() not in rq.lower() and s.replace(",", "") not in rq.replace(",", ""):
                if not (isinstance(x, str) and len(s) <= 3):
                    return "value_not_in_request", {}
    nested = any(depth_of(c["arguments"]) >= 2 for c in calls)
    return None, {"functions": fns, "request": rq.strip(), "calls": calls, "nested": nested}


def canon_calls(calls: Any) -> Any:
    def c(v: Any) -> Any:
        if isinstance(v, dict):
            return {k: c(v[k]) for k in sorted(v)}
        if isinstance(v, list):
            return [c(x) for x in v]
        if isinstance(v, float) and v.is_integer():
            return int(v)
        return v
    if not isinstance(calls, list):
        return None
    try:
        return sorted((json.dumps({"name": x["name"], "arguments": c(x["arguments"])}, sort_keys=True) for x in calls))
    except (KeyError, TypeError):
        return None


def bfcl_function_names() -> set[str]:
    names = set()
    for r in read_jsonl(MAIN / "data/processed/benchmarks/bfcl.jsonl"):
        user = r["prompt"][-1]["content"]
        names |= {m.lower() for m in re.findall(r'"name":\s*"([^"]+)"', user)}
    return names


def cmd_tool_ans(a: argparse.Namespace, cfg: dict) -> None:
    reps = replies(cfg, [a.gen])
    bnames = bfcl_function_names()
    drops = collections.Counter()
    rows = []
    for g in batch_rows(cfg, a.gen):
        rep = reps.get(g["id"])
        obj = extract_json(rep.get("content")) if rep else None
        items = obj.get("items") if isinstance(obj, dict) else None
        if not isinstance(items, list):
            drops["unparsed_generation" if rep else "no_reply"] += 1
            continue
        for i, it in enumerate(items[:3]):
            why, v = validate_tool_item(it, bnames)
            if why:
                drops[why] += 1
                continue
            rng = random.Random(h(f"v5tooltype:{g['meta']['key']}:{i}"))
            fns = json.loads(json.dumps(v["functions"]))
            if rng.random() < 0.5:  # half the rows use the "dict" spelling of the harness
                for f in fns:
                    f["parameters"]["type"] = "dict"
            user = ("Available functions:\n" + json.dumps(fns, ensure_ascii=False) + "\n\nUser request:\n"
                    + v["request"] + TOOL_TAIL)
            rows.append(req(f"v5tool::{g['meta']['key']}::i{i}", "tool", "flash_fast", 6000,
                            [{"role": "system", "content": TOOL_SYSTEM}, {"role": "user", "content": user}],
                            {"key": g["meta"]["key"], "gold": v["calls"], "nested": v["nested"],
                             "domain": g["meta"]["domain"]}))
    save_batch(cfg, a.name, rows, {"build": "tool", "step": "answer", "from": a.gen, "validation_drops": dict(drops),
                                   "nested_items": sum(r["meta"]["nested"] for r in rows)})


# ---------------------------------------------------------------- math


def norm_prompt(s: str) -> str:
    return _WS.sub(" ", (s or "").lower()).strip()


def cmd_math(a: argparse.Namespace, cfg: dict) -> None:
    inp = cfg["inputs"]
    data = json.loads(Path(inp["math_rl"]).read_text(encoding="utf-8"))
    rl = {norm_prompt(r["prompt"]) for r in read_jsonl(Path(inp["rl_general_pool"]))}
    for p in glob.glob(str(MAIN / "outputs/scaleup/rl_v3/pool/*.jsonl")):
        for r in read_jsonl(Path(p)):
            for m in r.get("prompt") or r.get("messages") or []:
                if isinstance(m, dict) and m.get("role") == "user":
                    rl.add(norm_prompt(m.get("content", "")))
    used = used_keys(cfg, "math")
    cands = []
    seen = set()
    drops = collections.Counter()
    for i, r in enumerate(data):
        prob, ans = str(r.get("problem", "")).strip(), str(r.get("answer", "")).strip()
        np_ = norm_prompt(prob)
        if np_ in seen:
            drops["duplicate"] += 1
            continue
        seen.add(np_)
        if np_ in rl:
            drops["in_rl_pool"] += 1
            continue
        if not ans or len(ans) > 24 or not 80 <= len(prob) <= 900:
            drops["length"] += 1
            continue
        if re.search(r"\[asy\]|\bfigure\b|diagram|shown below|http", prob, re.I):
            drops["figure"] += 1
            continue
        key = f"math:{h(np_)[:16]}"
        if key in used:
            continue
        cands.append((h("v5math:" + key), key, prob, ans, r.get("source")))
    cands.sort()
    if a.skip:
        cands = cands[a.skip:]
    cands = cands[: a.n]
    rows = []
    for _, key, prob, ans, src in cands:
        if a.variant == "boxed":
            msgs = [{"role": "user", "content": MATH_BOXED_HEAD + prob}]
        else:
            msgs = [{"role": "system", "content": MATH_JSON_SYSTEM}, {"role": "user", "content": prob + MATH_JSON_TAIL}]
        rows.append(req(f"v5math_{a.variant}::{key}", f"math_{a.variant}", "flash_fast", a.max_tokens, msgs,
                        {"key": key, "gold": ans, "source": src, "variant": a.variant}))
    save_batch(cfg, a.name, rows, {"build": "math", "step": a.variant, "pool_drops": dict(drops),
                                   "candidates": len(cands), "by_source": dict(collections.Counter(
                                       r["meta"]["source"] for r in rows))})


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1 : k]
    return None


def math_match(pred: str, gold: str) -> bool:
    from cybercti.scoring.benchmarks import score_math_exact

    class _It:
        def __init__(self, g: str) -> None:
            self.g = g

        def parsed_answer(self) -> dict:
            return {"answer": self.g}

    try:
        return bool(score_math_exact(_It(gold), {"answer": pred})[2])
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------- assemble


def cmd_assemble(a: argparse.Namespace, cfg: dict) -> None:
    """Rows from every answer batch with the given prefix list; written under rows_<tag>/."""
    reps = replies(cfg)
    outdir = od(cfg) / f"rows_{a.tag}"
    stats = collections.defaultdict(collections.Counter)
    out = collections.defaultdict(list)
    side = []
    names = [n for n in a.batches.split(",") if n]
    cves, capecs = load_heldout(cfg)
    seen_ids: set[str] = set()
    seen_tool: set[Any] = set()
    hint_of = {}
    for name in names:
        for r in batch_rows(cfg, name):
            if r["build"] == "scn_rms_hint":
                hint_of[r["meta"]["unhinted_id"]] = r
    for name in names:
        for r in batch_rows(cfg, name):
            b, m = r["build"], r["meta"]
            if b == "scn_rms_hint":
                continue
            rep = reps.get(r["id"])
            st = stats[b]
            st["requests"] += 1
            if rep is None:
                st["no_reply"] += 1
                continue
            sys_ = next((x["content"] for x in r["messages"] if x["role"] == "system"), None)
            user = r["messages"][-1]["content"]
            why = reasoning_ok(rep)
            content = rep.get("content") or ""
            row = None
            if b == "mcq":
                v = strict_json(content) or extract_json(content)
                pred = str(v.get("choice", "")).strip().upper()[:1] if isinstance(v, dict) else ""
                if why:
                    st[why] += 1
                elif len(rep["reasoning"].strip()) < 100:  # one-line guesses (2% of Mistral MCQ replies)
                    st["short_reasoning"] += 1
                elif pred != m["gold"]:
                    st["wrong_letter"] += 1
                else:
                    row = sft_row(r["id"], "v5_misp_mcq" if m.get("source") == "misp" else "v5_knowledge_mcq", sys_, user, json.dumps({"choice": pred}),
                                  rep["reasoning"], rep)
            elif b == "scn_ate":
                ok, pred = ate_ok(content, m["gold"])
                if why:
                    st[why] += 1
                elif not ok:
                    st["wrong"] += 1
                else:
                    row = sft_row(r["id"], "v5_scenario_ate", sys_, user, json.dumps(pred), rep["reasoning"], rep)
            elif b == "scn_rms":
                ok, pred = rms_ok(content, m["gold"])
                if not why and ok:
                    row = sft_row(r["id"], "v5_scenario_rms", sys_, user, json.dumps(pred), rep["reasoning"], rep)
                    st["kept_unhinted"] += 1
                else:
                    st["unhinted_" + (why or "wrong")] += 1
                    hr = hint_of.get(r["id"])
                    hrep = reps.get(hr["id"]) if hr else None
                    if hrep is None:
                        st["no_hint_reply"] += 1
                    else:
                        hwhy = reasoning_ok(hrep)
                        hok, hpred = rms_ok(hrep.get("content") or "", m["gold"])
                        if hwhy:
                            st["hint_" + hwhy] += 1
                        elif not hok:
                            st["hint_wrong"] += 1
                        elif MENTION.search(hrep["reasoning"]):
                            st["hint_mentioned"] += 1
                        else:
                            # The row's prompt is the unhinted prompt; the reasoning never refers to the hint.
                            row = sft_row(r["id"], "v5_scenario_rms", sys_, user, json.dumps(hpred),
                                          hrep["reasoning"], hrep)
                            row["source"] += "_hinted"
                            st["kept_hinted"] += 1
                            rep = hrep
            elif b == "tool":
                v = strict_json(content) or extract_json(content)
                calls = v.get("tool_calls") if isinstance(v, dict) else None
                if why:
                    st[why] += 1
                elif canon_calls(calls) is None or canon_calls(calls) != canon_calls(m["gold"]):
                    st["wrong_calls"] += 1
                else:
                    if strict_json(content) is None:
                        st["note_teacher_reply_not_strict"] += 1
                    clean_calls = [{"name": c["name"], "arguments": c["arguments"]} for c in calls]
                    row = sft_row(r["id"], "general_tool_call", sys_, user, json.dumps({"tool_calls": clean_calls},
                                  ensure_ascii=False), rep["reasoning"], rep)
            elif b == "scn_rms_rw":
                text = (rep.get("content") or "").strip()
                lines_ = text.splitlines()
                last = lines_[-1].strip() if lines_ else ""
                v = strict_json(last.strip("`"))
                body = "\n".join(lines_[:-1]).strip()
                if rep.get("finish_reason") != "stop":
                    st["finish_" + str(rep.get("finish_reason"))] += 1
                elif not isinstance(v, dict) or not rms_ok(json.dumps(v), m["gold"])[0]:
                    st["rewrite_wrong_or_unparsed"] += 1
                elif len(body) < 200:
                    st["rewrite_short"] += 1
                elif MENTION.search(body) or DRAFT_RE.search(body):
                    st["rewrite_mentions"] += 1
                elif any(x in body for x in TEMPLATE_MARKERS):
                    st["template_marker"] += 1
                else:
                    r = {**r, "id": m["rms_id"]}
                    row = sft_row(m["rms_id"], "v5_scenario_rms", RMS_SYSTEM, RMS_USER.format(s=m["scenario"]),
                                  json.dumps({"mitigations": m["gold"]["mitigations"]}), body, rep)
                    row["source"] += "_rewrite"
            elif b in ("math_boxed", "math_json"):
                if why:
                    st[why] += 1
                elif b == "math_boxed":
                    bx = last_boxed(content)
                    if bx is None:
                        st["no_boxed"] += 1
                    elif not math_match(bx, m["gold"]):
                        st["wrong"] += 1
                    else:
                        row = sft_row(r["id"], "general_math", sys_, user, content.strip(), rep["reasoning"], rep)
                else:
                    v = strict_json(content)
                    if not isinstance(v, dict) or set(v) != {"answer"}:
                        st["not_strict_json"] += 1
                    elif not math_match(str(v["answer"]), m["gold"]):
                        st["wrong"] += 1
                    else:
                        row = sft_row(r["id"], "general_math_json", sys_, user,
                                      json.dumps({"answer": str(v["answer"])}, ensure_ascii=False), rep["reasoning"], rep)
            if row is None:
                continue
            size = sum(len(x["content"] or "") + len(x["reasoning"] or "") for x in row["messages"])
            if size > MAX_ROW_CHARS:
                st["too_long"] += 1
                continue
            blob = "\n".join((x["content"] or "") + "\n" + (x["reasoning"] or "") for x in row["messages"])
            hh = heldout_hit(blob, cves, capecs)
            if hh:  # held-out CVE rule (prompt, reply and reasoning) and t16/t17 test-split CAPEC IDs
                st["dropped_" + hh] += 1
                continue
            if row["id"] in seen_ids:
                st["duplicate_id"] += 1
                continue
            if b == "tool":  # near-duplicates within the build: same request text or same function-name set
                req_key = norm(user.split("User request:\n", 1)[-1])
                fn_key = tuple(sorted(re.findall(r'"name": "([^"]+)", "description"', user)))
                if req_key in seen_tool or fn_key in seen_tool:
                    st["near_duplicate"] += 1
                    continue
                seen_tool.update({req_key, fn_key})
            seen_ids.add(row["id"])
            st["kept"] += 1
            fname = {"mcq": "mcq", "scn_ate": "scenario_ate_rms", "scn_rms": "scenario_ate_rms", "tool": "tool",
                     "math_boxed": "math_boxed", "math_json": "math_json", "scn_rms_rw": "scenario_ate_rms"}[b]
            if fname == "mcq" and m.get("source") == "misp":
                fname = "misp_mcq"
            out[fname].append(row)
            side.append({"id": r["id"], "build": b, "file": fname, "key": m.get("key"), "gold": m.get("gold"),
                         "evidence": m.get("evidence"), "key_text": m.get("key_text"), "source": m.get("source"),
                         "domain": m.get("domain"), "technique": m.get("technique"),
                         "provider": rep["provider"], "call_cost_usd": rep.get("cost_usd"),
                         "usage": rep.get("usage")})
    outdir.mkdir(parents=True, exist_ok=False)
    for f, rows in out.items():
        write_jsonl(outdir / f"{f}.jsonl", rows)
    write_jsonl(outdir / "rows_meta.jsonl", side)
    rep = {"batches": names, "stats": {k: dict(v) for k, v in stats.items()},
           "rows": {f: len(v) for f, v in out.items()}}
    (outdir / "assemble_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


FILE_LICENSE = {
    "mcq": "MITRE ATT&CK, CWE and CAPEC Terms of Use (notice kept); CISA advisories US government work; "
           "teacher outputs DeepSeek-V4.1-Flash (MIT)",
    "scenario_ate_rms": "MITRE ATT&CK Terms of Use (notice kept); teacher outputs DeepSeek-V4.1-Flash (MIT)",
    "tool": "teacher outputs DeepSeek-V4.1-Flash (MIT)",
    "misp_mcq": "MISP galaxy CC0-1.0 or BSD-2-Clause (clusters threat-actor, tool, rat, botnet; commit 0f1c08032f6a07fdbf7f22b6ebb7b90f30434cb0); teacher outputs DeepSeek-V4.1-Flash (MIT)",
    "math_boxed": "CC-BY-4.0 (nvidia/Nemotron-Cascade-RL-Math prompts and gold); teacher outputs DeepSeek-V4.1-Flash (MIT)",
    "math_json": "CC-BY-4.0 (nvidia/Nemotron-Cascade-RL-Math prompts and gold); teacher outputs DeepSeek-V4.1-Flash (MIT)",
}


def row_item(row: dict, fname: str) -> dict:
    prompt = [{"role": m["role"], "content": m["content"]} for m in row["messages"] if m["role"] in ("system", "user")]
    ans = row["messages"][-1]["content"]
    try:
        ok = isinstance(json.loads(ans), dict)
    except json.JSONDecodeError:
        ok = False
    if not ok:
        ans = json.dumps({"text": ans}, ensure_ascii=False)
    user = prompt[-1]["content"]
    stem = user.split("\n\nA) ", 1)[0]
    extra = {"question_type": "teacher_from_description" if len(stem.split()) >= 25 else "teacher_mcq"}
    return {"id": row["id"], "task": row["task"], "split": "train", "prompt": prompt, "answer": ans,
            "meta": {"source": row["source"], "source_id": row["id"], "date": None, "license": FILE_LICENSE.get(fname, "see report"),
                     "generator_version": "v5_teacher_1", "train_ok": True, "extra": extra}}


def body_text(user: str) -> str:
    """A user text without our fixed prompt templates (the ATE template alone is a 13-gram shared with
    every Athena ATE item), so the text index only sees the item's own content."""
    t = user
    for tail in (MCQ_TAIL, TOOL_TAIL, MATH_JSON_TAIL):
        t = t.replace(tail, "")
    t = t.replace(MATH_BOXED_HEAD, "")
    if "Attack scenario:\n" in t:
        t = t.split("Attack scenario:\n", 1)[1]
    t = t.replace("Available functions:\n", "").replace("User request:\n", "")
    return t.strip()


def cmd_decontam(a: argparse.Namespace, cfg: dict) -> None:
    """Dedup module (exact, 13-gram, MinHash) against every benchmark and frozen CTI test file; the
    t21 MCQ checks (stem exact, stem 13-gram, TF-IDF 0.5 / 0.4) for MCQ files; the t20 text index
    (exact, 13-gram, 8 to 12 word sentences) on every user text. Clean rows go to final_<tag>/."""
    from cybercti.data.dedup import extract_user_text, read_removed_rows, run_dedup
    from cybercti.schema import Item, load_items
    from cybercti.tasks import get_default_registry
    import scaleup_build_t20_t21 as tt

    src = od(cfg) / f"rows_{a.tag}"
    work = od(cfg) / f"decontam_{a.tag}"
    final = od(cfg) / f"final_{a.tag}"
    work.mkdir(parents=True, exist_ok=False)
    bench = sorted(glob.glob(cfg["inputs"]["benchmarks_glob"]))
    tests = sorted(glob.glob(cfg["inputs"]["test_glob"]))
    against = bench + tests
    registry = get_default_registry()
    bench_mcq = []
    for p in bench:
        st = Path(p).stem
        if st in registry and registry.get(st).scorer == "mcq":
            for it in load_items(Path(p)):
                stem, gold = tt.mcq_stem_gold(it)
                bench_mcq.append((f"{Path(p).name}:{it.id}", stem, gold, extract_user_text(it)))
    tindex = tt.TextIndex()
    for s, text in tt.iter_item_texts([Path(p) for p in against]):
        tindex.add(text, s, exact=False)
    tindex.freeze()
    report = {"against_files": [Path(p).name for p in against], "mcq_benchmark_items": len(bench_mcq), "files": {}}
    removed_all = []
    files = [f for f in sorted(src.glob("*.jsonl")) if f.name != "rows_meta.jsonl"]
    for f in files:  # one dedup-module run over every file (the against index is built once)
        write_jsonl(work / f"{f.stem}.items.jsonl", [row_item(r, f.stem) for r in read_jsonl(f)])
    ddir = work / "dedup_all"
    run_dedup(train_patterns=[str(work / f"{f.stem}.items.jsonl") for f in files], against_patterns=against,
              out_dir=ddir, workers=a.workers)
    dd_removed = {r["id"]: r for r in read_removed_rows(ddir)}
    for f in sorted(src.glob("*.jsonl")):
        if f.name == "rows_meta.jsonl":
            continue
        rows = read_jsonl(f)
        items = read_jsonl(work / f"{f.stem}.items.jsonl")
        ids = {x["id"] for x in items}
        ipath = work / f"{f.stem}.items.jsonl"
        rem = {r["id"]: {"id": r["id"], "file": f.stem, "check": "dedup_module", "reason": r.get("reason"),
                         "matched": r.get("matched_id") or r.get("against_id")} for r in dd_removed.values()
               if r["id"] in ids}
        if f.stem in ("mcq", "misp_mcq"):
            its = [Item.model_validate(x) for x in items]
            rows_rm, stats, review = tt.t21_checks({ipath: its}, bench_mcq, 0.5, 0.4)
            for r in rows_rm:
                rem.setdefault(r["id"], {"id": r["id"], "file": f.stem, "check": "t21_mcq", "reason": r["reason"],
                                         "matched": r["matched_id"], "score": r["score"]})
            report[f"mcq_check_stats_{f.stem}"] = stats
            write_jsonl(work / f"{f.stem}_similarity_review_local_only.jsonl", review)
        for x in items:
            if x["id"] in rem:
                continue
            hit = tindex.hit(body_text(x["prompt"][-1]["content"]))
            if hit:
                rem[x["id"]] = {"id": x["id"], "file": f.stem, "check": "t20_text_index", "reason": hit[0],
                                "matched": hit[1]}
        keep = [r for r in rows if r["id"] not in rem]
        write_jsonl(final / f.name, keep)
        removed_all += list(rem.values())
        report["files"][f.stem] = {"rows_in": len(rows), "removed": len(rem), "rows_out": len(keep),
                                   "by_check": dict(collections.Counter(v["check"] + ":" + str(v["reason"])
                                                                        for v in rem.values()))}
        print(json.dumps({f.stem: report["files"][f.stem]}), flush=True)
    write_jsonl(work / "removed.jsonl", removed_all)
    (work / "decontam_report.json").write_text(json.dumps(report, indent=1))


def cmd_costs(a: argparse.Namespace, cfg: dict) -> None:
    """Cost per batch and per build from the call logs."""
    agg = collections.defaultdict(lambda: collections.Counter())
    for p in sorted((od(cfg) / "calls").glob("*.jsonl")):
        if not p.name.startswith(("baseten.", "mistral.")):
            continue
        for r in read_jsonl(p):
            k = (r["provider"], r["batch"])
            agg[k]["calls"] += 1
            agg[k]["errors"] += bool(r.get("api_error"))
            agg[k]["cost_usd_x1e4"] += int(round(float(r.get("cost_usd") or 0) * 1e4))
            u = r.get("usage") or {}
            agg[k]["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            agg[k]["completion_tokens"] += int(u.get("completion_tokens") or 0)
            agg[k]["rejected_tokens"] += int(u.get("rejected_prediction_tokens") or 0)
    for (prov, b), c in sorted(agg.items()):
        n = max(1, c["calls"] - c["errors"])
        print(json.dumps({"provider": prov, "batch": b, "calls": c["calls"], "errors": c["errors"],
                          "cost_usd": c["cost_usd_x1e4"] / 1e4, "cost_per_call": round(c["cost_usd_x1e4"] / 1e4 / n, 5),
                          "mean_prompt": c["prompt_tokens"] // n, "mean_completion": c["completion_tokens"] // n,
                          "mean_rejected": c["rejected_tokens"] // n}))
    for p in cfg["providers"]:
        tot, own = api.provider_spent(cfg, p)
        print(json.dumps({"provider": p, "ledger_total": round(tot, 4), "this_config": round(own, 4)}))


def batch_costs(cfg: dict) -> dict:
    agg: dict = collections.defaultdict(lambda: {"calls": 0, "errors": 0, "cost_usd": 0.0, "prompt_tokens": 0,
                                                 "completion_tokens": 0, "rejected_tokens": 0})
    for p in sorted((od(cfg) / "calls").glob("*.jsonl")):
        if not p.name.startswith(("baseten.", "mistral.")):
            continue
        for r in read_jsonl(p):
            d = agg[f"{r['provider']}:{r['batch']}"]
            d["calls"] += 1
            d["errors"] += bool(r.get("api_error"))
            d["cost_usd"] += float(r.get("cost_usd") or 0)
            u = r.get("usage") or {}
            d["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
            d["completion_tokens"] += int(u.get("completion_tokens") or 0)
            d["rejected_tokens"] += int(u.get("rejected_prediction_tokens") or 0)
    for d in agg.values():
        d["cost_usd"] = round(d["cost_usd"], 4)
        # List price: the same tokens without the rejected speculative tokens the Baseten ledger books.
    return dict(sorted(agg.items()))


def cmd_report(a: argparse.Namespace, cfg: dict) -> None:
    """report.json, cost_ledger.json and SHA256SUMS at out_dir for the final_<tag> files."""
    root = od(cfg)
    final = root / f"final_{a.tag}"
    asm = json.loads((root / f"rows_{a.tag}" / "assemble_report.json").read_text())
    dec = json.loads((root / f"decontam_{a.tag}" / "decontam_report.json").read_text())
    files = sorted(final.glob("*.jsonl"))
    counts = {}
    for f in files:
        rows = read_jsonl(f)
        counts[f.stem] = {"rows": len(rows), "by_task": dict(collections.Counter(r["task"] for r in rows)),
                          "by_source": dict(collections.Counter(r["source"] for r in rows)),
                          "by_api": dict(collections.Counter(r["source_api"] for r in rows)),
                          "sha256": api.sha256_file(f), "license": FILE_LICENSE.get(f.stem)}
    costs = batch_costs(cfg)
    bt_tot, bt_own = api.provider_spent(cfg, "baseten")
    mi_tot, mi_own = api.provider_spent(cfg, "mistral")
    bt_list = 0.0
    for k, d in costs.items():
        if k.startswith("baseten:"):
            bt_list += (d["prompt_tokens"] * 0.6 + d["completion_tokens"] * 2.4) / 1e6
    ledger = {"baseten": {"ledger_total_usd": round(bt_tot, 4), "ledger_before_this_build_usd": round(bt_tot - bt_own, 4),
                          "this_build_ledger_usd": round(bt_own, 4), "cap_usd": cfg["providers"]["baseten"]["cap_usd"],
                          "this_build_list_price_usd": round(bt_list, 4),
                          "this_build_estimated_real_credit_usd": round(bt_own / 1.333, 2),
                          "note": "ledger books rejected speculative tokens as output; the user measured ledger/real "
                                  "credit at about 1.33 (43.68 ledger for 32.77 real on Dec 10)"},
              "mistral": {"ledger_total_usd": round(mi_tot, 4), "this_build_usd": round(mi_own, 4),
                          "cap_usd": cfg["providers"]["mistral"]["cap_usd"],
                          "note": "price table 0.3 / 1.2 USD per million tokens, no rejected tokens"},
              "per_batch": costs}
    commit, dirty = api.git_info()
    rep = {"title": "Weak-skill v5 teacher rows (Dec 11)", "tag": a.tag, "git_commit": commit, "git_dirty": dirty,
           "config": cfg["_path"], "config_sha256": api.sha256_file(Path(cfg["_path"])),
           "teacher": "deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT): Baseten -Fast variant, Mistral API for math",
           "row_schema": "SFT Stage 2 v4 rows: messages [system?, user, assistant with content and reasoning], "
                         "id, task, source, sample_idx, source_api",
           "files": counts, "assemble": asm, "decontam": dec, "cost": {k: v for k, v in ledger.items() if k != "per_batch"},
           "sources": {
               "attack": "ATT&CK Enterprise 17.1 (local), Mobile 17.1 and ICS 17.1 (fetched Dec 11, "
                         "outputs/scaleup/v5_rows/fetched_20261211/fetch_manifest.json); MITRE ATT&CK Terms of Use, "
                         "notice kept. No group or campaign descriptions and no uses relationships.",
               "cwe_capec": "CWE and CAPEC (local, MITRE Terms of Use); t21 train split only, t16/t17 test-split "
                            "CAPEC IDs dropped anywhere in a row",
               "cisa": "450 CISA ICS CSAF advisories before 2025-07-01, none named in a benchmark or test file "
                       "(US government work)",
               "misp": "MISP galaxy (https://github.com/MISP/misp-galaxy, commit 0f1c08032f6a07fdbf7f22b6ebb7b90f30434cb0, "
                       "2025-06-30), clusters threat-actor, tool, rat, botnet (cluster source MISP Project), repo "
                       "license CC0-1.0 or BSD-2-Clause; copyright CIRCL and the MISP Project contributors; no "
                       "CC-BY-SA cluster used, so no separate CC-BY-SA file",
               "math": "nvidia/Nemotron-Cascade-RL-Math (CC-BY-4.0), problems not in the RLVR v2 general pool or "
                       "the RL v3 pool",
           }}
    new_file(root / "report.json").write_text(json.dumps(rep, indent=1))
    new_file(root / "cost_ledger.json").write_text(json.dumps(ledger, indent=1))
    lines = [f"{api.sha256_file(f)}  final_{a.tag}/{f.name}" for f in files]
    lines += [f"{api.sha256_file(root / n)}  {n}" for n in ("report.json", "cost_ledger.json")]
    new_file(root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    print(json.dumps({"files": {k: v["rows"] for k, v in counts.items()}, "cost": rep["cost"]}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["pages", "mcq-gen", "mcq-ans", "scn-gen", "scn-ans", "scn-hint", "tool-gen",
                                        "tool-ans", "math", "assemble", "costs", "heldout", "scn-rms", "decontam",
                                        "misp-pages", "report"])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--name", default="")
    ap.add_argument("--gen", default="")
    ap.add_argument("--ans", default="")
    ap.add_argument("--pages", type=int, default=0)
    ap.add_argument("--source", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--variant", default="boxed", choices=["boxed", "json"])
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--tag", default="")
    ap.add_argument("--batches", default="")
    ap.add_argument("--ate-only", action="store_true")
    ap.add_argument("--slice", default="")
    ap.add_argument("--topup", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    cfg = api.load_cfg(a.config)
    {"pages": cmd_pages, "mcq-gen": cmd_mcq_gen, "mcq-ans": cmd_mcq_ans, "scn-gen": cmd_scn_gen,
     "scn-ans": cmd_scn_ans, "scn-hint": cmd_scn_hint, "tool-gen": cmd_tool_gen, "tool-ans": cmd_tool_ans,
     "math": cmd_math, "assemble": cmd_assemble, "costs": cmd_costs, "heldout": cmd_heldout, "scn-rms": cmd_scn_rms,
     "decontam": cmd_decontam, "misp-pages": cmd_misp_pages, "report": cmd_report}[a.command](a, cfg)


if __name__ == "__main__":
    main()
