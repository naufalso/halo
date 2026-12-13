"""Stage 4 hint rewrites (work item B): STaR rationalization for never-solved SFT-pool items.

Gemma gets the gold answer as a hint, the replies are scored and filtered, and kept traces
become SFT rows under the original prompt (no hint). Decision 3 in
docs/stages/04_data_augmentation.md. Subcommands, run in order by
scripts/slurm/stage4_hint_gemma.sbatch (generation and recovery calls go through
``python -m cybercti.eval``):

  prepare   never-solved items -> hinted_items.jsonl (eval input and audit side file), plus
            decoy-hint items (id suffix ::decoy, a plausible wrong answer as the hint) that run
            through every later step as a control and end in decoy_traces.jsonl, never in training
  selftest  masking and leak patterns on unhinted r1 traces (CPU, no model)
  filter    hinted replies -> rescored against the original item, decision 1 pass rules,
            leak filter, masked-answer recovery items for the kept traces
  finalize  recovery replies -> recovery results; 13-gram decontamination; hint_traces.jsonl,
            judge_queue.jsonl, report.md

The pass rules come from the coordinator's module (``stage4_module`` in the config), loaded
by path so work items A and B apply the same rule.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import re
import statistics
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from cybercti.catalogs import CatalogBundle
from cybercti.provenance import sha256_file
from cybercti.schema import Item
from cybercti.scoring import score

MASK = "[MASKED]"
TECH_TASKS = {"t01", "t02", "t03", "t07", "t08", "t09", "t12"}
CVSS_TASKS = {"t05", "t06"}
SFT_KEYS = ("messages", "id", "task", "source", "sample_idx")


# ---------------------------------------------------------------- shared helpers


def h(*parts: Any) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()


def load_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_s4(cfg: dict):
    spec = importlib.util.spec_from_file_location("stage4_shared", cfg["stage4_module"])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    sft_cfg = yaml.safe_load(Path(cfg["sft_config"]).read_text(encoding="utf-8"))
    return mod, sft_cfg


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def git_commit() -> tuple[str, bool]:
    try:
        c = subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"],
                                    stderr=subprocess.DEVNULL).decode().strip()
        d = subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain", "--",
                                     "src", "scripts", "configs"], stderr=subprocess.DEVNULL).decode().strip()
        return c, bool(d)
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def provenance(cfg_path: Path, cfg: dict, seed: int) -> dict:
    commit, dirty = git_commit()
    return {"git_commit": commit, "git_dirty": dirty, "seed": seed,
            "config": str(cfg_path), "config_sha256": sha256_file(cfg_path),
            "stage4_module": cfg["stage4_module"], "stage4_module_sha256": sha256_file(Path(cfg["stage4_module"])),
            "sft_config": cfg["sft_config"], "sft_config_sha256": sha256_file(Path(cfg["sft_config"])),
            "model": cfg["model"], "model_revision": cfg["model_revision"]}


def update_meta(out: Path, key: str, value: dict) -> None:
    p = out / "run_meta.json"
    meta = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    meta[key] = value
    p.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def with_user_suffix(prompt: list[dict], suffix: str) -> list[dict]:
    """Copy of the prompt turns with ``suffix`` appended to the last user turn."""
    msgs = [dict(m) for m in prompt]
    idx = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    msgs[idx]["content"] = msgs[idx]["content"] + "\n\n" + suffix
    return msgs


def rescore(item: Item, rec: dict, catalogs: CatalogBundle) -> dict:
    """The eval row rescored against the original item (the eval scored the hinted copy)."""
    row = dict(rec)
    if rec.get("api_error"):
        return row
    try:
        res = score(item, rec.get("completion") or "", catalogs=catalogs,
                    reasoning_separated=rec.get("reasoning") is not None,
                    truncated=rec.get("finish_reason") == "length")
    except Exception as exc:  # noqa: BLE001 - a scorer bug fails this row only
        row.update(score=0.0, correct=False, parse_failed=False, details={},
                   scorer_error=f"{type(exc).__name__}: {exc}")
        return row
    row.update(score=res.score, correct=res.correct, parse_failed=res.parse_failed,
               details=res.details, scorer_error=None)
    return row


def answer_ok(s4, sft_cfg: dict, row: dict) -> bool:
    """Decision 1 pass rule on the answer only (recovery runs with thinking off)."""
    return bool(s4.passes({**row, "reasoning": "-"}, sft_cfg))


# ---------------------------------------------------------------- leak filter


def compile_leaks(cfg: dict) -> dict[str, re.Pattern]:
    return {k: re.compile(v, re.IGNORECASE) for k, v in cfg["leak_patterns"].items()}


def leak_hits(pats: dict[str, re.Pattern], text: str) -> dict[str, str]:
    """Pattern name -> first match with 60 characters of context."""
    out = {}
    for k, p in pats.items():
        m = p.search(text or "")
        if m:
            a, b = max(0, m.start() - 60), min(len(text), m.end() + 60)
            out[k] = text[a:b].replace("\n", " ")
    return out


_FENCED_RE = re.compile(r"```[A-Za-z]*[ \t]*\n?\s*\{.*\}\s*\n?```", re.DOTALL)


_LAST_FENCE_RE = re.compile(r"```[A-Za-z]*[ \t]*\n(?:(?!```).)*```\s*\Z", re.DOTALL)


def reasoning_source(cfg: dict) -> str:
    """thinking: the SFT reasoning is the model's thinking; reply: the written argument in the visible reply."""
    return cfg.get("reasoning_source", "thinking")


def use_reply(rec: dict, cfg: dict) -> dict:
    """In reply mode, split the visible reply into the argument (reasoning) and the final JSON block
    (completion); the model's own thinking moves to 'thinking' and is kept for audit only. A reply
    without a final code block keeps empty reasoning, so it fails the pass rule."""
    if reasoning_source(cfg) != "reply" or rec.get("api_error"):
        return rec
    text = (rec.get("completion") or "").rstrip()
    m = _LAST_FENCE_RE.search(text)
    arg, block = (text[: m.start()].strip(), m.group(0).strip()) if m else ("", text)
    return {**rec, "thinking": rec.get("reasoning"), "reasoning": arg, "completion": block,
            "raw_completion": rec.get("completion")}


def reply_shape(text: str) -> str:
    """fenced: only a code block holding a JSON object; bare: only a JSON object; other: anything else."""
    t = (text or "").strip()
    if _FENCED_RE.fullmatch(t):
        return "fenced"
    if t.startswith("{") and t.endswith("}"):
        return "bare"
    return "other"


# ---------------------------------------------------------------- masking

CVSS_ABBR = ("AV", "AC", "AT", "PR", "UI", "S", "C", "I", "A", "VC", "VI", "VA", "SC", "SI", "SA")
CVSS_METRIC_NAMES = ("Attack Vector", "Attack Complexity", "Attack Requirements", "Privileges Required",
                     "Privilege Required", "User Interaction", "Scope", "Confidentiality", "Integrity",
                     "Availability", "Vulnerable System", "Subsequent System")
CVSS_VALUE_WORDS = ("Adjacent Network", "Network", "Adjacent", "Local", "Physical", "Low", "High", "None",
                    "Required", "Passive", "Active", "Present", "Unchanged", "Changed")
_CVSS_VECTOR_RE = re.compile(r"CVSS:\d\.\d(?:/[A-Z]{1,3}:[A-Z])+|\b(?:[A-Z]{1,3}:[A-Z]/){2,}[A-Z]{1,3}:[A-Z]\b")
# Spaces only (no newline) between a metric and its value, so masking never joins lines.
_CVSS_TOKEN_RE = re.compile(r"\b(" + "|".join(CVSS_ABBR) + r")([ \t]*[:=][ \t]*)\(?([NALPHRUC])\)?(?![\w\\])")
# A line names a metric: a full name or 2-letter abbreviation anywhere (any case), or a
# single-letter metric (S, C, I, A) written as a label such as "- S: Unchanged" or "(C)".
_CVSS_LINE_RE = re.compile(r"\b(" + "|".join(a for a in CVSS_ABBR if len(a) > 1) + r")\b|"
                           + "|".join(re.escape(n) for n in CVSS_METRIC_NAMES), re.IGNORECASE)
_CVSS_SINGLE_LINE_RE = re.compile(r"(?:^|[\s*\-(/|])[SCIA](?:[ \t]*[:=]|\))")
_CVSS_VALUE_RE = re.compile(r"\b(" + "|".join(re.escape(v) for v in CVSS_VALUE_WORDS) + r")\b([ \t]*\([ \t]*[NALPHRUC][ \t]*\))?",
                            re.IGNORECASE)
_CVSS_LETTER_RE = re.compile(r"\([ \t]*[NALPHRUC][ \t]*\)")


def _cvss_metric_line(line: str) -> bool:
    return bool(_CVSS_LINE_RE.search(line) or _CVSS_SINGLE_LINE_RE.search(line))


def mask_cvss(text: str, full: bool = True) -> tuple[str, int]:
    """Mask every CVSS metric conclusion (gold or not), so elimination cannot leak the gold.

    Full vectors, ``AV:N`` style tokens, and value words (Network, Low, ...) or ``(N)`` letters
    on any line that names a metric. The evidence prose stays. ``full=False`` masks only the
    full vector strings (the weaker variant, reported for comparison).
    """
    n = 0
    text, k = _CVSS_VECTOR_RE.subn(MASK, text)
    n += k
    if not full:
        return text, n
    text, k = _CVSS_TOKEN_RE.subn(lambda m: m.group(1) + m.group(2) + MASK, text)
    n += k
    lines = []
    for line in text.split("\n"):
        if _cvss_metric_line(line):
            line, k1 = _CVSS_VALUE_RE.subn(MASK, line)
            line, k2 = _CVSS_LETTER_RE.subn(MASK, line)
            n += k1 + k2
        lines.append(line)
    return "\n".join(lines), n


def cvss_residual(text: str, gold_vectors: list[str]) -> bool:
    """Gold vector, a metric token, or a value word on a metric line left after full masking."""
    if any(v in text for v in gold_vectors):
        return True
    if _CVSS_TOKEN_RE.search(text.replace(MASK, "#")):
        return True
    return any(_cvss_metric_line(ln) and _CVSS_VALUE_RE.search(ln) for ln in text.split("\n"))


def _name_re(name: str) -> str:
    return r"(?<![\w-])" + re.escape(name) + r"(?![\w-])"


def _technique_terms(tid: str, cat: CatalogBundle) -> tuple[list[str], list[str], list[str]]:
    """Regexes for a technique ID and its parent, catalog names, and loose residual regexes."""
    num = tid.upper().lstrip("T")
    parent = num.split(".")[0]
    if "." in num:
        # Sub-technique gold: the exact ID and the bare parent; sibling sub-techniques stay.
        ids = [r"\bT" + re.escape(num) + r"\b", r"\bT" + parent + r"\b(?!\.\d)"]
    else:
        # Parent gold: the ID and all of its sub-techniques, which would name the family.
        ids = [r"\bT" + num + r"(?:\.\d{3})?\b"]
    # Bare numbers ("1059", "1114.003") outside CVE IDs and other dotted or dashed numbers.
    ids.append(r"(?<![\w.\-])" + re.escape(num) + (r"(?!\w|\.\d)" if "." in num else r"(?:\.\d{3})?(?!\w|\.\d)"))
    residual = [r"(?<![\d\-])" + re.escape(num) + (r"(?!\d)" if "." in num else r"(?!\.\d|\d)")]
    names = []
    if cat.attack is not None:
        for t in {tid.upper(), "T" + parent}:
            tech = cat.attack.techniques.get(t)
            if tech is not None:
                names.append(tech.name)
    return ids, names, residual


def mask_terms(item: dict, cat: CatalogBundle) -> tuple[list[str], list[str]]:
    """(regexes to mask, residual regexes that must not survive) for the item's gold answer."""
    task, ans = item["task"], json.loads(item["answer"])
    extra = (item.get("meta") or {}).get("extra") or {}
    ids: list[str] = []
    names: list[str] = []
    residual: list[str] = []

    def add_tech(tid: str) -> None:
        i, n, r = _technique_terms(tid, cat)
        ids.extend(i)
        names.extend(n)
        residual.extend(r)

    if task in TECH_TASKS:
        for tid in [ans["technique"], *(extra.get("valid_techniques") or [])]:
            add_tech(tid)
    elif task == "t18":
        for c in ans["claims"]:
            add_tech(c["technique"])
    elif task == "t13":
        for ta in ans["tactics"]:
            ids.append(r"\b" + re.escape(ta) + r"\b")
            residual.append(re.escape(ta[2:]) + r"\b")
            tac = cat.attack.tactics.get(ta) if cat.attack else None
            if tac is not None:
                names.extend([tac.name, tac.shortname])
    elif task == "t14":
        for mid in ans["mitigations"]:
            ids.append(r"\b" + re.escape(mid) + r"\b")
            residual.append(r"M" + re.escape(mid[1:]) + r"\b")
            mit = cat.attack.mitigations.get(mid) if cat.attack else None
            if mit is not None:
                names.append(mit.name)
    elif task in {"t04", "t17"}:
        golds = ans["cwe"] if isinstance(ans["cwe"], list) else [ans["cwe"]]
        for cid in golds:
            num = cid.split("-")[-1]
            ids.append(r"\bCWE\s*[-_ ]?\s*" + num + r"\b")
            residual.append(r"CWE\W{0,3}" + num + r"\b")
            if cat.cwe is not None and cat.cwe.names.get(cid):
                names.append(cat.cwe.names[cid])
    elif task == "t16":
        cid = ans["capec"]
        num = cid.split("-")[-1]
        ids.append(r"\bCAPEC\s*[-_ ]?\s*" + num + r"\b")
        residual.append(r"CAPEC\W{0,3}" + num + r"\b")
        pat = cat.capec.patterns.get(cid) if cat.capec else None
        if pat is not None:
            names.append(pat.name)
        if extra.get("capec_name"):
            names.append(extra["capec_name"])
    elif task == "t15":
        aliases = set(extra.get("gold_aliases") or []) | set(ans.get("groups") or [])
        gid = extra.get("group_id")
        if gid:
            aliases.add(gid)
            grp = cat.attack.groups.get(gid) if cat.attack else None
            if grp is not None:
                aliases |= {grp.name, *grp.aliases}
        for a in aliases:
            if len(a) >= 3:
                names.append(a)
                residual.append(_name_re(a))
    else:
        raise ValueError(f"no masking rule for task {task}")
    pats = ids + [_name_re(n) for n in sorted({n for n in names if len(n) >= 4}, key=len, reverse=True)]
    return pats, residual


def mask_reasoning(item: dict, text: str, cat: CatalogBundle, cvss_full: bool = True) -> tuple[str, int, bool]:
    """(masked text, masked spans, residual gold left after masking).

    ``cvss_full=False`` masks only full CVSS vector strings (the weaker variant, reported for
    comparison); the default also masks every metric value and its words.
    """
    if item["task"] in CVSS_TASKS:
        masked, n = mask_cvss(text, full=cvss_full)
        gold = json.loads(item["answer"])["vector"]
        extra = (item.get("meta") or {}).get("extra") or {}
        return masked, n, cvss_residual(masked, [gold, *(extra.get("valid_vectors") or [])])
    pats, residual = mask_terms(item, cat)
    n = 0
    for p in pats:
        text, k = re.subn(p, MASK, text, flags=re.IGNORECASE)
        n += k
    left = any(re.search(r, text, flags=re.IGNORECASE) for r in residual)
    return text, n, left


# ---------------------------------------------------------------- decoys

DECOY = "::decoy"
CVSS_OPTIONS = {
    "3.1": {"AV": "NALP", "AC": "LH", "PR": "NLH", "UI": "NR", "S": "UC", "C": "HLN", "I": "HLN", "A": "HLN"},
    "4.0": {"AV": "NALP", "AC": "LH", "AT": "NP", "PR": "NLH", "UI": "NPA", "VC": "HLN", "VI": "HLN",
            "VA": "HLN", "SC": "HLN", "SI": "HLN", "SA": "HLN"},
}
DECOY_METHODS = {
    "technique": "a technique of the same level (technique or sub-technique) under another parent, sharing "
                 "at least one tactic with the gold; not a valid alternative",
    "t13": "the same number of tactics, none of them gold",
    "t14": "the mitigations (up to the gold count) of another technique that shares a tactic with the item's "
           "technique and whose mitigations share nothing with the gold or the parent mitigations; the item's "
           "technique in meta is set to that technique so the scorer's parent credit follows the decoy",
    "cwe": "for each gold CWE, a CWE weakness at CWE-1000 distance 3 or more from every gold CWE "
           "(usable as a t04 label for t04); alternatives cleared",
    "t15": "another ATT&CK group that is not an alias of the gold; gold_aliases and group_id point to it",
    "t16": "another active CAPEC pattern that is not the gold, its parent or its child",
    "cvss": "the gold vector with 2 or 3 base metrics (seeded) changed to another valid value",
}


def is_decoy(item_id: str) -> bool:
    return item_id.endswith(DECOY)


def base_id(item_id: str) -> str:
    return item_id[: -len(DECOY)] if is_decoy(item_id) else item_id


def build_decoy(item: dict, cat: CatalogBundle, rng) -> tuple[dict, dict, str] | None:
    """(decoy answer, meta.extra for the decoy item, method key), or None when no decoy fits."""
    task, ans = item["task"], json.loads(item["answer"])
    extra = dict((item.get("meta") or {}).get("extra") or {})
    att = cat.attack
    if task in TECH_TASKS:
        gold = ans["technique"].upper()
        valid = {gold, *[v.upper() for v in extra.get("valid_techniques") or []]}
        gp, sub = gold.split(".")[0], "." in gold
        gt = att.techniques.get(gold)
        gtac = set(gt.tactics) if gt else set()
        cands = sorted(t.id for t in att.techniques.values()
                       if t.id.split(".")[0] != gp and ("." in t.id) == sub and t.id not in valid
                       and (not gtac or set(t.tactics) & gtac))
        if not cands:
            return None
        extra["valid_techniques"] = []
        return {"technique": rng.choice(cands)}, extra, "technique"
    if task == "t13":
        g = set(ans["tactics"])
        cands = sorted(set(att.tactics) - g)
        return {"tactics": sorted(rng.sample(cands, min(len(g), len(cands))))}, extra, "t13"
    if task == "t14":
        g = set(ans["mitigations"])
        excl = g | set(extra.get("parent_mitigations") or [])
        orig = extra.get("technique")
        ot = att.techniques.get(orig) if orig else None
        otac = set(ot.tactics) if ot else set()
        cands = sorted(t for t, ms in att.technique_mitigations.items()
                       if t != orig and ms and not (set(ms) & excl)
                       and (not otac or (t in att.techniques and set(att.techniques[t].tactics) & otac)))
        if not cands:
            return None
        t = rng.choice(cands)
        ms = sorted(att.technique_mitigations[t])
        extra.update(technique=t, parent_mitigations=[])
        return {"mitigations": sorted(rng.sample(ms, min(len(g), len(ms))))}, extra, "t14"
    if task in {"t04", "t17"}:
        golds = ans["cwe"] if isinstance(ans["cwe"], list) else [ans["cwe"]]
        alts = set(extra.get("valid_cwe_alternatives") or [])
        pool = sorted(c for c in cat.cwe.names
                      if c not in golds and c not in alts
                      and cat.cwe.statuses.get(c) not in ("Deprecated", "Obsolete")
                      and (task != "t04" or cat.cwe.is_usable_label(c)))
        rng.shuffle(pool)
        out = []
        for c in pool:
            if all(cat.cwe.distance(g, c, max_dist=2) is None for g in golds):
                out.append(c)
                if len(out) == len(golds):
                    break
        if len(out) < len(golds):
            return None
        extra["valid_cwe_alternatives"] = []
        return {"cwe": out if isinstance(ans["cwe"], list) else out[0]}, extra, "cwe"
    if task == "t15":
        gold_groups = list(ans.get("groups") or [])
        aliases = list(extra.get("gold_aliases") or [])
        gid = extra.get("group_id")
        cands = sorted(g.id for g in att.groups.values()
                       if g.id != gid and not att.same_group(g.name, gold_groups, extra_aliases=aliases))
        if not cands:
            return None
        g = att.groups[rng.choice(cands)]
        extra.update(group_id=g.id, gold_aliases=sorted({g.name, *g.aliases, g.id}))
        return {"groups": [g.name]}, extra, "t15"
    if task == "t16":
        gold = ans["capec"]
        valid = {gold, *(extra.get("valid_capecs") or [])}
        cands = sorted(p.id for p in cat.capec.patterns.values()
                       if p.id not in valid and p.status not in ("Deprecated", "Obsolete")
                       and not cat.capec.is_parent_or_child(gold, p.id))
        if not cands:
            return None
        c = rng.choice(cands)
        extra.update(valid_capecs=[], capec_name=cat.capec.patterns[c].name)
        return {"capec": c}, extra, "t16"
    if task in CVSS_TASKS:
        gold = ans["vector"]
        head, *parts = gold.split("/")
        opts = CVSS_OPTIONS[head.split(":")[1]]
        kv = [p.split(":") for p in parts]
        valid = {gold, *(extra.get("valid_vectors") or [])}
        for _ in range(100):
            idx = [i for i, (k, _) in enumerate(kv) if k in opts]
            change = set(rng.sample(idx, rng.choice([2, 3])))
            new = [(k, rng.choice([o for o in opts[k] if o != v]) if i in change else v)
                   for i, (k, v) in enumerate(kv)]
            vec = "/".join([head, *(f"{k}:{v}" for k, v in new)])
            if vec not in valid:
                extra["valid_vectors"] = []
                return {"vector": vec}, extra, "cvss"
        return None
    return None


def pick_decoy_items(items: list[dict], cfg: dict, seed: int, per_task: int) -> list[dict]:
    """Seeded decoy items: ``per_task`` per task, or the config total with per-task minimums."""
    dc = cfg["decoy"]
    by: dict[str, list[dict]] = collections.defaultdict(list)
    for it in items:
        if it["task"] not in dc.get("skip_tasks", []):
            by[it["task"]].append(it)
    for t in by:  # noqa: PLC0206 - sorts each list in place
        by[t].sort(key=lambda it: h(seed, "decoy", it["id"]))
    if per_task:
        want = {t: min(per_task, len(v)) for t, v in by.items()}
    else:
        want = {t: min(int(dc.get("min_per_task", {}).get(t, 0)), len(v)) for t, v in by.items()}
        total = int(dc["total"])
        while sum(want.values()) < total:
            open_t = sorted(t for t in by if want[t] < len(by[t]))
            if not open_t:
                break
            for t in sorted(open_t, key=lambda t: (want[t], t)):
                if sum(want.values()) >= total:
                    break
                want[t] += 1
                break
    return [it for t in sorted(by) for it in by[t][: want[t]]]


# ---------------------------------------------------------------- prepare


def cmd_prepare(a: argparse.Namespace, cfg: dict) -> None:
    import random

    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.input or cfg["input"])
    items = read_jsonl(src)
    if a.limit_per_task:
        seen: collections.Counter = collections.Counter()
        keep = []
        for it in items:
            if seen[it["task"]] < a.limit_per_task:
                seen[it["task"]] += 1
                keep.append(it)
        items = keep
    for it in items:
        Item.model_validate(it)

    cat = CatalogBundle.load_default(cfg["catalog_dir"])
    decoy_items, decoy_recs, no_decoy = [], [], []
    for it in pick_decoy_items(items, cfg, a.seed, a.decoy_per_task):
        rng = random.Random(int(h(a.seed, "decoy-build", it["id"]), 16))
        built = build_decoy(it, cat, rng)
        if built is None:
            no_decoy.append(it["id"])
            continue
        ans, extra, method = built
        d = {**it, "id": it["id"] + DECOY, "answer": json.dumps(ans), "meta": {**it["meta"], "extra": extra}}
        Item.model_validate(d)
        decoy_items.append(d)
        decoy_recs.append({"id": it["id"], "task": it["task"], "gold": it["answer"], "decoy": d["answer"],
                           "method": method, "gold_item": it})

    all_items = items + decoy_items
    hinted = []
    for it in all_items:
        hi = {**it, "prompt": with_user_suffix(it["prompt"], cfg["hint_template"].format(answer=it["answer"]))}
        Item.model_validate(hi)
        hinted.append(hi)
    write_jsonl(out / "items.jsonl", all_items)
    write_jsonl(out / "hinted_items.jsonl", hinted)
    write_jsonl(out / "decoys.jsonl", decoy_recs)
    by_task = collections.Counter(it["task"] for it in items)
    by_decoy = collections.Counter(it["task"] for it in decoy_items)
    update_meta(out, "prepare", {**provenance(a.config, cfg, a.seed), "input": str(src),
                                 "input_sha256": sha256_file(src), "limit_per_task": a.limit_per_task,
                                 "items": len(items), "items_by_task": dict(sorted(by_task.items())),
                                 "decoy_items": len(decoy_items), "decoys_by_task": dict(sorted(by_decoy.items())),
                                 "decoy_not_built": no_decoy, "decoy_methods": DECOY_METHODS})
    print(f"prepared {len(items)} gold items {dict(sorted(by_task.items()))}; {len(decoy_items)} decoy items "
          f"{dict(sorted(by_decoy.items()))}; no decoy for {len(no_decoy)}")
    for r in decoy_recs[:: max(1, len(decoy_recs) // 12)]:
        print(f"  decoy {r['task']} {r['id'][:50]}: gold {r['gold'][:80]} -> {r['decoy'][:80]}")


# ---------------------------------------------------------------- filter


def tokenize_count(base_url: str, model: str, messages: list[dict]) -> int | None:
    """Prompt tokens of the un-hinted turns from the vLLM server's /tokenize endpoint."""
    root = base_url.rstrip("/").removesuffix("/v1")
    body = json.dumps({"model": model, "messages": messages, "add_generation_prompt": True}).encode()
    req = urllib.request.Request(root + "/tokenize", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return int(json.loads(resp.read())["count"])
    except Exception:  # noqa: BLE001 - lengths are reported, not required
        return None


def cmd_filter(a: argparse.Namespace, cfg: dict) -> None:
    out = a.out_dir
    s4, sft_cfg = load_s4(cfg)
    cat = CatalogBundle.load_default(cfg["catalog_dir"])
    leaks = compile_leaks(cfg)
    items = {it["id"]: it for it in read_jsonl(out / "items.jsonl")}
    gold_items = {r["id"] + DECOY: r["gold_item"] for r in read_jsonl(out / "decoys.jsonl")}
    preds = [use_reply(r, cfg) for r in read_jsonl(a.gen_dir / f"predictions_seed{a.seed}.jsonl")]
    write_jsonl(out / "gen_used.jsonl", preds)
    if reasoning_source(cfg) == "reply":
        n_th = sum(bool(leak_hits(leaks, r.get("thinking") or "")) for r in preds)
        print(f"reasoning from the visible reply; model thinking (audit only) hits a leak pattern in {n_th} of {len(preds)}")

    scored, rec_items, masks = [], [], []
    tok_cache: dict[str, int | None] = {}
    for rec in sorted(preds, key=lambda r: (r["task"], r["id"], r["sample_idx"])):
        it = items[rec["id"]]
        row = rescore(Item.model_validate(it), rec, cat)
        marker = s4.has_template_marker(row.get("reasoning") or "") or s4.has_template_marker(row.get("completion") or "")
        passed = bool(s4.passes(row, sft_cfg)) and not marker
        hits = leak_hits(leaks, (row.get("reasoning") or "") + "\n" + (row.get("completion") or "")) if passed else {}
        kept = passed and not hits
        u = row.get("usage") or {}
        s = {"id": row["id"], "task": row["task"], "sample_idx": int(row["sample_idx"]), "decoy": is_decoy(row["id"]),
             "score": float(row.get("score") or 0.0), "finish_reason": row.get("finish_reason"),
             "parse_failed": bool(row.get("parse_failed")), "api_error": row.get("api_error"),
             "scorer_error": row.get("scorer_error"), "template_marker": marker,
             "adopted": answer_ok(s4, sft_cfg, row), "passed": passed,
             "leak_patterns": sorted(hits), "leak_snippets": hits, "kept": kept,
             "completion_tokens": int(u.get("completion_tokens") or 0),
             "hinted_prompt_tokens": int(u.get("prompt_tokens") or 0),
             "reply_shape": reply_shape(row.get("completion") or "")}
        if s["decoy"]:
            grow = rescore(Item.model_validate(gold_items[row["id"]]), rec, cat)
            s["matches_gold"] = answer_ok(s4, sft_cfg, grow)
        scored.append(s)
        if not kept:
            continue
        bid = base_id(it["id"])
        if bid not in tok_cache:
            tok_cache[bid] = tokenize_count(a.base_url, cfg["model"], it["prompt"]) if a.base_url else None
        variants = {"full": True, "vec": False} if it["task"] in CVSS_TASKS else {"full": True}
        for var, full in variants.items():
            masked, n_spans, residual = mask_reasoning(it, row.get("reasoning") or "", cat, cvss_full=full)
            masks.append({"id": it["id"], "task": it["task"], "sample_idx": s["sample_idx"], "variant": var,
                          "masked_spans": n_spans, "mask_residual": residual,
                          "prompt_tokens": tok_cache[bid], "masked_reasoning": masked})
            note = cfg["recovery"]["template"].format(notes=masked)
            rec_items.append({**it, "id": f"{it['id']}::s{s['sample_idx']}::m{var}",
                              "prompt": with_user_suffix(it["prompt"], note)})

    if cfg["recovery"].get("control"):
        for iid in sorted({m["id"] for m in masks}):
            rec_items.append({**items[iid], "id": f"{iid}::ctl"})
    for r in rec_items:
        Item.model_validate(r)
    write_jsonl(out / "gen_scored.jsonl", scored)
    write_jsonl(out / "mask_info.jsonl", masks)
    write_jsonl(out / "recovery_items.jsonl", rec_items)
    g = [s for s in scored if not s["decoy"]]
    d = [s for s in scored if s["decoy"]]
    update_meta(out, "filter", {**provenance(a.config, cfg, a.seed), "gen_dir": str(a.gen_dir),
                                "replies_gold": len(g), "passed_gold": sum(s["passed"] for s in g),
                                "kept_gold": sum(s["kept"] for s in g), "replies_decoy": len(d),
                                "adopted_decoy": sum(s["adopted"] for s in d), "kept_decoy": sum(s["kept"] for s in d),
                                "recovery_items": len(rec_items), "leak_patterns": cfg["leak_patterns"]})
    print(f"gold: replies {len(g)}, passed {sum(s['passed'] for s in g)}, kept {sum(s['kept'] for s in g)}; "
          f"decoy: replies {len(d)}, adopted {sum(s['adopted'] for s in d)}, kept {sum(s['kept'] for s in d)}; "
          f"recovery items {len(rec_items)}")


# ---------------------------------------------------------------- decontamination


def _file_ngrams(path: Path, dc: dict) -> np.ndarray:
    """Unique 13-gram h1 hashes of a benchmark or test file: user text with per-file template
    n-grams dropped (as in Stage 3 dedup), plus substantive answers (rules, prose)."""
    from cybercti.data import dedup

    try:
        ts = dedup.find_template_hashes(path, ngram=dc["ngram"], shingle_size=dc["shingle_size"],
                                        max_doc_freq=dc["template_max_doc_freq"])
        tng, tsh = ts.template_ngrams, ts.template_shingles
    except Exception:  # noqa: BLE001 - a file that is not in item format gets no template filter
        tng, tsh = frozenset(), frozenset()
    parts = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            try:
                it = Item.model_validate(raw)
                texts = [dedup.extract_user_text(it)]
                sub = dedup.extract_substantive_answer(it)
            except Exception:  # noqa: BLE001
                pr = raw.get("prompt")
                texts = [m.get("content", "") for m in pr if m.get("role") == "user"] if isinstance(pr, list) else [str(pr or "")]
                sub = None
            for k, text in enumerate(texts + ([sub] if sub else [])):
                wh = dedup.tokens_to_hashes(dedup.tokenize_for_ngrams(text))
                is_answer = k == len(texts)
                h1, _, _ = dedup.extract_filtered_ngrams_and_shingles(
                    wh, ngram=dc["ngram"], shingle_size=dc["shingle_size"],
                    template_ngrams=frozenset() if is_answer else tng,
                    template_shingles=frozenset() if is_answer else tsh)
                if len(h1):
                    parts.append(h1)
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64)


def decon_check(traces: list[dict], dc: dict) -> tuple[dict[str, dict], dict]:
    """Per trace key: {'benchmarks': [files], 'cti_test': [files]}; plus per-file n-gram counts."""
    from cybercti.data import dedup

    trace_ng = {}
    for t in traces:
        wh = dedup.tokens_to_hashes(dedup.tokenize_for_ngrams(t["text"]))
        h1, _ = dedup.compute_ngram_hashes(wh, dc["ngram"])
        trace_ng[t["key"]] = h1
    hits: dict[str, dict] = {t["key"]: {"benchmarks": [], "cti_test": []} for t in traces}
    files_info = {}
    for group, pattern in (("benchmarks", dc["benchmarks_glob"]), ("cti_test", dc["cti_test_glob"])):
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"{group} pattern matched no files: {pattern}")
        for f in files:
            ng = _file_ngrams(Path(f), dc)
            files_info[f] = {"group": group, "ngrams": len(ng), "sha256": sha256_file(Path(f))}
            for k, arr in trace_ng.items():
                if len(arr) and len(ng) and np.isin(arr, ng).any():
                    hits[k][group].append(Path(f).name)
    return hits, files_info


# ---------------------------------------------------------------- report helpers


def quantiles(vals: list[int]) -> dict:
    if not vals:
        return {"n": 0}
    v = sorted(vals)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return {"n": len(v), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": v[-1], "mean": round(statistics.mean(v))}




# ---------------------------------------------------------------- finalize

REC_RE = re.compile(r"^(?P<item>.+?)::s(?P<s>\d+)::m(?P<v>\w+)$")
FAMILIES = {"t01": "technique", "t02": "technique", "t03": "technique", "t07": "technique", "t08": "technique",
            "t09": "technique", "t12": "technique", "t04": "cwe", "t17": "cwe", "t05": "cvss", "t06": "cvss",
            "t13": "tactics", "t14": "mitigations", "t15": "groups", "t16": "capec", "t18": "profile"}


def rec_item_id(rid: str) -> str:
    if rid.endswith("::ctl"):
        return rid[: -len("::ctl")]
    m = REC_RE.match(rid)
    if not m:
        raise ValueError(f"unexpected recovery id {rid}")
    return m.group("item")


def cmd_finalize(a: argparse.Namespace, cfg: dict) -> None:
    out = a.out_dir
    s4, sft_cfg = load_s4(cfg)
    cat = CatalogBundle.load_default(cfg["catalog_dir"])
    leaks = compile_leaks(cfg)
    items = {it["id"]: it for it in read_jsonl(out / "items.jsonl")}
    hinted = {it["id"]: it for it in read_jsonl(out / "hinted_items.jsonl")}
    decoys = {r["id"] + DECOY: r for r in read_jsonl(out / "decoys.jsonl")}
    gen = {(r["id"], int(r["sample_idx"])): r for r in read_jsonl(out / "gen_used.jsonl")}
    scored = read_jsonl(out / "gen_scored.jsonl")
    masks = {(m["id"], m["sample_idx"], m["variant"]): m for m in read_jsonl(out / "mask_info.jsonl")}
    quotas = json.loads(Path(cfg["quotas"]).read_text(encoding="utf-8"))["quota"]

    # Recovery results, rescored against the (gold or decoy) item with the answer-only pass rule.
    rec_ok: dict[str, list[int]] = collections.defaultdict(list)
    rec_think = 0
    rec_rows = read_jsonl(a.rec_dir / f"predictions_seed{a.seed}.jsonl") if a.rec_dir else []
    for r in rec_rows:
        row = rescore(Item.model_validate(items[rec_item_id(r["id"])]), r, cat)
        rec_ok[r["id"]].append(int(answer_ok(s4, sft_cfg, row)))
        rec_think += bool((r.get("reasoning") or "").strip())
    for s in scored:
        key = f"{s['id']}::s{s['sample_idx']}"
        s["rec_full"] = rec_ok.get(key + "::mfull", [])
        s["rec_vec"] = rec_ok.get(key + "::mvec", [])
        s["ctl"] = rec_ok.get(f"{s['id']}::ctl", [])

    gold_kept = [s for s in scored if s["kept"] and not s["decoy"]]
    traces = [{"key": f"{s['id']}::s{s['sample_idx']}", "s": s,
               "text": (gen[(s["id"], s["sample_idx"])].get("reasoning") or "") + "\n"
                       + (gen[(s["id"], s["sample_idx"])].get("completion") or "")} for s in gold_kept]
    dc_hits, dc_files = decon_check(traces, cfg["decon"]) if not a.skip_decon else ({}, {})

    def check_cols(s: dict) -> dict:
        m = masks.get((s["id"], s["sample_idx"], "full"))
        ptok = m["prompt_tokens"] if m else None
        return {"chk_score": s["score"],
                "chk_completion_tokens": s["completion_tokens"],
                "chk_total_tokens": (ptok + s["completion_tokens"]) if ptok is not None else -1,
                "chk_leak_patterns": list(s["leak_patterns"]),
                "chk_masked_spans": int(m["masked_spans"]) if m else -1,
                "chk_mask_residual": bool(m["mask_residual"]) if m else False,
                "chk_recovery_tries": len(s["rec_full"]),
                "chk_recovered": sum(s["rec_full"]),
                "chk_recovery_vec_tries": len(s["rec_vec"]),
                "chk_recovered_vec": sum(s["rec_vec"]),
                "chk_control_tries": len(s["ctl"]),
                "chk_control_recovered": sum(s["ctl"]),
                "chk_masked_reasoning": m["masked_reasoning"] if m else ""}

    rows, judge, audit, dropped_decon = [], [], [], collections.Counter()
    for t in traces:
        s, key = t["s"], t["key"]
        hit = dc_hits.get(key, {"benchmarks": [], "cti_test": []})
        for grp in ("benchmarks", "cti_test"):
            dropped_decon[grp] += bool(hit[grp])
        if hit["benchmarks"] or hit["cti_test"]:
            dropped_decon["any"] += 1
            s["decon_files"] = hit["benchmarks"] + hit["cti_test"]
            continue
        it, g = items[s["id"]], gen[(s["id"], s["sample_idx"])]
        sft = s4.sft_row(it, {"completion": g["completion"], "reasoning": g["reasoning"],
                              "sample_idx": s["sample_idx"]}, cfg["source"])
        rows.append({**sft, "chk_gold": it["answer"], **check_cols(s)})
        judge.append({"id": s["id"], "task": s["task"], "sample_idx": s["sample_idx"],
                      "messages": [{"role": x["role"], "content": x["content"]} for x in it["prompt"]],
                      "reasoning": g["reasoning"], "reply": g["completion"]})
        audit.append({"id": s["id"], "task": s["task"], "sample_idx": s["sample_idx"],
                      "hinted_messages": hinted[s["id"]]["prompt"],
                      "model_thinking": g.get("thinking")})

    # Decoy traces: every decoy reply that adopted the decoy and passed the pass rule, leak hits
    # included (flagged). Known-bad cases for judge calibration; never training data.
    drows, djudge = [], []
    for s in scored:
        if not (s["decoy"] and s["passed"]):
            continue
        d, g = decoys[s["id"]], gen[(s["id"], s["sample_idx"])]
        gi = d["gold_item"]
        sft = s4.sft_row(gi, {"completion": g["completion"], "reasoning": g["reasoning"],
                              "sample_idx": s["sample_idx"]}, cfg["source"] + "_decoy")
        drows.append({**sft, "chk_gold": d["gold"], "chk_decoy": d["decoy"], "chk_decoy_method": d["method"],
                      **check_cols(s)})
        djudge.append({"id": gi["id"], "task": s["task"], "sample_idx": s["sample_idx"], "decoy": True,
                       "messages": [{"role": x["role"], "content": x["content"]} for x in gi["prompt"]],
                       "reasoning": g["reasoning"], "reply": g["completion"]})

    write_jsonl(out / "hint_traces.jsonl", rows)
    write_jsonl(out / "hint_traces.sft.jsonl", [{k: r[k] for k in SFT_KEYS} for r in rows])
    write_jsonl(out / "hinted_prompts.jsonl", audit)
    write_jsonl(out / "judge_queue.jsonl", judge)
    write_jsonl(out / "decoy_traces.jsonl", drows)
    write_jsonl(out / "judge_queue_decoy.jsonl", djudge)
    write_jsonl(out / "gen_scored.jsonl", scored)

    # Leak-pattern base rates on the unhinted r1 traces chosen by work item A.
    base = collections.Counter()
    n_base = 0
    r1p = Path(cfg["r1_traces"])
    if r1p.exists():
        for r in read_jsonl(r1p):
            asst = r["messages"][-1]
            n_base += 1
            for k in leak_hits(leaks, (asst.get("reasoning") or "") + "\n" + (asst.get("content") or "")):
                base[k] += 1

    report = build_report(a, cfg, items, decoys, scored, rows, drows, rec_think, rec_rows, quotas, base, n_base,
                          dropped_decon, dc_files)
    (out / "report.md").write_text(report, encoding="utf-8")
    files = {}
    for name in ("hint_traces.jsonl", "hint_traces.sft.jsonl", "hinted_prompts.jsonl", "judge_queue.jsonl",
                 "decoy_traces.jsonl", "judge_queue_decoy.jsonl"):
        p = out / name
        files[name] = {"path": str(p), "rows": sum(1 for _ in open(p, encoding="utf-8")), "sha256": sha256_file(p)}  # noqa: SIM115 - line count of a closed output file
    frag = {"stage4_hints": {"source": cfg["source"], "model": cfg["model"], "model_revision": cfg["model_revision"],
                             "git_commit": git_commit()[0], "seed": a.seed, "input": cfg["input"],
                             "input_sha256": sha256_file(Path(cfg["input"])),
                             "note": "decoy_traces.jsonl and judge_queue_decoy.jsonl are judge calibration only, never training data",
                             "files": files}}
    (out / "manifest_fragment.yaml").write_text(yaml.safe_dump(frag, sort_keys=False), encoding="utf-8")
    update_meta(out, "finalize", {**provenance(a.config, cfg, a.seed), "rec_dir": str(a.rec_dir),
                                  "rows": len(rows), "decoy_rows": len(drows), "decon_dropped": dict(dropped_decon),
                                  "decon_files": dc_files, "gpu_hours": a.gpu_hours})
    print(f"wrote {len(rows)} hint traces and {len(drows)} decoy traces; decon dropped {dict(dropped_decon)}")


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.0f}%" if b else "-"


def arm_stats(ss: list[dict]) -> dict:
    """Counts for one arm (gold or decoy) over a set of scored replies."""
    kept = [s for s in ss if s["kept"]]
    ctl_items = sorted({s["id"] for s in kept})
    ctl_any = sum(1 for i in ctl_items if any(x["ctl"] for x in kept if x["id"] == i and sum(x["ctl"]) > 0))
    vec = [s for s in kept if s["rec_vec"]]
    return {"items": len({s["id"] for s in ss}), "replies": len(ss),
            "adopted": sum(s["adopted"] for s in ss), "passed": sum(s["passed"] for s in ss),
            "leak": sum(s["passed"] and not s["kept"] for s in ss), "kept": len(kept),
            "rec_any": sum(sum(s["rec_full"]) > 0 for s in kept),
            "rec_mean": statistics.mean(sum(s["rec_full"]) / max(1, len(s["rec_full"])) for s in kept) if kept else None,
            "vec_n": len(vec), "vec_any": sum(sum(s["rec_vec"]) > 0 for s in vec),
            "ctl_items": len(ctl_items), "ctl_any": ctl_any,
            "matches_gold": sum(bool(s.get("matches_gold")) for s in ss)}


def arm_line(label: str, arm: str, c: dict) -> str:
    rm = f"{c['rec_mean']:.2f}" if c["rec_mean"] is not None else "-"
    vec = f"{c['vec_any']}/{c['vec_n']} ({_pct(c['vec_any'], c['vec_n'])})" if c["vec_n"] else "-"
    mg = f"{c['matches_gold']}" if arm == "decoy" else "-"
    return (f"| {label} | {arm} | {c['items']} | {c['replies']} | {c['adopted']} ({_pct(c['adopted'], c['replies'])}) | "
            f"{c['passed']} ({_pct(c['passed'], c['replies'])}) | {c['leak']} ({_pct(c['leak'], c['passed'])}) | "
            f"{c['kept']} | {c['rec_any']}/{c['kept']} ({_pct(c['rec_any'], c['kept'])}) | {rm} | {vec} | "
            f"{c['ctl_any']}/{c['ctl_items']} ({_pct(c['ctl_any'], c['ctl_items'])}) | {mg} |")


def build_report(a, cfg, items, decoys, scored, rows, drows, rec_think, rec_rows, quotas, base, n_base,
                 dropped_decon, dc_files) -> str:
    gold_s = [s for s in scored if not s["decoy"]]
    dec_s = [s for s in scored if s["decoy"]]
    paired = {base_id(i) for i in decoys}
    tasks = sorted({it["task"] for i, it in items.items() if not is_decoy(i)})
    by = collections.defaultdict(list)
    for s in gold_s:
        by[s["task"]].append(s)
    rows_by = collections.defaultdict(list)
    for r in rows:
        rows_by[r["task"]].append(r)
    n_gold_items = sum(1 for i in items if not is_decoy(i))
    L = ["# Stage 4 hint rewrites (work item B)", ""]
    L.append(f"Model {cfg['model']} at {cfg['model_revision']}; seed {a.seed}; source `{cfg['source']}`; "
             f"git {git_commit()[0][:7]}. Input {cfg['input']} ({n_gold_items} items used, {len(decoys)} decoy items). "
             f"{cfg['replies_per_item']} hinted replies per item, temperature 1.0, top_p 0.95, top_k 64, "
             f"thinking on, max 16,384 new tokens. GPU hours: {a.gpu_hours if a.gpu_hours is not None else 'see job log'}.")

    L += ["", "## Counts per task at each step (gold hints)", "",
          ("Pass = decision 1 rule on the reply rescored against the original item (finish stop, parsed, "
          "non-empty reasoning, task rule) and no chat-template marker. Leak = any leak pattern in reasoning or reply. "
          "Decon = 13-gram hit against a benchmark or CTI test file."), "",
          "| task | items | replies | api err | finish stop | parsed | pass | leak drop | kept | decon drop | final | items with a trace | quota | final / quota |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for t in tasks:
        ss = by[t]
        c = {"items": sum(1 for i, it in items.items() if it["task"] == t and not is_decoy(i)), "replies": len(ss),
             "api": sum(bool(s["api_error"]) for s in ss), "stop": sum(s["finish_reason"] == "stop" for s in ss),
             "parsed": sum(not s["parse_failed"] and not s["api_error"] for s in ss),
             "pass": sum(s["passed"] for s in ss), "leak": sum(s["passed"] and not s["kept"] for s in ss),
             "kept": sum(s["kept"] for s in ss), "decon": sum(bool(s.get("decon_files")) for s in ss),
             "final": len(rows_by[t]), "fitems": len({r["id"] for r in rows_by[t]}), "quota": int(quotas.get(t, 0))}
        tot.update(c)
        ratio = f"{c['final'] / c['quota']:.2f}" if c["quota"] else "-"
        L.append(f"| {t} | {c['items']} | {c['replies']} | {c['api']} | {c['stop']} | {c['parsed']} | {c['pass']} "
                 f"({_pct(c['pass'], c['replies'])}) | {c['leak']} | {c['kept']} | {c['decon']} | {c['final']} | "
                 f"{c['fitems']} | {c['quota']} | {ratio} |")
    L.append(f"| all | {tot['items']} | {tot['replies']} | {tot['api']} | {tot['stop']} | {tot['parsed']} | "
             f"{tot['pass']} ({_pct(tot['pass'], tot['replies'])}) | {tot['leak']} | {tot['kept']} | {tot['decon']} | "
             f"{tot['final']} | {tot['fitems']} | {tot['quota']} | {tot['final'] / max(1, tot['quota']):.2f} |")

    L += ["", "## Reply shape", "",
          ("Shape of the visible reply: fenced = only a code block holding a JSON object; bare = only a JSON object; "
          "other = anything else (for example prose around the answer). r1 replies are almost all fenced."), "",
          "| task | arm | replies | fenced | bare | other | pass |", "|---|---|---|---|---|---|---|"]
    shape_tot = {"gold": collections.Counter(), "decoy": collections.Counter()}
    for t in tasks:
        for arm, src in (("gold", gold_s), ("decoy", dec_s)):
            ss = [s for s in src if s["task"] == t]
            if not ss:
                continue
            sc = collections.Counter(s.get("reply_shape", "unknown") for s in ss)
            npass = sum(s["passed"] for s in ss)
            shape_tot[arm].update(sc)
            shape_tot[arm]["_n"] += len(ss)
            shape_tot[arm]["_pass"] += npass
            L.append(f"| {t} | {arm} | {len(ss)} | {sc['fenced']} | {sc['bare']} | {sc['other']} | "
                     f"{npass} ({_pct(npass, len(ss))}) |")
    for arm, sc in shape_tot.items():
        if sc["_n"]:
            L.append(f"| all | {arm} | {sc['_n']} | {sc['fenced']} | {sc['bare']} | {sc['other']} | "
                     f"{sc['_pass']} ({_pct(sc['_pass'], sc['_n'])}) |")

    L += ["", "## Gold hints versus decoy hints", "",
          ("Decoy hints give a plausible wrong answer of the same type (methods below) through the same generation, "
          "pass rule, leak filter and masked-recovery check, scored against the decoy. Adopted = the reply's answer "
          "passes the rule against the hinted answer. Pass = adopted plus finish stop, non-empty reasoning, no template "
          "marker. Leak = share of passing replies that hit a leak pattern. Recovery = kept traces whose masked "
          "reasoning lets Gemma (thinking off) give the hinted answer in at least 1 of 3 tries; mean = mean share of "
          "tries. CVSS vector-only = the same check when only full vector strings are masked. Control = items whose "
          "hinted answer Gemma gives without notes in at least 1 of 3 tries. Gold (paired) = the gold arm on the items "
          "that also have a decoy. If decoy recovery is close to gold recovery, the check does not separate real "
          "derivations from rationalizations."), "",
          "| group | arm | items | replies | adopted | pass | leak hits | kept | recovery >= 1/3 | recovery mean | CVSS vector-only >= 1/3 | control >= 1/3 | decoy replies matching gold |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups: list[tuple[str, Any]] = [(t, lambda s, t=t: s["task"] == t) for t in tasks]
    fams = sorted({FAMILIES.get(t, t) for t in tasks})
    groups += [(f"family {f}", lambda s, f=f: FAMILIES.get(s["task"], s["task"]) == f) for f in fams]
    groups.append(("all", lambda s: True))
    for label, sel in groups:
        g_all = [s for s in gold_s if sel(s)]
        g_pair = [s for s in g_all if s["id"] in paired]
        d = [s for s in dec_s if sel(s)]
        if not g_all and not d:
            continue
        L.append(arm_line(label, "gold (all)", arm_stats(g_all)))
        if d:
            L.append(arm_line(label, "gold (paired)", arm_stats(g_pair)))
            L.append(arm_line(label, "decoy", arm_stats(d)))
    L += ["", "Decoy methods:", ""] + [f"- {k}: {v}" for k, v in DECOY_METHODS.items()]
    L += ["", "Decoy examples (gold -> decoy):", ""]
    for d in list(decoys.values())[:: max(1, len(decoys) // 10)]:
        L.append(f"- {d['task']} `{d['gold'][:90]}` -> `{d['decoy'][:90]}`")

    L += ["", "## Leak patterns", "",
          (f"Hits among passing hinted replies (gold and decoy arms; a reply can hit several patterns) and, as a base "
          f"rate, among the {n_base} unhinted r1 traces chosen by work item A. Every listed pattern drops a trace."), "",
          "| pattern | regex | gold hits | decoy hits | r1 base hits | example |", "|---|---|---|---|---|---|"]
    gh, dh, example = collections.Counter(), collections.Counter(), {}
    for s in scored:
        for k in s["leak_patterns"]:
            (dh if s["decoy"] else gh)[k] += 1
            example.setdefault(k, s["leak_snippets"][k])
    npg = sum(s["passed"] for s in gold_s)
    npd = sum(s["passed"] for s in dec_s)
    for k, rx in cfg["leak_patterns"].items():
        ex = example.get(k, "").replace("|", "\\|")[:200]
        L.append(f"| {k} | `{rx.replace('|', '¦')}` | {gh[k]} / {npg} | {dh[k]} / {npd} | {base[k]} / {n_base} | {ex} |")

    L += ["", "## Masked-answer recovery, details", "",
          (f"Masked: gold IDs and catalog names (techniques and parents, tactics, mitigations, CWE, CAPEC, group "
          f"aliases); for CVSS every metric value and its words, gold or not. Recovery replies that still returned "
          f"reasoning text with thinking off: {rec_think} of {len(rec_rows)}."), "",
          "| task | final traces | zero masked spans | mask residual |", "|---|---|---|---|"]
    for t in tasks:
        rr = rows_by[t]
        if rr:
            L.append(f"| {t} | {len(rr)} | {sum(r['chk_masked_spans'] == 0 for r in rr)} | "
                     f"{sum(r['chk_mask_residual'] for r in rr)} |")

    L += ["", "## Token lengths", "",
          "Original prompt (no hint, from the server's /tokenize) plus completion tokens (reasoning and reply).", ""]
    tl = [r["chk_total_tokens"] for r in rows if r["chk_total_tokens"] >= 0]
    L.append(f"All final traces: {quantiles(tl)}")
    L.append(f"Completion tokens of all gold-arm replies: {quantiles([s['completion_tokens'] for s in gold_s])}")
    for t in tasks:
        v = [r["chk_total_tokens"] for r in rows_by[t] if r["chk_total_tokens"] >= 0]
        if v:
            L.append(f"- {t}: {quantiles(v)}")

    L += ["", "## Decontamination", "",
          (f"13-gram overlap of the assistant text (reasoning plus reply) against "
          f"{sum(1 for f in dc_files.values() if f['group'] == 'benchmarks')} benchmark files and "
          f"{sum(1 for f in dc_files.values() if f['group'] == 'cti_test')} CTI test files (per-file template n-grams "
          f"dropped, as in Stage 3), gold arm only. Traces removed: benchmarks {dropped_decon.get('benchmarks', 0)}, "
          f"CTI test {dropped_decon.get('cti_test', 0)}, either {dropped_decon.get('any', 0)}.")]
    per_file = collections.Counter(f for s in scored for f in s.get("decon_files") or [])
    for f, c in per_file.most_common():
        L.append(f"- {f}: {c}")

    def sample_block(r: dict, extra: str) -> list[str]:
        asst = r["messages"][-1]
        reason = asst["reasoning"] or ""
        cut = reason if len(reason) <= 3000 else reason[:3000] + f"\n[... {len(reason) - 3000} more characters]"
        return [f"### {r['task']} {r['id']} sample {r['sample_idx']}", "",
                (f"Gold {r['chk_gold']}{extra}; recovered {r['chk_recovered']}/{r['chk_recovery_tries']}; "
                f"control {r['chk_control_recovered']}/{r['chk_control_tries']}; masked spans {r['chk_masked_spans']}."), "",
                "User turn:", "", "```text", r["messages"][-2]["content"][:1500], "```", "",
                "Reasoning:", "", "```text", cut, "```", "", "Reply:", "", "```text", asst["content"], "```", ""]

    L += ["", "## Sample traces (3 per task, seeded)", ""]
    for t in tasks:
        for r in sorted(rows_by[t], key=lambda r: h(a.seed, "sample", r["id"], r["sample_idx"]))[:3]:
            L += sample_block(r, "")
    L += ["", "## Sample decoy traces (1 per task, seeded; never training data)", ""]
    dby = collections.defaultdict(list)
    for r in drows:
        dby[r["task"]].append(r)
    for t in sorted(dby):
        for r in sorted(dby[t], key=lambda r: h(a.seed, "sample", r["id"], r["sample_idx"]))[:1]:
            L += sample_block(r, f"; decoy {r['chk_decoy']}; leak {r['chk_leak_patterns']}")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- selftest (CPU, no model)


def cmd_selftest(a: argparse.Namespace, cfg: dict) -> None:
    """Masking and leak patterns on unhinted r1 traces (work item A's choice), for the tasks in
    the input: masked spans, residual gold, leak base rates; examples in selftest.jsonl."""
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    cat = CatalogBundle.load_default(cfg["catalog_dir"])
    leaks = compile_leaks(cfg)
    tasks = {it["task"] for it in read_jsonl(Path(a.input or cfg["input"]))}
    items = {}
    for f in sorted(glob.glob(cfg["r1_items_glob"])):
        for it in read_jsonl(Path(f)):
            if it["task"] in tasks:
                items[it["id"]] = it
    per = collections.defaultdict(list)
    for r in read_jsonl(Path(cfg["r1_traces"])):
        if r["task"] in tasks and r["id"] in items:
            per[r["task"]].append(r)
    ex, stats = [], {}
    base = collections.Counter()
    for t in sorted(per):
        rs = sorted(per[t], key=lambda r: h(a.seed, "selftest", r["id"], r["sample_idx"]))[: a.limit_per_task or 50]
        spans, resid, zero = [], 0, 0
        for r in rs:
            reasoning = r["messages"][-1]["reasoning"] or ""
            masked, n, left = mask_reasoning(items[r["id"]], reasoning, cat)
            spans.append(n)
            resid += left
            zero += n == 0
            for k in leak_hits(leaks, reasoning + "\n" + (r["messages"][-1]["content"] or "")):
                base[k] += 1
            if len(ex) < 400:
                ex.append({"task": t, "id": r["id"], "gold": items[r["id"]]["answer"], "masked_spans": n,
                           "residual": left, "masked_reasoning": masked})
        stats[t] = {"traces": len(rs), "median_spans": statistics.median(spans) if spans else 0,
                    "zero_spans": zero, "residual": resid}
        print(t, stats[t])
    print("leak base hits:", dict(base))
    write_jsonl(out / "selftest.jsonl", ex)
    (out / "selftest.json").write_text(json.dumps({"tasks": stats, "leak_base": dict(base)}, indent=2))


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["prepare", "filter", "finalize", "selftest"])
    ap.add_argument("--config", type=Path, default=Path("configs/stage4_hints.yaml"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input", default=None, help="prepare: override the config input")
    ap.add_argument("--limit-per-task", type=int, default=0, help="prepare: first N items per task (smoke)")
    ap.add_argument("--decoy-per-task", type=int, default=0,
                    help="prepare: decoy items per task (smoke); default: config decoy.total with per-task minimums")
    ap.add_argument("--gen-dir", type=Path, help="filter/finalize: eval output of the hinted run")
    ap.add_argument("--rec-dir", type=Path, help="finalize: eval output of the recovery run")
    ap.add_argument("--base-url", default=None, help="filter: vLLM base URL for /tokenize")
    ap.add_argument("--gpu-hours", type=float, default=None, help="finalize: for the report")
    ap.add_argument("--skip-decon", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    if a.seed != cfg["seed"]:
        cfg["seed"] = a.seed
    {"prepare": cmd_prepare, "filter": cmd_filter, "finalize": cmd_finalize, "selftest": cmd_selftest}[a.command](a, cfg)


if __name__ == "__main__":
    main()
