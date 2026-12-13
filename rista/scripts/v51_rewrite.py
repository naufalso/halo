"""v5.1 explanation rewrites (Dec 11): prepare batches, assemble, decontaminate, check tokens, finalize.

Rewrites short reasoning traces of three Stage 2 mitigation families (rms, t14x, table) using
DeepSeek-V4.1-Flash-1017 in plain mode (flash_fast_nothink), keeping system message, user message,
and final gold JSON answer byte-identical to the v5 rows.

Usage (always run via scripts/v51_run.sh on a Slurm prod node):
    scripts/v51_run.sh rewrite prepare --family rms --name rms_pilot --n 25
    scripts/v51_run.sh rewrite assemble --family rms --batch rms_pilot --tag pilot1
    scripts/v51_run.sh rewrite decontam --family rms --tag pilot1 [--publish]
    scripts/v51_run.sh tokens --family rms --tag pilot1
    scripts/v51_run.sh rewrite finalize
"""

from __future__ import annotations

import argparse
import collections
import datetime
import glob
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import v5_teacher_api as api  # noqa: E402
import v5_teacher_build as v5b  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "v51_teacher.yaml"

MIT_ID_RE = re.compile(r"\bM\d{4}\b")
TECH_ID_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
# Tightened after pilot1: the broad prose patterns (rewrit\w*, "the key is", hint(s), "in the
# provided", "target list", ...) mostly hit ordinary domain prose such as "rewriting a registry
# value" or "a target list of privileged users". The real check is the teacher echoing a prompt
# label for the gold answer: the v1 label "Target mitigation list" and the v2 label
# "Mitigations to derive", plus answer/grading/solution key phrases.
LEAK_RE = re.compile(
    r"\btarget\s+mitigation\s+list\b|"
    r"\bmitigations\s+to\s+derive\b|"
    r"\b(?:answer|grading|solution)\s+key\b",
    re.I,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_attack_catalog(cfg: dict) -> dict[str, Any]:
    """Load active ATT&CK Enterprise 17.1 techniques, mitigations, and mitigates relationships."""
    objs = json.loads(Path(cfg["inputs"]["attack_enterprise"]).read_text(encoding="utf-8"))["objects"]
    by_stix = {o["id"]: o for o in objs}
    tactic_by_short = {
        o.get("x_mitre_shortname"): o.get("name")
        for o in objs
        if o.get("type") == "x-mitre-tactic" and v5b.active(o)
    }

    techniques: dict[str, dict[str, Any]] = {}
    mitigations: dict[str, dict[str, Any]] = {}
    mitigates: dict[tuple[str, str], str] = {}

    for o in objs:
        if not v5b.active(o):
            continue
        mid = v5b.stix_id(o)
        if not mid:
            continue
        typ = o.get("type")
        if typ == "attack-pattern":
            parent = mid.split(".")[0] if "." in mid else None
            tactics = [
                tactic_by_short.get(k.get("phase_name"), k.get("phase_name"))
                for k in (o.get("kill_chain_phases") or [])
            ]
            techniques[mid] = {
                "id": mid,
                "name": o.get("name") or mid,
                "parent": parent,
                "tactics": [t for t in tactics if t],
                "platforms": o.get("x_mitre_platforms") or [],
                "description": v5b.clean(o.get("description", ""), 2000),
            }
        elif typ == "course-of-action" and re.fullmatch(r"M\d{4}", mid):
            mitigations[mid] = {
                "id": mid,
                "name": o.get("name") or mid,
                "description": v5b.clean(o.get("description", ""), 600),
            }

    for t in techniques.values():
        p = techniques.get(t["parent"]) if t["parent"] else None
        t["parent_name"] = p["name"] if p else None
        t["parent_description"] = v5b.clean(p["description"], 600) if p else None

    for o in objs:
        if o.get("type") == "relationship" and o.get("relationship_type") == "mitigates" and v5b.active(o):
            src = by_stix.get(o.get("source_ref"))
            tgt = by_stix.get(o.get("target_ref"))
            if not src or not tgt or not v5b.active(src) or not v5b.active(tgt):
                continue
            mid_s, tid_t = v5b.stix_id(src), v5b.stix_id(tgt)
            if mid_s and tid_t and re.fullmatch(r"M\d{4}", mid_s):
                mitigates[(tid_t, mid_s)] = v5b.clean(o.get("description", ""), 800)

    return {"techniques": techniques, "mitigations": mitigations, "mitigates": mitigates}


def load_t14_tech_map(cfg: dict) -> dict[str, str]:
    """Map Stage 3 t14_train item IDs to their ATT&CK technique ID."""
    path = Path(cfg["inputs"]["t14_train_items"])
    out: dict[str, str] = {}
    for r in api.read_jsonl(path):
        tid = (r.get("meta") or {}).get("extra", {}).get("technique")
        if tid:
            out[r["id"]] = tid
    return out


def resolve_technique_id(family: str, row: dict, t14_map: dict[str, str]) -> str:
    rid = row["id"]
    if family == "rms":
        parts = rid.split("::")
        if len(parts) >= 2 and TECH_ID_RE.fullmatch(parts[1]):
            return parts[1]
        raise ValueError(f"cannot parse technique ID from rms id: {rid}")
    if family == "table":
        m = re.fullmatch(r"t14_attack_table_(T\d{4}(?:\.\d{3})?)_p\d+", rid)
        if not m:
            raise ValueError(f"cannot parse technique ID from table id: {rid}")
        return m.group(1)
    if family == "t14x":
        tid = t14_map.get(rid)
        if not tid:
            raise ValueError(f"missing technique ID in t14_train_items for {rid}")
        rsn = row["messages"][-1].get("reasoning") or ""
        m = TECH_ID_RE.search(rsn)
        if m and m.group(0) != tid:
            raise ValueError(f"technique mismatch for {rid}: t14_train={tid} vs reasoning={m.group(0)}")
        return tid
    raise ValueError(f"unknown family: {family}")


def load_family_rows(
    cfg: dict, family: str, catalog: dict[str, Any], t14_map: dict[str, str]
) -> list[dict[str, Any]]:
    fcfg = cfg["families"][family]
    rows = api.read_jsonl(Path(fcfg["file"]))
    sf = fcfg.get("source_filter")
    if sf:
        rows = [r for r in rows if r.get("source") == sf]
    enriched = []
    for r in rows:
        tid = resolve_technique_id(family, r, t14_map)
        if tid not in catalog["techniques"]:
            raise ValueError(f"technique {tid} for {r['id']} not in ATT&CK catalog")
        ans_obj = json.loads(r["messages"][-1]["content"])
        gold = sorted({str(x).strip().upper() for x in ans_obj["mitigations"]})
        for mid in gold:
            if mid not in catalog["mitigations"]:
                raise ValueError(f"mitigation {mid} for {r['id']} not in ATT&CK catalog")
        enriched.append({"row": r, "technique": tid, "gold": gold})
    return enriched


def format_catalog_facts(tid: str, gold: list[str], catalog: dict[str, Any]) -> str:
    t = catalog["techniques"][tid]
    lines = [
        f"Technique: {t['id']} {t['name']}"
        + (f" (sub-technique of {t['parent']} {t['parent_name']})" if t["parent"] else ""),
        f"Tactics: {', '.join(t['tactics']) or 'none'}",
        f"Platforms: {', '.join(t['platforms']) or 'none'}",
        f"Technique description: {t['description']}",
    ]
    if t.get("parent_description"):
        lines.append(f"Parent technique ({t['parent']} {t['parent_name']}) context: {t['parent_description']}")
    lines.append("Applicable ATT&CK Enterprise 17.1 mitigations:")
    for mid in gold:
        m = catalog["mitigations"][mid]
        rel = catalog["mitigates"].get((tid, mid), "")
        lines.append(f"- {mid} {m['name']}")
        if m["description"]:
            lines.append(f"  General control: {m['description']}")
        if rel:
            lines.append(f"  How it mitigates {tid}: {rel}")
    return "\n".join(lines)


REWRITE_SYSTEM = (
    "You are an expert cyber threat intelligence analyst writing internal step-by-step analytical reasoning "
    "from the task input alone to the exact MITRE ATT&CK Enterprise mitigation IDs. "
    "Write thorough, self-contained plain prose and end with the final JSON object alone on the last line."
)

REWRITE_USER_SCENARIO = """Write the step-by-step analytical reasoning for the CTI task below, leading from the task input to the final mitigation JSON.

=== Task instructions ===
{instructions}

=== Task input ===
{task_input}

=== Reference ATT&CK Enterprise 17.1 facts ===
{facts}

=== Mitigations to derive ===
{gold_json}

Requirements:
1. Structure the reasoning clearly in plain prose:
   - First, dissect the concrete technical observables, commands, artifacts, protocols, systems, and adversary objectives in the input.
   - Second, map that behavior to the exact ATT&CK Enterprise technique (and sub-technique, if applicable) and tactic, briefly explaining why neighboring techniques are a weaker fit.
   - Third, analyze each applicable mitigation in depth (citing its exact Mxxxx ID and official name): explain the underlying defensive mechanism, how it specifically disrupts the behavior in this input and technique, and practical deployment scope or operational considerations.
   - Fourth, briefly note why other broad defensive categories do not directly map to this technique in ATT&CK Enterprise, without mentioning any other Mxxxx IDs.
   - Finally, summarize why the exact mitigation set follows from the analysis.
2. Target {w_lo} to {w_hi} words of concrete, non-repetitive technical reasoning.
3. Write strictly as self-contained analyst reasoning from the task input alone. Never mention or allude to any hint, suggestion, draft, rewrite, key, expected/given/provided/target/gold answer, reference facts, or catalog excerpt.
4. Only cite Mxxxx IDs that belong to the target mitigation list above; never cite any excluded Mxxxx ID.
5. Do not invent or cite any CVE-YYYY-NNNN or CAPEC-NNN identifiers unless they appear verbatim in the task input above.
6. Use plain text only (no special chat tokens). On the very last line, output ONLY the bare JSON object {gold_json} with no code fence."""

REWRITE_USER_TABLE = """Write the step-by-step analytical reasoning for the CTI task below, leading from the technique named in the question to the final mitigation JSON.

=== Task instructions ===
{instructions}

=== Task input ===
{task_input}

=== Reference ATT&CK Enterprise 17.1 facts ===
{facts}

=== Mitigations to derive ===
{gold_json}

Requirements:
1. Structure the reasoning clearly in plain prose:
   - First, unpack the named MITRE ATT&CK technique (and parent technique, if it is a sub-technique), its tactics, target platforms, operational execution mechanics, and primary defensive choke points.
   - Second, analyze each applicable mitigation in depth (citing its exact Mxxxx ID and official name): explain its underlying control mechanism, exactly how it disrupts or limits this technique, and practical deployment scope, prerequisites, or operational trade-offs.
   - Third, briefly note why other broad defensive categories do not directly map to this technique in ATT&CK Enterprise, without mentioning any other Mxxxx IDs.
   - Finally, summarize why the exact mitigation set follows from the analysis.
2. Target {w_lo} to {w_hi} words of concrete, non-repetitive technical reasoning.
3. Write strictly as self-contained analyst reasoning from the task input alone. Never mention or allude to any hint, suggestion, draft, rewrite, key, expected/given/provided/target/gold answer, reference facts, or catalog excerpt.
4. Only cite Mxxxx IDs that belong to the target mitigation list above; never cite any excluded Mxxxx ID.
5. Do not invent or cite any CVE-YYYY-NNNN or CAPEC-NNN identifiers unless they appear verbatim in the task input above.
6. Use plain text only (no special chat tokens). On the very last line, output ONLY the bare JSON object {gold_json} with no code fence."""


def build_prompt(family: str, item: dict[str, Any], catalog: dict[str, Any], words: list[int]) -> list[dict[str, str]]:
    row = item["row"]
    tid = item["technique"]
    gold = item["gold"]
    sys_msg = next(m["content"] for m in row["messages"] if m["role"] == "system")
    user_msg = next(m["content"] for m in row["messages"] if m["role"] == "user")
    facts = format_catalog_facts(tid, gold, catalog)
    gold_json = row["messages"][-1]["content"]
    tpl = REWRITE_USER_TABLE if family == "table" else REWRITE_USER_SCENARIO
    content = tpl.format(
        instructions=sys_msg,
        task_input=user_msg,
        facts=facts,
        gold_json=gold_json,
        w_lo=words[0],
        w_hi=words[1],
    )
    return [{"role": "system", "content": REWRITE_SYSTEM}, {"role": "user", "content": content}]


def cmd_prepare(a: argparse.Namespace, cfg: dict) -> None:
    catalog = load_attack_catalog(cfg)
    t14_map = load_t14_tech_map(cfg) if a.family == "t14x" else {}
    items = load_family_rows(cfg, a.family, catalog, t14_map)
    fcfg = cfg["families"][a.family]
    words = a.words if a.words else fcfg["words"]
    if a.n:
        items = sorted(items, key=lambda it: sha256_text(f"v51:{cfg['seed']}:{a.family}:{it['row']['id']}"))
        items = items[: a.n]
    reqs = []
    for it in items:
        rid = f"v51rw_{a.prompt_version}::{a.family}::{it['row']['id']}"
        msgs = build_prompt(a.family, it, catalog, words)
        reqs.append(
            v5b.req(
                rid,
                f"v51_{a.family}",
                "flash_fast_nothink",
                int(fcfg["max_tokens"]),
                msgs,
                {
                    "family": a.family,
                    "orig_id": it["row"]["id"],
                    "technique": it["technique"],
                    "gold": it["gold"],
                    "prompt_version": a.prompt_version,
                },
            )
        )
    v5b.save_batch(
        cfg,
        a.name,
        reqs,
        {"family": a.family, "prompt_version": a.prompt_version, "words": words, "n_input": len(items)},
    )


def split_reply_body_and_json(text: str) -> tuple[str, dict | None]:
    """Separate final JSON object (on the last line or trailing fenced block) from prose body."""
    t = (text or "").strip()
    if not t:
        return "", None
    m_fence = re.search(r"\n```(?:json)?\s*(\{.*?\})\s*```\s*$", t, re.S)
    if m_fence:
        body = t[: m_fence.start()].strip()
        return body, v5b.strict_json(m_fence.group(1))
    lines = t.splitlines()
    last = lines[-1].strip().strip("`")
    parsed = v5b.strict_json(last)
    if parsed is not None:
        body = "\n".join(lines[:-1]).strip()
        return body, parsed
    return t, None


def load_v51_heldout(cfg: dict) -> tuple[set[str], set[str]]:
    d = json.loads(Path(cfg["inputs"]["heldout"]).read_text(encoding="utf-8"))
    cves = {c.upper() for c in d["held_out_cves"]}
    capecs = {c.upper() for c in d["capec_test_split"]}
    for p in sorted(glob.glob(cfg["inputs"]["benchmark_v2_glob"])):
        text = Path(p).read_text(encoding="utf-8")
        cves |= {m.upper() for m in v5b.CVE_RE.findall(text)}
        capecs |= {m.upper() for m in v5b.CAPEC_RE.findall(text)}
    return cves, capecs


def misnamed_mitigation(body: str, gold: list[str], mitigations: dict[str, dict[str, Any]]) -> str | None:
    """Detect if any Mxxxx in body is immediately followed by a different mitigation's official name."""
    gold_set = set(gold)
    for mid in gold_set:
        own_name = mitigations[mid]["name"].lower()
        for m in re.finditer(rf"\b{mid}\b[\s:(\[-]+([A-Za-z][A-Za-z0-9 /\-]{5,60})", body):
            following = m.group(1).lower()
            for other_id, info in mitigations.items():
                if other_id == mid:
                    continue
                oname = info["name"].lower()
                if len(oname) >= 8 and oname not in own_name and own_name not in oname:
                    if following.startswith(oname):
                        return f"{mid} labelled as {other_id} {info['name']}"
    return None


def cmd_assemble(a: argparse.Namespace, cfg: dict) -> None:
    od = Path(cfg["out_dir"])
    outdir = od / f"rows_{a.family}_{a.tag}"
    if outdir.exists():
        raise SystemExit(f"{outdir} exists; outputs are never overwritten")

    catalog = load_attack_catalog(cfg)
    t14_map = load_t14_tech_map(cfg) if a.family == "t14x" else {}
    orig_items = {it["row"]["id"]: it for it in load_family_rows(cfg, a.family, catalog, t14_map)}
    reqs = v5b.batch_rows(cfg, a.batch)
    reps = v5b.replies(cfg, [a.batch])
    cves, capecs = load_v51_heldout(cfg)
    fcfg = cfg["families"][a.family]
    min_chars = int(fcfg.get("min_chars", 2000))

    stats = collections.Counter()
    kept: list[dict] = []
    meta_rows: list[dict] = []
    dropped_rows: list[dict] = []

    def drop(rq: dict, reason: str, detail: str = "") -> None:
        stats[reason] += 1
        dropped_rows.append({"id": rq["id"], "orig_id": rq["meta"]["orig_id"], "reason": reason, "detail": detail})

    for rq in reqs:
        stats["requests"] += 1
        orig_id = rq["meta"]["orig_id"]
        orig_entry = orig_items[orig_id]
        orig = orig_entry["row"]
        gold = orig_entry["gold"]
        rep = reps.get(rq["id"])
        if rep is None:
            drop(rq, "no_reply")
            continue
        if rep.get("finish_reason") != "stop":
            drop(rq, f"finish_{rep.get('finish_reason')}")
            continue

        body, ans_obj = split_reply_body_and_json(rep.get("content") or "")
        if not isinstance(ans_obj, dict) or set(ans_obj.keys()) != {"mitigations"}:
            drop(rq, "unparsed_final_json")
            continue
        ok, _ = v5b.rms_ok(json.dumps(ans_obj), {"mitigations": gold})
        if not ok:
            drop(rq, "wrong_final_json", json.dumps(ans_obj))
            continue
        if any(m in body for m in v5b.TEMPLATE_MARKERS):
            drop(rq, "template_marker")
            continue
        m_leak = LEAK_RE.search(body)
        if m_leak:
            drop(rq, "leak_mention", m_leak.group(0))
            continue

        embedded_json_bad = False
        for jm in re.finditer(r'\{\s*"mitigations"\s*:\s*\[[^\]]*\]\s*\}', body):
            if not v5b.rms_ok(jm.group(0), {"mitigations": gold})[0]:
                embedded_json_bad = True
                break
        if embedded_json_bad:
            drop(rq, "embedded_json_mismatch")
            continue

        cited = set(MIT_ID_RE.findall(body))
        if cited != set(gold):
            missing = sorted(set(gold) - cited)
            extra = sorted(cited - set(gold))
            drop(rq, "m_id_mismatch", f"missing={missing} extra={extra}")
            continue

        misname = misnamed_mitigation(body, gold, catalog["mitigations"])
        if misname:
            drop(rq, "misnamed_mitigation", misname)
            continue

        if len(body) < min_chars:
            drop(rq, "too_short", f"chars={len(body)}")
            continue

        new_row = {
            "id": orig["id"],
            "task": orig["task"],
            "source": f"teacher_v51_{a.family}_{rep['provider']}",
            "sample_idx": orig["sample_idx"],
            "messages": [
                orig["messages"][0],
                orig["messages"][1],
                {
                    "role": "assistant",
                    "content": orig["messages"][2]["content"],
                    "reasoning": body,
                },
            ],
        }
        # Strict byte-identity checks for untouched fields
        assert new_row["id"] == orig["id"]
        assert new_row["task"] == orig["task"]
        assert new_row["sample_idx"] == orig["sample_idx"]
        assert new_row["messages"][0] == orig["messages"][0]
        assert new_row["messages"][1] == orig["messages"][1]
        assert new_row["messages"][2]["content"] == orig["messages"][2]["content"]
        assert list(new_row.keys()) == ["id", "task", "source", "sample_idx", "messages"]

        size = sum(len(x["content"] or "") + len(x["reasoning"] or "") for x in new_row["messages"])
        if size > v5b.MAX_ROW_CHARS:
            drop(rq, "too_long", f"chars={size}")
            continue

        blob = "\n".join((x["content"] or "") + "\n" + (x["reasoning"] or "") for x in new_row["messages"])
        hh = v5b.heldout_hit(blob, cves, capecs)
        if hh:
            drop(rq, f"dropped_{hh}")
            continue

        stats["kept"] += 1
        kept.append(new_row)
        meta_rows.append(
            {
                "id": new_row["id"],
                "req_id": rq["id"],
                "family": a.family,
                "technique": orig_entry["technique"],
                "provider": rep["provider"],
                "cost_usd": rep.get("cost_usd"),
                "usage": rep.get("usage"),
                "chars": len(body),
                "words": len(body.split()),
            }
        )

    outdir.mkdir(parents=True, exist_ok=False)
    v5b.write_jsonl(outdir / fcfg["out"], kept)
    v5b.write_jsonl(outdir / "rows_meta.jsonl", meta_rows)
    v5b.write_jsonl(outdir / "dropped.jsonl", dropped_rows)
    report = {
        "family": a.family,
        "batch": a.batch,
        "tag": a.tag,
        "stats": dict(stats),
        "by_provider": dict(collections.Counter(r["provider"] for r in meta_rows)),
    }
    (outdir / "assemble_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)


def v51_body_text(user: str) -> str:
    """Strip fixed prompt scaffolds so TextIndex checks only the item-specific body."""
    t = user
    t = t.replace('Output JSON format: {"mitigations": ["Mxxxx"]}\n\n', "")
    t = t.replace('\n\nReply format: {"mitigations": ["Mxxxx"]}', "")
    if t.startswith("Attack scenario:\n"):
        t = t[len("Attack scenario:\n") :]
    if t.startswith("Procedure example:\n"):
        t = t[len("Procedure example:\n") :]
    return t.strip()


def against_files(cfg: dict) -> list[str]:
    files: list[str] = []
    for key in ("benchmarks_glob", "test_glob", "benchmark_v2_glob"):
        hits = sorted(glob.glob(cfg["inputs"][key]))
        if not hits:
            raise FileNotFoundError(f"no files matched {key}: {cfg['inputs'][key]}")
        files.extend(hits)
    return sorted(set(files))


def cmd_decontam(a: argparse.Namespace, cfg: dict) -> None:
    import numpy as np
    import scaleup_build_t20_t21 as tt
    import stage4_assemble_sft as s4a
    from cybercti.data.dedup import read_removed_rows, run_dedup

    od = Path(cfg["out_dir"])
    fcfg = cfg["families"][a.family]
    out_name = fcfg["out"]
    src_path = od / f"rows_{a.family}_{a.tag}" / out_name
    work = od / f"decontam_{a.family}_{a.tag}"
    if work.exists():
        raise SystemExit(f"{work} exists; outputs are never overwritten")

    final_dir = od / "final_v51"
    final_out = final_dir / out_name
    if a.publish and final_out.exists():
        raise SystemExit(f"{final_out} exists; refusing to overwrite")

    rows = api.read_jsonl(src_path)
    against = against_files(cfg)
    work.mkdir(parents=True, exist_ok=False)

    items = [v5b.row_item(r, a.family) for r in rows]
    ipath = work / f"{a.family}.items.jsonl"
    v5b.write_jsonl(ipath, items)

    ddir = work / "dedup_all"
    run_dedup(
        train_patterns=[str(ipath)],
        against_patterns=against,
        out_dir=ddir,
        workers=a.workers,
        seed=int(cfg["seed"]),
    )
    dd_removed = {r["id"]: r for r in read_removed_rows(ddir)}

    tindex = tt.TextIndex()
    for s, text in tt.iter_item_texts([Path(p) for p in against]):
        tindex.add(text, s, exact=False)
    tindex.freeze()

    against_ngrams = s4a.Against(against)

    rem: dict[str, dict[str, Any]] = {}
    for rid, r in dd_removed.items():
        rem[rid] = {
            "id": rid,
            "check": "dedup_module",
            "reason": r.get("reason"),
            "matched": r.get("matched_id") or r.get("against_id"),
        }

    for r in rows:
        rid = r["id"]
        if rid in rem:
            continue
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        hit = tindex.hit(v51_body_text(user))
        if hit:
            rem[rid] = {"id": rid, "check": "t20_text_index", "reason": hit[0], "matched": hit[1]}
            continue

        # Check new reasoning 13-grams (excluding 13-grams copied from its own prompt)
        rsn = r["messages"][-1]["reasoning"] or ""
        user_g = s4a.ngrams(user)
        rsn_g = s4a.ngrams(rsn)
        if len(user_g):
            rsn_g = rsn_g[~np.isin(rsn_g, user_g)]
        hits_g = against_ngrams.lookup(rsn_g)
        if hits_g:
            rem[rid] = {
                "id": rid,
                "check": "reasoning_ngram13",
                "reason": "ngram13",
                "matched": sorted(set(hits_g.values()))[0],
                "spans": s4a.shared_spans(rsn, set(hits_g)),
            }

    keep = [r for r in rows if r["id"] not in rem]
    clean_dir = work / "clean"
    clean_dir.mkdir(parents=True, exist_ok=False)
    v5b.write_jsonl(clean_dir / out_name, keep)
    v5b.write_jsonl(work / "removed.jsonl", list(rem.values()))

    report = {
        "family": a.family,
        "tag": a.tag,
        "against_file_count": len(against),
        "rows_in": len(rows),
        "removed": len(rem),
        "rows_out": len(keep),
        "by_check": dict(collections.Counter(f"{v['check']}:{v['reason']}" for v in rem.values())),
    }
    (work / "decontam_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    if a.publish:
        final_dir.mkdir(parents=True, exist_ok=True)
        v5b.write_jsonl(final_out, keep)
        digest = api.sha256_file(final_out)
        (final_dir / f"{out_name}.sha256").write_text(f"{digest}  {out_name}\n", encoding="utf-8")
        report["published_path"] = str(final_out)
        report["published_sha256"] = digest
        (work / "decontam_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(json.dumps(report, indent=1), flush=True)


def percentile(sorted_vals: list[int], q: float) -> int:
    if not sorted_vals:
        return 0
    idx = int(round(q * (len(sorted_vals) - 1)))
    return sorted_vals[idx]


def measure_tokens(rows: list[dict], tok: Any) -> dict[str, Any]:
    rsn_lens: list[int] = []
    tot_lens: list[int] = []
    for r in rows:
        msgs = r["messages"]
        rsn = msgs[-1].get("reasoning") or ""
        rsn_n = len(tok.encode(rsn, add_special_tokens=False))
        rsn_lens.append(rsn_n)
        tot_n = 0
        for m in msgs:
            if m.get("content"):
                tot_n += len(tok.encode(m["content"], add_special_tokens=False))
            if m.get("reasoning"):
                tot_n += len(tok.encode(m["reasoning"], add_special_tokens=False))
        tot_lens.append(tot_n)
    rsn_s = sorted(rsn_lens)
    tot_s = sorted(tot_lens)
    return {
        "rows": len(rows),
        "reasoning": {
            "min": rsn_s[0] if rsn_s else 0,
            "p10": percentile(rsn_s, 0.10),
            "p25": percentile(rsn_s, 0.25),
            "p50": percentile(rsn_s, 0.50),
            "p75": percentile(rsn_s, 0.75),
            "p90": percentile(rsn_s, 0.90),
            "max": rsn_s[-1] if rsn_s else 0,
            "mean": round(sum(rsn_s) / max(1, len(rsn_s)), 1),
            "under_200": sum(1 for x in rsn_s if x < 200),
        },
        "total_row": {
            "p50": percentile(tot_s, 0.50),
            "p90": percentile(tot_s, 0.90),
            "max": tot_s[-1] if tot_s else 0,
            "over_15500": sum(1 for x in tot_s if x > 15500),
            "over_16384": sum(1 for x in tot_s if x > 16384),
        },
    }


def cmd_tokens(a: argparse.Namespace, cfg: dict) -> None:
    from transformers import AutoTokenizer

    fcfg = cfg["families"][a.family]
    od = Path(cfg["out_dir"])
    before_rows = api.read_jsonl(Path(fcfg["file"]))
    sf = fcfg.get("source_filter")
    if sf:
        before_rows = [r for r in before_rows if r.get("source") == sf]

    if a.after:
        after_path = Path(a.after)
    elif a.published:
        after_path = od / "final_v51" / fcfg["out"]
    else:
        after_path = od / f"decontam_{a.family}_{a.tag}" / "clean" / fcfg["out"]
    after_rows = api.read_jsonl(after_path)
    after_ids = {r["id"] for r in after_rows}
    before_matched = [r for r in before_rows if r["id"] in after_ids]

    tok = AutoTokenizer.from_pretrained(cfg["inputs"]["tokenizer"])
    res = {
        "family": a.family,
        "after_path": str(after_path),
        "before_all": measure_tokens(before_rows, tok),
        "before_matched_ids": measure_tokens(before_matched, tok),
        "after": measure_tokens(after_rows, tok),
    }
    if a.out:
        v5b.new_file(Path(a.out)).write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1), flush=True)


def cmd_finalize(a: argparse.Namespace, cfg: dict) -> None:
    od = Path(cfg["out_dir"])
    final_dir = od / "final_v51"
    if not final_dir.exists():
        raise SystemExit(f"{final_dir} missing")

    files_info = {}
    sum_lines = []
    for family, fcfg in cfg["families"].items():
        fpath = final_dir / fcfg["out"]
        if not fpath.exists():
            raise SystemExit(f"missing final file: {fpath}")
        rows = api.read_jsonl(fpath)
        orig_rows = api.read_jsonl(Path(fcfg["file"]))
        if fcfg.get("source_filter"):
            orig_rows = [r for r in orig_rows if r.get("source") == fcfg["source_filter"]]
        orig_by_id = {r["id"]: r for r in orig_rows}
        seen = set()
        for r in rows:
            assert list(r.keys()) == ["id", "task", "source", "sample_idx", "messages"], f"bad keys {r['id']}"
            assert r["id"] not in seen, f"duplicate id {r['id']}"
            seen.add(r["id"])
            orig = orig_by_id[r["id"]]
            assert r["task"] == orig["task"]
            assert r["sample_idx"] == orig["sample_idx"]
            assert r["messages"][0] == orig["messages"][0]
            assert r["messages"][1] == orig["messages"][1]
            assert r["messages"][2]["content"] == orig["messages"][2]["content"]
            assert r["messages"][2]["reasoning"] and r["messages"][2]["reasoning"].strip()
        digest = api.sha256_file(fpath)
        sum_lines.append(f"{digest}  {fcfg['out']}")
        files_info[family] = {
            "file": fcfg["out"],
            "path": str(fpath),
            "rows": len(rows),
            "input_rows": len(orig_rows),
            "sha256": digest,
            "by_source": dict(collections.Counter(r["source"] for r in rows)),
        }

    costs = v5b.batch_costs(cfg)
    bt_tot, bt_own = api.provider_spent(cfg, "baseten")
    mi_tot, mi_own = api.provider_spent(cfg, "mistral")
    bt_list = sum(
        (d["prompt_tokens"] * 0.6 + d["completion_tokens"] * 2.4) / 1e6
        for k, d in costs.items()
        if k.startswith("baseten:")
    )
    ledger = {
        "baseten": {
            "ledger_total_usd": round(bt_tot, 4),
            "ledger_before_this_build_usd": round(bt_tot - bt_own, 4),
            "this_build_ledger_usd": round(bt_own, 4),
            "cap_usd": cfg["providers"]["baseten"]["cap_usd"],
            "this_build_list_price_usd": round(bt_list, 4),
            "this_build_estimated_real_credit_usd": round(bt_own / 1.333, 2),
        },
        "mistral": {
            "ledger_total_usd": round(mi_tot, 4),
            "ledger_before_this_build_usd": round(mi_tot - mi_own, 4),
            "this_build_usd": round(mi_own, 4),
            "cap_usd": cfg["providers"]["mistral"]["cap_usd"],
        },
        "per_batch": costs,
    }
    commit, dirty = api.git_info()
    report = {
        "title": "v5.1 explanation rewrite rows (Dec 11)",
        "git_commit": commit,
        "git_dirty": dirty,
        "config": cfg["_path"],
        "config_sha256": api.sha256_file(Path(cfg["_path"])),
        "teacher": "deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT, flash_fast_nothink)",
        "files": files_info,
        "cost": {k: v for k, v in ledger.items() if k != "per_batch"},
    }
    v5b.new_file(final_dir / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")
    v5b.new_file(od / "cost_ledger.json").write_text(json.dumps(ledger, indent=1) + "\n", encoding="utf-8")
    v5b.new_file(od / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "assemble", "decontam", "tokens", "finalize"])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--family", choices=["rms", "t14x", "table"], default="rms")
    ap.add_argument("--name", default="")
    ap.add_argument("--batch", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--words", type=int, nargs=2, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--publish", action="store_true")
    ap.add_argument("--published", action="store_true")
    ap.add_argument("--after", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    cfg = api.load_cfg(a.config)
    {
        "prepare": cmd_prepare,
        "assemble": cmd_assemble,
        "decontam": cmd_decontam,
        "tokens": cmd_tokens,
        "finalize": cmd_finalize,
    }[a.command](a, cfg)


if __name__ == "__main__":
    main()
