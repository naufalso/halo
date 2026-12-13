"""v5.1n NER reasoning rewrites (Dec 11): teacher-hinted reasoning for the 1,322 v5.1n NER rows.

Replaces the template reasoning of outputs/scaleup/v5_rows/ner_v51/ner_v51.jsonl (989 rows: CyNER 957,
AZERG native 32) and ner_v51_cc_by_sa.jsonl (333 AZERG AnnoCTRPlus rows, kept in their own output file)
with step-by-step analyst reasoning from DeepSeek-V4.1-Flash-1017 on Mistral (plain mode,
flash_fast_nothink, reasoning_effort "none"). System message, user message and the final gold JSON answer
stay byte-identical to the inputs; only the assistant reasoning changes and source becomes
teacher_ner_v51_mistral. All new reasoning text comes from the teacher through the API.

Usage (always via scripts/v51n_run.sh on a Slurm prod node):
    scripts/v51n_run.sh rewrite prepare --batch ner_pilot --pilot 1
    scripts/v51n_run.sh api --batch ner_pilot --provider mistral --run-budget 8
    scripts/v51n_run.sh rewrite assemble --batch ner_pilot --tag pilot1
    scripts/v51n_run.sh rewrite decontam --tag pilot1
    scripts/v51n_run.sh rewrite prepare --batch ner_full
    scripts/v51n_run.sh api --batch ner_full --provider mistral --run-budget 8
    scripts/v51n_run.sh rewrite assemble --batch ner_full --tag full
    scripts/v51n_run.sh rewrite decontam --tag full
    scripts/v51n_run.sh rewrite finalize --tag full --publish
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import v5_teacher_api as api  # noqa: E402
import v5_teacher_build as v5b  # noqa: E402
from v51_rewrite import (  # noqa: E402
    against_files,
    load_v51_heldout,
    percentile,
    sha256_text,
    split_reply_body_and_json,
)

DEFAULT_CONFIG = ROOT / "configs" / "v51n_teacher.yaml"
PUBLISH_DIR = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup/v5_rows/ner_v51_teacher")
NEW_SOURCE = "teacher_ner_v51_mistral"

# Leak regex: the teacher must never echo the prompt label ("Entities to derive") or admit an
# external answer/key/hint. "key" only in answer-key style phrases so ordinary CTI prose
# ("encryption key", "public key") is not flagged.
NER_LEAK_RE = re.compile(
    r"\bentities\s+to\s+derive\b|"
    r"\b(?:given|provided|expected|target|gold|reference)\s+(?:answer|entities|entity\s+list|labels?|solution)\b|"
    r"\b(?:answer|solution|grading|labelling|labeling)\s+key\b|"
    r"\bthe\s+key\s+(?:is|to)\b|"
    r"\bhint(?:s|ed|ing)?\b|"
    r"\bgold\b|"
    r"\bannotation(?:s|ed|ing)?\b",
    re.I,
)

# A pair of a quoted span and a listed entity type on one line, e.g. - "VPNFilter" is a TOOL.
# A negation marker between the quoted span and the type token means the pair is not asserted
# (near-miss discussion like "not an Indicator").
NEG_BETWEEN = re.compile(
    r"\b(not|no|never|without|n't|cannot|can't|isn't|aren't|doesn't|don't|does not|do not|"
    r"exclude[sd]?|excluded|rather|instead|nor|neither)\b",
    re.I,
)

# Empty-gold rows must conclude that no span qualifies as an entity.
EMPTY_CONCL_RE = re.compile(
    r"\bno\s+(?:named\s+)?entit(?:y|ies)\b|"
    r"\bentit(?:y|ies)\b[^\n.]{0,80}\b(?:none|empty|zero|no)\b|"
    r"\bno\s+span[^\n.]{0,100}\b(?:qualif|match|count|is\s+label)",
    re.I,
)

NER_SYSTEM = (
    "You are an expert cyber threat intelligence analyst performing named entity recognition. "
    "You write step-by-step analytical reasoning that derives the exact entity list from the text alone, "
    "and you end with the final JSON object alone on the last line."
)

NER_USER = """Write the step-by-step analytical reasoning for the named entity recognition task below, leading from the task input to the final entity JSON.

=== Task instructions ===
{instructions}

=== Task input ===
{task_input}

=== Entities to derive ===
{gold_json}

Requirements:
1. Read the text carefully and consider the candidate spans one by one, in the order they appear.
2. For every entity above, write one bullet line that starts with its exact quoted span and its type in the exact capitalization of the type list, for example: - "Example" (TYPE): explanation. Then explain in detail why that span fits that type under the entity type list given in the task input. On a bullet line for an entity, name no other type from the list.
3. Also discuss the plausible near-misses (generic nouns, file names, product or brand mentions, and similar): say why each is not an entity. When you discuss a near-miss, do not put its quoted span and any entity type on the same line.
4. Where a label may look unusual for the span (for example a protocol or a legitimate tool carrying a label that is not the first thing one would expect), explain it as a rule of this type scheme: what the scheme counts under that type. Present it as how the type is defined here, never as a claim that is false about the real world, and never as something given to you.
5. If no span in the text qualifies, conclude explicitly that the text contains no entities and that the final list is empty.
6. Target {w_lo} to {w_hi} words of concrete, non-repetitive reasoning.
7. Write strictly as self-contained analyst reasoning from the task input alone. Never mention or allude to any hint, suggestion, draft, rewrite, key, expected, given, provided or target answer, the list above, or any external annotation or labelling.
8. Use plain text only (no special chat tokens). On the very last line, output ONLY the bare JSON object {gold_json} with no code fence."""


def canon_span(s: str) -> str:
    """Canonical span form for pair matching: lowercase, punctuation collapsed to spaces."""
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _negated_before(line: str, start: int, type_start: int) -> bool:
    """True when a negation between the span and the type token is not separated from the type
    by a sentence boundary (so "not an Indicator, Malware, ..." negates the whole list, while
    "... is not rendered as a link. The scheme counts under Indicator" does not negate)."""
    seg = line[start:type_start]
    for nm in NEG_BETWEEN.finditer(seg):
        if not re.search(r"[.;]\s|\n", seg[nm.end() :]):
            return True
    return False


# Typing cue in the ~20 chars right before a type token, marking an assertion like
# `- "span" (TYPE):`, `"span" is a TYPE`, `counts under TYPE`, `typed TYPE`.
CUE_RE = re.compile(
    r"(?:as an|as a|is an|is a|are a|type|types|fit|fits|qualif\w+|label\w*|classif\w+|"
    r"under|typed|falls? to|:)\s*\(?\s*$",
    re.I,
)


def extract_pairs(body: str, types: list[str], strict: bool = False, text_canon: str = "") -> set[tuple[str, str]]:
    """Quoted-span + listed-type pairs on a line. Lenient mode (check b): type token anywhere
    after the quoted span on the same line, not negated. Strict mode (check c): the type token
    must sit within 80 chars after the span with a typing cue right before it, in the exact case
    of the type list, and not negated, so definitional or hypothetical prose ("Malware is
    defined as ...", "would qualify under Malware") is not an assertion. Quoted spans longer
    than 90 chars or 12 words, or equal to the whole input text, are not entity-span candidates."""
    alts = sorted({t for t in types}, key=len, reverse=True)
    type_pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in alts) + r")\b", 0 if strict else re.I)
    span_pat = re.compile(r"[\"'“‘]([^\"'”’\n]{1,100})[\"'”’`]")
    pairs: set[tuple[str, str]] = set()
    for line in body.splitlines():
        for sm in span_pat.finditer(line):
            span = canon_span(sm.group(1))
            if not span or len(span) > 90 or len(span.split()) > 12 or span == text_canon:
                continue
            for tm in type_pat.finditer(line, sm.end()):
                if _negated_before(line, sm.end(), tm.start()):
                    continue
                if strict:
                    if tm.start() - sm.end() > 80:
                        continue
                    if not CUE_RE.search(line[max(sm.end(), tm.start() - 20) : tm.start()]):
                        continue
                pairs.add((span, tm.group(1).upper()))
    return pairs


def gold_pair_in_body(body: str, span: str, typ: str, types: list[str]) -> bool:
    """Check (b) fallback: the gold span appears unquoted on a line with its gold type after it."""
    lit = re.sub(r"\s+", r"\\s+", re.escape(span.strip()))
    type_pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(types, key=len, reverse=True)) + r")\b", re.I)
    for line in body.splitlines():
        for sm in re.finditer(lit, line, re.I):
            for tm in type_pat.finditer(line, sm.end()):
                if tm.group(1).upper() == typ.upper() and not _negated_before(line, sm.end(), tm.start()):
                    return True
    return False


def load_ner_items(cfg: dict, family: str) -> list[dict[str, Any]]:
    fcfg = cfg["families"][family]
    rows = api.read_jsonl(Path(fcfg["file"]))
    items = []
    for r in rows:
        sys_msg = next(m["content"] for m in r["messages"] if m["role"] == "system")
        user_msg = next(m["content"] for m in r["messages"] if m["role"] == "user")
        ans_obj = v5b.strict_json(r["messages"][-1]["content"])
        if not isinstance(ans_obj, dict) or not isinstance(ans_obj.get("entities"), list):
            raise ValueError(f"bad assistant content for {r['id']}")
        gold = [(str(e["text"]), str(e["type"])) for e in ans_obj["entities"]]
        types_line = user_msg.split("\n", 1)[0]
        types = [t.strip() for t in types_line.replace("Entity types:", "").split(",") if t.strip()]
        text = user_msg.partition("\nText:\n")[2]
        items.append(
            {
                "row": r,
                "system": sys_msg,
                "user": user_msg,
                "gold": gold,
                "types": types,
                "text": text,
                "empty": not gold,
                "stratum": stratum_of(r["id"]),
            }
        )
    return items


def stratum_of(rid: str) -> str:
    if rid.startswith("t20_v51_cyner_train"):
        return "cyner_train"
    if rid.startswith("t20_v51_cyner_valid"):
        return "cyner_valid"
    if rid.startswith("t20_v51_azerg_train"):
        return "azerg_native"
    if rid.startswith("t20_v51_azerg_annoctrplus"):
        return "annoctrplus"
    return "other"


def word_targets(text: str) -> tuple[int, int]:
    tw = len(text.split())
    if tw <= 90:  # single sentences (CyNER)
        return 200, 450
    return 300, 700  # longer AZERG passages


def build_prompt(item: dict[str, Any]) -> tuple[list[dict[str, str]], list[int]]:
    w_lo, w_hi = word_targets(item["text"])
    gold_json = json.dumps({"entities": [{"text": t, "type": y} for t, y in item["gold"]]}, ensure_ascii=False)
    content = NER_USER.format(
        instructions=item["system"],
        task_input=item["user"],
        gold_json=gold_json,
        w_lo=w_lo,
        w_hi=w_hi,
    )
    return [{"role": "system", "content": NER_SYSTEM}, {"role": "user", "content": content}], [w_lo, w_hi]


# Pilot: 40 rows covering all three sources (CyNER train/valid, AZERG native, AnnoCTRPlus),
# at least 6 empty-gold rows, and the "VPNFilter is a multi-stage" CC-BY-SA row, all chosen by stable hash.
PILOT_PLAN = {"cyner_train": 16, "cyner_valid": 8, "azerg_native": 8, "annoctrplus": 8}
PILOT_EMPTY = 6
FORCED_PILOT_IDS = {"t20_v51_azerg_annoctrplus_train-0004"}  # text starts "VPNFilter is a multi-stage"


def pilot_select(all_items: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    def key(it: dict) -> str:
        return sha256_text(f"v51n:{seed}:{it['row']['id']}")

    by_stratum: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for it in all_items:
        by_stratum[it["stratum"]].append(it)
    for v in by_stratum.values():
        v.sort(key=key)

    picked: list[dict[str, Any]] = []
    empty_pool = [it for it in by_stratum["cyner_train"] if it["empty"]]
    nonempty_pool = [it for it in by_stratum["cyner_train"] if not it["empty"]]
    picked += empty_pool[:PILOT_EMPTY]
    picked += [it for it in nonempty_pool if it not in picked][: PILOT_PLAN["cyner_train"] - PILOT_EMPTY]
    for st in ("cyner_valid", "azerg_native"):
        picked += by_stratum[st][: PILOT_PLAN[st]]
    cc = [it for it in by_stratum["annoctrplus"] if it["row"]["id"] not in FORCED_PILOT_IDS]
    picked += cc[: PILOT_PLAN["annoctrplus"] - len(FORCED_PILOT_IDS)]
    picked += [it for it in by_stratum["annoctrplus"] if it["row"]["id"] in FORCED_PILOT_IDS]
    picked.sort(key=key)
    return picked


def has_bracket_junk(gold: list[tuple[str, str]]) -> bool:
    """Coordinator filter (Dec 11 pilot review): drop rows whose gold has any span starting with
    ']' or '[' (CyNER tokenisation junk such as '] it' or '] top/'). Spans that only END in
    '[ .' (defanged convention, e.g. 'mmsprivate [ .') are kept."""
    return any(t.startswith("]") or t.startswith("[") for t, _ in gold)


def cmd_prepare(a: argparse.Namespace, cfg: dict) -> None:
    all_items: list[dict[str, Any]] = []
    for family in cfg["families"]:
        for it in load_ner_items(cfg, family):
            it["family"] = family
            all_items.append(it)
    # Coordinator filter applied to the inputs before any API call.
    junk = [it for it in all_items if has_bracket_junk(it["gold"])]
    all_items = [it for it in all_items if not has_bracket_junk(it["gold"])]
    junk_note = {
        "batch": a.batch,
        "pilot": bool(a.pilot),
        "rows_total": len(all_items) + len(junk),
        "rows_filtered_bracket_junk": len(junk),
        "by_stratum": dict(collections.Counter(it["stratum"] for it in junk)),
        "by_family": dict(collections.Counter(it["family"] for it in junk)),
    }
    with open(Path(cfg["out_dir"]) / "bracket_junk_filter.jsonl", "a", encoding="utf-8") as fo:
        fo.write(json.dumps(junk_note) + "\n")
    v5b.write_jsonl(
        Path(cfg["out_dir"]) / "batches" / f"{a.batch}.bracket_junk.jsonl",
        [{"id": it["row"]["id"], "family": it["family"], "stratum": it["stratum"],
          "spans": [t for t, _ in it["gold"] if t.startswith("]") or t.startswith("[")]} for it in junk],
    ) if junk else None
    if a.pilot:
        items = pilot_select(all_items, int(cfg["seed"]))
    else:
        items = sorted(all_items, key=lambda it: sha256_text(f"v51n:{cfg['seed']}:{it['row']['id']}"))
    if a.n:
        items = items[: a.n]
    reqs = []
    for it in items:
        rid = f"v51n_{a.prompt_version}::{it['family']}::{it['row']['id']}"
        msgs, words = build_prompt(it)
        reqs.append(
            v5b.req(
                rid,
                f"v51n_{it['family']}",
                "flash_fast_nothink",
                int(cfg["families"][it["family"]]["max_tokens"]),
                msgs,
                {
                    "family": it["family"],
                    "orig_id": it["row"]["id"],
                    "gold": it["gold"],
                    "types": it["types"],
                    "empty": it["empty"],
                    "stratum": it["stratum"],
                    "words": words,
                    "pilot": bool(a.pilot),
                    "prompt_version": a.prompt_version,
                },
            )
        )
    v5b.save_batch(
        cfg,
        a.batch,
        reqs,
        {
            "pilot": bool(a.pilot),
            "prompt_version": a.prompt_version,
            "n_input": len(items),
            "rows_filtered_bracket_junk": len(junk),
            "strata": dict(collections.Counter(it["stratum"] for it in items)),
            "empty": sum(1 for it in items if it["empty"]),
        },
    )


def ner_set_ok(ans_obj: Any, gold: list[tuple[str, str]]) -> bool:
    """Check (a): final JSON parses and equals the gold entity set exactly (NER F1 1.0)."""
    if not isinstance(ans_obj, dict) or set(ans_obj.keys()) != {"entities"}:
        return False
    ents = ans_obj["entities"]
    if not isinstance(ents, list):
        return False
    try:
        got = sorted((str(e["text"]), str(e["type"])) for e in ents)
    except (KeyError, TypeError):
        return False
    return got == sorted(gold)


def cmd_assemble(a: argparse.Namespace, cfg: dict) -> None:
    od = Path(cfg["out_dir"])
    outdir = od / f"rows_{a.tag}"
    if outdir.exists():
        raise SystemExit(f"{outdir} exists; outputs are never overwritten")

    items_by_req: dict[str, dict[str, Any]] = {}
    for family in cfg["families"]:
        for it in load_ner_items(cfg, family):
            it["family"] = family
            items_by_req[f"v51n_{a.prompt_version}::{family}::{it['row']['id']}"] = it

    reqs = v5b.batch_rows(cfg, a.batch)
    reps = v5b.replies(cfg, [a.batch] + a.also)
    cves, capecs = load_v51_heldout(cfg)

    stats = collections.Counter()
    kept: dict[str, list[dict]] = {f: [] for f in cfg["families"]}
    meta_rows: list[dict] = []
    dropped_rows: list[dict] = []

    def drop(rq: dict, reason: str, detail: str = "") -> None:
        stats[reason] += 1
        dropped_rows.append(
            {"id": rq["id"], "orig_id": rq["meta"]["orig_id"], "family": rq["meta"]["family"],
             "reason": reason, "detail": detail}
        )

    for rq in reqs:
        stats["requests"] += 1
        it = items_by_req[rq["id"]]
        orig = it["row"]
        gold = it["gold"]
        types = it["types"]
        rep = reps.get(rq["id"])
        if rep is None:
            drop(rq, "no_reply")
            continue
        if rep.get("finish_reason") != "stop":
            drop(rq, f"finish_{rep.get('finish_reason')}")
            continue

        body, ans_obj = split_reply_body_and_json(rep.get("content") or "")
        if not ner_set_ok(ans_obj, gold):  # check (a)
            drop(rq, "wrong_final_json", json.dumps(ans_obj)[:300] if ans_obj is not None else "unparsed")
            continue
        if any(m in body for m in v5b.TEMPLATE_MARKERS):
            drop(rq, "template_marker")
            continue
        m_leak = NER_LEAK_RE.search(body)  # check (e)
        if m_leak:
            drop(rq, "leak_mention", m_leak.group(0))
            continue

        gold_pairs = {(canon_span(t), y.upper()) for t, y in gold}
        text_canon = canon_span(it["text"])
        pairs_ci = extract_pairs(body, types, strict=False, text_canon=text_canon)
        missing = sorted(gold_pairs - pairs_ci)  # check (b), with unquoted-span fallback
        missing = [
            p for p in missing
            if not gold_pair_in_body(body, next(t for t, y in gold if canon_span(t) == p[0] and y.upper() == p[1]), p[1], types)
        ]
        if missing:
            drop(rq, "missing_gold_pair", json.dumps(missing[:5]))
            continue
        pairs_strict = extract_pairs(body, types, strict=True, text_canon=text_canon)
        extra = sorted(pairs_strict - gold_pairs)  # check (c)
        if extra:
            drop(rq, "extra_entity_pair", json.dumps(extra[:5]))
            continue
        if it["empty"] and not EMPTY_CONCL_RE.search(body):  # check (d)
            drop(rq, "empty_gold_no_conclusion")
            continue

        min_chars = int(cfg["families"][it["family"]].get("min_chars", 500))
        if len(body) < min_chars:
            drop(rq, "too_short", f"chars={len(body)}")
            continue

        new_row = {
            "id": orig["id"],
            "task": orig["task"],
            "source": NEW_SOURCE,
            "sample_idx": orig["sample_idx"],
            "messages": [
                orig["messages"][0],
                orig["messages"][1],
                {"role": "assistant", "content": orig["messages"][2]["content"], "reasoning": body},
            ],
        }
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
        kept[it["family"]].append(new_row)
        meta_rows.append(
            {
                "id": new_row["id"],
                "req_id": rq["id"],
                "family": it["family"],
                "stratum": it["stratum"],
                "empty": it["empty"],
                "provider": rep["provider"],
                "cost_usd": rep.get("cost_usd"),
                "usage": rep.get("usage"),
                "chars": len(body),
                "words": len(body.split()),
            }
        )

    outdir.mkdir(parents=True, exist_ok=False)
    for family, fcfg in cfg["families"].items():
        v5b.write_jsonl(outdir / fcfg["out"], kept[family])
    v5b.write_jsonl(outdir / "rows_meta.jsonl", meta_rows)
    v5b.write_jsonl(outdir / "dropped.jsonl", dropped_rows)
    report = {
        "batch": a.batch,
        "tag": a.tag,
        "stats": dict(stats),
        "by_stratum": dict(collections.Counter(m["stratum"] for m in meta_rows)),
        "by_provider": dict(collections.Counter(r["provider"] for r in meta_rows)),
    }
    (outdir / "assemble_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)

    if a.pilot_preview:
        lines = ["# v5.1n NER pilot rows (kept after checks a-e; decontam runs separately)\n"]
        for m in meta_rows:
            row = next(r for f in cfg["families"] for r in kept[f] if r["id"] == m["id"])
            lines.append(f"## {m['id']} (stratum {m['stratum']}, empty={m['empty']}, "
                         f"{m['words']} words, {m['chars']} chars, cost {m['cost_usd']:.4f} USD)\n")
            lines.append(row["messages"][2]["reasoning"])
            lines.append("")
        Path(a.pilot_preview).parent.mkdir(parents=True, exist_ok=True)
        if Path(a.pilot_preview).exists():
            raise SystemExit(f"{a.pilot_preview} exists; outputs are never overwritten")
        Path(a.pilot_preview).write_text("\n".join(lines), encoding="utf-8")


def cmd_decontam(a: argparse.Namespace, cfg: dict) -> None:
    import numpy as np
    import stage4_assemble_sft as s4a
    from cybercti.data.dedup import read_removed_rows, run_dedup

    od = Path(cfg["out_dir"])
    work = od / f"decontam_{a.tag}"
    if work.exists():
        raise SystemExit(f"{work} exists; outputs are never overwritten")

    rows: list[dict] = []
    for family, fcfg in cfg["families"].items():
        rows += api.read_jsonl(od / f"rows_{a.tag}" / fcfg["out"])
    against = against_files(cfg)
    work.mkdir(parents=True, exist_ok=False)

    items = [v5b.row_item(r, "ner") for r in rows]
    ipath = work / "ner.items.jsonl"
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

    against_ngrams = s4a.Against(against)

    rem: dict[str, dict[str, Any]] = {}
    for rid, r in dd_removed.items():
        rem[rid] = {"id": rid, "check": "dedup_module", "reason": r.get("reason"),
                    "matched": r.get("matched_id") or r.get("against_id")}

    for r in rows:
        rid = r["id"]
        if rid in rem:
            continue
        # Check (f): 13-grams of the new reasoning, excluding 13-grams copied from its own
        # system/user prompt, against the same benchmark sets as v51_rewrite.py.
        rsn = r["messages"][-1]["reasoning"] or ""
        prompt = "\n".join(
            (m.get("content") or "") for m in r["messages"] if m["role"] in ("system", "user")
        )
        prompt_g = s4a.ngrams(prompt)
        rsn_g = s4a.ngrams(rsn)
        if len(prompt_g):
            rsn_g = rsn_g[~np.isin(rsn_g, prompt_g)]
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
    for family, fcfg in cfg["families"].items():
        v5b.write_jsonl(clean_dir / fcfg["out"], [r for r in keep if r["id"] in
                         {x["id"] for x in api.read_jsonl(od / f"rows_{a.tag}" / fcfg["out"])}])
    v5b.write_jsonl(work / "removed.jsonl", list(rem.values()))

    report = {
        "tag": a.tag,
        "against_file_count": len(against),
        "rows_in": len(rows),
        "removed": len(rem),
        "rows_out": len(keep),
        "by_check": dict(collections.Counter(f"{v['check']}:{v['reason']}" for v in rem.values())),
    }
    (work / "decontam_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)


def cmd_finalize(a: argparse.Namespace, cfg: dict) -> None:
    od = Path(cfg["out_dir"])
    clean = od / f"decontam_{a.tag}" / "clean"
    if a.publish:
        pub = PUBLISH_DIR
        if (pub / "ner_v51t.jsonl").exists():
            raise SystemExit(f"{pub} already has final files; refusing to overwrite")
        pub.mkdir(parents=True, exist_ok=True)

    files_info = {}
    sum_lines = []
    all_dropped: list[dict] = []
    for family, fcfg in cfg["families"].items():
        fpath = clean / fcfg["out"]
        rows = api.read_jsonl(fpath)
        orig_rows = api.read_jsonl(Path(fcfg["file"]))
        orig_by_id = {r["id"]: r for r in orig_rows}
        seen = set()
        lens = []
        for r in rows:
            assert list(r.keys()) == ["id", "task", "source", "sample_idx", "messages"], f"bad keys {r['id']}"
            assert r["id"] not in seen, f"duplicate id {r['id']}"
            seen.add(r["id"])
            assert r["source"] == NEW_SOURCE, f"bad source {r['id']}"
            orig = orig_by_id[r["id"]]
            assert r["task"] == orig["task"]
            assert r["sample_idx"] == orig["sample_idx"]
            assert r["messages"][0] == orig["messages"][0]
            assert r["messages"][1] == orig["messages"][1]
            assert r["messages"][2]["content"] == orig["messages"][2]["content"]
            rsn = r["messages"][2]["reasoning"]
            assert rsn and rsn.strip()
            lens.append(len(rsn))
        s = sorted(lens)
        empty = sum(1 for r in rows if '"entities": []' in r["messages"][2]["content"]
                    or '"entities":[]' in r["messages"][2]["content"])
        files_info[family] = {
            "file": fcfg["out"],
            "rows": len(rows),
            "input_rows": len(orig_rows),
            "empty_gold_rows": empty,
            "empty_gold_share": round(empty / max(1, len(rows)), 4),
            "reasoning_chars": {
                "p10": percentile(s, 0.10), "p50": percentile(s, 0.50), "p90": percentile(s, 0.90),
                "min": s[0] if s else 0, "max": s[-1] if s else 0,
            },
        }
        if a.publish:
            v5b.write_jsonl(pub / fcfg["out"], rows)
            digest = api.sha256_file(pub / fcfg["out"])
            sum_lines.append(f"{digest}  {fcfg['out']}")
            files_info[family]["sha256"] = digest
        else:
            digest = api.sha256_file(fpath)
            files_info[family]["sha256"] = digest

    dropped = api.read_jsonl(od / f"rows_{a.tag}" / "dropped.jsonl")
    removed = api.read_jsonl(od / f"decontam_{a.tag}" / "removed.jsonl")
    all_dropped = dropped + removed
    by_check = dict(collections.Counter(d["reason"] for d in all_dropped))

    mi_tot, mi_own = api.provider_spent(cfg, "mistral")
    bj_path = od / "bracket_junk_filter.jsonl"
    bj = [json.loads(l) for l in bj_path.read_text(encoding="utf-8").splitlines() if l.strip()] if bj_path.exists() else []
    bj_full = next((r for r in bj if not r.get("pilot")), None)
    stats = {
        "tag": a.tag,
        "files": files_info,
        "drops_by_check": by_check,
        "total_dropped": len(all_dropped),
        "bracket_junk_filter_full_run": bj_full,
        "mistral_ledger_total_usd": round(mi_tot, 4),
        "mistral_this_job_usd": round(mi_own, 4),
        "mistral_cap_usd": cfg["providers"]["mistral"]["cap_usd"],
    }
    (od / f"finalize_{a.tag}.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")

    if a.publish:
        v5b.write_jsonl(pub / "dropped_by_check.jsonl", all_dropped)
        v5b.new_file(pub / "SHA256SUMS").write_text("\n".join(sum_lines) + "\n", encoding="utf-8")

    print(json.dumps(stats, indent=1), flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "assemble", "decontam", "finalize"])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--batch", default="")
    ap.add_argument("--also", action="append", default=[])
    ap.add_argument("--tag", default="")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pilot-preview", default="")
    ap.add_argument("--publish", action="store_true")
    a = ap.parse_args(argv)
    cfg = api.load_cfg(a.config)
    {
        "prepare": cmd_prepare,
        "assemble": cmd_assemble,
        "decontam": cmd_decontam,
        "finalize": cmd_finalize,
    }[a.command](a, cfg)


if __name__ == "__main__":
    main()
