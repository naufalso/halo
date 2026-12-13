"""Zero-cost template rows of the weak-skill plan (docs/stages/weak_skill_data_plan.md, sections 3, 5, 9).

Builds three SFT Stage 2 row files (thinking on, template reasoning from the gold labels, no API):

1. ``annoctr_cc_by_sa_v5.jsonl``: AnnoCTR NER rows from the TRAIN split only (CC-BY-SA-4.0, own file),
   one row per unique sentence, natural empty share, the benchmark prompt format.
2. ``attack_mitigation_table_v5.jsonl``: technique to mitigations recall rows from ATT&CK Enterprise
   17.1 (three phrasings per technique, Athena RMS system prompt and reply format).
3. ``t14_procedure_extra_v5.jsonl``: extra Procedure to Mitigations (t14) rows for items without a
   v4 Stage 2 row.

Every row set passes, before it is written: ``cybercti.data.dedup`` against every file in
``data/processed/benchmarks`` and every Stage 3 ``*_test.jsonl``; for the NER rows the t20 checks of
``scripts/scaleup_build_t20_t21.py`` (text equality, shared 13-grams, shared 8 to 12 word sentences with
any NER benchmark or MINERVA AZERG/AnnoCTR passage, and the whole AnnoCTR dev file); and the held-out
CVE rule of ``scripts/scaleup_rl_v3.py`` (Rules). The final folder is created only after all checks pass.

Run on a compute node with the clean worktree as the current directory::

    PYTHONPATH=src:scripts python scripts/v5_template_rows.py --seed 42
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
SU = MAIN / "outputs/scaleup"
BENCH_DIR = MAIN / "data/processed/benchmarks"
TASKS_DIR = MAIN / "data/processed/stage3/2025-07-01/tasks"
RAW = MAIN / "data/raw"
ANNO_DIR = RAW / "scaleup/cti/annoctr_cc_by_sa"
ATTACK_17_1 = RAW / "catalogs/attack/enterprise-attack-17.1.json"
CATALOGS = RAW / "catalogs"
PASSAGES = MAIN / "outputs/stage5/eval/_data/azerg_stix/processed/passages"
V4 = SU / "sft_stage2/final/cti_traces_v4-tok25/sft_train.jsonl"
STAGE1 = SU / "sft_stage1_v3/sft_stage1.jsonl"
STAGE1_CC = SU / "sft_stage1_v3/sft_stage1_annoctr_cc_by_sa.jsonl"
OLD_S2_CC = SU / "sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl"
RLVR = SU / "rlvr_v2_final/b/rlvr_v2_items.jsonl"
RL_V3 = SU / "rl_v3/train/train_items.jsonl"
S2_POOL = SU / "sft_stage2/cti_traces/item_ids.jsonl"

T14_TARGET_EXTRA = 3000
T14_BUFFER = 400
NER_BENCH_NAME = "annoctr_ner.jsonl"

SRC_ANNOCTR = "template_gold_annoctr_cc_by_sa"
SRC_TABLE = "template_attack_table_17_1"
SRC_T14 = "template_gold_t14_extra"

RMS_SYSTEM = (
    "You are a cyber threat intelligence analyst. Recommend the appropriate MITRE ATT&CK mitigation ID(s) "
    'for the attack scenario. Return JSON with format {"mitigations": ["Mxxxx"]}.'
)
MIT_FORMAT = '{"mitigations": ["Mxxxx"]}'

TYPE_GLOSS = {
    "CLICommand/CodeSnippet": "a command, code or rule snippet",
    "CON": "a security concept or general term",
    "DATE": "a date or time expression",
    "GROUP": "a named threat actor or group",
    "LOC": "a place, country or nationality",
    "MALWARE": "a named malware family",
    "ORG": "an organization or company",
    "SECTOR": "an industry sector",
    "TACTIC": "an attacker goal or tactic phrase",
    "TECHNIQUE": "an attack technique or method",
    "TOOL": "a named tool or utility",
}

_SENT_END = re.compile(r"(?<=[.!?])\s")


def h(key: str, seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


# Reasoning templates ------------------------------------------------------------------------


def annoctr_reasoning(types: list[str], entities: list[tuple[str, str]], seed: int, key: str) -> str:
    tl = ", ".join(types)
    v = h("ar:" + key, seed) % 3
    if not entities:
        return [
            f"The allowed types are {tl}. I check the sentence for a threat group, malware family, tool, technique, "
            "tactic, organization, sector, place, date, security concept or code snippet. No span in it is labelled "
            "with one of these types, so the entity list is empty.",
            f"Types to look for: {tl}. Reading the sentence span by span, nothing in it is a labelled entity of "
            "these types, so the answer is an empty list.",
            f"Entity types: {tl}. I scan the sentence for named or labelled spans. None of its words is an entity "
            "of the listed types, so I return no entities.",
        ][v]
    bullets = "\n".join(f'- "{t}" is {TYPE_GLOSS[ty]}, so its type is {ty}.' for t, ty in entities)
    n = len(entities)
    noun = "entity" if n == 1 else "entities"
    return [
        f"The allowed types are {tl}. I go through the sentence and keep the spans that this scheme labels with one of "
        f"them.\n{bullets}\nNo other span in the sentence is labelled, so the answer has {n} {noun}.",
        f"Types to look for: {tl}. Spans in the sentence that match a type:\n{bullets}\nThe rest of the sentence "
        f"carries no label, so I return these {n} {noun} with the exact span text.",
        f"Entity types: {tl}. Checking each span against the list:\n{bullets}\nEverything else is left out, which "
        f"gives {n} {noun} in the answer.",
    ][v]


def first_sentence(text: str, limit: int) -> str:
    s = _SENT_END.split(text.strip(), maxsplit=1)[0].strip()
    if len(s) > limit:
        s = s[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return s


def tech_label(attack: Any, tid: str) -> str:
    t = attack.techniques[tid]
    if t.parent_id and t.parent_id in attack.techniques:
        return f"{attack.techniques[t.parent_id].name}: {t.name}"
    return t.name


def tactic_names(attack: Any, tid: str) -> str:
    ids = sorted(attack.tactics_for_technique(tid))
    return ", ".join(attack.tactics[i].name for i in ids if i in attack.tactics)


def table_reasoning(attack: Any, tid: str, mids: list[str], why: dict[tuple[str, str], str], seed: int, key: str) -> str:
    label = tech_label(attack, tid)
    t = attack.techniques[tid]
    if t.parent_id and t.parent_id in attack.techniques:
        head = f"{tid} is {label}, a sub-technique of {t.parent_id} {attack.techniques[t.parent_id].name}"
    else:
        head = f"{tid} is {t.name}"
    tac = tactic_names(attack, tid)
    if tac:
        head += f" (tactic: {tac})"
    lines = []
    for m in mids:
        w = why.get((m, tid), "")
        lines.append(f"- {m} {attack.mitigations[m].name}" + (f": {w}" if w else ""))
    body = "\n".join(lines)
    n = len(mids)
    v = h("tr:" + key, seed) % 2
    if v == 0:
        return (
            f"{head}. ATT&CK Enterprise 17.1 lists these mitigations directly for it:\n{body}\n"
            f"The answer is {'these ' + str(n) + ' mitigation IDs' if n != 1 else 'that mitigation ID'}."
        )
    return (
        f"{head}. Mitigations that ATT&CK links to {tid}:\n{body}\n"
        f"I return {'the ' + str(n) + ' IDs' if n != 1 else 'the ID'} above."
    )


def t14_reasoning(attack: Any, tid: str, mids: list[str], seed: int, key: str) -> str:
    label = tech_label(attack, tid)
    tac = tactic_names(attack, tid)
    names = "\n".join(f"- {m} {attack.mitigations[m].name}" for m in mids)
    n = len(mids)
    v = h("t14:" + key, seed) % 2
    tail = f"those {n} mitigations" if n != 1 else "that mitigation"
    if v == 0:
        return (
            f"The procedure example describes the behavior of ATT&CK technique {tid} {label}"
            + (f" (tactic: {tac})" if tac else "")
            + f". ATT&CK Enterprise lists these mitigations for {tid}:\n{names}\nThe answer is {tail}."
        )
    return (
        f"The behavior in the example maps to {tid} {label}"
        + (f", an ATT&CK technique in the {tac} tactic" if tac else "")
        + f". Mitigations linked to {tid} in ATT&CK:\n{names}\nI return {tail}."
    )


# Main ---------------------------------------------------------------------------------------


def sft_row(item: Any, reasoning: str, source: str) -> dict:
    sysm = next(m.content for m in item.prompt if m.role == "system")
    user = next(m.content for m in item.prompt if m.role == "user")
    return {
        "messages": [
            {"role": "system", "content": sysm, "reasoning": None},
            {"role": "user", "content": user, "reasoning": None},
            {"role": "assistant", "content": item.answer, "reasoning": reasoning},
        ],
        "id": item.id,
        "task": item.task,
        "source": source,
        "sample_idx": 0,
    }


def sha(path: Path) -> str:
    from cybercti.provenance import sha256_file

    return sha256_file(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--work", type=Path, default=SU.parent / "scaleup" / "v5_rows_work" / "template")
    ap.add_argument("--final", type=Path, default=SU / "v5_rows" / "template")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args(argv)

    from scaleup_build_t20_t21 import (
        TextIndex,
        iter_item_texts,
        ner_benchmark_bodies,
        passage_texts,
        t20_checks,
        t20_heldout,
    )
    from scaleup_check_stage_overlap import load as overlap_load

    import scaleup_rl_v3 as rl3
    from cybercti.catalogs.attack import AttackCatalog, _extract_mitre_id, _is_inactive
    from cybercti.data.config import GenContext, load_data_config
    from cybercti.data.dedup import run_dedup
    from cybercti.provenance import require_clean_code
    from cybercti.rl_reward import ReplyScorer
    from cybercti.schema import Item, ItemMeta, ChatMessage, canonical_answer_json, load_items, save_items
    from cybercti.tasks import get_default_registry, t20

    commit, dirty = require_clean_code(allow_dirty=args.allow_dirty)
    if args.final.exists():
        sys.exit(f"{args.final} exists; refusing to overwrite")
    if args.work.exists():
        sys.exit(f"{args.work} exists; move it away first")
    args.work.mkdir(parents=True)
    seed = args.seed
    cfg = load_data_config()
    ctx = GenContext.from_config(cfg, raw_dir=RAW)

    bench_files = sorted(BENCH_DIR.glob("*.jsonl"))
    test_files = sorted(TASKS_DIR.glob("*_test.jsonl"))
    passages = sorted(PASSAGES.glob("*.jsonl"))
    if not bench_files or not test_files or len(passages) != 2:
        sys.exit(f"missing against files: {len(bench_files)} benchmarks, {len(test_files)} tests, {len(passages)} passages")
    registry = get_default_registry()
    log: dict[str, Any] = {}

    # ---- 1. AnnoCTR train rows ------------------------------------------------------------
    raw_lines = sum(1 for ln in (ANNO_DIR / "train.json").read_text(encoding="utf-8").splitlines() if ln.strip())
    train_recs = t20.annoctr_records(ANNO_DIR / "train.json", "train")
    dev_recs = t20.annoctr_records(ANNO_DIR / "dev.json", "dev")
    dev_texts = {t20.norm_text(r.text) for r in dev_recs}
    seen: set[str] = set()
    uniq, dup_text, in_dev = [], 0, 0
    for r in train_recs:
        n = t20.norm_text(r.text)
        if n in dev_texts:
            in_dev += 1
            continue
        if n in seen:
            dup_text += 1
            continue
        seen.add(n)
        uniq.append(r)
    a_items = [t20.build_item(ctx, "train", r) for r in uniq]
    dev_items = [t20.build_item(ctx, "dev", r) for r in dev_recs]
    log["annoctr_build"] = {
        "train_json_lines": raw_lines,
        "rows_after_min_tokens": len(train_recs),
        "dropped_text_equal_to_dev_text": in_dev,
        "dropped_repeated_text": dup_text,
        "rows_before_decontam": len(a_items),
        "empty_before_decontam": sum(1 for r in uniq if not r.entities),
    }

    # ---- 2. ATT&CK 17.1 table rows ---------------------------------------------------------
    attack = AttackCatalog.from_stix_file(ATTACK_17_1)
    bundle = json.loads(ATTACK_17_1.read_text(encoding="utf-8"))
    from cybercti.tasks._attack_items import clean_text

    objs = bundle["objects"]
    stix_mit = {o["id"]: _extract_mitre_id(o) for o in objs if o.get("type") == "course-of-action" and not _is_inactive(o)}
    stix_tech = {o["id"]: _extract_mitre_id(o) for o in objs if o.get("type") == "attack-pattern" and not _is_inactive(o)}
    why: dict[tuple[str, str], str] = {}
    for o in objs:
        if o.get("type") == "relationship" and o.get("relationship_type") == "mitigates" and not _is_inactive(o):
            m, t = stix_mit.get(o.get("source_ref")), stix_tech.get(o.get("target_ref"))
            if m and t and o.get("description"):
                why[(m, t)] = first_sentence(clean_text(str(o["description"])), 200)
    tech_with_mit = sorted(t for t in attack.techniques if attack.technique_mitigations.get(t))
    log["attack_17_1"] = {
        "techniques_and_subtechniques": len(attack.techniques),
        "with_direct_mitigations": len(tech_with_mit),
        "mitigations": len(attack.mitigations),
        "mitigates_relationships_with_text": len(why),
    }

    def tq(tid: str, k: int) -> str:
        label = tech_label(attack, tid)
        return [
            f"Which MITRE ATT&CK mitigations address {tid} {label}?",
            f"List the MITRE ATT&CK Enterprise mitigation IDs for technique {tid} ({label}).",
            f"A defender wants to reduce exposure to {label} ({tid}). Which ATT&CK mitigations apply to this technique?",
        ][k]

    tbl_items: list[Item] = []
    for tid in tech_with_mit:
        mids = sorted(attack.technique_mitigations[tid])
        for k in range(3):
            tbl_items.append(
                Item(
                    id=f"t14_attack_table_{tid}_p{k}",
                    task="t14",
                    split="train",
                    prompt=[
                        ChatMessage(role="system", content=RMS_SYSTEM),
                        ChatMessage(role="user", content=f"Output JSON format: {MIT_FORMAT}\n\n{tq(tid, k)}"),
                    ],
                    answer=canonical_answer_json({"mitigations": mids}),
                    meta=ItemMeta(
                        source="mitre_attack_enterprise_stix_17_1",
                        source_id=f"{tid}_p{k}",
                        date=None,
                        license="MITRE ATT&CK Terms of Use",
                        generator_version="v5_template_rows.1",
                        train_ok=True,
                        extra={"technique": tid, "phrasing": k},
                    ),
                )
            )

    # ---- 3. extra t14 procedure rows --------------------------------------------------------
    t14_all = load_items(TASKS_DIR / "t14_train.clean.jsonl")
    v4_t14_rows = [json.loads(x) for x in open(V4, encoding="utf-8") if '"task": "t14"' in x]
    v4_t14 = {r["id"] for r in v4_t14_rows if r["task"] == "t14"}
    s2_pool = {r["id"] for r in read_jsonl(S2_POOL) if r["task"] == "t14"}
    s1_rows = {r["id"]: r for r in read_jsonl(STAGE1) if r["task"] == "t14"}
    rl_ids = {r["id"] for r in read_jsonl(RLVR)} | {r["id"] for r in read_jsonl(RL_V3)}
    rules = rl3.Rules(
        argparse.Namespace(tasks_dir=rl3.TASKS_DIR, benchmarks_dir=rl3.BENCH_DIR, postcutoff=rl3.POSTCUTOFF, pre_bundle=rl3.PRE_BUNDLE)
    )
    by_id = {it.id: it for it in t14_all}
    cand_a = sorted([i for i in s2_pool if i in by_id and i not in v4_t14 and i not in rl_ids], key=lambda i: (h(i, seed), i))
    cand_b = sorted([i for i in s1_rows if i in by_id and i not in v4_t14 and i not in rl_ids and i not in set(cand_a)], key=lambda i: (h(i, seed), i))
    pc_stats: collections.Counter = collections.Counter()
    gold_mismatch: list[str] = []
    t14_cands: list[tuple[str, Item, str]] = []  # (pool, item with trained gold, id)
    for pool, ids in (("stage2_pool_no_v4_row", cand_a), ("stage1_moved", cand_b)):
        for i in ids:
            it = by_id[i]
            if pool == "stage1_moved":
                gold_answer = s1_rows[i]["messages"][-1]["content"]
                pc_stats["stage1_gold"] += 1
            else:
                d = it.model_dump(mode="json")
                ans, outcome = rules.apply_postcutoff(d, rules.pc.get(i), rules.t14_table, "relabel")
                pc_stats[outcome] += 1
                if ans is None:
                    continue
                gold_answer = ans
            tech = it.meta.extra["technique"]
            table = sorted(attack.technique_mitigations.get(tech, []))
            if sorted(json.loads(gold_answer)["mitigations"]) != table:
                gold_mismatch.append(i)
                continue
            t14_cands.append((pool, it.model_copy(update={"answer": gold_answer}), i))
    t14_cands = t14_cands[: T14_TARGET_EXTRA + T14_BUFFER]
    pool_of = {i: p for p, _, i in t14_cands}
    ex_items = [it for _, it, _ in t14_cands]
    log["t14_candidates"] = {
        "v4_t14_ids": len(v4_t14),
        "stage2_pool_t14_ids": len(s2_pool),
        "stage2_pool_without_v4_row": len(cand_a),
        "stage1_t14_ids_available": len(cand_b),
        "excluded_as_rl_ids": len(rl_ids & set(by_id)),
        "postcutoff_outcomes": dict(pc_stats),
        "gold_differs_from_17_1_direct_list_skipped": len(gold_mismatch),
        "candidates_taken_to_decontam": len(ex_items),
    }

    # ---- stage files and decontam -----------------------------------------------------------
    stage = args.work / "stage"
    stage.mkdir()
    p_anno, p_tbl, p_ex = stage / "annoctr.jsonl", stage / "table.jsonl", stage / "t14_extra.jsonl"
    save_items(a_items, p_anno)
    save_items(tbl_items, p_tbl)
    save_items(ex_items, p_ex)
    dd_dir = args.work / "dedup"
    report = run_dedup(
        train_patterns=[str(p_anno), str(p_tbl), str(p_ex)],
        against_patterns=[str(p) for p in [*bench_files, *test_files]],
        out_dir=dd_dir,
        workers=args.workers,
        seed=seed,
        write_clean=True,
    )
    print(f"dedup: {report['totals']}", flush=True)
    removed_rows = [json.loads(x) for x in open(dd_dir / "removed_ids.jsonl", encoding="utf-8") if x.strip()]
    dedup_removed = {r["id"]: r for r in removed_rows}

    # t20 text checks on the AnnoCTR rows (benchmarks, MINERVA passages, whole dev file)
    clean_anno = load_items(p_anno.with_name("annoctr.clean.jsonl"))
    ner_bench = [p for p in bench_files if p.stem in registry and registry.get(p.stem).scorer == "ner_f1"]
    against = TextIndex()
    for src, body in ner_benchmark_bodies(ner_bench):
        against.add(body, src, exact=True)
    for src, text in passage_texts(passages):
        against.add(text, src, exact=True)
    for src, text in iter_item_texts([*bench_files, *test_files]):
        against.add(text, src, exact=False)
    against.freeze()
    t20_rows = t20_checks({p_anno: clean_anno}, against, TextIndex(), permissive=set())
    del against
    removed_t20 = {r["id"] for r in t20_rows}
    t20_rows += t20_heldout({p_anno: clean_anno}, {ANNO_DIR / "dev.json": dev_items}, removed_t20)
    anno_removed = {r["id"]: r for r in t20_rows}

    # held-out CVE rule on every message (content and reasoning of final rows), applied after row build
    def flag(r: dict) -> dict | None:
        where: dict[str, set[str]] = collections.defaultdict(set)
        for m in r["messages"]:
            for field in ("content", "reasoning"):
                v = m.get(field)
                for c in rules.cve_re.findall(v if isinstance(v, str) else ""):
                    where[c.upper()].add(f"{m['role']}.{field}")
        hit = {c for c in where if c in rules.held_out}
        if not hit:
            return None
        in_user = any(w.startswith("user.") for c in hit for w in where[c])
        test = bool(hit & rules.named_test)
        return {"id": r["id"], "cves": sorted(hit), "drop": bool(in_user or test)}

    # ---- build rows -------------------------------------------------------------------------
    clean_tbl = {it.id: it for it in load_items(p_tbl.with_name("table.clean.jsonl"))}
    clean_ex = {it.id: it for it in load_items(p_ex.with_name("t14_extra.clean.jsonl"))}
    anno_by_id = {r.key: r for r in uniq}
    types = list(t20.ANNOCTR_TYPES)
    ner_ref = next(r for r in read_jsonl(BENCH_DIR / NER_BENCH_NAME))["prompt"]

    rows_anno, rows_tbl, rows_ex = [], [], []
    cve_drops: list[dict] = []
    for it in clean_anno:
        if it.id in anno_removed:
            continue
        rec = anno_by_id[it.meta.source_id]
        ents = list(rec.entities)
        row = sft_row(it, annoctr_reasoning(sorted(rec.types), ents, seed, it.id), SRC_ANNOCTR)
        f = flag(row)
        if f and f["drop"]:
            cve_drops.append({**f, "file": "annoctr"})
            continue
        rows_anno.append(row)
    for tid in tech_with_mit:
        for k in range(3):
            iid = f"t14_attack_table_{tid}_p{k}"
            if iid not in clean_tbl:
                continue
            it = clean_tbl[iid]
            mids = json.loads(it.answer)["mitigations"]
            row = sft_row(it, table_reasoning(attack, tid, mids, why, seed, iid), SRC_TABLE)
            f = flag(row)
            if f and f["drop"]:
                cve_drops.append({**f, "file": "table"})
                continue
            rows_tbl.append(row)
    for _, it0, iid in t14_cands:
        if iid not in clean_ex:
            continue
        if len(rows_ex) >= T14_TARGET_EXTRA:
            break
        it = clean_ex[iid]
        tech = it.meta.extra["technique"]
        mids = json.loads(it.answer)["mitigations"]
        row = sft_row(it, t14_reasoning(attack, tech, mids, seed, iid), SRC_T14)
        f = flag(row)
        if f and f["drop"]:
            cve_drops.append({**f, "file": "t14_extra"})
            continue
        rows_ex.append(row)

    # ---- verification -----------------------------------------------------------------------
    scorer = ReplyScorer(str(CATALOGS))
    v4_first = json.loads(open(V4, encoding="utf-8").readline())
    v4_keys, v4_msg_keys = list(v4_first), list(v4_first["messages"][0])
    mit_re = re.compile(r"M\d{4}")
    problems: list[str] = []
    scored = collections.Counter()
    all_rows = {"annoctr": rows_anno, "table": rows_tbl, "t14_extra": rows_ex}
    items_by_id = {**{i.id: i for i in clean_anno}, **clean_tbl, **clean_ex}
    for name, rows in all_rows.items():
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            problems.append(f"{name}: duplicate ids")
        for r in rows:
            if list(r) != v4_keys or any(list(m) != v4_msg_keys for m in r["messages"]):
                problems.append(f"{r['id']}: key set or order differs from v4")
            m = r["messages"]
            if [x["role"] for x in m] != ["system", "user", "assistant"] or m[2]["reasoning"] in (None, ""):
                problems.append(f"{r['id']}: roles or missing reasoning")
            item = items_by_id[r["id"]]
            res = scorer.score_reply(item, m[2]["reasoning"], m[2]["content"], "stop")
            scored[(name, res["score"] >= 1.0 - 1e-9 and not res["parse_failed"])] += 1
            ans = json.loads(m[2]["content"])
            rsn = m[2]["reasoning"]
            if name == "annoctr":
                if m[0]["content"] != ner_ref[0]["content"] or not m[1]["content"].startswith(ner_ref[1]["content"].split("\n\nText:\n")[0] + "\n\nText:\n"):
                    problems.append(f"{r['id']}: prompt differs from the benchmark format")
                quoted = re.findall(r'^- "(.*)" is ', rsn, flags=re.M)
                if sorted(quoted) != sorted(e["text"] for e in ans["entities"]):
                    problems.append(f"{r['id']}: reasoning spans differ from answer")
            else:
                if sorted(set(mit_re.findall(rsn))) != sorted(ans["mitigations"]):
                    problems.append(f"{r['id']}: reasoning mitigation IDs differ from answer")
    bad_scores = {k: v for k, v in scored.items() if not k[1]}
    if bad_scores:
        problems.append(f"gold replies not scoring 1.0: {dict(bad_scores)}")
    if problems:
        (args.work / "problems.txt").write_text("\n".join(problems[:200]) + f"\n({len(problems)} total)\n")
        sys.exit(f"{len(problems)} verification problems, first: {problems[:5]}")

    # ---- stage overlap (reported, not filtered) -----------------------------------------------
    named = {"rlvr_v2": RLVR, "rl_v3_train": RL_V3, "stage1": STAGE1, "stage1_cc": STAGE1_CC, "stage2_v4": V4, "stage2_old_cc_v3c": OLD_S2_CC}
    existing = {k: overlap_load(p) for k, p in named.items()}
    overlap: dict[str, Any] = {}
    overlap_ids: dict[str, list[str]] = {}
    for name, rows in all_rows.items():
        ids = {r["id"] for r in rows}
        prompts = {}
        for r in rows:
            u = re.sub(r"\s+", " ", r["messages"][1]["content"]).strip().lower()
            prompts.setdefault(u, r["id"])
        for k, (eids, eprompts, _) in existing.items():
            sid = sorted(ids & set(eids))
            spr = sorted(set(prompts) & set(eprompts))
            overlap[f"{name}|{k}"] = {"shared_ids": len(sid), "shared_prompts": len(spr)}
            if sid:
                overlap_ids[f"{name}|{k}"] = sid
    moved = sorted(r["id"] for r in rows_ex if r["id"] in s1_rows)

    # ---- write ----------------------------------------------------------------------------------
    out = args.work / "out"
    out.mkdir()
    files = {
        "annoctr_cc_by_sa_v5.jsonl": rows_anno,
        "attack_mitigation_table_v5.jsonl": rows_tbl,
        "t14_procedure_extra_v5.jsonl": rows_ex,
    }
    for name, rows in files.items():
        write_jsonl(out / name, rows)
    write_jsonl(out / "decontam_removed.jsonl", [
        *[{"id": i, "file": "annoctr", "step": "dedup", "reason": r["reason"], "matched_file": r.get("matched_file"), "matched_id": r.get("matched_id")} for i, r in dedup_removed.items() if i.startswith("t20_")],
        *[{"id": i, "file": "annoctr", "step": "t20_checks", "reason": r["reason"], "matched_file": r["matched_file"], "matched_id": r["matched_id"]} for i, r in anno_removed.items()],
        *[{"id": i, "file": "t14", "step": "dedup", "reason": r["reason"], "matched_file": r.get("matched_file"), "matched_id": r.get("matched_id")} for i, r in dedup_removed.items() if i.startswith("t14_")],
        *[{"id": d["id"], "file": d["file"], "step": "held_out_cve", "cves": d["cves"]} for d in cve_drops],
    ])
    (out / "stage1_ids_moved.json").write_text(json.dumps({"note": "t14 ids whose Stage 1 row duplicates a row of t14_procedure_extra_v5.jsonl; drop them from Stage 1 to keep the stages disjoint", "ids": moved}, indent=1) + "\n")
    (out / "stage_overlap_ids.json").write_text(json.dumps(overlap_ids, indent=1) + "\n")

    def count_by(rows: list[dict], key) -> dict:
        return dict(sorted(collections.Counter(key(r) for r in rows).items()))

    n_empty = sum(1 for r in rows_anno if json.loads(r["messages"][2]["content"])["entities"] == [])
    ent_types = collections.Counter(e["type"] for r in rows_anno for e in json.loads(r["messages"][2]["content"])["entities"])
    dd_by_reason = collections.Counter(f"{r['reason']}" for r in removed_rows)
    removed_by_file = {"annoctr": collections.Counter(), "t14": collections.Counter()}
    for i, r in dedup_removed.items():
        removed_by_file["annoctr" if i.startswith("t20_") else "t14"][f"dedup:{r['reason']}"] += 1
    for r in t20_rows:
        removed_by_file["annoctr"][f"t20_checks:{r['reason']}"] += 1
    rep = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "script": "scripts/v5_template_rows.py",
        "seed": seed,
        "api_calls": 0,
        "thinking": "on (template reasoning in the reasoning field)",
        "row_schema": "v4 SFT Stage 2: messages[system,user,assistant] each with role, content, reasoning; id, task, source, sample_idx",
        "reply_contract": "unfenced canonical JSON equal to the benchmark gold string: {\"entities\": [...]} and {\"mitigations\": [...]}",
        "files": {
            name: {
                "rows": len(rows),
                "sha256": sha(out / name),
                "task": sorted({r["task"] for r in rows}),
                "source": sorted({r["source"] for r in rows}),
            }
            for name, rows in files.items()
        },
        "licenses": {
            "annoctr_cc_by_sa_v5.jsonl": "CC-BY-SA-4.0 (AnnoCTR train split, boschresearch/anno-ctr-lrec-coling-2024); keep in its own file and Hub config",
            "attack_mitigation_table_v5.jsonl": "MITRE ATT&CK Terms of Use (Enterprise 17.1 STIX, data/raw/catalogs/attack/enterprise-attack-17.1.json)",
            "t14_procedure_extra_v5.jsonl": "MITRE ATT&CK Terms of Use (procedure examples, Stage 3 t14 train split)",
        },
        "sources": {
            "annoctr": str(ANNO_DIR / "train.json"),
            "attack_17_1": str(ATTACK_17_1),
            "t14_items": str(TASKS_DIR / "t14_train.clean.jsonl"),
            "t14_gold_for_moved_rows": str(STAGE1),
        },
        "annoctr": {
            **log["annoctr_build"],
            "rows_final": len(rows_anno),
            "empty_rows_final": n_empty,
            "empty_share_final": round(n_empty / max(1, len(rows_anno)), 4),
            "entities_by_type": dict(sorted(ent_types.items())),
            "plan_target_rows": 8600,
            "note": "the plan figure of about 8,600 included the AnnoCTR dev split minus 500 held-out sentences; this build uses train only, as instructed",
        },
        "table": {**log["attack_17_1"], "rows_final": len(rows_tbl), "phrasings_per_technique": 3},
        "t14": {
            **log["t14_candidates"],
            "target_extra_rows": T14_TARGET_EXTRA,
            "extra_rows_final": len(rows_ex),
            "by_pool": count_by(rows_ex, lambda r: pool_of[r["id"]]),
            "v4_t14_rows": len(v4_t14_rows),
            "t14_total_v4_plus_extra": len(v4_t14_rows) + len(rows_ex),
            "t14_total_incl_table_rows": len(v4_t14_rows) + len(rows_ex) + len(rows_tbl),
        },
        "decontam": {
            "against": {"benchmark_files": [p.name for p in bench_files], "stage3_test_files": [p.name for p in test_files], "minerva_passage_files": len(passages), "annoctr_dev_file": "dev.json (all rows)"},
            "dedup_totals": report["totals"],
            "removed_by_file_and_reason": {k: dict(v) for k, v in removed_by_file.items()},
            "t20_checks_removed": len(t20_rows),
            "held_out_cve_rule": {**rules.counts, "rows_dropped": len(cve_drops)},
            "ids_file": "decontam_removed.jsonl",
        },
        "verification": {
            "gold_reply_scores_1_0": {f"{k[0]}": v for k, v in scored.items() if k[1]},
            "key_order_equal_to_v4": True,
            "reasoning_names_exactly_the_answer": True,
            "annoctr_prompt_equal_to_benchmark_format": True,
        },
        "stage_overlap_reported_not_filtered": overlap,
        "stage1_ids_moved": len(moved),
    }
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    sums = [f"{sha(out / n)}  {n}" for n in [*files, "decontam_removed.jsonl", "stage1_ids_moved.json", "stage_overlap_ids.json", "report.json"]]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    args.final.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(out, args.final)  # fails if the folder exists
    print(json.dumps({k: rep[k] for k in ("files", "annoctr", "table", "t14", "decontam", "stage_overlap_reported_not_filtered")}, indent=1))


if __name__ == "__main__":
    main()
