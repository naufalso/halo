"""Dense CTI NER template rows for the v5.1 SFT Stage 2 set (gold labels, no API).

Why: the MT-v2 + SFT-v5 model returns empty entity lists on many APTNER sentences that
have entities. v5 added 6,597 AnnoCTR template rows with 47% empty gold. These rows add
gold-labelled CyNER and AZERG rows where entities are present, with a small empty share.

Sources (train splits only, never their test splits):

* CyNER ``train.txt`` and ``valid.txt`` (MIT), minus every sentence of the Stage 3 t20 dev
  files, so the t20 dev set stays held out.
* AZERG train (``azerg_T1_train.json`` spans, ``azerg_T2_train.json`` types). The license
  flag is the ``source_dataset`` field of ``azerg/consolidated/train.json``, which is the
  row-aligned join of T1 and T2 (checked here row by row): ``AZERG Data`` rows are
  Apache-2.0 and go to ``ner_v51.jsonl``; ``AnnoCTRPlus`` rows are AnnoCTR-derived,
  CC-BY-SA-4.0, and go to ``ner_v51_cc_by_sa.jsonl`` only (as in
  ``scripts/scaleup_build_t20_t21.py`` and ``cybercti.tasks.t20``).

Rows whose text is already in a v5 Stage 2 t20 row are skipped. Prompts are built by
``cybercti.tasks.t20`` (the benchmark NER scaffold). The answer is a fenced JSON block, as
in the v5 t20_train_cyner and t20_train_azerg rows. The reasoning is a template from the gold
labels (type list, then each span with its type, or an empty-list statement).

Decontamination (before rows are written): ``cybercti.data.dedup`` against every
``data/processed/benchmarks/*.jsonl``, every Stage 3 ``*_test.jsonl`` and every benchmark v2
build task file; the t20 text checks of ``scripts/scaleup_build_t20_t21.py`` (text equal to
a NER benchmark item, a MINERVA AZERG/AnnoCTR passage or an AZERG test passage; a shared
13-gram or 8 to 12 word sentence with any of those or any benchmark/test/v2 item); AnnoCTR
isolation for the permissive rows; the t20 dev held-out check; and the held-out CVE rule
of ``scripts/scaleup_rl_v3.py``.

Empty-gold rows are kept per source at min(natural share, 15%), chosen by stable hash after
every removal.

Two steps, both on a compute node from the repository root::

    PYTHONPATH=src:scripts .venv/bin/python scripts/v51_ner_rows.py --seed 42 [--allow-dirty]
    .venv-vllm/bin/python scripts/v51_ner_rows.py --count-tokens

The second step needs ``transformers`` (only in ``.venv-vllm``); it adds token counts to
``report.json`` and writes ``SHA256SUMS``.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from v5_template_rows import h, read_jsonl, write_jsonl

MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
SU = MAIN / "outputs/scaleup"
BENCH_DIR = MAIN / "data/processed/benchmarks"
STAGE3 = MAIN / "data/processed/stage3/2025-07-01"
TASKS_DIR = STAGE3 / "tasks"
CC_TASKS_DIR = STAGE3 / "cc_by_sa/tasks"
V2_TASKS = MAIN / "outputs/benchmark_scaleup/phase2/benchmark_v2_provisional/rv_v2p_20261211b/tasks"
RAW = MAIN / "data/raw"
CTI = RAW / "scaleup/cti"
AZ_CONS = CTI / "azerg/consolidated/train.json"
AZ_T1 = CTI / "azerg/train/azerg_T1_train.json"
AZ_T2 = CTI / "azerg/train/azerg_T2_train.json"
ANNO_DIR = CTI / "annoctr_cc_by_sa"
PASSAGES = MAIN / "outputs/stage5/eval/_data/azerg_stix/processed/passages"
AZ_TEST_RAW = MAIN / "outputs/stage5/eval/_data/azerg_stix/raw"
V5_DIR = SU / "sft_stage2/final/cti_traces_v5"
V5_MAIN = V5_DIR / "sft_train.jsonl"
V5_CC = V5_DIR / "sft_stage2_cc_by_sa_v5.jsonl"
STAGE1 = SU / "sft_stage1_v3/sft_stage1.jsonl"
STAGE1_CC = SU / "sft_stage1_v3/sft_stage1_annoctr_cc_by_sa.jsonl"
TOK = MAIN / "outputs/stage5/compare/scaleup_sft_stage1_v3_full/checkpoint-2644"
OUT = SU / "v5_rows/ner_v51"

OUT_PERM = "ner_v51.jsonl"
OUT_CC = "ner_v51_cc_by_sa.jsonl"
EMPTY_CAP = 0.15
FENCE = True  # v5 t20_train_cyner and t20_train_azerg rows answer in a ```json block
SRC_PERM = "template_ner_v51"
SRC_CC = "template_ner_v51_cc_by_sa"
SOURCES = ("cyner", "azerg", "azerg_annoctrplus")
BENCH_OF = {"cyner": "cyner_ner.jsonl", "azerg": "azerg_ner.jsonl", "azerg_annoctrplus": "azerg_ner.jsonl"}
V5_PREFIX = {"cyner": "t20_train_cyner", "azerg": "t20_train_azerg_train", "azerg_annoctrplus": "t20_train_azerg_annoctrplus"}

GLOSS = {
    "cyner": {
        "Indicator": "an indicator of compromise such as a file name, hash, domain, URL or IP address",
        "Malware": "a malware family or malicious program",
        "Organization": "an organization, company or group",
        "System": "a software product, platform, operating system or device",
        "Vulnerability": "a vulnerability or a CVE identifier",
    },
    "azerg": {
        "ATTACK_PATTERN": "a way adversaries attempt to compromise targets",
        "CAMPAIGN": "a named campaign or wave of attacks",
        "COURSE_OF_ACTION": "a recommended action or mitigation",
        "IDENTITY": "an individual, organization, group or class of them such as a sector",
        "INDICATOR": "a pattern for detecting malicious activity such as an IP address, hash, file name, registry key or file path",
        "INFRASTRUCTURE": "a system, service or resource used in or targeted by an attack",
        "LOCATION": "a geographic location",
        "MALWARE": "malicious code",
        "THREAT_ACTOR": "an actor or group operating with malicious intent",
        "TOOL": "legitimate software that threat actors can use",
        "VULNERABILITY": "a software flaw that can be used to gain access",
    },
}
LOOK_FOR = {
    "cyner": "an indicator such as a file name, hash or address, a malware family, an organization, a software system or a vulnerability",
    "azerg": "an attack pattern, campaign, course of action, identity, indicator, infrastructure, location, malware, threat actor, tool or vulnerability",
}


def src_of(row_id: str) -> str:
    return next(s for s in reversed(SOURCES) if row_id.startswith(f"t20_v51_{s}_"))


def schema_of(source: str) -> str:
    return "cyner" if source == "cyner" else "azerg"


def ner_reasoning(source: str, types: list[str], entities: list[tuple[str, str]], seed: int, key: str) -> str:
    """Template reasoning from the gold labels, in the style of the v5 AnnoCTR rows."""
    schema = schema_of(source)
    unit = "sentence" if schema == "cyner" else "passage"
    tl = ", ".join(types)
    v = h("nr:" + key, seed) % 3
    if not entities:
        return [
            f"The allowed types are {tl}. I check the {unit} for {LOOK_FOR[schema]}. No span in it is labelled "
            "with one of these types, so the entity list is empty.",
            f"Types to look for: {tl}. Reading the {unit} span by span, nothing in it is a labelled entity of "
            "these types, so the answer is an empty list.",
            f"Entity types: {tl}. I scan the {unit} for named or labelled spans. None of its words is an entity "
            "of the listed types, so I return no entities.",
        ][v]
    bullets = "\n".join(f'- "{t}" is {GLOSS[schema][ty]}, so its type is {ty}.' for t, ty in entities)
    n = len(entities)
    noun = "entity" if n == 1 else "entities"
    return [
        f"The allowed types are {tl}. I go through the {unit} and keep the spans that this scheme labels with one of "
        f"them.\n{bullets}\nNo other span in the {unit} is labelled, so the answer has {n} {noun}.",
        f"Types to look for: {tl}. Spans in the {unit} that match a type:\n{bullets}\nThe rest of the {unit} "
        f"carries no label, so I return these {n} {noun} with the exact span text.",
        f"Entity types: {tl}. Checking each span against the list:\n{bullets}\nEverything else is left out, which "
        f"gives {n} {noun} in the answer.",
    ][v]


def answer_content(entities: list[tuple[str, str]]) -> str:
    obj = {"entities": [{"text": t, "type": ty} for t, ty in entities]}
    body = json.dumps(obj, indent=2, ensure_ascii=False) if entities else json.dumps(obj)
    return f"```json\n{body}\n```" if FENCE else body


def parse_answer(content: str) -> dict:
    m = re.fullmatch(r"```json\n(.*)\n```", content, flags=re.S)
    return json.loads(m.group(1) if m else content)


def body_of(user: str) -> str:
    _, sep, body = user.partition("\nText:\n")
    return body if sep else user


def scaffold(user: str) -> str:
    return user.split("\n\nText:\n", 1)[0]


def t20_rows_of(path: Path) -> list[dict]:
    """t20 rows of a large SFT file (substring prefilter, then JSON)."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if '"task": "t20"' in line:
                r = json.loads(line)
                if r.get("task") == "t20":
                    out.append(r)
    return out


def sha256(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            d.update(b)
    return d.hexdigest()


# AZERG alignment ----------------------------------------------------------------------------


def azerg_alignment() -> dict[str, Any]:
    """Check that consolidated/train.json is the row-aligned join of T1 (spans) and T2 (types)."""
    cons = json.loads(AZ_CONS.read_text(encoding="utf-8"))
    t1 = json.loads(AZ_T1.read_text(encoding="utf-8"))
    t2 = json.loads(AZ_T2.read_text(encoding="utf-8"))
    t2_type: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for r in t2:
        m = re.fullmatch(r"### Entity:\n(.*?)\n\n---\n\n### Text Passage:\n(.*)", r["input"], flags=re.S)
        mt = re.fullmatch(r"<entity_type>(.*)</entity_type>", r["output"].strip())
        if not m or not mt:
            raise SystemExit(f"unparsed T2 row: {r['input'][:80]!r}")
        t2_type[(m.group(1).strip(), m.group(2).strip())].add(mt.group(1).strip())
    stats = collections.Counter()
    if len(cons) != len(t1):
        raise SystemExit(f"consolidated has {len(cons)} rows, T1 {len(t1)}")
    for c, r in zip(cons, t1, strict=True):
        m = re.fullmatch(r"### Text Passage:\n(.*)", r["input"], flags=re.S)
        mo = re.fullmatch(r"<entities>(.*)</entities>", r["output"].strip(), flags=re.S)
        para = m.group(1).strip() if m else None
        stats["paragraph_equal" if para == c["paragraph"].strip() else "paragraph_differs"] += 1
        spans = [s.strip() for s in mo.group(1).split("|") if s.strip()] if mo else None
        names = [str(e["name"]).strip() for e in c["entities"]]
        stats["t1_spans_equal" if spans == names else "t1_spans_differ"] += 1
        cons_types: dict[str, set[str]] = collections.defaultdict(set)  # a name may carry two types in one passage
        for e in c["entities"]:
            cons_types[str(e["name"]).strip()].add(e["type"])
        for e in c["entities"]:
            name = str(e["name"]).strip()
            types = t2_type.get((name, c["paragraph"].strip()), set())
            stats["t2_type_equal" if types == cons_types[name] else ("t2_type_missing" if not types else "t2_type_differs")] += 1
        stats[f"source_dataset:{c['source_dataset']}"] += 1
    stats["t2_rows"] = len(t2)
    stats["consolidated_entities"] = sum(len(c["entities"]) for c in cons)
    bad = {k: v for k, v in stats.items() if k.endswith(("differs", "differ", "missing"))}
    if bad:
        raise SystemExit(f"AZERG consolidated does not match T1/T2: {bad}")
    return {
        "rule": "consolidated/train.json row i equals T1 row i (paragraph, pipe-separated spans in order) and each entity type equals its T2 row; source_dataset 'AZERG Data' = native Apache-2.0, 'AnnoCTRPlus' = AnnoCTR-derived CC-BY-SA-4.0",
        **dict(sorted(stats.items())),
    }


# Token step ---------------------------------------------------------------------------------


def count_tokens(out: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(TOK))

    def ntok(r: dict) -> int:
        s = "".join((m.get("content") or "") + (m.get("reasoning") or "") for m in r["messages"])
        return len(tok(s, add_special_tokens=False)["input_ids"])

    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    tokens: dict[str, Any] = {"tokenizer": str(TOK), "method": "content + reasoning of every message, no special tokens (as scripts/v5_assemble.py)", "files": {}}
    total = 0
    for name in (OUT_PERM, OUT_CC):
        by_src: dict[str, list[int]] = collections.defaultdict(list)
        for r in read_jsonl(out / name):
            by_src[src_of(r["id"])].append(ntok(r))
        n = sum(sum(v) for v in by_src.values())
        total += n
        tokens["files"][name] = {
            "tokens": n,
            "by_source": {k: {"rows": len(v), "tokens": sum(v), "mean": round(sum(v) / len(v), 1), "max": max(v)} for k, v in sorted(by_src.items())},
        }
    tokens["total_tokens"] = total
    rep["tokens"] = tokens
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    names = [OUT_PERM, OUT_CC, "decontam_removed.jsonl", "report.json"]
    (out / "SHA256SUMS").write_text("".join(f"{sha256(out / n)}  {n}\n" for n in names))
    print(json.dumps(tokens, indent=1))


# Build --------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--count-tokens", action="store_true", help="token step only (needs transformers)")
    args = ap.parse_args(argv)
    if args.count_tokens:
        count_tokens(args.out)
        return

    from scaleup_build_t20_t21 import TextIndex, iter_item_texts, ner_benchmark_bodies, passage_texts, t20_checks, t20_heldout

    import scaleup_rl_v3 as rl3
    from cybercti.data.config import GenContext, load_data_config
    from cybercti.data.dedup import run_dedup
    from cybercti.provenance import require_clean_code
    from cybercti.rl_reward import ReplyScorer
    from cybercti.schema import load_items, save_items
    from cybercti.tasks import get_default_registry, t20

    commit, dirty = require_clean_code(allow_dirty=args.allow_dirty)
    out: Path = args.out
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    work = out / "work"
    work.mkdir(parents=True)
    seed = args.seed
    ctx = GenContext.from_config(load_data_config(), raw_dir=RAW)
    norm = t20.norm_text

    bench_files = sorted(BENCH_DIR.glob("*.jsonl"))
    test_files = sorted(TASKS_DIR.glob("*_test.jsonl"))
    v2_files = sorted(V2_TASKS.glob("*.jsonl"))
    passages = sorted(PASSAGES.glob("*.jsonl"))
    if not bench_files or not test_files or not v2_files or len(passages) != 2:
        sys.exit(f"missing against files: {len(bench_files)} benchmarks, {len(test_files)} tests, {len(v2_files)} v2, {len(passages)} passages")
    registry = get_default_registry()
    log: dict[str, Any] = {}

    # ---- records ---------------------------------------------------------------------------
    log["azerg_alignment"] = azerg_alignment()
    raw_counts = {
        "cyner_train_sentences": len(t20.parse_conll_sentences((CTI / "cyner/train.txt").read_text(encoding="utf-8", errors="replace"))),
        "cyner_valid_sentences": len(t20.parse_conll_sentences((CTI / "cyner/valid.txt").read_text(encoding="utf-8", errors="replace"))),
    }
    recs = {
        "cyner": t20.cyner_records(CTI / "cyner/train.txt", "train") + t20.cyner_records(CTI / "cyner/valid.txt", "valid"),
        "azerg": t20.azerg_records(AZ_CONS, t20.AZERG_NATIVE),
        "azerg_annoctrplus": t20.azerg_records(AZ_CONS, t20.AZERG_ANNOCTR),
    }
    for s in ("azerg", "azerg_annoctrplus"):
        raw_counts[f"{s}_passages"] = len(recs[s])

    # v5 Stage 2 t20 rows (skip), Stage 3 t20 dev (held out), Stage 1 t20 rows (reported)
    v5_rows = t20_rows_of(V5_MAIN) + t20_rows_of(V5_CC)
    v5_text: dict[str, str] = {}
    v5_ids_by_src: dict[str, set[str]] = collections.defaultdict(set)
    for r in v5_rows:
        v5_text.setdefault(norm(body_of(r["messages"][1]["content"])), r["id"])
        for s, p in V5_PREFIX.items():
            if r["id"].startswith(p):
                v5_ids_by_src[s].add(r["id"])
    dev_paths = [TASKS_DIR / "t20_dev.jsonl", CC_TASKS_DIR / "t20_dev.jsonl"]
    dev_items = {p: load_items(p) for p in dev_paths}
    dev_text = {norm(body_of(m.content)) for items in dev_items.values() for it in items for m in it.prompt if m.role == "user"}
    s1_rows = t20_rows_of(STAGE1) + t20_rows_of(STAGE1_CC)
    s1_text = {norm(body_of(r["messages"][1]["content"])) for r in s1_rows}

    pools: dict[str, list] = {}
    build: dict[str, dict[str, Any]] = {}
    for s in SOURCES:
        seen: set[str] = set()
        uniq, dup = [], 0
        for r in recs[s]:
            n = norm(r.text)
            if n in seen:
                dup += 1
                continue
            seen.add(n)
            uniq.append(r)
        in_v5 = [r for r in uniq if norm(r.text) in v5_text]
        in_dev = [r for r in uniq if norm(r.text) not in v5_text and norm(r.text) in dev_text]
        pool = [r for r in uniq if norm(r.text) not in v5_text and norm(r.text) not in dev_text]
        natural = sum(1 for r in uniq if not r.entities) / max(1, len(uniq))
        build[s] = {
            "records_after_min_tokens": len(recs[s]),
            "repeated_text_dropped": dup,
            "unique_texts": len(uniq),
            "natural_empty_share": round(natural, 4),
            "empty_share_target": round(min(natural, EMPTY_CAP), 4),
            "v5_rows_of_this_source": len(v5_ids_by_src[s]),
            "skipped_text_in_v5_stage2": len(in_v5),
            "skipped_text_in_stage3_t20_dev": len(in_dev),
            "candidates_to_decontam": len(pool),
            "candidates_empty": sum(1 for r in pool if not r.entities),
        }
        if s == "cyner":
            build[s]["candidates_by_upstream_split"] = dict(collections.Counter(r.upstream_split for r in pool))
        pools[s] = pool

    # ---- items and decontam -------------------------------------------------------------------
    stage = work / "stage"
    stage.mkdir()
    paths = {s: stage / f"{s}.jsonl" for s in SOURCES}
    rec_of: dict[str, Any] = {}
    for s in SOURCES:
        items = []
        for r in pools[s]:
            it = t20.build_item(ctx, "train", r)
            iid = f"t20_v51_{r.source}_{r.key}"
            it = it.model_copy(update={"id": iid})
            rec_of[iid] = r
            items.append(it)
        if len({i.id for i in items}) != len(items):
            sys.exit(f"{s}: duplicate ids")
        save_items(items, paths[s])
    dd_dir = work / "dedup"
    report = run_dedup(
        train_patterns=[str(paths[s]) for s in SOURCES],
        against_patterns=[str(p) for p in [*bench_files, *test_files, *v2_files]],
        out_dir=dd_dir,
        workers=args.workers,
        seed=seed,
        write_clean=True,
    )
    print(f"dedup: {report['totals']}", flush=True)
    dd_rows = [json.loads(x) for x in open(dd_dir / "removed_ids.jsonl", encoding="utf-8") if x.strip()]
    dd_removed = {r["id"]: r for r in dd_rows}
    clean = {s: load_items(paths[s].with_name(f"{s}.clean.jsonl")) for s in SOURCES}

    ner_bench = [p for p in bench_files if p.stem in registry and registry.get(p.stem).scorer == "ner_f1"]
    if len(ner_bench) != 4:
        sys.exit(f"expected 4 NER benchmark files, got {[p.name for p in ner_bench]}")
    against = TextIndex()
    for src, body in ner_benchmark_bodies(ner_bench):
        against.add(body, src, exact=True)
    for src, text in passage_texts(passages):
        against.add(text, src, exact=True)
    az_test_files = sorted(AZ_TEST_RAW.glob("**/test/azerg_T*_test.json"))
    n_az_test = 0
    for p in az_test_files:
        for i, r in enumerate(json.loads(p.read_text(encoding="utf-8"))):
            m = re.search(r"### Text Passage:\n(.*)", str(r.get("input", "")), flags=re.S)
            if m:
                against.add(m.group(1).strip(), f"{p.parent.parent.name}_{p.name}:{i}", exact=True)
                n_az_test += 1
    for src, text in iter_item_texts([*bench_files, *test_files, *v2_files]):
        against.add(text, src, exact=False)
    against.freeze()
    anno = TextIndex()
    for rec in t20.annoctr_records(ANNO_DIR / "train.json", "train") + t20.annoctr_records(ANNO_DIR / "dev.json", "dev"):
        anno.add(rec.text, f"annoctr_{rec.key}", exact=True)
    for rec in recs["azerg_annoctrplus"]:
        anno.add(rec.text, f"azerg_annoctrplus_{rec.key}", exact=True)
    anno.freeze()
    t20_rm = t20_checks({paths[s]: clean[s] for s in SOURCES}, against, anno, permissive={paths["cyner"], paths["azerg"]})
    del against
    # held-out: Stage 3 t20 dev files and, as in v5_template_rows.py, the whole AnnoCTR dev file
    anno_dev = {ANNO_DIR / "dev.json": [t20.build_item(ctx, "dev", r) for r in t20.annoctr_records(ANNO_DIR / "dev.json", "dev")]}
    t20_rm += t20_heldout({paths[s]: clean[s] for s in SOURCES}, {**dev_items, **anno_dev}, {r["id"] for r in t20_rm})
    t20_removed = {r["id"]: r for r in t20_rm}

    rules = rl3.Rules(argparse.Namespace(tasks_dir=rl3.TASKS_DIR, benchmarks_dir=rl3.BENCH_DIR, postcutoff=rl3.POSTCUTOFF, pre_bundle=rl3.PRE_BUNDLE))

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
        return {"id": r["id"], "cves": sorted(hit), "drop": bool(in_user or hit & rules.named_test)}

    # ---- rows -----------------------------------------------------------------------------------
    v5_first = json.loads(open(V5_MAIN, encoding="utf-8").readline())
    keys, msg_keys = list(v5_first), list(v5_first["messages"][0])

    def make_row(it: Any, s: str) -> dict:
        r = rec_of[it.id]
        ents = list(r.entities)
        sysm = next(m.content for m in it.prompt if m.role == "system")
        user = next(m.content for m in it.prompt if m.role == "user")
        row = {
            "id": it.id,
            "task": it.task,
            "source": SRC_CC if s == "azerg_annoctrplus" else SRC_PERM,
            "sample_idx": 0,
            "messages": [
                {"role": "system", "content": sysm, "reasoning": None},
                {"role": "user", "content": user, "reasoning": None},
                {"role": "assistant", "content": answer_content(ents), "reasoning": ner_reasoning(s, sorted(r.types), ents, seed, it.id)},
            ],
        }
        return {k: row[k] for k in keys}

    rows: dict[str, list[dict]] = {}
    cve_drops: list[dict] = []
    cve_flagged_kept = 0
    capped: dict[str, list[str]] = {}
    items_by_id: dict[str, Any] = {}
    for s in SOURCES:
        surv = []
        for it in clean[s]:
            if it.id in t20_removed:
                continue
            row = make_row(it, s)
            f = flag(row)
            if f and f["drop"]:
                cve_drops.append({**f, "source": s})
                continue
            cve_flagged_kept += bool(f)
            surv.append(row)
            items_by_id[it.id] = it
        full = [r for r in surv if rec_of[r["id"]].entities]
        empty = [r for r in surv if not rec_of[r["id"]].entities]
        share = min(build[s]["natural_empty_share"], EMPTY_CAP)
        limit = int(share * len(full) / (1.0 - share))
        keep = {r["id"] for r in sorted(empty, key=lambda r: (h("empty:" + r["id"], seed), r["id"]))[:limit]}
        capped[s] = sorted(r["id"] for r in empty if r["id"] not in keep)
        rows[s] = [r for r in surv if rec_of[r["id"]].entities or r["id"] in keep]
        build[s]["after_decontam"] = len(surv)
        build[s]["after_decontam_empty"] = len(empty)
        build[s]["empty_dropped_by_cap"] = len(capped[s])

    # ---- verification ---------------------------------------------------------------------------
    scorer = ReplyScorer(str(RAW / "catalogs"))
    bench_ref = {s: read_jsonl(BENCH_DIR / BENCH_OF[s]) for s in SOURCES}
    v5_ref = {s: next((r for r in v5_rows if r["id"].startswith(V5_PREFIX[s])), None) for s in SOURCES}
    scaffold_rep: dict[str, Any] = {}
    problems: list[str] = []
    for s in SOURCES:
        b = bench_ref[s]
        b_sys = {next(m["content"] for m in x["prompt"] if m["role"] == "system") for x in b}
        b_scaf = {scaffold(next(m["content"] for m in x["prompt"] if m["role"] == "user")) for x in b}
        v = v5_ref[s]
        sys_set = {r["messages"][0]["content"] for r in rows[s]}
        scaf_set = {scaffold(r["messages"][1]["content"]) for r in rows[s]}
        body_ok = all(r["messages"][1]["content"] == f"{scaffold(r['messages'][1]['content'])}\n\nText:\n{body_of(r['messages'][1]['content'])}" for r in rows[s])
        scaffold_rep[s] = {
            "benchmark_file": BENCH_OF[s],
            "benchmark_items": len(b),
            "benchmark_distinct_system_texts": len(b_sys),
            "benchmark_distinct_user_scaffolds": len(b_scaf),
            "system_equal_to_benchmark": sys_set == b_sys and len(b_sys) == 1,
            "user_scaffold_equal_to_benchmark": scaf_set == b_scaf and len(b_scaf) == 1,
            "v5_reference_row": v["id"] if v else None,
            "system_equal_to_v5_row": bool(v) and sys_set == {v["messages"][0]["content"]},
            "user_scaffold_equal_to_v5_row": bool(v) and scaf_set == {scaffold(v["messages"][1]["content"])},
            "answer_fenced_like_v5_row": bool(v) and v["messages"][2]["content"].startswith("```json\n") == FENCE,
            "user_is_scaffold_plus_text": body_ok,
        }
        if not all(x for k, x in scaffold_rep[s].items() if isinstance(x, bool)):
            problems.append(f"{s}: scaffold mismatch {scaffold_rep[s]}")
    scored = collections.Counter()
    for s in SOURCES:
        ids = [r["id"] for r in rows[s]]
        if len(set(ids)) != len(ids):
            problems.append(f"{s}: duplicate ids")
        for r in rows[s]:
            m = r["messages"]
            if list(r) != keys or any(list(x) != msg_keys for x in m):
                problems.append(f"{r['id']}: key order differs from v5")
            if [x["role"] for x in m] != ["system", "user", "assistant"] or not m[2]["reasoning"]:
                problems.append(f"{r['id']}: roles or missing reasoning")
            item = items_by_id[r["id"]]
            res = scorer.score_reply(item, m[2]["reasoning"], m[2]["content"], "stop")
            ok = res["score"] >= 1.0 - 1e-9 and not res["parse_failed"]
            scored[(s, ok)] += 1
            ans = parse_answer(m[2]["content"])
            if ans != json.loads(item.answer):
                problems.append(f"{r['id']}: answer differs from gold")
            quoted = re.findall(r'^- "(.*)" is ', m[2]["reasoning"], flags=re.M)
            if sorted(quoted) != sorted(e["text"] for e in ans["entities"]):
                problems.append(f"{r['id']}: reasoning spans differ from answer")
            if norm(body_of(m[1]["content"])) in v5_text or norm(body_of(m[1]["content"])) in dev_text:
                problems.append(f"{r['id']}: text in v5 or dev")
    if any(not k[1] for k in scored):
        problems.append(f"gold replies not scoring 1.0: {dict(scored)}")
    if problems:
        (work / "problems.txt").write_text("\n".join(problems[:200]) + f"\n({len(problems)} total)\n")
        sys.exit(f"{len(problems)} verification problems, first: {problems[:5]}")

    # ---- write ----------------------------------------------------------------------------------
    perm = rows["cyner"] + rows["azerg"]
    cc = rows["azerg_annoctrplus"]
    write_jsonl(out / OUT_PERM, perm)
    write_jsonl(out / OUT_CC, cc)
    rm_out = []
    for i, r in sorted(dd_removed.items()):
        rm_out.append({"id": i, "step": "dedup", "reason": r["reason"], "matched_file": r.get("matched_file"), "matched_id": r.get("matched_id")})
    for i, r in sorted(t20_removed.items()):
        rm_out.append({"id": i, "step": "t20_checks", "reason": r["reason"], "matched_file": r["matched_file"], "matched_id": r["matched_id"]})
    for d in cve_drops:
        rm_out.append({"id": d["id"], "step": "held_out_cve", "cves": d["cves"]})
    write_jsonl(out / "decontam_removed.jsonl", rm_out)

    removals: dict[str, collections.Counter] = {s: collections.Counter() for s in SOURCES}
    for i, r in dd_removed.items():
        removals[src_of(i)][f"dedup:{r['reason']}"] += 1
    for i, r in t20_removed.items():
        removals[src_of(i)][f"t20_checks:{r['reason']}"] += 1
    for d in cve_drops:
        removals[d["source"]]["held_out_cve"] += 1

    per_source = {}
    for s in SOURCES:
        ents = [len(rec_of[r["id"]].entities) for r in rows[s]]
        n_empty = sum(1 for e in ents if e == 0)
        types = collections.Counter(ty for r in rows[s] for _, ty in rec_of[r["id"]].entities)
        overlap_s1 = sum(1 for r in rows[s] if norm(body_of(r["messages"][1]["content"])) in s1_text)
        per_source[s] = {
            **build[s],
            "removed_by_check": dict(sorted(removals[s].items())),
            "rows_final": len(rows[s]),
            "empty_rows_final": n_empty,
            "empty_share_final": round(n_empty / max(1, len(ents)), 4),
            "entities_per_row_mean": round(sum(ents) / max(1, len(ents)), 3),
            "entities_per_nonempty_row_mean": round(sum(ents) / max(1, len(ents) - n_empty), 3),
            "entities_by_type": dict(sorted(types.items())),
            "rows_whose_text_is_in_stage1_v3_t20_rows": overlap_s1,
            "output_file": OUT_CC if s == "azerg_annoctrplus" else OUT_PERM,
        }
    script = Path(__file__).resolve()
    rep = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "script": "scripts/v51_ner_rows.py",
        "script_sha256": sha256(script),
        "seed": seed,
        "api_calls": 0,
        "thinking": "on (template reasoning from gold in the assistant reasoning field)",
        "row_schema": "v5 Stage 2: id, task, source, sample_idx, messages[system,user,assistant] each with role, content, reasoning",
        "reply_format": "fenced ```json block, indent 2 (compact {\"entities\": []} when empty), as the v5 t20_train_cyner and t20_train_azerg rows",
        "empty_share_rule": f"per source min(natural share of unique texts, {EMPTY_CAP}), applied after all removals, empties chosen by stable hash",
        "files": {
            OUT_PERM: {"rows": len(perm), "license": "CyNER rows MIT; AZERG native rows Apache-2.0", "sha256": sha256(out / OUT_PERM)},
            OUT_CC: {"rows": len(cc), "license": "CC-BY-SA-4.0 (AZERG AnnoCTRPlus rows, AnnoCTR-derived); keep in its own file and Hub config", "sha256": sha256(out / OUT_CC)},
        },
        "raw_counts": raw_counts,
        "azerg_license_split": log["azerg_alignment"],
        "per_source": per_source,
        "v5_skip_reference": {"files": [str(V5_MAIN), str(V5_CC)], "t20_rows": len(v5_rows), "unique_texts": len(v5_text)},
        "stage3_t20_dev_held_out": {"files": [str(p) for p in dev_paths], "items": sum(len(v) for v in dev_items.values())},
        "stage1_v3_t20_rows_reported_not_filtered": len(s1_rows),
        "scaffold_match": scaffold_rep,
        "decontam": {
            "against": {
                "benchmark_files": [p.name for p in bench_files],
                "stage3_test_files": [p.name for p in test_files],
                "benchmark_v2_task_files": [str(p.relative_to(MAIN)) for p in v2_files],
                "minerva_passage_files": [p.name for p in passages],
                "azerg_test_raw_files": [str(p.relative_to(MAIN)) for p in az_test_files],
                "azerg_test_passages_indexed": n_az_test,
                "annoctr_isolation_index": "AnnoCTR train+dev and AZERG AnnoCTRPlus passages (permissive rows only)",
                "heldout_dev": [str(p.relative_to(MAIN)) for p in dev_paths] + [str((ANNO_DIR / "dev.json").relative_to(MAIN)) + " (all rows)"],
            },
            "dedup_totals": report["totals"],
            "removed_total_by_check": dict(sorted(sum(removals.values(), collections.Counter()).items())),
            "held_out_cve_rule": {**rules.counts, "rows_dropped": len(cve_drops), "rows_flagged_kept": cve_flagged_kept},
            "ids_file": "decontam_removed.jsonl",
        },
        "verification": {
            "gold_reply_scores_1_0": {s: scored[(s, True)] for s in SOURCES},
            "key_order_equal_to_v5": True,
            "reasoning_names_exactly_the_answer": True,
            "no_text_in_v5_or_t20_dev": True,
        },
        "work_dir": "work/ (staged items, dedup reports; may quote benchmark text, local only)",
        "tokens": "pending: run with --count-tokens in .venv-vllm",
    }
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("files", "per_source", "scaffold_match", "decontam")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
