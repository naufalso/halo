"""Re-gate the new (non-frozen) items of a benchmark build against further training files.

The checks are the gate's own: this script only builds a private gate root that indexes the new
training files, and afterwards names the rows and families behind each gate reason. Run through
Slurm, in this order:

    python scripts/benchmark_scaleup_regate.py setup --out RUN
    python scripts/benchmark_scaleup_gate_index.py subject|cooccur|sentences|text --gate-root RUN ...
    python scripts/benchmark_scaleup_gate.py --items RUN/items/... --gate-root RUN --out RUN/gate_...
    python scripts/benchmark_scaleup_regate.py post --out RUN

``setup`` refuses a folder that already holds an index or items. The real ``gate/`` folder is only read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cybercti.benchgate import subject as subj

BASE = Path("$PROJECT_DIR/workspace/CyberCTI/outputs")
GATE = BASE / "benchmark_scaleup/phase2/gate"
BUILD = BASE / "benchmark_scaleup/phase2/benchmark_v2_provisional/rv_abd_20261210e"
FINAL = BASE / "scaleup/sft_stage2/final"
V5_ROWS = BASE / "scaleup/v5_rows"
FROZEN = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks")

SETS = {
    "sft_stage2_v4": FINAL / "cti_traces_v4-tok25/sft_train.jsonl",
    "sft_stage2_v5": FINAL / "cti_traces_v5/sft_train.jsonl",
    "sft_stage2_v5_cc_by_sa": FINAL / "cti_traces_v5/sft_stage2_cc_by_sa_v5.jsonl",
    "sft_stage2_v5_norms": FINAL / "cti_traces_v5/sft_train_norms.jsonl",
}
FAMILY_FILES = [
    *(V5_ROWS / "teacher/final_v5" / f"{n}.jsonl"
      for n in ("math_boxed", "math_json", "mcq", "misp_mcq", "scenario_ate_rms", "tool")),
    *(V5_ROWS / "template" / f"{n}.jsonl"
      for n in ("annoctr_cc_by_sa_v5", "attack_mitigation_table_v5", "t14_procedure_extra_v5")),
]
# gate run name -> (tasks, track, rule), as the gate README assigns them
RUNS = {"A": (("t01", "t02", "t03"), "A", "strict"), "B": (("t15", "t18"), "B", "content"),
        "D": (("t19",), "D", "strict")}
PHASE = "regate_v5"
CONTROL_SET = "sft_stage2_v4"
# Profile v2_freeze (Dec 11): the new items in task means of build rv_v2p_20261211b (Attribution, Actor
# profile, Sigma rule writing) against the v5 Stage 2 training file and its CC BY-SA file only.
PROFILES = {
    "v2_freeze": {
        "BUILD": BASE / "benchmark_scaleup/phase2/benchmark_v2_provisional/rv_v2p_20261211b",
        "SETS": {k: SETS[k] for k in ("sft_stage2_v5", "sft_stage2_v5_cc_by_sa")},
        "RUNS": {k: RUNS[k] for k in ("B", "D")},
        "PHASE": "v2_freeze", "CONTROL_SET": "sft_stage2_v5"},
}
TASK_NAMES = {"t01": "CVE→Technique", "t02": "CVE→Primary impact", "t03": "CVE→Secondary impact",
              "t15": "Attribution", "t18": "Actor profile", "t19": "Sigma rule writing"}


def read_jsonl(path):
    with open(path, "rb") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ---------------------------------------------------------------------------
# setup


def cmd_setup(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)  # may hold scripts/ and logs/ only
    si = out / "subject_index"
    (si / "sentences").mkdir(parents=True)
    for name in ("context.json", "names_dictionary.json"):
        shutil.copy2(GATE / "subject_index" / name, si / name)
    shutil.copy2(GATE / "subject_index/sentences/_pre_cutoff.npy", si / "sentences/_pre_cutoff.npy")
    shutil.copytree(GATE / "index/task_templates_perfile", out / "index/task_templates_perfile")
    sets = [{"name": n, "role": "training", "paths": [str(p)], "used_by": "re-gate against SFT v4 and v5",
             "phase": PHASE} for n, p in SETS.items()]
    (si / "sets.json").write_text(json.dumps({"sets": sets}, indent=1), encoding="utf-8")

    items = out / "items"
    items.mkdir()
    counts: dict[str, Counter] = {}
    manifest = json.loads((BUILD / "manifest.json").read_text(encoding="utf-8"))
    for run, (tasks, _track, _rule) in RUNS.items():
        with open(items / f"new_{run}.jsonl", "xb") as fh:
            for task in tasks:
                with open(BUILD / "tasks" / f"{task}_test.jsonl", "rb") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        extra = json.loads(line)["meta"].get("extra") or {}
                        if extra.get("subset") == "frozen_v1":
                            continue
                        counts.setdefault(task, Counter())[extra.get("subset")] += 1
                        fh.write(line)
    run_tasks = {t for tasks, _tr, _ru in RUNS.values() for t in tasks}
    for task, m in ((t, m) for t, m in manifest["tasks"].items() if t in run_tasks):
        want = {k: v for k, v in m["per_subset"].items() if k != "frozen_v1"}
        if dict(counts.get(task, {})) != want:
            raise SystemExit(f"{task}: selected {dict(counts.get(task, {}))}, manifest says {want}")
    (items / "counts.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")

    # Positive control: frozen train items that are training rows (renamed, since the gate skips a
    # training row with the item's own id), and the frozen t15 test file under the strict rule.
    ctl = out / "control"
    ctl.mkdir()
    v4_ids = {r["id"] for r in read_jsonl(SETS[CONTROL_SET]) if r.get("task") == "t04"}
    n = 0
    with open(ctl / "t04_train_renamed.jsonl", "x", encoding="utf-8") as fh:
        for r in read_jsonl(FROZEN / "t04_train.jsonl"):
            if r["id"] not in v4_ids:
                continue
            cve = r["id"].split("t04_train_")[1]
            r["id"] = "control-" + r["id"]
            r["meta"].setdefault("extra", {})
            r["meta"]["extra"] = {**(r["meta"]["extra"] or {}), "subject": {"cve": [cve]}}
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
            if n == 5:
                break
    print(json.dumps({"counts": counts, "total": sum(sum(c.values()) for c in counts.values()), "control": n},
                     indent=1))


# ---------------------------------------------------------------------------
# post: families and rows behind each gate reason


def row_hash(row: dict) -> str:
    body = json.dumps([row.get("id"), row.get("messages")], sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(body.encode("utf-8")).hexdigest()


def finer_source(family: str, row: dict) -> str:
    """Finer origin of a row: the knowledge source in a v5 MCQ id, else the row's source field."""
    rid = str(row.get("id") or "")
    if rid.startswith("v5mcq::"):
        return rid.split("::")[1].split(":")[0]
    if family == "v4_or_older":
        return str(row.get("task") or "")
    return str(row.get("source") or "")


def family_of(row: dict, families: dict[str, str]) -> str:
    return families.get(row_hash(row), "v4_or_older")


def key_matches(row, keys: set[tuple[str, str]], names: dict, attack_ids: set[str], matcher, ambiguous_forms) -> set:
    """Which subject keys a row holds, with the gate's matching rules (see subject.run_join)."""
    text = subj.row_text(row)
    found = subj.extract_content(text, attack_ids)
    low = subj.lower_same_length(text)
    hits = matcher.find(low)
    cleaned = None
    out = set()
    for cls, key in keys:
        if cls in subj.CONTENT_CLASSES:
            if key in found[cls]:
                out.add((cls, key))
        elif cls == "names" and key in names:
            pos = hits.get(key)
            if pos and (not names[key]["ambiguous"]
                        or any(text[p:p + len(key)] in ambiguous_forms[key] for p in pos)):
                out.add((cls, key))
        else:
            if key in hits:
                out.add((cls, key))
                continue
            if "](" in low or "(citation:" in low:
                if cleaned is None:
                    cleaned = matcher.find(subj.clean_attack_text(low))
                if key in cleaned:
                    out.add((cls, key))
    return out


def excerpt(row, needle: str | None, width: int = 180) -> str:
    """At most ``width`` characters of the row around ``needle`` (lower case), else the last message."""
    text = " ".join(subj.row_text(row).split())
    i = text.lower().find(needle) if needle else -1
    if i < 0:
        msgs = row.get("messages") or []
        text = " ".join(str(msgs[1 if len(msgs) > 1 else 0].get("content", "")).split()) if msgs else text
        return text[:width]
    start = max(0, i - width // 2)
    return text[start:start + width]


W: dict = {}


def _init(state: dict) -> None:
    W.update(state)
    W["matcher"] = subj.TermMatcher(sorted({k for c, k in W["keys"] if c not in subj.CONTENT_CLASSES}))


def _scan(job):
    import numpy as np

    from cybercti.benchgate import text as tx
    from cybercti.benchgate.sentences import row_keys

    setname, path, start, end = job
    subject_hits: dict = {}
    text_hits: dict = {}
    families: Counter = Counter()
    hashes = []
    for offset, line in subj.iter_range(path, start, end, with_offset=True):
        row = json.loads(line)
        fam = family_of(row, W["families"])
        families[fam] += 1
        hashes.append(hashlib.sha1(line).hexdigest())
        rec = {"row_id": str(row.get("id") or ""), "byte_offset": offset, "detail": finer_source(fam, row)}
        found = [("key", k) for k in key_matches(row, W["keys"], W["names"], W["attack_ids"], W["matcher"],
                                                  W["forms"])]
        if W["sentences"]:
            found += [("sentence", ("sentence_sha1", k)) for k in row_keys(row) & W["sentences"]]
        for _kind, key in found:
            e = subject_hits.setdefault((setname, key, fam), {"rows": 0, "details": Counter(), "examples": []})
            e["rows"] += 1
            e["details"][rec["detail"]] += 1
            if len(e["examples"]) < 3:
                e["examples"].append({**rec, "excerpt": excerpt(row, key[1] if key[0] != "sentence_sha1" else None)})
        # Text: every row's shared 13-grams with the items the gate matched in this file.
        wanted = W["text"].get(setname)
        if not wanted:
            continue
        segs = tx.segments(row)[:255]
        parts, exact = [], set()
        for seg in segs:
            if not seg:
                continue
            exact.add(tx.exact_key(seg))
            parts.append(tx.compute_ngram_hashes(tx.tokens_to_hashes(tx.tokenize_for_ngrams(seg)), tx.NGRAM)[0])
        grams = np.unique(np.concatenate(parts)) if parts else np.empty(0, np.uint64)
        for (item, kind), q in wanted.items():
            if kind in ("ngram", "answer_ngram"):
                shared = np.intersect1d(grams, q["keys"], assume_unique=True)
                if not len(shared):
                    continue
                score = len(shared) / q["denom"]
            elif kind in ("exact", "exact_answer"):
                if q["key"] not in exact:
                    continue
                score = 1.0
            else:
                continue
            e = text_hits.setdefault((setname, item, kind, fam),
                                     {"rows": 0, "rows_over_floor": 0, "details": Counter(), "best": None})
            e["rows"] += 1
            e["rows_over_floor"] += score >= tx.NGRAM_MIN_CONTAINMENT
            e["details"][rec["detail"]] += 1
            if e["best"] is None or score > e["best"]["score"]:
                needle = None
                if kind in ("ngram", "answer_ngram"):
                    needle = _first_shared_words(segs, set(shared.tolist()))
                e["best"] = {**rec, "score": round(score, 4), "excerpt": excerpt(row, needle)}
    return setname, start, subject_hits, text_hits, families, hashes


def _first_shared_words(segs: list[str], shared: set) -> str | None:
    """The first words of the row's first shared 13-gram, to centre the excerpt on it."""
    from cybercti.benchgate import text as tx

    for seg in segs:
        toks = tx.tokenize_for_ngrams(seg)
        grams = tx.compute_ngram_hashes(tx.tokens_to_hashes(toks), tx.NGRAM)[0]
        for i, g in enumerate(grams.tolist()):
            if g in shared:
                return " ".join(toks[i:i + 3]).lower()
    return None


def load_results(out: Path) -> dict[str, dict]:
    results = {}
    for run in RUNS:
        for r in read_jsonl(out / f"gate_{run}" / "gate_result.jsonl"):
            if r["item_id"] in results:
                raise SystemExit(f"item id twice: {r['item_id']}")
            results[r["item_id"]] = r
    return results


def severity(reason: dict) -> str:
    if reason.get("counted", True):
        return "fail"
    return "minor" if reason.get("minor") else "reported_not_counted"


def _present(grams, sorted_keys):
    """The sorted unique ``grams`` that occur in the sorted array ``sorted_keys``."""
    import numpy as np

    if not len(sorted_keys) or not len(grams):
        return grams[:0]
    pos = np.searchsorted(sorted_keys, grams)
    pos[pos >= len(sorted_keys)] = 0
    return grams[sorted_keys[pos] == grams]


def item_status(result: dict) -> str:
    if not result["pass"]:
        return "fail"
    return "minor" if result.get("text_overlap_minor") else "clean"


def cmd_post(args) -> None:
    import numpy as np

    from cybercti.benchgate.text import TextGate
    from cybercti.schema import Item

    out = Path(args.out)
    for name in ("flags.jsonl", "summary.json"):
        if (out / name).exists():
            raise SystemExit(f"{out / name} exists")
    index = subj.Index(out / "subject_index")
    results = load_results(out)
    items = {}
    for run in RUNS:
        for line in open(out / "items" / f"new_{run}.jsonl", "rb"):  # noqa: SIM115
            it = Item.model_validate_json(line)
            items[it.id] = it
    if set(items) != set(results):
        raise SystemExit("gate results do not cover the items")

    families: dict[str, str] = {}
    family_rows: Counter = Counter()
    for p in FAMILY_FILES:
        for row in read_jsonl(p):
            h = row_hash(row)
            if families.get(h, p.stem) != p.stem:
                raise SystemExit(f"row in two families: {row.get('id')}")
            families[h] = p.stem
            family_rows[p.stem] += 1

    # Subject keys and text matches to locate.
    keys, sentences = set(), set()
    text: dict = defaultdict(dict)
    tg = TextGate(out / "index")
    queries = {i: tg._query(it) for i, it in items.items()}
    # Each set's sorted 13-gram keys, loaded once (an NpzFile re-reads the array on every access).
    ng_keys = {f["group"]: np.load(tg.dir / "files" / f"{f['file_id']}.npz")["ng_keys"] for f in tg.files}
    for i, r in results.items():
        for x in r["reasons"]:
            if x["check"] == "subject" and "key" in x:
                cls = "attack_id" if x["class"].startswith("attack_id") else x["class"]
                if cls == "names_ambiguous":
                    cls = "names" if f"names:{x['key']}" in r["keys_checked"] else "strings"
                if not x["class"].startswith("attack_id_"):
                    keys.add((cls, x["key"]))
            elif x["check"] == "subject_sentence" and "key" in x:
                sentences.add(x["key"])
            elif x["check"] == "text":
                q, kind = queries[i], x["kind"]
                if kind in ("ngram", "answer_ngram"):
                    grams = q["ng"] if kind == "ngram" else q["ans_ng"]
                    kept = _present(grams, ng_keys[x["set"]])
                    text[x["set"]][(i, kind)] = {"keys": kept, "denom": max(1, len(grams))}
                elif kind in ("exact", "exact_answer"):
                    text[x["set"]][(i, kind)] = {"key": q["ex"] if kind == "exact" else q["ex_ans"]}
    state = {"keys": keys, "sentences": sentences, "text": dict(text), "families": families,
             "names": {k: index.names[k] for c, k in keys if c == "names" and k in index.names},
             "forms": {k: set(index.names[k]["forms"]) for c, k in keys if c == "names" and k in index.names},
             "attack_ids": set(index.context["attack_ids"])}
    jobs = [(n, p, a, b) for n, paths in index.paths.items() for p, a, b in subj.chunk_ranges(paths)]
    subject_hits, text_hits = {}, {}
    set_families: dict = defaultdict(Counter)
    set_hashes: dict = defaultdict(set)
    with Pool(args.cpus, initializer=_init, initargs=(state,)) as pool:
        parts = pool.map(_scan, jobs, chunksize=1)
    for setname, _start, s_hits, t_hits, fams, hashes in sorted(parts, key=lambda p: (p[0], p[1])):
        set_families[setname].update(fams)
        set_hashes[setname].update(hashes)
        for k, v in s_hits.items():
            e = subject_hits.setdefault(k, {"rows": 0, "details": Counter(), "examples": []})
            e["rows"] += v["rows"]
            e["details"].update(v["details"])
            e["examples"] = (e["examples"] + v["examples"])[:3]
        for k, v in t_hits.items():
            e = text_hits.get(k)
            if e is None:
                text_hits[k] = v
                continue
            e["rows"] += v["rows"]
            e["rows_over_floor"] += v["rows_over_floor"]
            e["details"].update(v["details"])
            if v["best"]["score"] > e["best"]["score"]:
                e["best"] = v["best"]

    cooccur = json.loads((out / "subject_index/post_cutoff_id_rows.json").read_text(encoding="utf-8"))["ids"]
    paths = {n: p[0] for n, p in index.paths.items()}

    def row_at(setname, offset):
        with open(paths[setname], "rb") as f:
            f.seek(offset)
            return json.loads(f.readline())

    by_key: dict = defaultdict(dict)
    for (setname, key, fam), v in subject_hits.items():
        by_key[(setname, key)][fam] = v

    flags, mismatches = [], []
    for i, r in results.items():
        it = items[i]
        base = {"item_id": i, "task": it.task, "task_name": TASK_NAMES[it.task],
                "subset": (it.meta.extra or {}).get("subset"), "item_status": item_status(r)}
        for x in r["reasons"]:
            rule = f"{x['check']}:{x.get('class') or x.get('kind') or x.get('reason')}"
            f0 = {**base, "rule": rule, "severity": severity(x), "set": x.get("set"), "key": x.get("key")}
            found: list[dict] = []
            if x["check"] == "subject" and str(x.get("class")).startswith("attack_id_"):
                sk = {str(k) for k in ((it.meta.extra or {}).get("content_keys") or {}).get("sentence_sha1") or []}
                want_ctx = x["class"] == "attack_id_with_name_or_sentence"
                per: dict = defaultdict(list)
                for e in cooccur.get(x["key"], []):
                    if e["set"] != x["set"] or (e["has_name"] or bool(sk & set(e["sentence_keys"]))) != want_ctx:
                        continue
                    row = row_at(e["set"], e["byte_offset"])
                    fam = family_of(row, families)
                    per[fam].append((row, e))
                for fam, rows in per.items():
                    row, e = rows[0]
                    found.append({"family": fam, "row_id": e["row_id"], "byte_offset": e["byte_offset"],
                                  "rows_matched": len(rows), "score": None,
                                  "source_detail": dict(Counter(finer_source(fam, rw) for rw, _ in rows)),
                                  "excerpt": excerpt(row, x["key"].lower())})
                expect = x["rows"]
            elif x["check"] in ("subject", "subject_sentence") and "key" in x:
                if x["check"] == "subject_sentence":
                    key = ("sentence_sha1", x["key"])
                    expect = None
                else:
                    cls = x["class"]
                    if cls == "names_ambiguous":
                        cls = "names" if f"names:{x['key']}" in r["keys_checked"] else "strings"
                    key = (cls, x["key"])
                    expect = x["rows"]
                for fam, v in by_key.get((x["set"], key), {}).items():
                    ex = v["examples"][0]
                    found.append({"family": fam, "row_id": ex["row_id"], "byte_offset": ex["byte_offset"],
                                  "rows_matched": v["rows"], "score": None, "source_detail": dict(v["details"]),
                                  "excerpt": ex["excerpt"],
                                  "more_row_ids": [e["row_id"] for e in v["examples"][1:]]})
            elif x["check"] == "text" and x["kind"] == "minhash":
                path = paths[x["set"]]
                for row in read_jsonl(path):
                    if str(row.get("id")) == x["row_id"]:
                        fam = family_of(row, families)
                        found.append({"family": fam, "row_id": x["row_id"], "rows_matched": 1,
                                      "score": x["jaccard"], "source_detail": {finer_source(fam, row): 1},
                                      "excerpt": excerpt(row, None)})
                        break
                expect = None
            elif x["check"] == "text":
                for (setname, item, kind, fam), v in text_hits.items():
                    if (setname, item, kind) != (x["set"], i, x["kind"]):
                        continue
                    b = v["best"]
                    found.append({"family": fam, "row_id": b["row_id"], "byte_offset": b["byte_offset"],
                                  "rows_matched": v["rows"], "rows_over_floor": v["rows_over_floor"],
                                  "score": b["score"], "source_detail": dict(v["details"]),
                                  "excerpt": b["excerpt"]})
                f0.update(gate_score=x.get("ratio", x.get("jaccard", 1.0)), gate_row_id=x["row_id"])
                expect = None
            else:
                flags.append({**f0, "reason": x.get("reason"), "family": None, "row_id": None, "score": None})
                continue
            total = sum(f["rows_matched"] for f in found)
            if not found or (expect is not None and total != expect):
                mismatches.append({"item_id": i, "rule": rule, "set": x.get("set"), "key": x.get("key"),
                                   "gate_rows": expect, "located_rows": total})
            flags.extend({**f0, **f} for f in found)

    flags.sort(key=lambda f: (f["task"], f["item_id"], f["rule"], str(f["set"]), str(f["family"])))
    with open(out / "flags.jsonl", "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(f, ensure_ascii=False) + "\n" for f in flags)

    def distinct(rows, *fields):
        groups: dict = defaultdict(set)
        for f in rows:
            groups[" | ".join(str(f[k]) for k in fields)].add(f["item_id"])
        return {k: len(v) for k, v in sorted(groups.items())}

    per_task = {}
    for task, name in TASK_NAMES.items():
        ids = [i for i in items if items[i].task == task]
        status = Counter(item_status(results[i]) for i in ids)
        tf = [f for f in flags if f["task"] == task]
        per_task[name] = {
            "checked": len(ids), "fail": status["fail"], "minor": status["minor"], "clean": status["clean"],
            "items_by_severity_rule": distinct(tf, "severity", "rule"),
            "items_by_severity_set": distinct(tf, "severity", "set"),
            "items_by_severity_set_family": distinct(tf, "severity", "set", "family"),
        }
    status = Counter(item_status(r) for r in results.values())
    has_norms = "sft_stage2_v5_norms" in set_hashes
    v5_only = set_hashes["sft_stage2_v5_norms"] - set_hashes["sft_stage2_v5"] if has_norms else set()
    summary = {
        "build": str(BUILD), "items_checked": len(items),
        "items": {k: status[k] for k in ("fail", "minor", "clean")},
        "by_task": per_task,
        "items_by_severity_rule": distinct(flags, "severity", "rule"),
        "items_by_severity_set": distinct(flags, "severity", "set"),
        "items_by_severity_set_family": distinct(flags, "severity", "set", "family"),
        "flag_lines": len(flags),
        "located_vs_gate_row_mismatches": mismatches,
        "minor_text_with_a_row_at_or_over_floor": sorted(
            {f"{f['item_id']} {f['set']}" for f in flags if f["severity"] == "minor" and f.get("rows_over_floor")}),
        "family_file_rows": dict(family_rows),
        "rows_by_set_family": {k: dict(v) for k, v in sorted(set_families.items())},
        "norms_rows_not_in_v5": len(v5_only) if has_norms else None,
        "v5_rows_not_in_norms": (len(set_hashes["sft_stage2_v5"] - set_hashes["sft_stage2_v5_norms"])
                                 if has_norms else None),
        "runs": {run: json.loads((out / f"gate_{run}/summary.json").read_text(encoding="utf-8"))["git"]
                 for run in RUNS},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("items_checked", "items", "items_by_severity_rule",
                                              "items_by_severity_set", "norms_rows_not_in_v5",
                                              "v5_rows_not_in_norms", "rows_by_set_family")},
                     indent=1, ensure_ascii=False))
    print("mismatches", len(mismatches), mismatches[:5])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "post"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cpus", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42, help="recorded only; the checks are deterministic")
    ap.add_argument("--profile", choices=["regate_v5", *PROFILES], default="regate_v5",
                    help="regate_v5: the Dec 11 re-gate (default); v2_freeze: see PROFILES")
    args = ap.parse_args(argv)
    if args.profile in PROFILES:
        globals().update(PROFILES[args.profile])
    {"setup": cmd_setup, "post": cmd_post}[args.cmd](args)


if __name__ == "__main__":
    main()
