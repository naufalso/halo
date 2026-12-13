"""Stage 5 comparison: overlap between an SFT training set and eval sets, per eval item.

Two measures, as the Stage 5 comparison spec asks:

1. Word 13-grams of prompts plus answers, with the Stage 4 code (`scripts/stage4_assemble_sft.py`:
   `ngrams` drops 13-grams mostly made of CVSS vector tokens; per-file template 13-grams, those in
   at least max(3, 1% + 1) of a file's items, are ignored). Train side: the user prompt, the reasoning
   and the reply of each row; templates found per task. Eval side: the user turns plus the answer
   when it is prose (Stage 4 `substantive_answer`); templates found per eval file. Two levels: "any"
   (the item shares one non-template 13-gram with any train row, the strict Stage 4 test) and
   "coverage" (at least 3 shared and at least 50% of the item's non-template 13-grams occur in the
   train set). Common phrasing, such as NVD's "allows remote attackers to execute arbitrary code
   via", trips the "any" test without the item's record being in the train set; coverage does not.
   The count without template removal is reported too.
2. Record IDs: the same CVE or GHSA ID in the prompt or answer of both; the same item-specific text
   line (a prompt line that is not a template line, at least 6 words, after dropping a short
   "Label:" prefix; this covers ATT&CK procedure text, CAPEC examples and scenarios too short for a
   13-gram); the same Sigma, Sentinel or Splunk rule title. Reported apart, as label overlap only
   (not record overlap): an item about a threat actor or a CAPEC entry whose gold actor name or CAPEC
   ID is the gold of a train item about one.

An eval item is in the main overlap list (`<suite>.txt`) if the coverage level of measure 1 or the
record part of measure 2 flags it; `<suite>.any13gram.txt` holds the strict "any" level and
`<suite>.label_only.txt` the label-only items. The JSON and the lists hold only counts and item IDs.
The --examples file holds up to 3 matched pairs per eval file with shared spans, for checking by
hand; it contains text from both sides and must stay outside git. Runs in the main .venv (numpy,
pyarrow, cybercti on PYTHONPATH) on a compute node.

Usage:
  python scripts/stage5_overlap.py --train dart=<parquet> --eval-default --out-json <json> \
      --list-dir <dir> --examples <json outside git>
  python scripts/stage5_overlap.py --train v1-tok25=<jsonl> --eval minerva_dev=<parquet> \
      --out-json <json> --list-dir <dir> --list-prefix v1-tok25__ --examples <json outside git>
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage4_assemble_sft as s4a  # noqa: E402  (Stage 4 13-gram helpers)
from cybercti.provenance import git_info, sha256_file  # noqa: E402

MAIN = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed")
STAGE3 = MAIN / "stage3/2025-07-01/tasks"
BENCH = MAIN / "benchmarks"
MINERVA_DEV = Path("$PROJECT_DIR/workspace/external/minerva_baseline/raw/minerva_base_dev.parquet")

CVE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)
GHSA = re.compile(r"\bGHSA(?:-[23456789cfghjmpqrvwx]{4}){3}\b", re.I)
CAPEC = re.compile(r"\bCAPEC-\d+\b", re.I)
RULE_HINT = re.compile(r"^\s*\"?(detection|logsource|query|search|queryFrequency|relevantTechniques)\"?\s*:", re.M)
TITLE = re.compile(r"^\s*\"?(title|name|displayName)\"?\s*:\s*\"?(.+?)\"?,?\s*$", re.M)
LABEL_PREFIX = re.compile(r"^[A-Za-z][A-Za-z /&()'-]{0,40}:\s+")
WORD = re.compile(r"[a-z0-9]+")
ACTOR_TASKS = {"threat_actor"}


def norm(text: str) -> str:
    return " ".join(WORD.findall(text.lower()))


def gold_actors(answer: str, task: str) -> set[str]:
    """Gold actor names of an item about a threat actor: a JSON answer with a group key (our files,
    CTIBench and AthenaBench TAA), or the plain answer of MINERVA's threat_actor task."""
    try:
        a = json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        a = None
    if isinstance(a, dict):
        for k in ("groups", "group", "actor", "actors", "threat_actor"):
            if k in a:
                v = a[k]
                return {norm(x) for x in (v if isinstance(v, list) else [v]) if isinstance(x, str) and x.strip()}
        return set()
    if task in ACTOR_TASKS and answer and len(answer) < 80:
        return {norm(answer)}
    return set()


def answer_text(answer: str) -> str:
    """The answer with JSON string values unescaped (a t19 answer holds a whole Sigma rule)."""
    try:
        a = json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        return answer
    out = []

    def walk(x):
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(a)
    return "\n".join(out)


class Item:
    __slots__ = ("id", "task", "user", "answer", "extra")

    def __init__(self, id_: str, task: str, user: str, answer: str, extra: str = ""):
        self.id, self.task, self.user, self.answer, self.extra = id_, task, user, answer, extra


def load_jsonl_items(path: Path) -> list[Item]:
    out = []
    for ln in open(path, encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        user = "\n".join(m.get("content") or "" for m in r.get("prompt") or [] if m.get("role") == "user")
        out.append(Item(r["id"], r.get("task") or path.stem, user, str(r.get("answer") or "")))
    return out


def load_minerva_dev(path: Path) -> list[Item]:
    out = []
    for r in pq.read_table(path).to_pylist():
        user = "\n".join(m["content"] for m in r["prompt"] if m["role"] == "user")
        ei = r["extra_info"]
        out.append(Item(f"minerva_dev_{ei['index']}", ei.get("task") or r["data_source"], user,
                        str(r["reward_model"]["ground_truth"] or "")))
    return out


def load_train(path: Path) -> list[Item]:
    """Train rows: DART parquet (rows with analysis and final, as trained) or a Halo SFT jsonl."""
    out = []
    if path.suffix == ".parquet":
        for r in pq.read_table(path).to_pylist():
            a, f = r["response_analysis"] or "", r["response_final"] or ""
            if not a.strip() or not f.strip():
                continue
            out.append(Item(f"{r['uid']}#{r['accepted_rank']}", r["task"], r["prompt"], str(r["answer"] or ""),
                            a + "\n" + f))
    else:
        for n, ln in enumerate(open(path, encoding="utf-8")):
            r = json.loads(ln)
            m = r["messages"]
            user = "\n".join(x["content"] for x in m if x["role"] == "user")
            reply = m[-1]["content"]
            gold = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", reply)  # the reply is the (correct) answer
            # Mid-training rows carry no task, sample_idx or reasoning: they group by source and form.
            task = r.get("task") or f"{r.get('source')}:{r.get('form')}"
            out.append(Item(f"{r['id']}#{r.get('sample_idx', '')}#{n}", task, user, gold,
                            (m[-1].get("reasoning") or "") + "\n" + reply))
    return out


def template_lines(items: list[Item]) -> set[str]:
    df = collections.Counter()
    for it in items:
        df.update({norm(x) for x in it.user.splitlines() if x.strip()})
    thr = max(3, len(items) // 100 + 1)
    return {k for k, v in df.items() if v >= thr}


def content_lines(it: Item, tpl: set[str]) -> set[str]:
    out = set()
    for x in it.user.splitlines():
        n = norm(x)
        if not n or n in tpl:
            continue
        n2 = norm(LABEL_PREFIX.sub("", x.strip()))
        if len(n2.split()) >= 6:
            out.add(n2)
    return out


def record_ids(text: str) -> set[str]:
    ids = {m.upper() for m in CVE.findall(text)} | {m.upper() for m in GHSA.findall(text)}
    if RULE_HINT.search(text):
        for _, t in TITLE.findall(text):
            t = norm(t)
            if len(t) >= 15:
                ids.add("rule:" + t)
    return ids


def grams_of(texts: list[str]) -> list[np.ndarray]:
    return [s4a.ngrams(t) for t in texts]


def by_group(items: list[Item], key) -> dict[str, list[int]]:
    g = collections.defaultdict(list)
    for i, it in enumerate(items):
        g[key(it)].append(i)
    return g


def build_train_index(train: list[Item]) -> dict:
    texts = [it.user + "\n" + it.extra for it in train]
    grams = grams_of(texts)
    tpl = set()
    for idxs in by_group(train, lambda it: it.task).values():
        tpl |= s4a.doc_freq_templates([grams[i] for i in idxs])
    tplv = np.fromiter(tpl, dtype=np.uint64, count=len(tpl))
    cat = np.concatenate(grams) if grams else np.empty(0, np.uint64)
    row_of = np.repeat(np.arange(len(grams)), [len(g) for g in grams])
    allv, first, df = np.unique(cat, return_index=True, return_counts=True)
    keep = ~np.isin(allv, tplv)
    keys, owner, kdf = allv[keep], row_of[first][keep], df[keep]
    del cat, row_of
    lines: dict[str, int] = {}
    rec, actors, capec = collections.Counter(), set(), set()
    for idxs in by_group(train, lambda it: it.task).values():
        tl = template_lines([train[i] for i in idxs])
        for i in idxs:
            for ln in content_lines(train[i], tl):
                lines.setdefault(ln, i)
    for it in train:
        rec.update(record_ids(it.user + "\n" + answer_text(it.answer)))
        actors |= gold_actors(it.answer, it.task)
        if it.task.startswith("capec_example_to_capec") or '"capec"' in it.answer.lower():
            capec |= {m.upper() for m in CAPEC.findall(it.answer)}
    return {"keys_raw": allv, "keys": keys, "owner": owner, "df": kdf, "template_ngrams": len(tpl),
            "lines": lines, "record_ids": rec, "actors": actors, "capec": capec, "rows": len(train),
            "train": train}


def lookup(grams: np.ndarray, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions in keys and a hit mask for grams."""
    if len(grams) == 0 or len(keys) == 0:
        return np.zeros(len(grams), np.int64), np.zeros(len(grams), bool)
    pos = np.searchsorted(keys, grams)
    pos[pos >= len(keys)] = 0
    return pos, keys[pos] == grams


COV_MIN, COV_MIN_SHARED = 0.5, 3


def check_eval(name: str, items: list[Item], idx: dict, examples: list) -> dict:
    texts = [it.user + "\n" + s4a.substantive_answer(it.answer) for it in items]
    grams = grams_of(texts)
    tpl = s4a.doc_freq_templates(grams)
    tplv = np.fromiter(tpl, dtype=np.uint64, count=len(tpl))
    tl = template_lines(items)
    train = idx["train"]
    flag = collections.defaultdict(list)
    src_task = collections.Counter()
    cov_hist = collections.Counter()
    n_ex = 0
    for it, g, text in zip(items, grams, texts, strict=True):
        if lookup(g, idx["keys_raw"])[1].any():
            flag["ngram13_raw"].append(it.id)
        g_nt = g[~np.isin(g, tplv)]
        pos, m = lookup(g_nt, idx["keys"])
        n_sh = int(m.sum())
        cov = n_sh / max(1, len(g_nt))
        src = None
        if n_sh:
            flag["ngram13"].append(it.id)
            cov_hist[min(9, int(cov * 10))] += 1
            src = collections.Counter(idx["owner"][pos[m]].tolist()).most_common(1)[0][0]
            if n_sh >= COV_MIN_SHARED and cov >= COV_MIN:
                flag["ngram13_cov50"].append(it.id)
        ids = record_ids(it.user + "\n" + answer_text(it.answer))
        shared = {x for x in ids if x in idx["record_ids"]}
        if any(x.startswith("CVE-") for x in shared):
            flag["cve"].append(it.id)
        if any(x.startswith("GHSA-") for x in shared):
            flag["ghsa"].append(it.id)
        if any(x.startswith("rule:") for x in shared):
            flag["rule_title"].append(it.id)
        same = [idx["lines"][x] for x in content_lines(it, tl) if x in idx["lines"]]
        if same:
            flag["same_text_line"].append(it.id)
            src = same[0]
        act = gold_actors(it.answer, it.task)
        if act & idx["actors"]:
            flag["label_actor"].append(it.id)
        if "capec" in it.answer.lower() and {m_.upper() for m_ in CAPEC.findall(it.answer)} & idx["capec"]:
            flag["label_capec"].append(it.id)
        in_main = bool(same) or bool(shared) or (n_sh >= COV_MIN_SHARED and cov >= COV_MIN)
        if in_main and src is not None:
            src_task[f"{it.task} <- {train[src].task}"] += 1
            if n_ex < 3:
                n_ex += 1
                spans = s4a.shared_spans(text, set(g_nt[m].tolist()), limit=2) if n_sh else []
                examples.append({"eval_file": name, "eval_id": it.id, "eval_task": it.task, "train_id": train[src].id,
                                 "train_task": train[src].task, "coverage": round(cov, 3), "shared_ngrams": n_sh,
                                 "same_line": bool(same), "spans": spans})
    main = set()
    for k in ("ngram13_cov50", "cve", "ghsa", "rule_title", "same_text_line"):
        main |= set(flag[k])
    label_only = (set(flag["label_actor"]) | set(flag["label_capec"])) - main
    order = {it.id: i for i, it in enumerate(items)}
    return {
        "items": len(items),
        "eval_template_ngrams": len(tpl),
        "counts": {k: len(set(v)) for k, v in sorted(flag.items())},
        "coverage_deciles_of_items_with_any_shared_13gram": {f"{k / 10:.1f}": v for k, v in sorted(cov_hist.items())},
        "main_by_task_pair": dict(src_task.most_common()),
        "main": sorted(main, key=order.get),
        "label_only": sorted(label_only, key=order.get),
        "by_measure": {k: sorted(set(v), key=order.get) for k, v in sorted(flag.items())},
    }


BENCH_GROUPS = ("athenabench", "ctibench", "cticonnect", "sigmahq")


def default_evals() -> dict[str, tuple[str, Path]]:
    """Keyed by '<suite>/<file name>': benchmarks/t18_test.jsonl and the Stage 3 t18_test.jsonl share a name."""
    ev = {}
    for p in sorted(STAGE3.glob("t*_dev.clean.jsonl")):
        ev[f"stage3_dev/{p.name}"] = ("stage3_dev", p)
    for p in sorted(STAGE3.glob("t*_test.jsonl")):
        ev[f"stage3_test/{p.name}"] = ("stage3_test", p)
    for p in sorted(BENCH.glob("*.jsonl")):
        pre = p.stem.split("_")[0]
        suite = pre if pre in BENCH_GROUPS else "bench_" + p.stem
        ev[f"{suite}/{p.name}"] = (suite, p)
    ev["minerva_dev/minerva_base_dev.parquet"] = ("minerva_dev", MINERVA_DEV)
    return ev


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", required=True, help="label=path[,path...] (DART parquet or Halo SFT jsonl files)")
    ap.add_argument("--eval", action="append", default=[], help="suite=path (jsonl item file or MINERVA dev parquet)")
    ap.add_argument("--eval-default", action="store_true", help="Stage 3 dev and test, all benchmarks, MINERVA dev")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--list-dir", type=Path, required=True)
    ap.add_argument("--list-prefix", default="")
    ap.add_argument("--examples", type=Path, required=True, help="examples file with shared text (keep outside git)")
    ap.add_argument("--seed", type=int, default=42, help="unused: deterministic")
    args = ap.parse_args()

    label, tpath = args.train.split("=", 1)
    tpaths = [Path(p) for p in tpath.split(",")]  # several files (shards) are one train set
    train = [it for p in tpaths for it in load_train(p)]
    assert len({it.id for it in train}) == len(train), "train ids not unique"
    idx = build_train_index(train)
    rid_types = collections.Counter(x.split("-")[0] if not x.startswith("rule:") else "rule" for x in idx["record_ids"])
    print(f"train {label}: rows {idx['rows']}, ngrams {len(idx['keys_raw'])}, non-template {len(idx['keys'])}, "
          f"template {idx['template_ngrams']}, content lines {len(idx['lines'])}, record ids {dict(rid_types)}, "
          f"actor labels {len(idx['actors'])}, capec labels {len(idx['capec'])}", flush=True)

    evals = default_evals() if args.eval_default else {}
    for spec in args.eval:
        suite, p = spec.split("=", 1)
        evals[f"{suite}/{Path(p).name}"] = (suite, Path(p))
    suites = collections.Counter(s for s, _ in evals.values())
    for s in ("stage3_dev", "stage3_test", "minerva_dev") if args.eval_default else ():
        assert suites[s] > 0, f"no eval files for {s}"

    result = {"train": {"label": label, "path": tpath, "sha256": ",".join(sha256_file(p) for p in tpaths), "rows": idx["rows"]},
              "git": git_info(), "ngram": s4a.NGRAM, "files": {}}
    per_suite_main, per_suite_label = collections.defaultdict(list), collections.defaultdict(list)
    examples: list = []
    per_suite_any = collections.defaultdict(list)
    for fname, (suite, p) in sorted(evals.items()):
        items = load_minerva_dev(p) if p.suffix == ".parquet" else load_jsonl_items(p)
        r = check_eval(fname, items, idx, examples)
        r.update({"suite": suite, "path": str(p), "sha256": sha256_file(p)})
        result["files"][fname] = r
        per_suite_main[suite] += r["main"]
        per_suite_label[suite] += r["label_only"]
        per_suite_any[suite] += r["by_measure"].get("ngram13", [])
        print(f"{fname:48s} items {r['items']:5d} main {len(r['main']):5d} label-only "
              f"{len(r['label_only']):4d} {r['counts']}", flush=True)

    args.examples.parent.mkdir(parents=True, exist_ok=True)
    args.examples.write_text(json.dumps(examples, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    args.list_dir.mkdir(parents=True, exist_ok=True)
    for suite in sorted(suites):
        (args.list_dir / f"{args.list_prefix}{suite}.txt").write_text(
            "".join(x + "\n" for x in per_suite_main[suite]), encoding="utf-8")
        (args.list_dir / f"{args.list_prefix}{suite}.label_only.txt").write_text(
            "".join(x + "\n" for x in per_suite_label[suite]), encoding="utf-8")
        (args.list_dir / f"{args.list_prefix}{suite}.any13gram.txt").write_text(
            "".join(x + "\n" for x in per_suite_any[suite]), encoding="utf-8")
    print("written", args.out_json, args.list_dir)


if __name__ == "__main__":
    main()
