"""Knowledge recall probe for mid-training checkpoints (scale-up v2, Dec 10).

Compares checkpoints before any SFT on what mid-training should have stored: ATT&CK catalog
facts (technique to mitigations and back, technique name to ID, technique to tactics), the
Stage 3 dev splits of t12, t13 and t14, and one general benchmark slice (forgetting check).

The recall slice is built from the PRE-CUTOFF catalog ATT&CK Enterprise 17.1 only. Its items are
catalog facts, not dataset items; no test split or benchmark item is used.

Subcommands (all CPU; the sbatch runs generation through stage5_minerva_eval.py generate):

  build    ATT&CK 17.1 STIX -> recall items JSONL (keys id, index, task, data_source, messages,
           ground_truth, meta). Seeded sample per kind; prints counts and the sha256.
  render   Render one probe prompt with the hub template and with a template file, thinking off,
           and report whether the two strings are identical.
  prepare  Write a run's inputs: t12/t13/t14 dev subsets (cap, seed), the general slice (cap,
           seed 42, inside the Stage 2 slice), a copy of the recall items, and run_meta.json.
  facts    Per probe item, its knowledge-set fact and whether that fact kept any row in the
           knowledge annealing mix (decontamination dropped some); checks that no probe prompt
           repeats a knowledge-set request and that the fact's replies carry the probe gold.
  score    Score recall predictions by set F1 against the catalog gold (strict JSON, as the repo
           scorers): per-row file, summary.json, summary.md; split by fact kept or dropped when
           the facts file exists.
  append   Add one row per run to results.md (the sbatch holds a flock around it).
  lenient  Rescore a run's dev and general replies with the fixed fallback of
           stage5_lenient_rescore.py; lenient.json and one row in results_lenient.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from cybercti.catalogs.attack import AttackCatalog, parent_technique_id
from cybercti.scoring.parsing import parse_json_reply

MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")
ATTACK_17_1 = MAIN_REPO / "data/raw/catalogs/attack/enterprise-attack-17.1.json"
DEV_DIR = MAIN_REPO / "data/processed/stage3/2025-07-01/tasks"
DEV_REL = "data/processed/stage3/2025-07-01/tasks"
DEV_TASKS = ("t12", "t13", "t14")
BENCH_DIR = MAIN_REPO / "data/processed/benchmarks"
GENERAL_SEED = 42
DATA_SOURCE = "attack-enterprise-17.1"
KINDS = ("t2m", "m2t", "name2id", "t2tac")
# m2t: (mitigation, tactic) pairs; there are only about 44 mitigations, so the reverse direction
# is scoped by tactic. Pairs with more gold techniques than this are left out.
M2T_MAX_GOLD = 20

SYSTEM = {
    "t2m": ("You are a cyber threat intelligence analyst. Give every MITRE ATT&CK Enterprise "
            "mitigation that ATT&CK maps to the technique below, as mitigation IDs. Reply with a "
            "single JSON object."),
    "m2t": ("You are a cyber threat intelligence analyst. Give every MITRE ATT&CK Enterprise "
            "technique and sub-technique of the tactic below that ATT&CK maps to the mitigation "
            "below, as technique IDs (Txxxx or Txxxx.xxx). Reply with a single JSON object."),
    "name2id": ("You are a cyber threat intelligence analyst. Give the MITRE ATT&CK Enterprise ID "
                "of the technique or sub-technique named below. Reply with a single JSON object."),
    "t2tac": ("You are a cyber threat intelligence analyst. Give every MITRE ATT&CK Enterprise "
              "tactic that the technique below belongs to, as tactic IDs. Reply with a single "
              "JSON object."),
}
REPLY = {
    "t2m": ("mitigations", '{"mitigations": ["Mxxxx"]}'),
    "m2t": ("techniques", '{"techniques": ["Txxxx or Txxxx.xxx"]}'),
    "name2id": ("technique", '{"technique": "Txxxx or Txxxx.xxx"}'),
    "t2tac": ("tactics", '{"tactics": ["TAxxxx"]}'),
}
ID_RE = {
    "t2m": re.compile(r"^\s*(M\d{4})\s*$", re.IGNORECASE),
    "m2t": re.compile(r"^\s*(T\d{4}(?:\.\d{3})?)\s*$", re.IGNORECASE),
    "name2id": re.compile(r"^\s*(T\d{4}(?:\.\d{3})?)\s*$", re.IGNORECASE),
    "t2tac": re.compile(r"^\s*(TA\d{4})\s*$", re.IGNORECASE),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


# ----------------------------------------------------------------------------- build


def display_name(attack: AttackCatalog, tid: str) -> str:
    """ATT&CK's own display form: 'Parent: Sub' for a sub-technique, the name otherwise."""
    tech = attack.techniques[tid]
    if tech.is_subtechnique and tech.parent_id in attack.techniques:
        return f"{attack.techniques[tech.parent_id].name}: {tech.name}"
    return tech.name


def _item(kind: str, n: int, user: str, gold: list[str], meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"recall_{kind}_{n:04d}",
        "task": f"recall_{kind}",
        "data_source": DATA_SOURCE,
        "messages": [{"role": "system", "content": SYSTEM[kind]},
                     {"role": "user", "content": f"{user}\n\nReply format: {REPLY[kind][1]}"}],
        "ground_truth": sorted(gold),
        "meta": meta,
    }


def build_items(attack: AttackCatalog, counts: dict[str, int], seed: int) -> list[dict[str, Any]]:
    """Seeded sample of catalog facts per kind. Sorted candidates, so the pick is reproducible."""
    techs = sorted(attack.techniques)
    items: list[dict[str, Any]] = []

    def pick(kind: str, cands: list[Any]) -> list[Any]:
        rng = random.Random(f"{seed}:{kind}")
        n = min(counts.get(kind, 0), len(cands))
        return sorted(rng.sample(cands, n), key=str)

    # Technique -> mitigations: techniques with at least one mitigation mapped to the exact ID.
    t2m = [t for t in techs if attack.technique_mitigations.get(t)]
    for i, tid in enumerate(pick("t2m", t2m)):
        items.append(_item("t2m", i, f"Technique: {tid} {display_name(attack, tid)}",
                           list(attack.technique_mitigations[tid]),
                           {"technique": tid}))

    # Mitigation -> techniques, scoped by tactic.
    by_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    for tid in techs:
        for mid in attack.technique_mitigations.get(tid, ()):
            for ta in attack.tactics_for_technique(tid):
                by_pair[(mid, ta)].add(tid)
    pairs = sorted(p for p, gold in by_pair.items() if 1 <= len(gold) <= M2T_MAX_GOLD)
    for i, (mid, ta) in enumerate(pick("m2t", pairs)):
        user = (f"Mitigation: {mid} {attack.mitigations[mid].name}\n"
                f"Tactic: {ta} {attack.tactics[ta].name}")
        items.append(_item("m2t", i, user, list(by_pair[(mid, ta)]),
                           {"mitigation": mid, "tactic": ta}))

    # Technique name -> ID: only display names that name one technique.
    names: dict[str, list[str]] = defaultdict(list)
    for tid in techs:
        names[display_name(attack, tid).casefold()].append(tid)
    unique = [t for t in techs if len(names[display_name(attack, t).casefold()]) == 1]
    for i, tid in enumerate(pick("name2id", unique)):
        items.append(_item("name2id", i, f"Technique name: {display_name(attack, tid)}", [tid],
                           {"technique": tid}))

    # Technique -> tactics.
    t2tac = [t for t in techs if attack.tactics_for_technique(t)]
    for i, tid in enumerate(pick("t2tac", t2tac)):
        items.append(_item("t2tac", i, f"Technique: {tid} {display_name(attack, tid)}",
                           list(attack.tactics_for_technique(tid)), {"technique": tid}))

    for i, it in enumerate(items):
        it["index"] = i
    return items


def cmd_build(args: argparse.Namespace) -> None:
    attack = AttackCatalog.from_stix_file(args.attack)
    counts = {"t2m": args.n_t2m, "m2t": args.n_m2t, "name2id": args.n_name2id, "t2tac": args.n_t2tac}
    items = build_items(attack, counts, args.seed)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; not overwriting")
    write_jsonl(args.out, items)
    per_kind: dict[str, list[int]] = defaultdict(list)
    for it in items:
        per_kind[it["task"]].append(len(it["ground_truth"]))
    info = {
        "attack": str(args.attack), "attack_sha256": sha256_file(args.attack), "seed": args.seed,
        "requested": counts, "m2t_max_gold": M2T_MAX_GOLD, "rows": len(items),
        "per_kind": {k: {"items": len(v), "gold_mean": round(sum(v) / len(v), 2), "gold_max": max(v)}
                     for k, v in sorted(per_kind.items())},
        "catalog": {"techniques": len(attack.techniques), "mitigations": len(attack.mitigations),
                    "tactics": len(attack.tactics)},
        "items_sha256": sha256_file(args.out), "git_commit": git_commit(),
    }
    write_json(args.out.with_suffix(".manifest.json"), info)
    print(json.dumps(info, indent=1))


# ---------------------------------------------------------------------------- render


def cmd_render(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.base))
    template = args.template.read_text(encoding="utf-8")
    rows = read_jsonl(args.items)[: args.n]
    same = 0
    for r in rows:
        msgs = r["messages"]
        hub = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
        ours = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False, chat_template=template)
        same += hub == ours
        if r is rows[0]:
            print("--- hub template\n" + hub + "\n--- " + args.template.name + "\n" + ours + "\n---")
    print(f"identical renders: {same}/{len(rows)}")


# --------------------------------------------------------------------------- prepare


def cmd_prepare(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    from stage5_eval_checkpoint import (
        _check_general_slice,
        _manifest_hashes,
        checkpoint_record,
    )

    from cybercti.eval.subsets import build
    from cybercti.provenance import code_fingerprint, git_info

    out: Path = args.out
    if (out / "run_meta.json").exists():
        raise SystemExit(f"{out} already holds a run; pick a new RUN_NAME")
    expected = _manifest_hashes(REPO / "data/manifests/datasets.yaml")
    dev_files = [DEV_DIR / f"{t}_dev.clean.jsonl" for t in DEV_TASKS]
    dev_sha = {}
    for f in dev_files:
        sha = sha256_file(f)
        if expected.get(f"{DEV_REL}/{f.name}") != sha:
            raise SystemExit(f"{f.name}: sha256 {sha} does not match the manifest")
        dev_sha[f.name] = sha
    dev = build(",".join(str(f) for f in dev_files), cap=args.cap, seed=args.seed,
                out_dir=out / "inputs/dev")
    general = build(str(BENCH_DIR / f"{args.general}.jsonl"), cap=args.general_cap,
                    seed=GENERAL_SEED, out_dir=out / "inputs/general")
    _check_general_slice(general)
    for part in ("dev", "general"):
        shutil.rmtree(out / f"inputs/{part}/rest", ignore_errors=True)
    (out / "inputs/dev_benchmarks.txt").write_text(
        ",".join(e["subset"] for e in dev["benchmarks"]) + "\n")
    (out / "inputs/general_benchmarks.txt").write_text(
        ",".join(e["subset"] for e in general["benchmarks"]) + "\n")
    if args.items_sha256 and sha256_file(args.items) != args.items_sha256:
        raise SystemExit(f"{args.items}: sha256 differs from {args.items_sha256}")
    items = read_jsonl(args.items)
    if args.recall_limit:
        per: dict[str, int] = defaultdict(int)
        kept = []
        for r in items:
            per[r["task"]] += 1
            if per[r["task"]] <= args.recall_limit:
                kept.append(r)
        items = kept
    write_jsonl(out / "inputs/recall_items.jsonl", items)
    commit, dirty = git_info()
    meta = {
        "git_commit": commit, "git_dirty": dirty, "git_code_fingerprint": code_fingerprint(),
        "checkpoint": checkpoint_record(args.ckpt or None, "full" if args.ckpt else "base"),
        "settings": json.loads(args.settings) if args.settings else {},
        "dev": {"cap": args.cap, "seed": args.seed, "source_sha256": dev_sha,
                "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]] for e in dev["benchmarks"]}},
        "general": {"cap": args.general_cap, "seed": GENERAL_SEED,
                    "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]]
                             for e in general["benchmarks"]}},
        "recall": {"items": str(args.items), "items_sha256": sha256_file(args.items),
                   "limit_per_kind": args.recall_limit, "rows": len(items)},
    }
    write_json(out / "run_meta.json", meta)
    print(f"dev {sum(e['subset_rows'] for e in dev['benchmarks'])}, general "
          f"{sum(e['subset_rows'] for e in general['benchmarks'])}, recall {len(items)}; "
          f"commit {commit[:7]} dirty={dirty}")


# ----------------------------------------------------------------------------- score


def set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred and not gold:
        return 1.0
    if not pred or not gold:
        return 0.0
    return 2.0 * len(pred & gold) / (len(pred) + len(gold))


def _parent(tid: str) -> str:
    return parent_technique_id(tid) if not tid.startswith("__invalid__") else tid


def score_reply(kind: str, gold: list[str], completion: str | None,
                finish_reason: str | None = None) -> dict[str, Any]:
    """Strict JSON reply, exact IDs (an entry that is not an ID counts as a wrong prediction).

    Returns f1 (exact IDs), f1_parent (technique kinds: both sides collapsed to parent IDs),
    exact (pred set equals gold set), parse_failed and truncated. A truncated reply scores 0.
    """
    key, _ = REPLY[kind]
    out = {"f1": 0.0, "f1_parent": 0.0, "exact": False, "parse_failed": False,
           "truncated": finish_reason == "length", "pred": None}
    if out["truncated"]:
        return out
    payload, _err = parse_json_reply(completion or "")
    value = payload.get(key) if isinstance(payload, dict) else None
    if kind == "name2id" and isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        out["parse_failed"] = True
        return out
    pred: list[str] = []
    for v in value:
        m = ID_RE[kind].match(v) if isinstance(v, str) else None
        tok = m.group(1).upper() if m else f"__invalid__:{str(v).strip()}"
        if tok not in pred:
            pred.append(tok)
    if kind == "name2id" and len(pred) > 1:
        pred = pred[:1]  # one ID asked for; only the first counts
    gold_set = {g.upper() for g in gold}
    out.update(pred=pred, f1=set_f1(set(pred), gold_set), exact=set(pred) == gold_set)
    if kind in ("m2t", "name2id"):
        out["f1_parent"] = set_f1({_parent(p) for p in pred}, {_parent(g) for g in gold_set})
    else:
        out["f1_parent"] = out["f1"]
    return out


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per kind and ALL; with fact status on the rows, also '<kind>|kept' and '<kind>|dropped'."""
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
        if r.get("fact_kept") is not None:
            tag = "kept" if r["fact_kept"] else "dropped"
            by[f"{r['task']}|{tag}"].append(r)
            by[f"ALL|{tag}"].append(r)
    out = {}
    for task, rs in [*sorted(by.items()), ("ALL", rows)]:
        n = len(rs)
        out[task] = {
            "total": n,
            "exact": sum(r["exact"] for r in rs),
            "f1": sum(r["f1"] for r in rs) / n if n else 0.0,
            "f1_parent": sum(r["f1_parent"] for r in rs) / n if n else 0.0,
            "parse_failures": sum(r["parse_failed"] for r in rs),
            "truncated": sum(r["truncated"] for r in rs),
            "api_errors": sum(bool(r.get("api_error")) for r in rs),
        }
    return out


def cmd_score(args: argparse.Namespace) -> None:
    items = {r["id"]: r for r in read_jsonl(args.items)}
    preds = {r["id"]: r for r in read_jsonl(args.preds)}
    missing = sorted(set(items) - set(preds))
    if missing:
        raise SystemExit(f"{len(missing)} items have no prediction, e.g. {missing[:3]}")
    facts = None
    if args.facts and Path(args.facts).exists():
        facts = json.loads(Path(args.facts).read_text())["items"]
    rows = []
    for iid, it in items.items():
        p = preds[iid]
        kind = it["task"].removeprefix("recall_")
        res = score_reply(kind, it["ground_truth"], p.get("completion"), p.get("finish_reason"))
        fk = facts[iid]["kept"] if facts is not None else None
        rows.append({"id": iid, "task": it["task"], "gold": it["ground_truth"], "fact_kept": fk,
                     "completion": p.get("completion"), "api_error": p.get("api_error"), **res})
    summary = summarize(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "scored.jsonl", rows)
    write_json(args.out / "summary.json", {"items": str(args.items),
                                           "items_sha256": sha256_file(args.items),
                                           "facts": str(args.facts) if facts is not None else None,
                                           "facts_sha256": sha256_file(Path(args.facts))
                                           if facts is not None else None,
                                           "preds": str(args.preds), "summary": summary})
    lines = ["| kind | n | F1 | F1 parent | exact | parse fail | truncated |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for task, s in summary.items():
        lines.append(f"| {task} | {s['total']} | {100 * s['f1']:.1f} | {100 * s['f1_parent']:.1f} "
                     f"| {s['exact']}/{s['total']} | {s['parse_failures']} | {s['truncated']} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- facts


FACT_RID = {"t2m": ("technique_mitigations", "M"), "m2t": ("mitigation_techniques", "T"),
            "name2id": ("technique_tactics", "TA"), "t2tac": ("technique_tactics", "TA")}
ANY_ID = {"M": re.compile(r"\bM\d{4}\b"), "T": re.compile(r"\bT\d{4}(?:\.\d{3})?\b"),
          "TA": re.compile(r"\bTA\d{4}\b")}
PROBE_LEADS = ("Technique:", "Mitigation:", "Tactic:", "Technique name:", "Reply format:")


def fact_key(item: dict[str, Any]) -> str:
    """Knowledge-set fact (scripts/scaleup_knowledge_set.py, '<relation>:<subject id>') that a
    probe item asks about. m2t asks for the tactic slice of the mitigation's technique list;
    name2id uses the technique's own subject fact (its tactics row names it with its ID)."""
    kind = item["task"].removeprefix("recall_")
    rel = FACT_RID[kind][0]
    sid = item["meta"]["mitigation"] if kind == "m2t" else item["meta"]["technique"]
    return f"{rel}:{sid}"


def knowledge_fact(row_id: str) -> str | None:
    """'knowledge:technique_mitigations:T1001|knowledge_prose|a0' -> 'technique_mitigations:T1001'."""
    if not row_id.startswith("knowledge:"):
        return None
    return row_id.removeprefix("knowledge:").split("|", 1)[0]


def fact_table(items: list[dict[str, Any]], mix_rows: list[dict[str, Any]],
               built_rows: list[dict[str, Any]], hit_ids: list[str]) -> dict[str, Any]:
    """Per probe item: its fact, kept (at least one row of the fact in the training mix), row
    counts; plus the phrasing check (no probe prompt repeats a knowledge row) and a gold check
    (IDs in the fact's replies against the probe gold)."""
    mix_n: dict[str, int] = defaultdict(int)
    texts: dict[str, list[str]] = defaultdict(list)
    users: set[str] = set()
    for r in [*mix_rows, *built_rows]:
        f = knowledge_fact(str(r.get("id", "")))
        if f is None:
            continue
        users.add(r["messages"][0]["content"].strip())
        texts[f].append(r["messages"][-1]["content"])
    for r in mix_rows:
        f = knowledge_fact(str(r.get("id", "")))
        if f is not None:
            mix_n[f] += 1
    hits: dict[str, int] = defaultdict(int)
    for h in hit_ids:
        f = knowledge_fact(h)
        if f is not None:
            hits[f] += 1
    out: dict[str, Any] = {}
    gold_mismatch = []
    exact_prompt = 0
    for it in items:
        kind = it["task"].removeprefix("recall_")
        key = fact_key(it)
        out[it["id"]] = {"fact": key, "kept": mix_n[key] > 0, "mix_rows": mix_n[key],
                         "decontam_dropped_rows": hits[key]}
        user = it["messages"][1]["content"]
        exact_prompt += user.strip() in users or user.split("\n\nReply format:")[0].strip() in users
        if texts[key] and kind != "name2id":
            sid = key.split(":", 1)[1]
            found = {x for t in texts[key] for x in ANY_ID[FACT_RID[kind][1]].findall(t)} - {sid}
            gold = set(it["ground_truth"])
            if (kind == "m2t" and not gold <= found) or (kind != "m2t" and gold != found):
                gold_mismatch.append({"id": it["id"], "fact": key, "gold": sorted(gold),
                                      "knowledge": sorted(found)})
    leads = {lead: sum(lead in u for u in users) for lead in PROBE_LEADS}
    by_kind: dict[str, dict[str, int]] = defaultdict(lambda: {"kept": 0, "dropped": 0})
    for it in items:
        by_kind[it["task"]]["kept" if out[it["id"]]["kept"] else "dropped"] += 1
    return {
        "items": out,
        "by_kind": dict(by_kind),
        "dropped_facts": sorted({v["fact"] for v in out.values() if not v["kept"]}),
        "checks": {
            "knowledge_user_messages": len(users),
            "probe_prompts_equal_to_a_knowledge_request": exact_prompt,
            "knowledge_requests_containing_probe_lead": leads,
            "gold_mismatches": gold_mismatch,
            "items_with_fact_rows_to_check": sum(bool(texts[fact_key(it)]) for it in items),
        },
    }


def cmd_facts(args: argparse.Namespace) -> None:
    items = read_jsonl(args.items)
    kdir: Path = args.knowledge_dir
    built = [*read_jsonl(kdir / "knowledge.jsonl"), *read_jsonl(kdir / "knowledge_copy_b.jsonl")]
    hit_ids = [r["id"] for r in read_jsonl(kdir / "decontam_hits.jsonl")]
    table = fact_table(items, read_jsonl(args.mix), built, hit_ids)
    table["sources"] = {"items_sha256": sha256_file(args.items), "mix": str(args.mix),
                        "mix_sha256": sha256_file(args.mix), "knowledge_dir": str(kdir),
                        "git_commit": git_commit()}
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; not overwriting")
    write_json(args.out, table)
    print(json.dumps({k: v for k, v in table.items() if k != "items"}, indent=1))


# ---------------------------------------------------------------------------- append


HEADER = (
    "| run | checkpoint | step | t12 | t13 | t14 | mmlu_pro | t2m F1 | m2t F1 (parent) | "
    "name2id | t2tac F1 | m2t F1 fact kept / dropped | parse fail / trunc | job | commit |\n"
    "|---|---|---:|---|---|---|---|---|---|---|---|---|---|---|---|\n"
)
RESULTS_INTRO = """# Recall probe results (mid-training checkpoints, before SFT)

Thinking off, `gemma4-reasoning-effort-thinkoff.jinja` served as the chat template, greedy
(temperature 0), one pass, seed 42. Script `scripts/scaleup_recall_probe.py`, sbatch
`scripts/slurm/scaleup_recall_probe.sbatch`.

- t12, t13, t14: Stage 3 dev (`*_dev.clean.jsonl`), at most 300 items each (seed 42 rank), repo
  scorers via `python -m cybercti.eval`. Cell: mean score x100 (correct/total).
- mmlu_pro: 200 items (seed 42, inside the Stage 2 slice). Cell: accuracy x100 (correct/total).
- Recall slice from ATT&CK Enterprise 17.1 (catalog facts, no test or benchmark items), strict
  JSON reply, exact IDs: t2m technique to mitigations (set F1), m2t (mitigation, tactic) to
  techniques (set F1, and in brackets F1 with both sides collapsed to parent techniques),
  name2id technique name to ID (accuracy x100, correct/total), t2tac technique to tactics (set F1).
- m2t fact kept / dropped: m2t F1 over items whose knowledge-set fact (the mitigation's full
  technique list, `scripts/scaleup_knowledge_set.py`) has at least one row in the knowledge
  annealing mix, and over items whose fact lost every row to decontamination (M1030, M1031, M1037,
  M1042: 24 of 150 items). Every t2m and t2tac fact and 149 of 150 name2id facts are kept, so m2t
  is the only kind with a usable dropped group; the per-kind split is in each run's
  `recall/scored/summary.json` (`configs/eval/recall_probe_v1_facts.json`). The split is defined
  by the mix for every run; only the knowledge-annealed checkpoint was trained on that mix.
- Parse fail / trunc: summed over every part of the run.

"""


def _dev_cell(summary: dict[str, Any], task: str) -> tuple[str, int, int]:
    s = summary["per_seed"]["42"].get(task)
    if not s:
        return "n/a", 0, 0
    return (f"{100 * s['our_score']:.1f} ({s['correct']}/{s['total']})",
            s["parse_failures"], s["truncated"])


def cmd_append(args: argparse.Namespace) -> None:
    run: Path = args.run
    meta = json.loads((run / "run_meta.json").read_text())
    job = json.loads((run / "job.json").read_text()) if (run / "job.json").exists() else {}
    pf = tr = 0
    cells = []
    for part, tasks in (("dev", DEV_TASKS), ("general", (args.general,))):
        sp = run / part / "summary.json"
        summ = json.loads(sp.read_text()) if sp.exists() else None
        for t in tasks:
            if summ is None:
                cells.append("missing")
                continue
            c, p, t_ = _dev_cell(summ, t)
            cells.append(c)
            pf += p
            tr += t_
    rp = run / "recall/scored/summary.json"
    if rp.exists():
        rs = json.loads(rp.read_text())["summary"]
        t2m, m2t, n2i, tac = (rs.get(f"recall_{k}", {}) for k in KINDS)
        cells.append(f"{100 * t2m.get('f1', 0):.1f} (n={t2m.get('total', 0)})")
        cells.append(f"{100 * m2t.get('f1', 0):.1f} ({100 * m2t.get('f1_parent', 0):.1f}) "
                     f"(n={m2t.get('total', 0)})")
        cells.append(f"{100 * n2i.get('f1', 0):.1f} ({n2i.get('exact', 0)}/{n2i.get('total', 0)})")
        cells.append(f"{100 * tac.get('f1', 0):.1f} (n={tac.get('total', 0)})")
        kept, drop = rs.get("recall_m2t|kept"), rs.get("recall_m2t|dropped")
        cells.append("n/a" if kept is None else
                     f"{100 * kept['f1']:.1f} (n={kept['total']}) / "
                     + ("-" if drop is None else f"{100 * drop['f1']:.1f} (n={drop['total']})"))
        pf += rs["ALL"]["parse_failures"]
        tr += rs["ALL"]["truncated"]
    else:
        cells += ["missing"] * 5
    ck = meta["checkpoint"]
    name = "base (hub 4d7ae49)" if ck["kind"] == "base" else str(ck["path"]).replace(
        "$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/compare/", "")
    row = (f"| {run.name} | {name} | {ck.get('global_step') or '-'} | " + " | ".join(cells)
           + f" | {pf} / {tr} | {job.get('slurm_job_id', '?')} | {meta['git_commit'][:7]} |\n")
    res: Path = args.results
    if not res.exists():
        res.write_text(RESULTS_INTRO + HEADER, encoding="utf-8")
    with res.open("a", encoding="utf-8") as fh:
        fh.write(row)
    print(row, end="")


# --------------------------------------------------------------------------- lenient


LENIENT_HEADER = """# Recall probe: strict and lenient scores of the dev and general parts

Lenient rescore with the fixed fallback of `scripts/stage5_lenient_rescore.py` (last JSON object in
the reply, else the last option letter for multiple choice), applied only to replies the strict
scorer could not parse. The base model, thinking off, writes its working in the reply and ends
with a fenced JSON object, which the strict scorer counts as a parse failure. Cell: strict /
lenient, x100; parse failures strict -> lenient over the dev and general parts.

| run | t12 | t13 | t14 | mmlu_pro | parse fail strict -> lenient | job |
|---|---|---|---|---|---|---|
"""


def cmd_lenient(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    import yaml
    from stage5_lenient_rescore import item_map, rescore_part

    from cybercti.catalogs import CatalogBundle

    run: Path = args.run
    out = run / "lenient.json"
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    spec = yaml.safe_load((REPO / "configs/tasks.yaml").read_text())
    keys = {t["id"]: t.get("reply_key", "") for t in (spec.get("tasks") if isinstance(spec, dict) else spec)}
    cat = CatalogBundle.load_default(args.catalog_dir)
    items = item_map(run / "inputs")
    res: dict[str, Any] = {}
    for part in ("dev", "general"):
        pf = run / part / "predictions_seed42.jsonl"
        if pf.exists():
            for task, e in rescore_part(pf, items, cat, keys).items():
                res[task] = {k: v for k, v in e.items() if not k.startswith("item_")}
    write_json(out, res)
    cells = []
    pf_s = pf_l = 0.0
    for t in (*DEV_TASKS, args.general):
        e = res.get(t)
        if e is None:
            cells.append("missing")
            continue
        cells.append(f"{100 * e['strict']:.1f} / {100 * e['lenient']:.1f}")
        pf_s += e["parse_fail"] * e["rows"]
        pf_l += e["parse_fail_lenient"] * e["rows"]
    job = json.loads((run / "job.json").read_text()) if (run / "job.json").exists() else {}
    row = (f"| {run.name} | " + " | ".join(cells)
           + f" | {round(pf_s)} -> {round(pf_l)} | {job.get('slurm_job_id', '?')} |\n")
    if not args.results.exists():
        args.results.write_text(LENIENT_HEADER, encoding="utf-8")
    with args.results.open("a", encoding="utf-8") as fh:
        fh.write(row)
    print(row, end="")


# ------------------------------------------------------------------------------ main


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--attack", type=Path, default=ATTACK_17_1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-t2m", type=int, default=300)
    p.add_argument("--n-m2t", type=int, default=150)
    p.add_argument("--n-name2id", type=int, default=150)
    p.add_argument("--n-t2tac", type=int, default=150)
    p = sub.add_parser("render")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--template", type=Path, required=True)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=42, help="unused; rows are fixed")
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ckpt", default="")
    p.add_argument("--cap", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--general", default="mmlu_pro")
    p.add_argument("--general-cap", type=int, default=200)
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--items-sha256", default="")
    p.add_argument("--recall-limit", type=int, default=0, help="per kind, smoke runs only")
    p.add_argument("--settings", default="")
    p = sub.add_parser("score")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--preds", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--facts", default=str(REPO / "configs/eval/recall_probe_v1_facts.json"),
                   help="fact status per item (facts step); skipped when the file is missing")
    p.add_argument("--seed", type=int, default=42, help="unused; recorded by the caller")
    p = sub.add_parser("facts")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--mix", type=Path, default=MAIN_REPO / "outputs/scaleup/knowledge_v1/mix/midtrain-00000.jsonl")
    p.add_argument("--knowledge-dir", type=Path, default=MAIN_REPO / "outputs/scaleup/knowledge_v1/knowledge")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42, help="unused; no sampling")
    p = sub.add_parser("lenient")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--general", default="mmlu_pro")
    p.add_argument("--catalog-dir", type=Path, default=MAIN_REPO / "data/raw/catalogs")
    p.add_argument("--seed", type=int, default=42, help="unused")
    p = sub.add_parser("append")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--general", default="mmlu_pro")
    p.add_argument("--seed", type=int, default=42, help="unused")
    args = ap.parse_args(argv)
    {"build": cmd_build, "render": cmd_render, "prepare": cmd_prepare, "score": cmd_score,
     "facts": cmd_facts, "append": cmd_append, "lenient": cmd_lenient}[args.cmd](args)


if __name__ == "__main__":
    main()
