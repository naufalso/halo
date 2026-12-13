"""t14 label arm (comparison arm only, not a release candidate; coordinator, Dec 6).

Adds to an assembled SFT file (v1-tok25):
  - t14 gold rows: one row per non-RL t14 train item, the original t14 prompt and as reply exactly
    the gold answer in the format the prompt asks for ({"mitigations": [...]}), no reasoning,
    thinking off (row field reasoning_effort "off", as in the mid-training chat corpus).
  - catalog rows (task catalog_mitigations): for every active ATT&CK Enterprise technique and
    sub-technique created before the cutoff with at least one active "mitigates" relationship
    created before the cutoff (the mid-training seed rules, scripts/stage4_midtrain_seeds.py),
    3 requests per technique, phrasings chosen by a seeded sha256 ranking, and a reply listing
    every mitigation as ID and official name; thinking off. With --table stage3 the lists use every
    active mitigates relation whatever its date, which is the rule of the Stage 3 t14 gold
    (src/cybercti/tasks/t14.py through AttackCatalog); the default keeps the mid-training rule.
    With --relabel precutoff (coordinator decision, Dec 6) the t14 gold rows take the pre-cutoff
    list of the item's technique instead of the Stage 3 gold, and items whose technique was
    created after the cutoff (or has no pre-cutoff list) are dropped.
Checks (as scripts/stage4_assemble_sft.py): word 13-grams against every benchmark and CTI test
file. t14 gold rows are checked on the reply minus their own prompt and dropped on a hit; catalog
rows are catalog text (label exemption) and are checked whole, hits reported and kept. Rows whose
prompt names a test CVE are dropped. Report only: the same check with prompts included.
Also reports the gold-answer distribution of the t14 rows and how many rows the v1 5% answer cap
would remove, and the share of t14 and AthenaBench RMS gold sets that the table reproduces.

Writes <out>/sft_train.jsonl (base + t14 gold rows + catalog rows, hash-shuffled),
<out>/sft_train_anscap5.jsonl (the same with the v1 5% answer cap on the t14 gold rows),
<out>/catalog_rows.jsonl, <out>/t14_gold_rows.jsonl and <out>/report.json.

Usage: python scripts/stage4_label_arm.py --base <v1-tok25>/sft_train.jsonl --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cybercti.catalogs.attack import AttackCatalog
from cybercti.data import stage4 as s4
from cybercti.provenance import git_info, sha256_file

_spec = importlib.util.spec_from_file_location("assemble", ROOT / "scripts" / "stage4_assemble_sft.py")
asm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(asm)

DATA = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks")
STIX = Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs/attack/enterprise-attack.json")
RMS = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks/athenabench_rms.jsonl")
RL = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4/rl/v1/rl_candidates.jsonl")

PHRASINGS = [
    "Which ATT&CK mitigations apply to {tid} ({name})?",
    "List the MITRE ATT&CK Enterprise mitigations for technique {tid} ({name}).",
    "What mitigations does MITRE ATT&CK map to {tid} ({name})? Give each mitigation ID and name.",
    "Name every ATT&CK mitigation that addresses {name} ({tid}).",
    "Which MITRE ATT&CK mitigation IDs cover the technique {name} ({tid})?",
    "Give the ATT&CK Enterprise mitigations mapped to {tid}, {name}.",
    "I need the MITRE ATT&CK mitigations for {name} ({tid}). Which are they?",
    "For the ATT&CK technique {tid} ({name}), what are the mitigations?",
]
PER_TECHNIQUE = 3


def day(ts: object) -> str:
    s = str(ts or "")
    return s[:10] if len(s) >= 10 else ""


def mitre_id(o: dict) -> str | None:
    for r in o.get("external_references") or []:
        if r.get("source_name") == "mitre-attack" and r.get("external_id"):
            return str(r["external_id"]).upper()
    return None


def inactive(o: dict) -> bool:
    return bool(o.get("revoked") or o.get("x_mitre_deprecated"))


def mitigation_table(stix: Path, cutoff: str) -> tuple[dict[str, set[str]], dict[str, str], dict[str, str], dict]:
    """technique -> mitigations, technique names ("Parent: Sub"), mitigation names, counts."""
    objs = json.loads(stix.read_text(encoding="utf-8"))["objects"]
    by_stix = {o["id"]: o for o in objs if "id" in o}
    techs, stix_to_tech, mits = {}, {}, {}
    stats = collections.Counter()
    for o in objs:
        if o.get("type") == "attack-pattern":
            t = mitre_id(o)
            if not t or not t.startswith("T"):
                continue
            if inactive(o):
                stats["technique_inactive"] += 1
                continue
            if day(o.get("created")) >= cutoff:
                stats["technique_created_after_cutoff"] += 1
                continue
            techs[t] = o
            stix_to_tech[o["id"]] = t
        elif o.get("type") == "course-of-action" and not inactive(o):
            m = mitre_id(o)
            if m and re.fullmatch(r"M\d{4}", m):
                mits[m] = o
    table: dict[str, set[str]] = collections.defaultdict(set)
    table_all: dict[str, set[str]] = collections.defaultdict(set)  # any relation date (Stage 3 t14 gold rule)
    parent: dict[str, str] = {}
    for o in objs:
        if o.get("type") != "relationship" or inactive(o):
            continue
        src, tgt = by_stix.get(o.get("source_ref", "")), by_stix.get(o.get("target_ref", ""))
        if src is None or tgt is None:
            continue
        rt = o.get("relationship_type")
        if rt == "subtechnique-of":
            a, b = stix_to_tech.get(src["id"]), stix_to_tech.get(tgt["id"])
            if a and b:
                parent[a] = b
        elif rt == "mitigates":
            m, t = mitre_id(src), stix_to_tech.get(tgt["id"])
            if m in mits and t:
                table_all[t].add(m)
                if day(o.get("created")) >= cutoff:
                    stats["mitigates_created_after_cutoff"] += 1
                    continue
                table[t].add(m)
    names = {}
    for t, o in techs.items():
        p = parent.get(t)
        names[t] = f"{techs[p]['name']}: {o['name']}" if p in techs else o["name"]
    stats["techniques_active_pre_cutoff"] = len(techs)
    stats["techniques_with_pre_cutoff_mitigates"] = len(table)
    stats["techniques_with_any_mitigates"] = len(table_all)
    stats["techniques_whose_lists_differ"] = sum(1 for t in table_all if table_all[t] != table.get(t, set()))
    stats["mitigations"] = len(mits)
    return dict(table), dict(table_all), names, {m: o["name"] for m, o in mits.items()}, dict(stats)


def pick_phrasings(seed: int, tid: str) -> list[int]:
    order = sorted(range(len(PHRASINGS)), key=lambda k: hashlib.sha256(f"{seed}:phrasing:{tid}:{k}".encode()).hexdigest())
    return order[:PER_TECHNIQUE]


def reply_for(tid: str, name: str, mids: list[str], mit_names: dict[str, str]) -> str:
    lines = [f"- {m}: {mit_names[m]}" for m in mids]
    return f"MITRE ATT&CK maps these mitigations to {tid} ({name}):\n" + "\n".join(lines)


def label_row(messages: list[dict], rid: str, task: str, source: str, k: int) -> dict:
    return {"messages": messages, "id": rid, "task": task, "source": source, "sample_idx": k,
            "reasoning_effort": "off"}


def reproduces(items: list[dict], table: dict[str, set[str]]) -> dict:
    n = same = no_tech = 0
    for it in items:
        gold = set(json.loads(it["answer"]).get("mitigations", []))
        t = ((it.get("meta") or {}).get("extra") or {}).get("technique")
        n += 1
        if not t:
            no_tech += 1
            continue
        same += gold == table.get(t, set())
    return {"items": n, "gold_equals_table": same, "share": round(same / max(1, n), 4), "no_technique": no_tech}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True, help="assembled SFT file (v1-tok25)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoff", default="2025-07-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/datasets.yaml"))
    ap.add_argument("--config", type=Path, default=Path("configs/stage4_sft_v2.yaml"), help="for the v1 answer cap")
    ap.add_argument("--table", choices=["precutoff", "stage3"], default="precutoff",
                    help="catalog rows from mitigates relations created before the cutoff (mid-training seed "
                    "rule) or from every active relation (the rule of the Stage 3 t14 gold); techniques are "
                    "the pre-cutoff ones either way")
    ap.add_argument("--relabel", choices=["none", "precutoff"], default="none",
                    help="precutoff: t14 gold rows take the --table list of the item's technique (needs "
                    "--table precutoff); items whose technique has no list are dropped")
    args = ap.parse_args(argv)
    if args.relabel == "precutoff" and args.table != "precutoff":
        raise SystemExit("--relabel precutoff needs --table precutoff")
    commit, dirty = git_info()

    # t14 train items, checked against the manifest; RL candidates left out.
    path = DATA / "t14_train.clean.jsonl"
    man = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    want = {str(e["local_path"]): str(e["sha256"]) for e in man["datasets"] if e.get("local_path") and e.get("sha256")}
    if sha256_file(path) != want.get(f"data/processed/stage3/{args.cutoff}/tasks/{path.name}"):
        raise SystemExit(f"{path} does not match the manifest")
    items = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    rl_ids = {json.loads(x)["id"] for x in RL.read_text(encoding="utf-8").splitlines() if x.strip()}
    pool = [it for it in items if it["id"] not in rl_ids]

    table_pre, table_all, tnames, mnames, tstats = mitigation_table(STIX, args.cutoff)
    table = table_pre if args.table == "precutoff" else table_all

    # Gold rows. With --relabel precutoff the reply is the item's technique's list in the catalog
    # table (same JSON form as the Stage 3 answer); items with no such list are dropped.
    t14_rows = []
    relabel = collections.Counter()
    relabel_tech = collections.Counter()
    for it in sorted(pool, key=lambda x: x["id"]):
        answer = it["answer"]
        if args.relabel == "precutoff":
            t = it["meta"]["extra"]["technique"]
            if not table.get(t):
                relabel["dropped_technique_after_cutoff" if t not in tnames else "dropped_empty_list"] += 1
                continue
            new = json.dumps({"mitigations": sorted(table[t])})
            old = set(json.loads(answer)["mitigations"])
            if old == set(table[t]):
                if new != answer:
                    raise SystemExit(f"{it['id']}: same set but a different answer string")
                relabel["unchanged"] += 1
            else:
                relabel["changed"] += 1
                relabel_tech[t] += 1
                relabel["changed_removed_ids" if old > set(table[t]) else "changed_other"] += 1
                answer = new
        msgs = [{"role": m["role"], "content": m["content"], "reasoning": None} for m in it["prompt"]]
        msgs.append({"role": "assistant", "content": answer, "reasoning": None})
        t14_rows.append(label_row(msgs, it["id"], "t14",
                                  "t14_gold_label_precutoff" if args.relabel == "precutoff" else "t14_gold_label", 0))
    cat_rows = []
    for t in sorted(table):
        mids = sorted(table[t])
        reply = reply_for(t, tnames[t], mids, mnames)
        for k in pick_phrasings(args.seed, t):
            req = PHRASINGS[k].format(tid=t, name=tnames[t])
            msgs = [{"role": "user", "content": req, "reasoning": None},
                    {"role": "assistant", "content": reply, "reasoning": None}]
            cat_rows.append(label_row(msgs, f"catalog_mitigations:{t}#{k}", "catalog_mitigations",
                                      "mitre_attack_enterprise_stix", k))

    # 13-gram and test-CVE checks.
    against = asm.Against(asm.DEFAULT_AGAINST)
    parts = [("cti", r) for r in t14_rows] + [("general", r) for r in cat_rows]
    grams = [asm.row_grams(k, r) for k, r in parts]
    by_task = collections.defaultdict(list)
    for i, (_, r) in enumerate(parts):
        by_task[r["task"]].append(i)
    tpl: set[int] = set()
    for idxs in by_task.values():
        tpl |= asm.doc_freq_templates([grams[i] for i in idxs])
    drop, hits_t14, hits_cat = set(), [], []
    for i, (k, r) in enumerate(parts):
        found = {g: fn for g, fn in against.lookup(grams[i]).items() if g not in tpl}
        if found:
            rec = {"id": r["id"], "task": r["task"], "n_shared": len(found), "against": sorted(set(found.values())),
                   "spans": asm.shared_spans(asm.row_text(r), set(found))}
            if k == "cti":
                drop.add(i)
                hits_t14.append(rec)
            else:
                hits_cat.append(rec)
    # Report only: t14 rows with prompts included.
    full = [asm.ngrams(asm.row_text(r)) for r in t14_rows]
    ftpl = asm.doc_freq_templates(full)
    strict = sum(1 for g in full if any(x not in ftpl for x in against.lookup(g)))
    cve_re = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
    ghsa_re = re.compile(r"\bGHSA-[\w-]{14}\b", re.IGNORECASE)
    test_ids: set[str] = set()
    for f in against.files:
        txt = Path(f).read_text(encoding="utf-8")
        test_ids |= {m.upper() for m in cve_re.findall(txt)} | {m.upper() for m in ghsa_re.findall(txt)}
    id_drop = 0
    id_drop_rows = []
    for i, (k, r) in enumerate(parts):
        user = "\n".join(m["content"] for m in r["messages"] if m["role"] == "user")
        ids = {m.upper() for m in cve_re.findall(user)} | {m.upper() for m in ghsa_re.findall(user)}
        if ids & test_ids and i not in drop:
            drop.add(i)
            id_drop += 1
            id_drop_rows.append({"id": r["id"], "shared_ids": sorted(ids & test_ids)})
    t14_keep = [r for i, (k, r) in enumerate(parts) if k == "cti" and i not in drop]
    cat_keep = [r for i, (k, r) in enumerate(parts) if k == "general" and i not in drop]

    # Gold-answer distribution and the v1 5% answer cap (s4.fill with the v2 config, as the SFT
    # builder applies it: the cap holds at the final size, hash order).
    dist = collections.Counter(r["messages"][-1]["content"] for r in t14_keep)
    cfg, _ = s4.load_config(args.config)
    traces = [{"rank": 0, "hash": s4.h(args.seed, "label_cap", r["id"]), "gold": r["messages"][-1]["content"],
               "assigner": None, "row": r} for r in t14_keep]
    capped = [x["row"] for x in s4.fill("t14", traces, len(traces), cfg)]
    cap = max(1, math.floor(float(cfg["answer_share_budgeted"]) * len(capped)))

    base = [json.loads(x) for x in args.base.read_text(encoding="utf-8").splitlines() if x.strip()]
    if any(r["task"] == "catalog_mitigations" or str(r.get("source", "")).startswith("t14_gold_label") for r in base):
        raise SystemExit("the base file already holds label-arm rows")
    shuffle = lambda rows: sorted(rows, key=lambda r: hashlib.sha256(  # noqa: E731
        f"{args.seed}:shuffle:{r['source']}:{r['id']}:{r['sample_idx']}".encode()).hexdigest())
    args.out.mkdir(parents=True, exist_ok=True)
    outs = {
        "sft_train.jsonl": shuffle(base + t14_keep + cat_keep),
        "sft_train_anscap5.jsonl": shuffle(base + capped + cat_keep),
        "catalog_rows.jsonl": cat_keep,
        "t14_gold_rows.jsonl": t14_keep,
    }
    for name, rows in outs.items():
        with open(args.out / name, "w", encoding="utf-8") as fo:
            for r in rows:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    # RL holdout untouched: no RL candidate in the new rows.
    assert not ({r["id"] for r in t14_keep} & rl_ids)

    t14_test = [json.loads(x) for x in (DATA / "t14_test.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    dev_path = DATA / "t14_dev.jsonl"
    t14_dev = [json.loads(x) for x in dev_path.read_text(encoding="utf-8").splitlines() if x.strip()] if dev_path.exists() else []
    rms = [json.loads(x) for x in RMS.read_text(encoding="utf-8").splitlines() if x.strip()]
    full_cat = AttackCatalog.from_stix_file(STIX)
    full_table = {t: set(m) for t, m in full_cat.technique_mitigations.items()}

    def all_sets(tab: dict[str, set[str]]) -> dict:
        return {"t14_train_non_rl": reproduces(pool, tab), "t14_train_all": reproduces(items, tab),
                "t14_dev": reproduces(t14_dev, tab) if t14_dev else None,
                "t14_test": reproduces(t14_test, tab), "athenabench_rms": reproduces(rms, tab)}

    # t14 gold rows of this file whose gold differs from the catalog rows' list for the same technique.
    kept_ids = {r["id"] for r in t14_keep}
    tech_of = {it["id"]: it["meta"]["extra"]["technique"] for it in pool}
    gold_of = {r["id"]: set(json.loads(r["messages"][-1]["content"])["mitigations"]) for r in t14_keep}
    conflict = [i for i in kept_ids if tech_of[i] in table and gold_of[i] != table[tech_of[i]]]
    orig_answer = {it["id"]: it["answer"] for it in pool}
    changed_kept = [r for r in t14_keep if r["messages"][-1]["content"] != orig_answer[r["id"]]]
    changed_kept_tech = collections.Counter(tech_of[r["id"]] for r in changed_kept)
    report = {
        "purpose": "comparison arm only (label arm), not a release candidate",
        "git_commit": commit, "git_dirty": dirty, "seed": args.seed, "cutoff": args.cutoff,
        "catalog_table": args.table,
        "relabel": {"mode": args.relabel, "items_before_checks": dict(relabel),
                    "changed_by_technique_before_checks": dict(relabel_tech.most_common()),
                    "kept_rows_changed": len(changed_kept),
                    "kept_rows_changed_by_technique": dict(changed_kept_tech.most_common()),
                    "example": ({"id": changed_kept[0]["id"], "technique": tech_of[changed_kept[0]["id"]],
                                 "stage3": orig_answer[changed_kept[0]["id"]],
                                 "relabelled": changed_kept[0]["messages"][-1]["content"]} if changed_kept else None)},
        "t14_gold_rows_disagreeing_with_catalog_rows": {
            "rows": len(conflict), "share": round(len(conflict) / max(1, len(kept_ids)), 4),
            "techniques": len({tech_of[i] for i in conflict})},
        "base": {"path": str(args.base), "sha256": sha256_file(args.base), "rows": len(base)},
        "t14_train": {"path": str(path), "items": len(items), "rl_candidates": len(items) - len(pool),
                      "gold_rows": len(t14_rows), "kept": len(t14_keep)},
        "catalog": {"stix": str(STIX), "stix_sha256": sha256_file(STIX), **tstats,
                    "phrasings": PHRASINGS, "per_technique": PER_TECHNIQUE, "rows": len(cat_rows), "kept": len(cat_keep),
                    "mitigations_per_technique": dict(sorted(collections.Counter(len(v) for v in table.values()).items()))},
        "ngram13": {"against_files": len(against.files),
                    "t14_rows_dropped": len(hits_t14), "catalog_rows_with_hits_kept": len(hits_cat),
                    "catalog_hits": hits_cat[:50], "t14_hits": hits_t14[:50],
                    "t14_rows_with_hits_prompt_included_report_only": strict,
                    "rows_dropped_test_record_id_in_prompt": id_drop,
                    "distinct_shared_ids": len({x for d in id_drop_rows for x in d["shared_ids"]}),
                    "id_drop_hits": id_drop_rows},
        "t14_gold_distribution": {"distinct": len(dist), "largest_share": round(dist.most_common(1)[0][1] / len(t14_keep), 4),
                                  "singletons": sum(1 for n in dist.values() if n == 1),
                                  "top": [[a, n, round(n / len(t14_keep), 4)] for a, n in dist.most_common(15)],
                                  "v1_answer_cap_5pct": {"cap": cap, "rows_kept": len(capped), "rows_removed": len(t14_keep) - len(capped)}},
        "table_reproduces_gold": {
            "pre_cutoff_table": all_sets(table_pre),
            "all_relations_pre_cutoff_techniques": all_sets(table_all),
            "full_catalog_table_AttackCatalog": all_sets(full_table),
        },
        "outputs": {name: {"rows": len(rows), "sha256": sha256_file(args.out / name)} for name, rows in outs.items()},
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    keys = ("catalog_table", "relabel", "t14_gold_rows_disagreeing_with_catalog_rows", "t14_train", "catalog", "ngram13",
            "t14_gold_distribution", "table_reproduces_gold", "outputs")
    short = {k: report[k] for k in keys}
    short["catalog"] = {k: v for k, v in report["catalog"].items() if k != "phrasings"}
    short["ngram13"] = {k: v for k, v in report["ngram13"].items() if not k.endswith("_hits")}
    short["t14_gold_distribution"] = {k: v for k, v in report["t14_gold_distribution"].items() if k != "top"}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
