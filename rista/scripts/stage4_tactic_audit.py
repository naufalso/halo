"""Audit of ATT&CK tactic changes after the cutoff (measurement only; nothing is rebuilt).

1. Tactic-level differences between the last pre-cutoff release (17.1) and the release the
   generators use (data/raw/catalogs/attack/enterprise-attack.json, 20.1): new, removed and
   renamed tactics and technique-to-tactic links added or removed; 18.0 dates each change to
   before or after that release.
2. t13 items whose gold differs from the 17.1 links of their technique (Stage 3 train, dev,
   test), the SFT rows built on them, and rows of t12/t13/t14 (and other tasks) whose reasoning
   or reply names a changed tactic.
3. Catalog-check drops caused by post-cutoff names: each wrong pair is re-judged against the
   17.1 catalog; a reply counts as dropped by a rename when every wrong pair is fine under 17.1.
4. The mid-training corpus: rows naming post-cutoff tactic content.

Writes <out>/report.md and <out>/report.json, plus <out>/t13_changed_items.jsonl (one line per
Stage 3 t13 item whose gold needs a post-cutoff tactic fact).

Usage: python scripts/stage4_tactic_audit.py --out outputs/stage4/v2/tactics --seed 42
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cybercti.provenance import git_info  # noqa: E402

RAW = Path("$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs")
B17 = RAW / "attack" / "enterprise-attack-17.1.json"
B18 = RAW / "attack" / "enterprise-attack-18.0.json"
B20 = RAW / "attack" / "enterprise-attack.json"
TASKS = Path("$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks")
S = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4")
V = S / "v2"
SFT = {
    "v1-tok25": S / "sft_final/v1-tok25/sft_train.jsonl",
    "v1-large-tok25": S / "sft_final/v1-large-tok25/sft_train.jsonl",
    "v2-tok25": V / "sft_final/v2-tok25/sft_train.jsonl",
    "v2-large-tok25": V / "sft_final/v2-large-tok25/sft_train.jsonl",
    "v2-wide-tok25": V / "sft_final/v2-wide-tok25/sft_train.jsonl",
    "v2-full-tok25": V / "sft_final/v2-full-tok25/sft_train.jsonl",
    "v2.1-tok25": V / "sft_final/v2.1-tok25/sft_train.jsonl",
    "v2.1-large-tok25": V / "sft_final/v2.1-large-tok25/sft_train.jsonl",
    "v2.1-wide-tok25": V / "sft_final/v2.1-wide-tok25/sft_train.jsonl",
    "v2.1-full-tok25": V / "sft_final/v2.1-full-tok25/sft_train.jsonl",
    "label_arm_t14_precut (R4)": V / "label_arm_t14_precut/sft_train_anscap5.jsonl",
}
FLAGS = {
    "r1": S / "hints/catalog_check/flags_allpass.jsonl",
    "r2": V / "catalog/flags_r2.jsonl",
    "r3": V / "catalog/flags_r3.jsonl",
    "t14cat": V / "catalog/flags_t14cat.jsonl",
    "rlfull": V / "catalog/flags_rlfull.jsonl",
    "r1full (RL halves incl.)": V / "catalog/flags_r1full.jsonl",
    "teacher1 (final)": V / "teacher1_snapshot_v2.1/flags_teacher1.jsonl",
}
MIDTRAIN = sorted((S / "midtrain/corpus/final").glob("corpus-0000*.jsonl")) + sorted(
    (S / "midtrain/corpus/v1-chat").glob("corpus-0000*.jsonl")
)
T13_FILES = ["t13_train.clean", "t13_train", "t13_dev.clean", "t13_dev", "t13_test"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def mitre_id(o: dict) -> str | None:
    return next((r.get("external_id") for r in o.get("external_references", [])
                 if r.get("source_name") == "mitre-attack"), None)


def active(o: dict) -> bool:
    return not o.get("revoked") and not o.get("x_mitre_deprecated")


def release(path: Path) -> dict:
    objs = json.loads(path.read_text(encoding="utf-8"))["objects"]
    coll = next((o for o in objs if o.get("type") == "x-mitre-collection"), {})
    tactics, short = {}, {}
    for o in objs:
        if o.get("type") == "x-mitre-tactic" and active(o) and mitre_id(o):
            t = mitre_id(o)
            tactics[t] = {"name": o["name"], "short": o.get("x_mitre_shortname"),
                          "created": o.get("created", "")[:10], "modified": o.get("modified", "")[:10],
                          "description": o.get("description", "")}
            short[o.get("x_mitre_shortname")] = t
    techs = {}
    for o in objs:
        if o.get("type") != "attack-pattern" or not mitre_id(o) or not mitre_id(o).startswith("T"):
            continue
        t = mitre_id(o)
        if t in techs and techs[t]["active"] and not active(o):
            continue
        techs[t] = {
            "name": o.get("name"), "active": active(o), "created": o.get("created", "")[:10],
            "tactics": sorted({short[k["phase_name"]] for k in o.get("kill_chain_phases", []) or []
                               if k.get("kill_chain_name") == "mitre-attack" and k.get("phase_name") in short}),
        }
    by_stix = {o["id"]: o for o in objs if "id" in o}
    revoked_by = {}
    for o in objs:
        if o.get("type") == "relationship" and o.get("relationship_type") == "revoked-by":
            a, b = by_stix.get(o.get("source_ref")), by_stix.get(o.get("target_ref"))
            if a and b and mitre_id(a) and mitre_id(b):
                revoked_by[mitre_id(a)] = mitre_id(b)
    return {"version": coll.get("x_mitre_version"), "modified": coll.get("modified"), "path": str(path),
            "sha256": sha(path), "tactics": tactics, "techs": techs, "revoked_by": revoked_by}


def diff(r17: dict, r18: dict, r20: dict) -> dict:
    out: dict = {"new_tactics": [], "removed_tactics": [], "renamed_tactics": [], "link_added": [],
                 "link_removed": [], "new_techniques": 0, "new_technique_links": collections.Counter(),
                 "techniques_inactive_since": []}
    for t, o in sorted(r20["tactics"].items()):
        if t not in r17["tactics"]:
            out["new_tactics"].append({"id": t, **{k: o[k] for k in ("name", "short", "created", "modified")},
                                       "in_18.0": t in r18["tactics"]})
        else:
            p = r17["tactics"][t]
            if p["name"] != o["name"] or p["short"] != o["short"]:
                out["renamed_tactics"].append({
                    "id": t, "name_17.1": p["name"], "name_20.1": o["name"], "short_17.1": p["short"],
                    "short_20.1": o["short"], "name_18.0": r18["tactics"].get(t, {}).get("name"),
                    "modified_20.1": o["modified"], "description_changed": p["description"] != o["description"]})
    for t in sorted(set(r17["tactics"]) - set(r20["tactics"])):
        out["removed_tactics"].append({"id": t, "name": r17["tactics"][t]["name"]})
    for t, o in sorted(r20["techs"].items()):
        if not o["active"]:
            continue
        p = r17["techs"].get(t)
        if not p or not p["active"]:
            out["new_techniques"] += 1
            for ta in o["tactics"]:
                out["new_technique_links"][ta] += 1
            continue
        q = r18["techs"].get(t, {"tactics": []})
        for ta in sorted(set(o["tactics"]) - set(p["tactics"])):
            out["link_added"].append({"technique": t, "name": o["name"], "tactic": ta, "in_18.0": ta in q["tactics"]})
        for ta in sorted(set(p["tactics"]) - set(o["tactics"])):
            out["link_removed"].append({"technique": t, "name": o["name"], "tactic": ta,
                                        "still_in_18.0": ta in q["tactics"]})
    for t, p in sorted(r17["techs"].items()):
        if p["active"] and not r20["techs"].get(t, {}).get("active"):
            out["techniques_inactive_since"].append(t)
    out["new_technique_links"] = dict(out["new_technique_links"])
    # Dating of technique additions and retirements, and where retired techniques went.
    new = [t for t, o in r20["techs"].items() if o["active"] and not r17["techs"].get(t, {}).get("active")]
    out["new_techniques_active_in_18.0"] = sorted(t for t in new if r18["techs"].get(t, {}).get("active"))
    out["new_techniques_created"] = {t: r20["techs"][t]["created"] for t in sorted(new)}
    out["retired_techniques_still_active_in_18.0"] = sum(
        1 for t in out["techniques_inactive_since"] if r18["techs"].get(t, {}).get("active"))
    out["retired_revoked_by"] = {t: r20["revoked_by"].get(t) for t in out["techniques_inactive_since"]}
    # Techniques active in both releases whose name changed.
    out["renamed_techniques"] = [
        {"technique": t, "name_17.1": r17["techs"][t]["name"], "name_20.1": o["name"],
         "name_18.0": r18["techs"].get(t, {}).get("name")}
        for t, o in sorted(r20["techs"].items())
        if o["active"] and r17["techs"].get(t, {}).get("active") and r17["techs"][t]["name"] != o["name"]]
    return out


def load_items(name: str) -> dict[str, dict]:
    p = TASKS / f"{name}.jsonl"
    if not p.exists():
        return {}
    return {it["id"]: it for it in map(json.loads, open(p, encoding="utf-8"))}


def t13_status(it: dict, r17: dict, post_tactics: set[str]) -> dict:
    gold = set(json.loads(it["answer"])["tactics"])
    tech = it["meta"]["extra"].get("technique")
    p = r17["techs"].get(tech)
    pre = set(p["tactics"]) if p and p["active"] else None
    st = {"gold": sorted(gold), "technique": tech, "pre": sorted(pre) if pre is not None else None}
    if pre is None:
        st["status"] = "technique_not_in_17.1"
    elif gold == pre:
        st["status"] = "same"
    else:
        st["status"] = "differs"
        st["added"] = sorted(gold - pre)
        st["removed"] = sorted(pre - gold)
    st["post_tactic_in_gold"] = sorted(gold & post_tactics)
    # Exemption check, as for techniques: the post-cutoff tactic stated in the item's own prompt.
    prompt = " ".join(m["content"] for m in it["prompt"])
    st["post_tactic_in_prompt"] = sorted(t for t in st["post_tactic_in_gold"]
                                         if re.search(rf"\b{t}\b", prompt) or POST_NAMES.get(t, "~").lower() in prompt.lower())
    return st


POST_NAMES: dict[str, str] = {}


def reply_tactics(content: str) -> set[str] | None:
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return None
    try:
        x = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    t = x.get("tactics") if isinstance(x, dict) else None
    return set(t) if isinstance(t, list) else None


def passes(reply: set[str] | None, gold: set[str] | None, min_recall: float = 0.5) -> bool:
    """Decision 1 for set tasks: no wrong element (precision 1.0) and recall >= 0.5."""
    if not reply or not gold:
        return False
    return reply <= gold and len(reply & gold) / len(gold) >= min_recall


# Pattern classes: "definite" names a post-cutoff tactic fact without doubt (new tactic ID, new
# tactic name capitalised, 20.1 tactic name paired with its ID, 20.1-only technique name paired
# with its ID); "broad" adds the 20.1 tactic name as a capitalised word (minus group names);
# "info" is the pre-cutoff name, which is fine.
NOT_TACTIC_AFTER = {"Stealth": r"(?!\s+(?:Falcon|Mango|Soldier|mode))"}


def mention_patterns(d: dict, r17: dict, r20: dict) -> dict[str, tuple[str, re.Pattern]]:
    pats = {}
    for n in d["new_tactics"]:
        pats[f"{n['id']} (new tactic ID)"] = ("definite", re.compile(rf"\b{n['id']}\b"))
        pats[f"'{n['name']}' (new tactic name)"] = (
            "definite", re.compile(r"\b" + re.escape(n["name"]).replace("ense", "en[cs]e") + r"\b"))
    for r in d["renamed_tactics"]:
        new = re.escape(r["name_20.1"])
        pats[f"{r['id']} named '{r['name_20.1']}' (20.1 name, paired)"] = ("definite", re.compile(
            rf"\b{r['id']}\b\W{{0,4}}{new}\b|\b{new}\b\W{{0,4}}\(?{r['id']}\b"))
        pats[f"'{r['name_20.1']}' as a capitalised word (not a group name)"] = (
            "broad", re.compile(rf"\b{new}\b" + NOT_TACTIC_AFTER.get(r["name_20.1"], "")))
        old = re.escape(r["name_17.1"]).replace("ense", "en[cs]e")
        pats[f"'{r['name_17.1']}' (17.1 name, any case)"] = ("info", re.compile(old, re.I))
    # Joined and tag spellings used by detection rules (Sentinel "DefenseEvasion", Sigma
    # "attack.defense-evasion"): the 20.1 short names and the new tactic name written as one word.
    tags = []
    for n in d["new_tactics"]:
        joined = re.escape(n["name"].replace(" ", "")).replace("ense", "en[cs]e")
        short = n['short'].replace('ense', 'en[cs]e').replace('-', '[-_]')  # letters and hyphens only
        tags += [rf"\b{joined}\b", rf"\b{short}\b"]
    for r in d["renamed_tactics"]:
        tags.append(rf"\battack\.{re.escape(r['short_20.1'])}\b")
    pats["20.1 tactic in joined or tag spelling"] = ("definite", re.compile("|".join(tags), re.I))
    # 20.1-only technique names, paired with their ID (bare names such as 'Shell History' also
    # occur inside pre-cutoff names such as 'Clear Linux/Unix Shell History').
    alts = []
    for x in d["renamed_techniques"]:
        i, nm = re.escape(x["technique"]), re.escape(x["name_20.1"])
        alts.append(rf"\b{i}\b\W{{0,4}}(?:[A-Z][\w ]+: )?{nm}\b|\b{nm}\b\W{{0,4}}\(?{i}\b")
    if alts:
        pats["20.1-only technique name paired with its ID"] = ("definite", re.compile("|".join(alts)))
    return pats


def classify(text: str, pats: dict) -> tuple[set[str], set[str]]:
    """(pattern names that match, classes that match)."""
    hit = {pn for pn, (_, p) in pats.items() if p.search(text)}
    return hit, {pats[pn][0] for pn in hit}


def last_turn(row: dict) -> tuple[str, str]:
    m = row["messages"][-1]
    return m.get("reasoning") or "", m.get("content") or ""


def load_check_module():
    spec = importlib.util.spec_from_file_location("cc", ROOT / "scripts" / "stage4_catalog_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def catdir_for(bundle: Path, out: Path) -> Path:
    d = out / f"catdir_{bundle.stem}"
    (d / "attack").mkdir(parents=True, exist_ok=True)
    for sub, src in (("attack/enterprise-attack.json", bundle), ("cwe", RAW / "cwe"), ("capec", RAW / "capec")):
        link = d / sub
        if not link.exists():
            link.symlink_to(src)
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sft", nargs="+", default=None, help="label=path ...: audit these SFT files in place of the built-in list")
    ap.add_argument("--flags", nargs="+", default=None, help="label=path ...: catalog flag files in place of the built-in list")
    ap.add_argument("--midtrain", nargs="+", type=Path, default=None, help="corpus shards in place of the built-in list")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    r17, r18, r20 = release(B17), release(B18), release(B20)
    d = diff(r17, r18, r20)
    post_tactics = {n["id"] for n in d["new_tactics"]}
    POST_NAMES.update({n["id"]: n["name"] for n in d["new_tactics"]})
    rep: dict = {"git": git_info(), "seed": args.seed,
                 "releases": {r["version"]: {"path": r["path"], "sha256": r["sha256"], "modified": r["modified"]}
                              for r in (r17, r18, r20)},
                 "diff": d}

    # 2a. Stage 3 t13 golds.
    t13 = {}
    changed_lines = []
    for name in T13_FILES:
        items = load_items(name)
        c = collections.Counter()
        for it in items.values():
            st = t13_status(it, r17, post_tactics)
            c[st["status"]] += 1
            if st["post_tactic_in_gold"]:
                c["post_tactic_in_gold"] += 1
            if st["post_tactic_in_prompt"]:
                c["post_tactic_stated_in_prompt"] += 1
            if st["post_tactic_in_gold"] or st["status"] == "technique_not_in_17.1":
                c["rule a (post-cutoff tactic in gold or technique not in 17.1)"] += 1
                if st["status"] == "technique_not_in_17.1" and r20["techs"].get(st["technique"], {}).get("created", "9") < "2025-07-01":
                    c["  technique created before the cutoff but first released after 17.1"] += 1
            elif st["status"] == "differs":
                c["rule b (links changed; judged per reply)"] += 1
            if st["status"] == "differs":
                key = "+" + ",".join(st["added"]) + " -" + ",".join(st["removed"])
                c[f"differs: {key}"] += 1
            if st["status"] == "technique_not_in_17.1":
                c[f"new technique {st['technique']} gold {','.join(st['gold'])}"] += 1
            if name == "t13_train.clean" and st["status"] != "same":
                changed_lines.append({"id": it["id"], **st})
        t13[name] = {"items": len(items), **dict(c.most_common())}
    rep["stage3_t13"] = t13
    with open(args.out / "t13_changed_items.jsonl", "w", encoding="utf-8") as fo:
        for x in changed_lines:
            fo.write(json.dumps(x) + "\n")
    t13_train = load_items("t13_train.clean")
    t13_status_by_id = {i: t13_status(it, r17, post_tactics) for i, it in t13_train.items()}
    # Stage 5 RL candidates of t13.
    rl = collections.Counter()
    for x in map(json.loads, open(S / "rl/v1/rl_candidates.jsonl", encoding="utf-8")):
        if x.get("task") == "t13":
            st = t13_status_by_id.get(x["id"])
            rl["t13 candidates"] += 1
            rl[f"status {st['status'] if st else 'no train item'}"] += 1
            if st and st["post_tactic_in_gold"]:
                rl["post-cutoff tactic in gold"] += 1
            if st and (st["post_tactic_in_gold"] or st["status"] == "technique_not_in_17.1"):
                rl["rule a"] += 1
            elif st and st["status"] == "differs":
                rl["rule b (links changed)"] += 1
    rep["rl_candidates_t13"] = dict(rl)

    # 2b. SFT rows.
    pats = mention_patterns(d, r17, r20)
    sft = {}
    examples: list[dict] = []
    sft_files = dict(x.split("=", 1) for x in args.sft) if args.sft else SFT
    for vname, path in sft_files.items():
        path = Path(path)
        if not path.exists():
            sft[vname] = {"missing": str(path)}
            continue
        c = collections.defaultdict(collections.Counter)
        for row in map(json.loads, open(path, encoding="utf-8")):
            task = row["task"]
            grp = task if task in ("t12", "t13", "t14") else ("general" if task.startswith("general") else "other CTI")
            c[grp]["rows"] += 1
            reasoning, content = last_turn(row)
            prompt = " ".join(m.get("content") or "" for m in row["messages"][:-1])
            hits, classes = classify(reasoning + "\n" + content, pats)
            for pn in hits:
                c[grp][f"mentions {pn}"] += 1
            for pn in classify(content, pats)[0]:
                c[grp][f"reply names {pn}"] += 1
            if "definite" in classes:
                c[grp]["rows naming post-cutoff content, definite"] += 1
                c[grp][f"  definite, task {task}"] += 1
                if bool(classify(prompt, pats)[1] & {"definite"}):
                    c[grp][f"  definite, task {task}, prompt holds it"] += 1
            if classes & {"definite", "broad"}:
                c[grp]["rows naming post-cutoff content, broad (adds Stealth as a capitalised word)"] += 1
                in_prompt = bool(classify(prompt, pats)[1] & {"definite", "broad"})
                if in_prompt:
                    c[grp]["  of which the prompt itself holds such content"] += 1
                if grp != "t13" and len(examples) < 60:
                    examples.append({"file": vname, "task": task, "id": row["id"], "source": row.get("source"),
                                     "patterns": sorted(p for p in hits if pats[p][0] != "info"),
                                     "prompt_holds_it": in_prompt})
            if task == "t13":
                st = t13_status_by_id.get(row["id"])
                if st is None:
                    c[grp]["t13 row without a Stage 3 train item"] += 1
                else:
                    c[grp][f"t13 gold {st['status']}"] += 1
                    if st["post_tactic_in_gold"]:
                        c[grp]["t13 gold holds a post-cutoff tactic"] += 1
                    if st["status"] != "same":
                        c[grp]["t13 gold needs a post-cutoff fact (differs or technique not in 17.1)"] += 1
                        rt = reply_tactics(content)
                        pre = set(st["pre"]) if st["pre"] is not None else None
                        if passes(rt, pre):
                            c[grp]["  reply also passes the 17.1 gold"] += 1
                        else:
                            c[grp]["  reply fails the 17.1 gold"] += 1
                            c[grp][f"  fails 17.1 gold, {st['status']} " + "+" + ",".join(st.get("added", []))
                                   + " -" + ",".join(st.get("removed", []))] += 1
                        rule_a = bool(st["post_tactic_in_gold"]) or st["status"] == "technique_not_in_17.1"
                        if rule_a:
                            c[grp]["rule a drops: post-cutoff tactic in gold or technique not in 17.1"] += 1
                        elif passes(rt, pre):
                            c[grp]["rule b keeps: links changed, reply passes the 17.1 gold"] += 1
                            c[grp]["  rule b keeps, +" + ",".join(st["added"]) + " -" + ",".join(st["removed"])] += 1
                        else:
                            c[grp]["rule b drops: links changed, reply fails the 17.1 gold"] += 1
                        if st["post_tactic_in_prompt"]:
                            c[grp]["  post-cutoff tactic stated in the prompt"] += 1
        sft[vname] = {"path": str(path), "sha256": sha(path), "by_group": {g: dict(v) for g, v in c.items()}}
    rep["sft"] = sft
    rep["sft_non_t13_examples"] = examples

    # 3. Catalog-check drops under 20.1 names that are fine under 17.1.
    cc = load_check_module()
    cat20 = cc.load_catalog(catdir_for(B20, args.out))
    cat17 = cc.load_catalog(catdir_for(B17, args.out))
    tactic17 = {cc.norm(o["name"]) for o in r17["tactics"].values()}
    drops = {}
    flag_files = dict(x.split("=", 1) for x in args.flags) if args.flags else FLAGS
    for run, path in flag_files.items():
        path = Path(path)
        if not path.exists():
            drops[run] = {"missing": str(path)}
            continue
        c = collections.defaultdict(collections.Counter)
        de_pairs = collections.Counter()
        rename_pairs = collections.Counter()
        for f in map(json.loads, open(path, encoding="utf-8")):
            task = f["task"]
            c[task]["checked replies"] += 1
            if not int(f.get("n_wrong") or 0):
                continue
            c[task]["flagged replies"] += 1
            fine17, de = [], []
            for w in f["wrong"]:
                v17, _ = cc.verdict(w["id"], w["name"], cat17)
                fine17.append(v17 in ("ok", "context"))
                is_de = cc.norm(w["name"]) in tactic17 and cc.norm(w["name"]) not in cat20["tactic_names"]
                de.append(is_de)
                if is_de:
                    de_pairs[(cc.kind_of(w["id"]), w["name"], w.get("belongs_to") or "", v17)] += 1
                elif v17 in ("ok", "context"):
                    rename_pairs[(w["id"], w["name"], w.get("catalog_name") or "", v17)] += 1
            if all(fine17):
                c[task]["flagged only by post-cutoff names (fine under 17.1)"] += 1
                if all(de):
                    c[task]["  of which every wrong pair is a 17.1 tactic name"] += 1
            if any(de):
                c[task]["flagged replies with a 17.1-only tactic name pair"] += 1
        drops[run] = {"path": str(path), "by_task": {t: dict(v) for t, v in sorted(c.items())},
                      "tactic_name_pairs": [{"kind": k, "name": n, "belongs_to_20.1": b, "verdict_17.1": v, "count": x}
                                            for (k, n, b, v), x in de_pairs.most_common(15)],
                      "other_post_cutoff_name_pairs": [{"id": i, "name": n, "catalog_name_20.1": cn, "verdict_17.1": v,
                                                        "count": x} for (i, n, cn, v), x in rename_pairs.most_common(15)]}
    rep["catalog_drops"] = drops
    # How the 20.1 check judges a few typical pairs, and the 17.1 check for comparison.
    probes = [("TA0005", "Defense Evasion"), ("TA0005", "Stealth"), ("TA0112", "Defense Impairment"),
              ("TA0112", "Stealth"), ("TA0112", "Defense Evasion"), ("T1027", "Defense Evasion"),
              ("T1562", "Defense Evasion"), ("T1562", "Impair Defenses")]
    rep["probes"] = [{"id": i, "name": n, "verdict_20.1": cc.verdict(i, n, cat20), "verdict_17.1": cc.verdict(i, n, cat17)}
                     for i, n in probes]

    # 4. Mid-training corpus.
    changed = {x["technique"] for x in d["link_added"] + d["link_removed"]}
    mt = {}
    for p in (args.midtrain or MIDTRAIN):
        c = collections.Counter()
        for row in map(json.loads, open(p, encoding="utf-8")):
            text = ((row.get("title") or "") + "\n" + row["text"]) if row.get("text") else \
                "\n".join(m.get("content") or "" for m in row.get("messages", []))
            c["rows"] += 1
            hits, classes = classify(text, pats)
            for pn in hits:
                c[pn] += 1
            seed_tech = (row.get("source_id") or "").split("#")[0]
            link_only = row.get("source") == "mitre_attack_enterprise_stix" and seed_tech in changed
            if "definite" in classes:
                reason = "definite (TA0112, Defense Impairment, TA0005 paired with Stealth, or a 20.1-only technique name with its ID)"
            elif "broad" in classes:
                reason = "broad only (Stealth as a capitalised word)"
            elif link_only:
                reason = "neither, but an ATT&CK seed on a technique whose tactic links changed"
            else:
                continue
            kind = (row.get("id") or "").split(":")[0]
            c[f"affected: {reason}"] += 1
            c[f"affected by source: {row.get('source')}"] += 1
            c[f"affected by form: {row.get('form')}"] += 1
            c[f"affected by seed kind: {kind}"] += 1
            c[f"affected by reason and source: {reason[:5]} | {row.get('source')}"] += 1
        mt[f"{p.parent.name}/{p.name}"] = {"sha256": sha(p), **dict(c.most_common())}
    rep["midtrain"] = mt

    (args.out / "report.json").write_text(json.dumps(rep, indent=1, default=list), encoding="utf-8")
    print(json.dumps({"releases": rep["releases"], "new_tactics": d["new_tactics"],
                      "renamed": d["renamed_tactics"], "link_added": len(d["link_added"]),
                      "link_removed": len(d["link_removed"])}, indent=1))


if __name__ == "__main__":
    main()
