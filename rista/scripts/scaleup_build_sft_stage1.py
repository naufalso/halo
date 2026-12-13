"""Build the SFT Stage 1 file of the scale-up v2 (concise thinking-off rows).

Generalises the t14 label arm (scripts/stage4_label_arm.py) to every task and adds the extra
Stage 1 sources (CLAUDE_HANDOFF.md, Step 3 item 2; docs/decisions.md, "Data scale-up v2 policy").

1. Gold rows: every frozen pre-cutoff train item of t01 to t19
   (data/processed/stage3/<cutoff>/tasks/<task>_train.clean.jsonl, sha256 checked against
   data/manifests/datasets.yaml as scripts/stage4_select_items.py does) gives one row: the
   item's original prompt and, as reply, exactly the gold answer (checked against the reply
   format line of the prompt), no reasoning, reasoning_effort "off".
   Post-cutoff label rules (scripts/stage4_postcutoff_labels.py --pre-bundle 17.1
   --t13-tactics, rerun into <out>/postcutoff): rule a items are dropped unless exempt (the
   post-cutoff ID is stated in the prompt); t14 gold is relabelled to the 17.1 mitigation list
   of the item's technique, as the label arm's --relabel precutoff did; t13 gold that differs
   from the 17.1 tactics of the item's technique is relabelled to them, and t13 items whose
   technique is not in 17.1 are dropped. --postcutoff-mode drop drops instead of relabelling.
2. Exclusions in the reservation order RLVR, SFT Stage 2, SFT Stage 1, mid-training: items of
   the RL lists (--rl) and of the further reserved files (--reserved: the SFT Stage 2
   sampling runs) are dropped by item ID and by exact normalised prompt (user turns). Then an
   RLVR v2 holdout, round(--rlvr-share * n) items of each task by seeded hash, is written to
   --rlvr-out and kept out of Stage 1 (with the pre-cutoff gold of step 1 as its answer).
3. Extra sources, one module each with its licence (scripts/scaleup_sft1_*.py): catalog gold
   rows (ATT&CK 17.1, CWE, CAPEC), CIRCL CTID labels, exploitintel CWE consensus, GHSA
   advisories, general replay, and hooks for t20 NER rows, Tier-1/2 QA and AnnoCTR (AnnoCTR
   goes to its own file under CC-BY-SA-4.0).
4. Checks as scripts/stage4_assemble_sft.py: row schema; word 13-grams against every
   benchmark and CTI test file (gold rows: reply minus its own prompt, label-only replies
   skipped; every other source: the whole row); rows whose prompt names a held-out CVE (the
   subject of a dev, test or dedup-removed item, or named in a test or benchmark file, as
   scripts/stage4_midtrain_seeds.py scan_frozen finds them) or a GHSA ID named in a test or
   benchmark file are dropped; exact duplicates (normalised prompt and reply) are dropped.
5. Caps per task: the D10 answer cap (no reply above --answer-share of the task's kept rows, or the
   task's --answer-share-task value for tasks with few distinct answers such as t13,
   s4.fill at the final size) and an optional --task-cap; rows removed by each are reported.
6. Hash-ordered shuffle; writes sft_stage1.jsonl, report.json (rows per source and task at
   each step, drops per reason, token estimate, licences, inputs with sha256, git commit,
   dirty flag, seed), samples.md and decontam_hits.jsonl under --out.

Run only through Slurm (scripts/slurm/scaleup_build_sft_stage1.sbatch).
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaleup_sft1_catalog as cat
import scaleup_sft1_circl as circl
import scaleup_sft1_exploitintel as exi
import scaleup_sft1_general as gen
import scaleup_sft1_ghsa as ghsa
import scaleup_sft1_hooks as hooks
from scaleup_sft1_common import (
    CVE_RE,
    GHSA_RE,
    _load,
    asm,
    cap_answers,
    check_row,
    gold_row,
    la,
    prompt_key,
    rlvr_reserve,
    s4,
    token_estimate,
    user_text,
)

from cybercti.data.dedup import normalize_exact
from cybercti.provenance import code_fingerprint, git_info, sha256_file
from cybercti.schema import canonical_answer_json

MAIN = Path("$PROJECT_DIR/workspace/CyberCTI")
DATA = MAIN / "data"
TASKS = ["t01", "t02", "t03", "t04", "t05", "t06", "t07", "t08", "t09", "t12", "t13", "t14", "t15",
         "t16", "t17", "t18", "t19", "t20", "t21"]
CVE_TASKS = {"t01", "t02", "t03", "t04", "t05", "t06"}
# CC-BY-SA task files (AnnoCTR t20): their gold rows go to a file of their own.
CC_TASKS = ["t20"]
CC_SUFFIX = "_cc_by_sa"
CC_SOURCE = "stage3_gold_annoctr_cc_by_sa"
CC_OUT = "sft_stage1_annoctr_cc_by_sa.jsonl"
DEFAULT_RL = [
    str(MAIN / "outputs/stage4/rl/v1/rl_candidates.jsonl"),
    str(MAIN / "outputs/stage5/rl/items_v1_clean.jsonl"),
    str(MAIN / "outputs/stage5/rl/items_v2_clean.jsonl"),
    str(MAIN / "outputs/stage4/v2/sampling/rlfull/shard_??.jsonl"),
]
DEFAULT_RESERVED = [
    str(MAIN / "outputs/stage4/sampling/r1/shard_??.jsonl"),
    str(MAIN / "outputs/stage4/sampling/r2/shard_??.jsonl"),
    str(MAIN / "outputs/stage4/v2/sampling/r3/shard_??.jsonl"),
    str(MAIN / "outputs/stage4/v2/sampling/t14cat/shard_??.jsonl"),
    str(MAIN / "outputs/scaleup/sampling/r4/shard_??.jsonl"),
    str(MAIN / "outputs/scaleup/sampling/r5/shard_??.jsonl"),
]


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def manifest_hashes(path: Path) -> dict[str, str]:
    man = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {str(e["local_path"]): str(e["sha256"]) for e in man.get("datasets", []) or []
            if isinstance(e, dict) and e.get("local_path") and e.get("sha256")}


def load_reserved(patterns: list[str]) -> tuple[set[str], set[str], dict]:
    """Item IDs and normalised prompts of every file matching the patterns. Every pattern must
    match a file, so a wrong path never reserves nothing."""
    ids: set[str] = set()
    prompts: set[str] = set()
    files = {}
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if not hits:
            raise SystemExit(f"reserved pattern matches no file: {pat}")
        for f in hits:
            rows = read_jsonl(Path(f))
            fid = {r["id"] for r in rows}
            ids |= fid
            prompts |= {prompt_key(r) for r in rows if r.get("prompt") or r.get("messages")}
            files[f] = {"sha256": sha256_file(Path(f)), "ids": len(fid)}
    prompts.discard("")
    return ids, prompts, files


def exclude(items: list[dict], stages: list[tuple[str, set[str], set[str]]]) -> tuple[list[dict], collections.Counter]:
    """Items not reserved by an earlier stage. stages: (name, ids, normalised prompts) in
    reservation order; an item counts once, under the first stage and key (id before prompt)."""
    keep, why = [], collections.Counter()
    for it in items:
        pk = prompt_key(it)
        reason = None
        for name, ids, prompts in stages:
            if it["id"] in ids:
                reason = f"{name}_id"
            elif pk in prompts:
                reason = f"{name}_prompt"
            if reason:
                break
        if reason:
            why[reason] += 1
        else:
            keep.append(it)
    return keep, why


def apply_postcutoff(item: dict, rec: dict | None, t14_table: dict[str, set[str]], mode: str) -> tuple[str | None, str]:
    """(answer, outcome) of one train item under the post-cutoff rules; answer None means drop.
    t14 gold becomes the 17.1 list of the item's technique (label arm --relabel precutoff);
    t13 gold that differs from 17.1 becomes the 17.1 tactics; other rule a items are dropped
    unless exempt. mode "drop" drops every non-exempt record instead of relabelling."""
    task, ans = item["task"], item["answer"]
    if rec is not None and rec.get("exempt"):
        return ans, "exempt_kept"
    if task == "t14":
        if rec is not None and rec["rule"] == "a":
            return None, f"dropped_{rec['reason']}"
        tech = item["meta"]["extra"]["technique"]
        if not t14_table.get(tech):
            return None, "dropped_t14_no_pre_cutoff_list"
        new = canonical_answer_json({"mitigations": sorted(t14_table[tech])})
        old = set(json.loads(ans)["mitigations"])
        if old == set(t14_table[tech]):
            if new != ans:
                raise SystemExit(f"{item['id']}: same set but a different answer string")
            return ans, "unchanged"
        if mode == "drop":
            return None, "dropped_t14_list_differs_from_17.1"
        return new, "relabelled_t14_17.1_list"
    if rec is None:
        return ans, "unchanged"
    if task == "t13" and rec.get("status") == "differs" and rec.get("pre_bundle_tactics") and mode == "relabel":
        return canonical_answer_json({"tactics": sorted(rec["pre_bundle_tactics"])}), "relabelled_t13_17.1_tactics"
    return None, f"dropped_{rec['reason']}" + (f"_{rec['status']}" if rec.get("status") else "")


def task_template(item: dict) -> tuple[str, str, str]:
    """(system prompt, question line, reply format) of a frozen t01 to t06 item, whose user turn
    ends with the question and the "Output JSON format:" line (cybercti.data.nvd.user_prompt)."""
    lines = user_text(item).splitlines()
    prefix = "Output JSON format: "
    if len(lines) < 2 or not lines[-1].startswith(prefix):
        raise SystemExit(f"{item['id']}: unexpected prompt layout")
    return item["prompt"][0]["content"], lines[-2], lines[-1][len(prefix):]


def all_text(r: dict) -> str:
    """Every turn of a row."""
    return "\n".join(m["content"] for m in r["messages"])


def paragraph_grams(r: dict, ngrams) -> np.ndarray:
    """Unique 13-gram hashes of every paragraph (blank-line separated block) of every turn."""
    paras = [p for m in r["messages"] for p in re.split(r"\n\s*\n", m["content"]) if p.strip()]
    arrs = [ngrams(p) for p in paras]
    return np.unique(np.concatenate(arrs)) if arrs else np.empty(0, dtype=np.uint64)


def subject_cve(item_id: str) -> str | None:
    m = CVE_RE.search(item_id)
    return m.group(0).upper() if m else None


def samples_md(rows: list[dict], per: int = 2, width: int = 700) -> str:
    by = collections.defaultdict(list)
    for r in rows:
        if len(by[(r["source"], r["task"])]) < per:
            by[(r["source"], r["task"])].append(r)
    out = ["# SFT Stage 1 samples", "", "Two rows per (source, task), long turns cut.", ""]
    for (src, task), rs in sorted(by.items()):
        out.append(f"## {src} / {task}")
        for r in rs:
            out.append(f"\nid `{r['id']}`\n")
            for m in r["messages"]:
                c = m["content"] if len(m["content"]) <= width else m["content"][:width] + " [...]"
                out.append(f"**{m['role']}**:\n\n```\n{c}\n```\n")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=MAIN / "outputs/scaleup/sft_stage1")
    ap.add_argument("--rlvr-out", type=Path, default=MAIN / "outputs/scaleup/rlvr_v2/reserved_items.jsonl")
    ap.add_argument("--cutoff", default="2025-07-01")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--tasks-dir", type=Path, default=None, help="default data/processed/stage3/<cutoff>/tasks")
    ap.add_argument("--cc-by-sa-tasks", nargs="*", default=CC_TASKS,
                    help=f"tasks with a CC-BY-SA train file; their gold rows go to {CC_OUT}")
    ap.add_argument("--cc-by-sa-tasks-dir", type=Path, default=None,
                    help="default data/processed/stage3/<cutoff>/cc_by_sa/tasks")
    ap.add_argument("--manifest", type=Path, default=MAIN / "data/manifests/datasets.yaml")
    ap.add_argument("--rl", nargs="*", default=DEFAULT_RL, help="RL item lists (RLVR reservation)")
    ap.add_argument("--reserved", nargs="*", default=None,
                    help="SFT Stage 2 sampling shard lists reserved whole (default: every run in DEFAULT_RESERVED, "
                         "or none when --stage2-row-files is given)")
    ap.add_argument("--stage2-row-files", nargs="*", default=None,
                    help="SFT Stage 2 row files (stage4_build_sft / stage4_assemble_sft output, row id = item id): "
                         "reserve only the items that have a Stage 2 row; replaces the shard lists unless "
                         "--reserved is also given")
    ap.add_argument("--rlvr-share", type=float, default=0.08, help="RLVR v2 holdout share of each task")
    ap.add_argument("--answer-share", type=float, default=0.05, help="D10 cap: max share of one reply in a task")
    ap.add_argument("--answer-cap-exempt", nargs="*", default=["t21"],
                    help="tasks without the D10 cap (t21 multiple choice has four replies, about 25%% each)")
    ap.add_argument("--t06-assigner-share", type=float, default=1.0, help="optional t06 assigner cap (1.0: off)")
    ap.add_argument("--answer-share-task", action="append", default=[], metavar="TASK=SHARE",
                    help="per-task D10 cap that replaces --answer-share for a task with few distinct answers, "
                         "e.g. --answer-share-task t13=0.15 (repeatable)")
    ap.add_argument("--task-cap", action="append", default=[], metavar="TASK=N",
                    help="optional per-task row cap, e.g. --task-cap t04=60000 (repeatable)")
    ap.add_argument("--postcutoff-mode", choices=["relabel", "drop"], default="relabel")
    ap.add_argument("--pre-bundle", type=Path, default=DATA / "raw/catalogs/attack/enterprise-attack-17.1.json")
    ap.add_argument("--cwe-xml", type=Path, default=DATA / "raw/catalogs/cwe/cwec_latest.xml")
    ap.add_argument("--capec-xml", type=Path, default=DATA / "raw/catalogs/capec/capec_latest.xml")
    ap.add_argument("--benchmarks-dir", type=Path, default=DATA / "processed/benchmarks")
    ap.add_argument("--against", nargs="*", default=asm.DEFAULT_AGAINST)
    ap.add_argument("--catalog-per-entry", type=int, default=cat.PER_ENTRY)
    ap.add_argument("--exploitintel", type=Path, default=DATA / "raw/scaleup/cti/exploitintel/data/train-00000-of-00001.parquet")
    ap.add_argument("--exploitintel-mode", choices=["agree", "off"], default=exi.MODE,
                    help="agree: description-only t04 rows where the consensus equals the t04 gold; off: counts only")
    ap.add_argument("--circl", type=Path, default=DATA / "raw/scaleup/cti/circl/train_cleaned.jsonl")
    ap.add_argument("--ghsa-root", type=Path, default=DATA / "raw/scaleup/open_cti")
    ap.add_argument("--general", type=Path, default=DATA / "raw/scaleup/general/sft_stage1_general_replay.jsonl")
    ap.add_argument("--t20", default=None, help="t20 NER rows or items (glob); skipped when missing")
    ap.add_argument("--tier-qa", default=None, help="Tier-1/2 structured QA rows or items (glob); skipped when missing")
    ap.add_argument("--annoctr", default=None, help=f"further AnnoCTR rows or items (glob); written to {CC_OUT}")
    ap.add_argument("--skip", nargs="*", default=[], choices=["catalog", "circl", "exploitintel", "ghsa", "general"])
    ap.add_argument("--limit", type=int, default=None, help="smoke runs: at most this many items per task and rows per source")
    args = ap.parse_args(argv)
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[{time.time() - t0:.0f}s] {msg}", flush=True)

    tasks_dir = args.tasks_dir or DATA / f"processed/stage3/{args.cutoff}/tasks"
    task_caps = {k: int(v) for k, v in (x.split("=", 1) for x in args.task_cap)}
    answer_share_task = {k: float(v) for k, v in (x.split("=", 1) for x in args.answer_share_task)}
    commit, dirty = git_info()
    args.out.mkdir(parents=True, exist_ok=True)
    report: dict = {"git_commit": commit, "git_dirty": dirty, "git_code_fingerprint": code_fingerprint(),
                    "seed": args.seed, "cutoff": args.cutoff, "args": {k: str(v) for k, v in vars(args).items()},
                    "inputs": {}, "steps": {}, "drops": {}, "licenses": {}}
    inputs = report["inputs"]
    steps = report["steps"]

    # 1. Frozen train items, checked against the manifest.
    want = manifest_hashes(args.manifest)
    rel = f"data/processed/stage3/{args.cutoff}/tasks"
    # Pools: one per task, plus one per CC-BY-SA task file (AnnoCTR t20), whose rows go to their
    # own output file. Pool keys of CC-BY-SA files end in CC_SUFFIX.
    items: dict[str, list[dict]] = {}
    pool_files = [(t, tasks_dir / f"{t}_train.clean.jsonl", f"{rel}/{t}_train.clean.jsonl") for t in args.tasks]
    cc_rel = f"data/processed/stage3/{args.cutoff}/cc_by_sa/tasks"
    pool_files += [(t + CC_SUFFIX, cc_dir / f"{t}_train.clean.jsonl", f"{cc_rel}/{t}_train.clean.jsonl")
                   for cc_dir in ([args.cc_by_sa_tasks_dir or DATA / f"processed/stage3/{args.cutoff}/cc_by_sa/tasks"])
                   for t in args.cc_by_sa_tasks]
    for key, path, relpath in pool_files:
        sha = sha256_file(path)
        if want.get(relpath) != sha:
            raise SystemExit(f"{path} does not match {args.manifest}")
        items[key] = read_jsonl(path)
        inputs[f"train:{key}"] = {"path": str(path), "sha256": sha, "items": len(items[key])}
    pools = list(items)
    steps["1_frozen_items"] = {t: len(v) for t, v in items.items()}
    templates = {t: task_template(items[t][0]) for t in sorted(CVE_TASKS & set(args.tasks))}
    log(f"frozen items {sum(len(v) for v in items.values())}")

    # 2. Exclusions: RL lists, then the SFT Stage 2 reserved files.
    rl_ids, rl_prompts, rl_files = load_reserved(args.rl)
    if args.reserved is None:
        args.reserved = [] if args.stage2_row_files else DEFAULT_RESERVED
    st2_ids, st2_prompts, st2_files = load_reserved(args.reserved)
    inputs["rl_lists"] = rl_files
    inputs["sft_stage2_reserved"] = st2_files
    if args.stage2_row_files:
        # Rows carry the Stage 3 item id in "id" (also for hinted or masked variants); general
        # and catalog rows have ids that match no item and reserve nothing.
        row_ids, row_prompts, row_files = load_reserved(args.stage2_row_files)
        st2_ids |= row_ids
        st2_prompts |= row_prompts
        inputs["sft_stage2_rows"] = row_files
    excl = {}
    for key in pools:
        items[key], why = exclude(items[key], [("rl", rl_ids, rl_prompts), ("sft_stage2", st2_ids, st2_prompts)])
        excl[key] = dict(why)
    report["drops"]["2_exclusions"] = excl
    steps["2_after_exclusions"] = {t: len(v) for t, v in items.items()}
    log(f"after exclusions {sum(len(v) for v in items.values())}")

    # 3. Post-cutoff label rules (rerun of stage4_postcutoff_labels.py with the 17.1 bundle).
    pl = _load("postcutoff_labels", "stage4_postcutoff_labels.py")
    pc_dir = args.out / "postcutoff"
    pl.main(["--out", str(pc_dir), "--cutoff", args.cutoff, "--pre-bundle", str(args.pre_bundle), "--t13-tactics"])
    pc_report = json.loads((pc_dir / "report.json").read_text(encoding="utf-8"))
    # The post-cutoff rules cover the ATT&CK-labelled tasks of stage4_postcutoff_labels.TASKS;
    # other pools (t20, t21) have no such record and keep their gold.
    for task in set(args.tasks) & set(pl.TASKS):
        if pc_report["train_files"][task]["sha256"] != inputs[f"train:{task}"]["sha256"]:
            raise SystemExit(f"post-cutoff list was built from another {task} train file")
    pc = s4.load_post_cutoff(pc_dir / "exclusions.jsonl")
    inputs["postcutoff_exclusions"] = {"path": str(pc_dir / "exclusions.jsonl"),
                                       "sha256": sha256_file(pc_dir / "exclusions.jsonl"), "records": len(pc)}
    t14_table = la.mitigation_table(args.pre_bundle, "9999-12-31")[0]
    answers: dict[str, str] = {}
    pc_out = {}
    for key in pools:
        keep, oc = [], collections.Counter()
        for it in items[key]:
            ans, outcome = apply_postcutoff(it, pc.get(it["id"]), t14_table, args.postcutoff_mode)
            oc[outcome] += 1
            if ans is not None:
                answers[it["id"]] = ans
                keep.append(it)
        items[key] = keep
        pc_out[key] = dict(oc)
    report["drops"]["3_postcutoff"] = pc_out
    steps["3_after_postcutoff"] = {t: len(v) for t, v in items.items()}

    # 4. RLVR v2 holdout (regular pools only: CC-BY-SA items stay out of the shared RL file).
    reserve = rlvr_reserve({k: v for k, v in items.items() if not k.endswith(CC_SUFFIX)}, args.rlvr_share, args.seed)
    held = []
    for key in pools:
        for it in items[key]:
            if it["id"] in reserve:
                it2 = json.loads(json.dumps(it))
                if answers[it["id"]] != it["answer"]:
                    it2["meta"]["extra"]["stage1_relabel"] = {"stage3_answer": it["answer"], "rule": "pre-cutoff 17.1"}
                    it2["answer"] = answers[it["id"]]
                held.append(it2)
        items[key] = [it for it in items[key] if it["id"] not in reserve]
    held.sort(key=lambda it: (it["task"], it["id"]))
    write_jsonl(args.rlvr_out, held)
    rlvr_info = {"path": str(args.rlvr_out), "sha256": sha256_file(args.rlvr_out), "items": len(held),
                 "share": args.rlvr_share, "seed": args.seed, "per_task": dict(collections.Counter(it["task"] for it in held)),
                 "git_commit": commit, "git_dirty": dirty}
    args.rlvr_out.with_suffix(".json").write_text(json.dumps(rlvr_info, indent=1) + "\n", encoding="utf-8")
    report["rlvr_v2_holdout"] = rlvr_info
    steps["4_after_rlvr_holdout"] = {t: len(v) for t, v in items.items()}
    log(f"RLVR v2 holdout {len(held)}; Stage 1 items {sum(len(v) for v in items.values())}")

    if args.limit is not None:
        items = {t: sorted(v, key=lambda it: s4.h(args.seed, "limit", it["id"]))[: args.limit] for t, v in items.items()}

    # 5. Gold rows.
    parts: list[tuple[str, dict]] = []  # (13-gram mode, row)
    fmt_bad = collections.Counter()
    for key in pools:
        for it in sorted(items[key], key=lambda x: x["id"]):
            src = "stage3_gold_precutoff_relabel" if answers[it["id"]] != it["answer"] else "stage3_gold"
            if key.endswith(CC_SUFFIX):
                src = CC_SOURCE
            try:
                parts.append(("cti", gold_row(it, answers[it["id"]], src)))
            except ValueError:
                fmt_bad[key] += 1
    report["drops"]["5_gold_reply_format_mismatch"] = dict(fmt_bad)

    # Reserved and held-out CVEs: the extra sources must not teach a reserved item's label.
    reserved_ids = rl_ids | st2_ids | reserve
    reserved_cves = {c for c in map(subject_cve, reserved_ids) if c}
    ms = _load("midtrain_seeds", "stage4_midtrain_seeds.py")
    frozen = ms.scan_frozen(tasks_dir, args.benchmarks_dir)
    deny_cves = {k[4:] for k in frozen["deny"] if k.startswith("cve:")}
    held_out_cves = deny_cves | frozen["named_cves_test"] | frozen["named_cves_bench"]
    report["held_out_cves"] = {"subject_of_dev_test_or_dedup_removed_item": len(deny_cves),
                               "named_in_cti_test_items": len(frozen["named_cves_test"]),
                               "named_in_benchmarks": len(frozen["named_cves_bench"]),
                               "union": len(held_out_cves), "reserved_item_subjects": len(reserved_cves)}
    # Report only: RLVR v2 holdout items whose prompt names a held-out CVE (the holdout is drawn
    # before this check, as the RL lists were).
    report["rlvr_v2_holdout"]["items_naming_a_held_out_cve"] = dict(collections.Counter(
        it["task"] for it in held if {m.upper() for m in CVE_RE.findall(user_text(it))} & held_out_cves))
    # CVE -> task -> split of every t01-t06 item ("train" for clean train items, "train_removed"
    # for train items Stage 3 dedup removed), and the Stage 3 gold of the clean train items.
    status = collections.defaultdict(dict)
    gold_answer = {}
    for task in sorted(CVE_TASKS & set(args.tasks)):
        for it in read_jsonl(tasks_dir / f"{task}_train.clean.jsonl"):
            cve = it["meta"]["source_id"].upper()
            status[cve][task] = "train"
            gold_answer[(task, cve)] = it["answer"]
        for split in ("train", "dev", "test"):
            for it in read_jsonl(tasks_dir / f"{task}_{split}.jsonl"):
                cve = it["meta"]["source_id"].upper()
                status[cve].setdefault(task, "train_removed" if split == "train" else split)
    blocked_cves = held_out_cves | reserved_cves
    log("frozen scan done")

    # 6. Extra sources.
    extra_stats = {}
    from cybercti.data.config import GenContext, load_data_config

    ctx = GenContext.from_config(load_data_config(), cutoff_date=args.cutoff, seed=args.seed, raw_dir=DATA / "raw")
    if "catalog" not in args.skip:
        rows, st = cat.build(args.pre_bundle, args.cwe_xml, args.capec_xml, args.cutoff, ctx.split_for,
                             frozen["deny"], args.seed, ms, args.catalog_per_entry)
        parts += [("general", r) for r in rows[: args.limit]]
        extra_stats["catalog"] = st
        report["licenses"].update(cat.LICENSES)
        inputs["catalog"] = {str(p): sha256_file(p) for p in (args.pre_bundle, args.cwe_xml, args.capec_xml)}
        log(f"catalog rows {len(rows)}")
    corpus = None
    if not {"circl", "exploitintel", "ghsa"} <= set(args.skip):
        from cybercti.data.nvd import load_corpus

        corpus = load_corpus(ctx)
        log("NVD corpus loaded")
    for name, mod, path in (("circl", circl, args.circl), ("exploitintel", exi, args.exploitintel), ("ghsa", ghsa, args.ghsa_root)):
        if name in args.skip:
            continue
        kw = {"mode": args.exploitintel_mode} if name == "exploitintel" else {}
        rows, st = mod.build(path, corpus=corpus, ctx=ctx, status=status, gold_answer=gold_answer,
                             templates=templates, blocked_cves=blocked_cves, pre_bundle=args.pre_bundle,
                             cutoff=args.cutoff, seed=args.seed, limit=args.limit, **kw)
        parts += [("general", r) for r in rows]
        extra_stats[name] = st
        report["licenses"].update(mod.LICENSES)
        if path.is_file():
            inputs[name] = {"path": str(path), "sha256": sha256_file(path)}
        else:
            commit_file = path / "advisory-database.commit"
            inputs[name] = {"path": str(path), "git_commit": commit_file.read_text(encoding="utf-8").strip()
                            if commit_file.is_file() else "unknown"}
        log(f"{name} rows {len(rows)}")
    if "general" not in args.skip:
        rows, st = gen.build(args.general, args.limit)
        parts += [("general", r) for r in rows]
        extra_stats["general"] = st
        report["licenses"].update(gen.LICENSES)
        inputs["general"] = {"path": str(args.general), "sha256": sha256_file(args.general)}
        log(f"general rows {len(rows)}")
    for name, pat in (("t20", args.t20), ("tier_qa", args.tier_qa)):
        rows, st = hooks.load(pat, name, args.limit)
        parts += [("general", r) for r in rows]
        extra_stats[name] = st
    annoctr_rows, st = hooks.load(args.annoctr, "annoctr", args.limit)
    parts += [("cti", {**r, "source": CC_SOURCE}) for r in annoctr_rows]
    extra_stats["annoctr"] = st
    report["licenses"].update(hooks.LICENSES)
    report["extra_sources"] = extra_stats

    def by_src_task(ps) -> dict:
        c = collections.Counter(f"{r['source']}|{r['task']}" for _, r in ps)
        return dict(sorted(c.items()))

    steps["6_rows_built"] = by_src_task(parts)

    # 7. Schema check.
    bad = collections.Counter()
    ok = []
    for k, r in parts:
        err = check_row(r, multi_turn=r["task"].startswith("general_"))
        if err:
            bad[f"{r['source']}|{r['task']}: {err}"] += 1
        else:
            ok.append((k, r))
    parts = ok
    report["drops"]["7_schema"] = dict(bad)
    log(f"schema ok {len(parts)}")

    # 8. 13-gram check (as the assembler: SFT-side templates per task are ignored).
    against = asm.Against(args.against)
    report["against"] = {"files": len(against.files), "ngrams": len(against.keys)}
    # Gold rows: reply minus its own prompt (label-only replies skipped). Other rows: every turn
    # (system, earlier assistant and tool turns of multi-turn replay rows included), per
    # paragraph: a 13-gram across the end of a description and the task question that follows
    # it is no evidence of overlap, and it matched test prompts of the same task in the smoke run.
    grams = []
    for k, r in parts:
        if k == "cti":
            ok_reply = asm.substantive_answer(r["messages"][-1]["content"])
            grams.append(asm.row_grams(k, r) if ok_reply else np.empty(0, dtype=np.uint64))
        else:
            grams.append(paragraph_grams(r, asm.ngrams))
    by_task = collections.defaultdict(list)
    for i, (_, r) in enumerate(parts):
        by_task[r["task"]].append(i)
    sft_tpl: set[int] = set()
    for idxs in by_task.values():
        sft_tpl |= asm.doc_freq_templates([grams[i] for i in idxs])
    removed: dict[int, str] = {}
    hits = []
    for i, (k, r) in enumerate(parts):
        found = {g: fn for g, fn in against.lookup(grams[i]).items() if g not in sft_tpl}
        if found:
            removed[i] = "ngram13"
            hits.append({"part": k, "source": r["source"], "id": r["id"], "task": r["task"], "n_shared": len(found),
                         "against": sorted(set(found.values())),
                         "spans": asm.shared_spans(asm.row_text(r) if k == "cti" else all_text(r), set(found))})
    log(f"13-gram hits {len(hits)}")
    test_ghsa: set[str] = set()
    for f in against.files:
        test_ghsa |= {m.upper() for m in GHSA_RE.findall(Path(f).read_text(encoding="utf-8"))}
    # Held-out CVE and test GHSA IDs: gold rows by their prompt (the reply is a label), every
    # other row by all its turns (catalog replies, replay conversations).
    for i, (k, r) in enumerate(parts):
        if i in removed:
            continue
        u = user_text(r) if k == "cti" else all_text(r)
        if {m.upper() for m in CVE_RE.findall(u)} & held_out_cves:
            removed[i] = "held_out_cve_named"
        elif {m.upper() for m in GHSA_RE.findall(u)} & test_ghsa:
            removed[i] = "test_ghsa_named"
    dc = collections.defaultdict(collections.Counter)
    for i, why in removed.items():
        dc[why][f"{parts[i][1]['source']}|{parts[i][1]['task']}"] += 1
    report["drops"]["8_decontam"] = {k: dict(sorted(v.items())) for k, v in dc.items()}

    # 9. Exact duplicates (normalised user turns and reply); first row kept (gold rows come first).
    seen, dup = set(), collections.Counter()
    clean = []
    for i, (_, r) in enumerate(parts):
        if i in removed:
            continue
        key = normalize_exact(user_text(r)) + "\x00" + normalize_exact(r["messages"][-1]["content"])
        if key in seen:
            dup[f"{r['source']}|{r['task']}"] += 1
            continue
        seen.add(key)
        clean.append(r)
    report["drops"]["9_exact_duplicates"] = dict(sorted(dup.items()))
    steps["9_after_checks"] = dict(sorted(collections.Counter(f"{r['source']}|{r['task']}" for r in clean).items()))

    # 10. Caps per task (task rows of every source; catalog and general rows are not capped).
    # CC-BY-SA rows are capped as a group of their own and written to their own file.
    task_rows = collections.defaultdict(list)
    other = []
    for r in clean:
        key = r["task"] + CC_SUFFIX if r["source"] == CC_SOURCE else r["task"]
        (task_rows[key] if re.fullmatch(r"t\d\d", r["task"]) else other).append(r)
    assigner = {}
    if args.t06_assigner_share < 1.0:
        for it in items.get("t06", []):
            assigner[it["id"]] = ((it.get("meta") or {}).get("extra") or {}).get("gold_source") or "unknown"
    caps = {}
    final = list(other)
    for task, rows in sorted(task_rows.items()):
        base = task.removesuffix(CC_SUFFIX)
        share = 1.0 if base in args.answer_cap_exempt else answer_share_task.get(base, args.answer_share)
        a = cap_answers(task, rows, share, args.seed, None, assigner, args.t06_assigner_share)
        b = cap_answers(task, rows, share, args.seed, task_caps[task], assigner,
                        args.t06_assigner_share) if task in task_caps else a
        top = collections.Counter(r["messages"][-1]["content"] for r in rows).most_common(3)
        caps[task] = {"rows_in": len(rows), "removed_by_answer_cap": len(rows) - len(a),
                      "removed_by_task_cap": len(a) - len(b), "rows_out": len(b),
                      "largest_reply_share_before": round(top[0][1] / len(rows), 4) if rows else 0,
                      "top_replies_before": [[x[:80], n] for x, n in top]}
        final += b
    report["drops"]["10_caps"] = caps

    # 11. Shuffle and write.
    final.sort(key=lambda r: s4.h(args.seed, "shuffle", r["source"], r["id"], r["sample_idx"]))
    cc_final = [r for r in final if r["source"] == CC_SOURCE]
    final = [r for r in final if r["source"] != CC_SOURCE]
    out_file = args.out / "sft_stage1.jsonl"
    write_jsonl(out_file, final)
    outputs = {"sft_stage1.jsonl": {"rows": len(final), "sha256": sha256_file(out_file)}}
    if cc_final:
        write_jsonl(args.out / CC_OUT, cc_final)
        outputs[CC_OUT] = {"rows": len(cc_final), "license": "CC-BY-SA-4.0", "tokens": token_estimate(cc_final),
                           "by_task": dict(collections.Counter(r["task"] for r in cc_final)),
                           "sha256": sha256_file(args.out / CC_OUT)}
        report["licenses"][CC_SOURCE] = "CC-BY-SA-4.0 (AnnoCTR); ShareAlike: keep in its own file"
    write_jsonl(args.out / "decontam_hits.jsonl", hits)
    (args.out / "samples.md").write_text(samples_md(final + cc_final), encoding="utf-8")
    fin_c = collections.Counter(r["task"] for r in final)
    report["final"] = {
        "rows": len(final),
        "by_task": dict(sorted(fin_c.items())),
        "by_source": dict(sorted(collections.Counter(r["source"] for r in final).items())),
        "by_source_task": dict(sorted(collections.Counter(f"{r['source']}|{r['task']}" for r in final).items())),
        "tokens": token_estimate(final),
        "tokens_by_group": {g: token_estimate([r for r in final if (r["task"].startswith(g) if g != "task" else re.fullmatch(r"t\d\d", r["task"]))])
                            for g in ("task", "catalog_", "general_")},
    }
    # exploitintel rows repeat Stage 1 t04 gold labels without the CVE line: totals without them.
    no_exi = [r for r in final if r["source"] != "exploitintel_cwe_consensus"]
    report["final"]["without_exploitintel"] = {"rows": len(no_exi), "tokens": token_estimate(no_exi)}
    # Report only: gold rows whose subject CVE is also the subject of a reserved item of another
    # task (RL, SFT Stage 2 or the RLVR v2 holdout); exclusion is by item ID and prompt only.
    report["unsettled_same_cve_across_stages"] = dict(sorted(collections.Counter(
        r["task"] for r in final if r["source"].startswith("stage3_gold") and subject_cve(r["id"]) in reserved_cves).items()))
    report["outputs"] = outputs
    report["seconds"] = round(time.time() - t0, 1)
    (args.out / "report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"final": {k: v for k, v in report["final"].items() if k != "by_source_task"}, "outputs": outputs,
                      "drops": {k: v for k, v in report["drops"].items() if k != "10_caps"}}, indent=1))
    log("done")


if __name__ == "__main__":
    main()
