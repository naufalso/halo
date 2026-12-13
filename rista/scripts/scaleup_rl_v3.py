"""Scale-up RL v3 data: the candidate pool for the hardness prescreen, and the RL train set after it (Dec 10).

Two subcommands, both CPU only (srun or sbatch on prod, never on the login node):

  pool    The RLVR v2 item file (build b, 22,363 rows) plus the never-solved CTI items
          (teacher_baseten phase0 `<task>_target_ids.txt`, items from the v3 trace build's never_solved_all.jsonl)
          that pass the rules below, in the RLVR v2 row layout (`scaleup_build_rlvr_v2.ROW_KEYS`, source
          `never_solved_v3`, reward_ref = make_reward_ref(item)). A never-solved item is left out, in this order, when:
          it has no item record; it is not a train-split item; its licence is CC-BY-SA; its ID or normalized prompt is
          in an SFT file (--exclude), in the RLVR v2 file or in a mid-training shard (--midtrain); it is a SFT Stage 1
          13-gram decontamination hit; its prompt names a held-out CVE (the SFT Stage 1 rule: the subject of a dev,
          test or dedup-removed Stage 3 item, or a CVE named in a CTI test item or a benchmark); the Stage 1
          post-cutoff rules would drop or relabel it (drop mode of `scaleup_build_sft_stage1.apply_postcutoff`);
          its rendered prompt is over --max-prompt-tokens; its own gold does not score 1.0 through the reward path.
          RLVR v2 rows are taken as built; each pool row gets tags (held-out CVE, post-cutoff outcome) that `select`
          applies by default, so the same rules hold for every RL row. The whole pool is checked for zero ID and
          prompt overlap with every --exclude file and the mid-training shards (exit 1 otherwise).
          With --dump-candidates, writes the id and prompt of every never-solved item that passes the rules before
          the token check, for scripts/scaleup_rlvr_v2_prompt_tokens.py, and stops.
  select  Reads the prescreen replies (CTI: scripts/slurm/stage5_rl_resample.sbatch, `cybercti.eval` rows; general:
          scripts/slurm/scaleup_rl_prescreen_general.sbatch) and keeps a row when: its tags pass (held-out CVE and
          post-cutoff, unless --keep-held-out / --keep-postcutoff); it has --n-samples replies without API or scorer
          error; for general rows, fewer than --long-share of its replies are long (rendered prompt tokens plus
          completion tokens over --max-total-tokens, or finish reason "length"), since long general rows are dropped
          and not truncated (coordinator, Dec 10); and its rewards spread (max > min over the replies; an all-0,
          all-1 or flat partial group gives GRPO no advantage). From that spread pool the train set takes
          --target-rows rows in the smoke run's stratum mix (`scaleup_rl_smoke_v2.SMOKE_COUNTS`, by water-filling:
          a stratum with fewer rows than its share gives all it has and the rest is shared by weight), CTI rows
          inside a task chosen under the SFT answer and t06 assigner caps (`cybercti.data.stage4.fill` with
          --caps-config, as `stage5_rl_gate.py select`), general rows in seeded hash order. Writes the trainer-view
          train set (`KEEP_FIELDS`, hash-shuffled), the spread pool with per-row prescreen stats, and a report.
          Exits non-zero, before writing the train set, when the prescreen is incomplete (--min-complete), the spread
          pool is under --min-rows, or the train set overlaps an SFT or mid-training file: the RL job is chained
          afterok on this one.

Every output file is created new (mode "x"); nothing is overwritten.
Usage:
  python scripts/scaleup_rl_v3.py pool --out <dir> [--dump-candidates <jsonl>] [--prompt-tokens <jsonl> ...]
  python scripts/scaleup_rl_v3.py select --pool <pool dir> --cti-run <dir> --general-run <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import re
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scaleup_check_stage_overlap import load as overlap_load
from scaleup_check_stage_overlap import prompt_text

from cybercti.provenance import git_info, sha256_file

DATA = Path("$PROJECT_DIR/workspace/CyberCTI")
SU = DATA / "outputs/scaleup"
RLVR = SU / "rlvr_v2_final/b/rlvr_v2_items.jsonl"
RLVR_TOKENS = SU / "rlvr_v2_final/b/prompt_tokens.jsonl"
NEVER_DIR = SU / "teacher_baseten/phase0/never_solved"
NEVER_ITEMS = SU / "sft_stage2/cti_traces_v3/never_solved_all.jsonl"
# The SFT files of the main line: Stage 1 (scaleup_sft_stage1_v3_full.yaml) and Stage 2
# (scaleup_sft_stage2_v3_full.yaml), plus the other CC-BY-SA files of the same builds.
EXCLUDE = {
    "sft_stage1": SU / "sft_stage1_v3/sft_stage1.jsonl",
    "sft_stage1_cc": SU / "sft_stage1_v3/sft_stage1_annoctr_cc_by_sa.jsonl",
    "sft_stage1_cc_off": SU / "sft_v3_train/sft_stage1_annoctr_cc_by_sa_off.jsonl",
    "sft_stage2": SU / "sft_stage2/final/cti_traces_v3-tok25/sft_train.jsonl",
    "sft_stage2_cc": SU / "sft_v3_train/sft_stage2_annoctr_cc_by_sa.jsonl",
    "sft_stage2_cc_final": SU / "sft_stage2_cc/final/cti_traces_v3/sft_train.jsonl",
}
# Mid-training of the main line (scaleup_midtrain_v2d_g30_full.yaml, the init of SFT Stage 1).
MIDTRAIN_GLOB = str(SU / "midtrain_v2/final/v2d_g30/midtrain-*.jsonl")
STAGE1_DECONTAM = SU / "sft_stage1_v3/decontam_hits.jsonl"
POSTCUTOFF = SU / "sft_stage1_v3/postcutoff/exclusions.jsonl"
PRE_BUNDLE = DATA / "data/raw/catalogs/attack/enterprise-attack-17.1.json"
TASKS_DIR = DATA / "data/processed/stage3/2025-07-01/tasks"
BENCH_DIR = DATA / "data/processed/benchmarks"
CATALOGS = DATA / "data/raw/catalogs"
CC_BY_SA = re.compile(r"\bCC[- ]BY[- ]SA\b", re.IGNORECASE)
NS_SOURCE = "never_solved_v3"
KEEP_POSTCUTOFF = ("unchanged", "exempt_kept", "not_ruled")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_json(path: Path, obj: Any) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
        fh.write("\n")


def provenance() -> dict:
    commit, dirty = git_info()
    return {"git_commit": commit, "git_dirty": dirty, "argv": sys.argv}


def named_paths(specs: list[str] | None, default: dict[str, Path]) -> dict[str, Path]:
    return {k: Path(v) for k, v in (s.split("=", 1) for s in specs)} if specs else dict(default)


def load_overlap_sets(exclude: dict[str, Path], midtrain: list[Path]) -> dict[str, tuple[set, set]]:
    """name -> (ids, normalized prompts) of the non-general rows, as scaleup_check_stage_overlap.py reads them; the
    mid-training shards are one set."""
    out = {}
    for name, p in exclude.items():
        ids, prompts, _ = overlap_load(p)
        out[name] = (set(ids), set(prompts))
    mi, mp = set(), set()
    for p in midtrain:
        ids, prompts, _ = overlap_load(p)
        mi |= set(ids)
        mp |= set(prompts)
    out["midtrain"] = (mi, mp)
    return out


def overlap_report(rows: list[dict], sets: dict[str, tuple[set, set]]) -> dict:
    """Shared IDs and prompts of the non-general rows with each named set (scaleup_check_stage_overlap.py rules)."""
    cti = [r for r in rows if not str(r.get("task", "")).startswith("general")]
    ids = {str(r["id"]) for r in cti}
    prompts = {t for t in (prompt_text(r) for r in cti) if t}
    rep = {"checked_rows": len(cti), "pairs": {}}
    for name, (si, sp) in sets.items():
        hi, hp = sorted(ids & si), sorted(prompts & sp)
        rep["pairs"][name] = {"shared_ids": len(hi), "shared_prompts": len(hp), "example_ids": hi[:20]}
    rep["zero_overlap"] = all(v["shared_ids"] == 0 and v["shared_prompts"] == 0 for v in rep["pairs"].values())
    return rep


# ------------------------------------------------------------------------------------------------------------ pool
class Rules:
    """The SFT Stage 1 held-out CVE and post-cutoff rules, loaded once."""

    def __init__(self, a: argparse.Namespace):
        from scaleup_build_sft_stage1 import apply_postcutoff
        from scaleup_sft1_common import CVE_RE, _load, la, user_text

        from cybercti.data import stage4 as s4

        ms = _load("midtrain_seeds", "stage4_midtrain_seeds.py")
        frozen = ms.scan_frozen(a.tasks_dir, a.benchmarks_dir)
        deny = {k[4:] for k in frozen["deny"] if k.startswith("cve:")}
        self.named_test = set(frozen["named_cves_test"]) | set(frozen["named_cves_bench"])
        self.held_out = deny | self.named_test
        self.counts = {"subject_of_dev_test_or_dedup_removed_item": len(deny),
                       "named_in_cti_test_items": len(frozen["named_cves_test"]),
                       "named_in_benchmarks": len(frozen["named_cves_bench"]), "union": len(self.held_out)}
        self.cve_re, self.user_text = CVE_RE, user_text
        self.pc = s4.load_post_cutoff(a.postcutoff)
        self.t14_table = la.mitigation_table(a.pre_bundle, "9999-12-31")[0]
        self.apply_postcutoff = apply_postcutoff
        self.pc_tasks = set(_load("postcutoff_labels", "stage4_postcutoff_labels.py").TASKS)

    def cves(self, item: dict) -> set[str]:
        return {m.upper() for m in self.cve_re.findall(self.user_text(item))}

    def tags(self, item: dict) -> dict:
        """held_out_cve, named_in_test_or_bench and the post-cutoff outcome (drop mode) of one CTI item."""
        c = self.cves(item)
        if item["task"] in self.pc_tasks:
            ans, outcome = self.apply_postcutoff(item, self.pc.get(item["id"]), self.t14_table, "drop")
            if ans is not None and ans != item["answer"]:
                outcome = "relabelled"
        else:
            outcome = "not_ruled"
        return {"held_out_cve": bool(c & self.held_out), "named_in_test_or_bench": bool(c & self.named_test),
                "postcutoff": outcome}


def ns_row(it: dict) -> dict:
    from cybercti.rl_reward import make_reward_ref

    return {"id": it["id"], "task": it["task"], "prompt": it["prompt"], "reward_ref": make_reward_ref(it),
            "base_n_pass": None, "base_n": None, "answer": it["answer"], "source": NS_SOURCE, "bucket": "cti"}


def cmd_pool(a: argparse.Namespace) -> None:
    from scaleup_build_rlvr_v2 import ROW_KEYS, gold_check
    from scaleup_rl_smoke_v2 import hkey

    from cybercti.rl_reward import ReplyScorer

    exclude = named_paths(a.exclude, EXCLUDE)
    midtrain = [Path(p) for p in sorted(glob.glob(a.midtrain_glob))]
    if not midtrain:
        sys.exit(f"no mid-training shards match {a.midtrain_glob}")
    rlvr = read_jsonl(a.rlvr)
    sets = load_overlap_sets(exclude, midtrain)
    rl_ids = {str(r["id"]) for r in rlvr}
    rl_prompts = {t for t in (prompt_text(r) for r in rlvr) if t}
    decontam = {r["id"] for r in read_jsonl(a.stage1_decontam)}
    rules = Rules(a)
    never = {it["id"]: it for it in read_jsonl(a.never_items)}

    kept: list[dict] = []
    dropped: list[dict] = []
    targets: dict[str, int] = {}
    for f in sorted(a.never_dir.glob("*_target_ids.txt")):
        task = f.name.split("_", 1)[0]
        ids = [x.strip() for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        targets[task] = len(ids)
        for i in ids:
            it = never.get(i)
            reason = None
            if it is None:
                reason = "no_item_record"
            elif it.get("split") != "train" or it["task"] != task:
                reason = "not_train_split_or_task"
            elif CC_BY_SA.search(str((it.get("meta") or {}).get("license", ""))):
                reason = "cc_by_sa_licence"
            else:
                p = prompt_text(it)
                for name, (si, sp) in sets.items():
                    if i in si or (p and p in sp):
                        reason = f"in_{name}"
                        break
                if reason is None and (i in rl_ids or (p and p in rl_prompts)):
                    reason = "in_rlvr_v2"
                if reason is None and i in decontam:
                    reason = "stage1_decontam_hit"
                if reason is None:
                    tg = rules.tags(it)
                    if tg["held_out_cve"]:
                        reason = "held_out_cve_named"
                    elif tg["postcutoff"] not in KEEP_POSTCUTOFF:
                        reason = f"postcutoff_{tg['postcutoff']}"
            if reason:
                dropped.append({"id": i, "task": task, "reason": reason})
            else:
                kept.append(it)

    if a.dump_candidates:
        a.dump_candidates.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(a.dump_candidates, ({"id": it["id"], "prompt": it["prompt"]} for it in kept))
        print(f"wrote {len(kept)} never-solved candidates to {a.dump_candidates}")
        print(json.dumps(dict(collections.Counter(f"{d['task']}:{d['reason']}" for d in dropped)), indent=1))
        return

    if not a.prompt_tokens:
        sys.exit("--prompt-tokens is required (RLVR v2 and never-solved token files)")
    tokens: dict[str, int] = {}
    for p in a.prompt_tokens:
        for r in read_jsonl(p):
            tokens[str(r["id"])] = int(r["n_tokens"])
    rows_ns = []
    for it in kept:
        if it["id"] not in tokens:
            sys.exit(f"{it['id']}: no prompt token count")
        if tokens[it["id"]] > a.max_prompt_tokens:
            dropped.append({"id": it["id"], "task": it["task"], "reason": f"prompt_over_{a.max_prompt_tokens}_tokens"})
            continue
        rows_ns.append(ns_row(it))
    gold, bad = gold_check(rows_ns, ReplyScorer(str(a.catalog_dir)))
    bad_ids = {b["id"] for b in bad}
    for r in rows_ns:
        if r["id"] in bad_ids:
            dropped.append({"id": r["id"], "task": r["task"], "reason": "gold_check_failed"})
    rows_ns = [r for r in rows_ns if r["id"] not in bad_ids]

    pool = sorted(rlvr + rows_ns, key=lambda r: hkey(a.seed, "rl_v3_pool", r["id"]))
    seen_i, seen_p = set(), set()
    for r in pool:
        if list(r) != list(ROW_KEYS):
            sys.exit(f"{r['id']}: row keys {list(r)}")
        p = prompt_text(r)
        if r["id"] in seen_i or (p and p in seen_p):
            sys.exit(f"{r['id']}: duplicate id or prompt in the pool")
        seen_i.add(r["id"])
        if p:
            seen_p.add(p)
        if r["id"] not in tokens:
            sys.exit(f"{r['id']}: no prompt token count")
    ov = overlap_report(pool, sets)

    tags = []
    for r in pool:
        t = {"id": r["id"], "task": r["task"], "source": r["source"], "prompt_tokens": tokens[r["id"]]}
        if r["bucket"] == "cti":
            t.update(rules.tags({**json.loads(r["reward_ref"]), "prompt": r["prompt"]}))
        tags.append(t)

    a.out.mkdir(parents=True, exist_ok=True)
    cti = [r for r in pool if r["bucket"] == "cti"]
    gen = [r for r in pool if r["bucket"] != "cti"]
    files = {"pool.jsonl": pool, "pool_cti.jsonl": cti, "pool_general.jsonl": gen, "pool_tags.jsonl": tags,
             "never_solved_rows.jsonl": rows_ns, "never_solved_dropped.jsonl": dropped,
             "never_solved_gold_check_failed.jsonl": bad}
    for name, rows in files.items():
        write_jsonl(a.out / name, rows)
    by_task = collections.Counter(r["task"] for r in pool)
    tag_counts = collections.defaultdict(collections.Counter)
    for t in tags:
        if "held_out_cve" in t:
            tag_counts[t["task"]]["held_out_cve"] += t["held_out_cve"]
            tag_counts[t["task"]]["named_in_test_or_bench"] += t["named_in_test_or_bench"]
            tag_counts[t["task"]][f"postcutoff_{t['postcutoff']}"] += 1
    report = {
        **provenance(), "seed": a.seed,
        "inputs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in
                   {"rlvr_v2": a.rlvr, "never_items": a.never_items, "stage1_decontam": a.stage1_decontam,
                    "postcutoff": a.postcutoff, **exclude}.items()},
        "midtrain_shards": [str(p) for p in midtrain],
        "prompt_token_files": [str(p) for p in a.prompt_tokens], "max_prompt_tokens": a.max_prompt_tokens,
        "held_out_cves": rules.counts,
        "never_solved": {
            "targets": targets, "targets_total": sum(targets.values()),
            "dropped_by_reason": dict(sorted(collections.Counter(d["reason"] for d in dropped).items())),
            "dropped_by_task_reason": dict(sorted(collections.Counter(f"{d['task']}:{d['reason']}"
                                                                      for d in dropped).items())),
            "kept_by_task": dict(sorted(collections.Counter(r["task"] for r in rows_ns).items())),
            "kept": len(rows_ns), "gold_check": gold, "gold_check_failed": len(bad)},
        "pool": {"rows": len(pool), "cti": len(cti), "general": len(gen), "by_task": dict(sorted(by_task.items())),
                 "by_source": dict(sorted(collections.Counter(r["source"] for r in pool).items()))},
        "cti_tags_by_task": {k: dict(v) for k, v in sorted(tag_counts.items())},
        "overlap": ov,
        "outputs": {n: {"path": str(a.out / n), "sha256": sha256_file(a.out / n)} for n in files},
    }
    write_json(a.out / "pool_report.json", report)
    print(json.dumps({k: report[k] for k in ("never_solved", "pool", "cti_tags_by_task")}, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("shared_ids", "shared_prompts")} for k, v in ov["pairs"].items()}))
    if not ov["zero_overlap"]:
        sys.exit("overlap check failed")


# ---------------------------------------------------------------------------------------------------------- select
def allocate(avail: dict[str, int], weights: dict[str, int], total: int) -> dict[str, int]:
    """Rows per stratum: shares by weight, a stratum with fewer rows than its share gives all of them and the rest is
    shared by the others' weights (water-filling), integers by largest remainder."""
    from scaleup_rl_smoke_v2 import largest_remainder

    total = min(total, sum(avail.values()))
    active = {s for s in weights if avail.get(s, 0) > 0}
    fixed: dict[str, int] = {}
    while active:
        w = sum(weights[s] for s in active)
        rest = total - sum(fixed.values())
        over = {s for s in active if weights[s] * rest / w >= avail[s]}
        if not over:
            break
        for s in over:
            fixed[s] = avail[s]
        active -= over
    out = dict(fixed)
    if active:
        out.update(largest_remainder({s: weights[s] for s in active}, total - sum(fixed.values())))
    return out


def reply_stats(rs: list[dict], prompt_tokens: int, max_total: int) -> dict:
    sc = [float(r["score"]) for r in rs]
    long_ = sum(1 for r in rs if r.get("finish_reason") == "length"
                or (r.get("completion_tokens") is not None and prompt_tokens + int(r["completion_tokens"]) > max_total))
    return {"n": len(rs), "errors": sum(r.get("api_error") is not None or r.get("scorer_error") is not None
                                        for r in rs),
            "score_mean": round(statistics.fmean(sc), 6) if sc else None,
            "score_min": min(sc) if sc else None, "score_max": max(sc) if sc else None,
            "n_long": long_, "n_length": sum(r.get("finish_reason") == "length" for r in rs)}


def cmd_select(a: argparse.Namespace) -> None:
    import yaml
    from scaleup_rl_smoke_v2 import (
        KEEP_FIELDS,
        SMOKE_COUNTS,
        hkey,
        latest_rows,
        run_files,
        stratum,
    )
    from stage5_rl_gate import read_predictions

    from cybercti.data import stage4 as s4

    pool = read_jsonl(a.pool / "pool.jsonl")
    tags = {t["id"]: t for t in read_jsonl(a.pool / "pool_tags.jsonl")}
    cti_rows, cti_files, n_dup = read_predictions(a.cti_run)
    gen_rows = latest_rows(run_files(a.general_run, ("replies.jsonl.partial", "replies.jsonl")),
                           lambda r: (r["id"], int(r["sample_idx"])))
    replies = collections.defaultdict(list)
    for r in cti_rows + gen_rows:
        replies[r["id"]].append(r)

    status: dict[str, str] = {}
    stats: dict[str, dict] = {}
    for r in pool:
        i, t = r["id"], tags[r["id"]]
        st = reply_stats(replies.get(i, []), t["prompt_tokens"], a.max_total_tokens)
        stats[i] = st
        general = r["task"].startswith("general")
        if not general and t["held_out_cve"] and not a.keep_held_out:
            status[i] = "rule_held_out_cve"
        elif not general and t["postcutoff"] not in KEEP_POSTCUTOFF and not a.keep_postcutoff:
            status[i] = "rule_postcutoff"
        elif st["n"] < a.n_samples or st["errors"]:
            status[i] = "incomplete_or_error"
        elif general and st["n_long"] >= a.long_share * st["n"]:
            status[i] = "long_general"
        elif st["score_max"] == st["score_min"]:
            status[i] = "flat_all0" if st["score_max"] == 0 else "flat_all1" if st["score_max"] >= 1.0 else "flat_partial"
        else:
            status[i] = "spread"

    ruled = {"rule_held_out_cve", "rule_postcutoff"}
    screened = [r for r in pool if status[r["id"]] not in ruled]
    complete = sum(status[r["id"]] != "incomplete_or_error" for r in screened)
    complete_share = complete / len(screened) if screened else 0.0
    spread = [r for r in pool if status[r["id"]] == "spread"]

    # Mix: the smoke run's stratum weights; CTI rows under the SFT answer and t06 assigner caps.
    cfg = yaml.safe_load(a.caps_config.read_text(encoding="utf-8"))
    by_s: dict[str, list[dict]] = collections.defaultdict(list)
    for r in spread:
        by_s[stratum(r)].append(r)
    unknown = sorted(set(by_s) - set(SMOKE_COUNTS))
    if unknown:
        sys.exit(f"strata without a smoke weight: {unknown}")
    traces: dict[str, list[dict]] = {}
    for s, rs in by_s.items():
        if s.startswith("general"):
            traces[s] = sorted(rs, key=lambda r: hkey(a.seed, "rl_v3_pick", r["id"]))
            continue
        tr = []
        for r in rs:
            ref = json.loads(r["reward_ref"])
            tr.append({"id": r["id"], "task": ref["task"], "rank": 0, "hash": s4.h(a.seed, "rl_v3_pick", r["id"]),
                       "gold": ref["answer"],
                       "assigner": ((ref.get("meta") or {}).get("extra") or {}).get("gold_source")})
        traces[s] = tr

    def pick(s: str, n: int) -> list[dict]:
        return traces[s][:n] if s.startswith("general") else s4.fill(s, traces[s], n, cfg)

    avail = {s: len(pick(s, len(traces[s]))) for s in traces}
    for _ in range(20):
        quota = allocate(avail, SMOKE_COUNTS, a.target_rows)
        chosen = {s: pick(s, n) for s, n in quota.items()}
        short = {s: len(chosen[s]) for s in chosen if len(chosen[s]) < quota[s]}
        if not short:
            break
        avail.update(short)
    else:
        sys.exit("allocation did not settle")
    train_ids = {x["id"] for v in chosen.values() for x in v}
    by_id = {r["id"]: r for r in pool}
    train = sorted((by_id[i] for i in train_ids), key=lambda r: hkey(a.seed, "rl_v3_train", r["id"]))

    exclude = named_paths(a.exclude, EXCLUDE)
    midtrain = [Path(p) for p in sorted(glob.glob(a.midtrain_glob))]
    ov = overlap_report(train, load_overlap_sets(exclude, midtrain))

    per = {}
    for s in sorted({stratum(r) for r in pool}, key=lambda x: (x.startswith("general"), x)):
        rs = [r for r in pool if stratum(r) == s]
        c = collections.Counter(status[r["id"]] for r in rs)
        per[s] = {"pool": len(rs), "never_solved": sum(r["source"] == NS_SOURCE for r in rs), **dict(c),
                  "after_rules": len(rs) - c["rule_held_out_cve"] - c["rule_postcutoff"],
                  "after_long_drop": len(rs) - c["rule_held_out_cve"] - c["rule_postcutoff"] - c["long_general"],
                  "spread": c["spread"], "available_after_caps": avail.get(s, 0),
                  "smoke_weight": SMOKE_COUNTS.get(s), "quota": quota.get(s, 0), "train": len(chosen.get(s, [])),
                  "train_never_solved": sum(by_id[x["id"]]["source"] == NS_SOURCE for x in chosen.get(s, [])),
                  "replies_long": sum(stats[r["id"]]["n_long"] for r in rs),
                  "replies_length_finish": sum(stats[r["id"]]["n_length"] for r in rs)}
    tot = collections.Counter()
    for d in per.values():
        for k, v in d.items():
            if isinstance(v, int) and k != "smoke_weight":
                tot[k] += v
    checks = {"complete_share": round(complete_share, 4), "min_complete": a.min_complete,
              "spread_pool": len(spread), "min_rows": a.min_rows, "zero_overlap": ov["zero_overlap"]}
    fail = []
    if complete_share < a.min_complete:
        fail.append("prescreen_incomplete")
    if len(spread) < a.min_rows:
        fail.append("spread_pool_under_min_rows")
    if not ov["zero_overlap"]:
        fail.append("overlap")

    a.out.mkdir(parents=True, exist_ok=False)
    write_jsonl(a.out / "item_stats.jsonl", ({"id": r["id"], "task": r["task"], "stratum": stratum(r),
                                              "source": r["source"], "status": status[r["id"]],
                                              "in_train": r["id"] in train_ids, **stats[r["id"]]} for r in pool))
    report = {
        **provenance(), "seed": a.seed, "pool": str(a.pool), "pool_sha256": sha256_file(a.pool / "pool.jsonl"),
        "cti_run": str(a.cti_run), "cti_prediction_files": cti_files, "cti_duplicate_replies_dropped": n_dup,
        "general_run": str(a.general_run), "n_samples": a.n_samples,
        "rules": {"held_out_cve": not a.keep_held_out, "postcutoff": not a.keep_postcutoff,
                  "long_general": f"dropped when >= {a.long_share} of replies have prompt + completion tokens over "
                                  f"{a.max_total_tokens} or finish_reason length",
                  "spread": "max reward > min reward over the replies"},
        "mix": {"weights": SMOKE_COUNTS, "target_rows": a.target_rows, "caps_config": str(a.caps_config),
                "caps_sha256": sha256_file(a.caps_config)},
        "checks": checks, "failed": fail, "per_stratum": per, "total": dict(tot),
        "train": {"rows": len(train), "by_task": dict(sorted(collections.Counter(r["task"] for r in train).items())),
                  "by_source": dict(sorted(collections.Counter(r["source"] for r in train).items()))},
        "overlap": ov,
    }
    if not fail:
        write_jsonl(a.out / "spread_pool.jsonl", ({**r, "prescreen": stats[r["id"]]} for r in spread))
        write_jsonl(a.out / "train_items.jsonl", ({f: r.get(f) for f in KEEP_FIELDS} for r in train))
        report["outputs"] = {n: {"path": str(a.out / n), "sha256": sha256_file(a.out / n)}
                             for n in ("item_stats.jsonl", "spread_pool.jsonl", "train_items.jsonl")}
    write_json(a.out / "select_report.json", report)
    hdr = ("stratum", "pool", "ns", "rules_out", "incompl", "long", "all0", "all1", "flat_p", "spread", "avail",
           "quota", "train")
    print(" ".join(f"{h:>9s}" for h in hdr))
    for s, d in list(per.items()) + [("total", tot)]:
        vals = [s, d["pool"], d["never_solved"], d.get("rule_held_out_cve", 0) + d.get("rule_postcutoff", 0),
                d.get("incomplete_or_error", 0), d.get("long_general", 0), d.get("flat_all0", 0),
                d.get("flat_all1", 0), d.get("flat_partial", 0), d.get("spread", 0), d.get("available_after_caps", 0),
                d.get("quota", 0), d.get("train", 0)]
        print(" ".join(f"{v:>9}" for v in vals))
    print(json.dumps(checks))
    if fail:
        sys.exit(f"select failed: {fail}; no train set written ({a.out / 'select_report.json'})")
    print(f"wrote {a.out / 'train_items.jsonl'} ({len(train)} rows)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("pool")
    o.add_argument("--out", type=Path)
    o.add_argument("--dump-candidates", type=Path)
    o.add_argument("--prompt-tokens", type=Path, action="append")
    o.add_argument("--max-prompt-tokens", type=int, default=4096)
    o.add_argument("--rlvr", type=Path, default=RLVR)
    o.add_argument("--never-dir", type=Path, default=NEVER_DIR)
    o.add_argument("--never-items", type=Path, default=NEVER_ITEMS)
    o.add_argument("--stage1-decontam", type=Path, default=STAGE1_DECONTAM)
    o.add_argument("--postcutoff", type=Path, default=POSTCUTOFF)
    o.add_argument("--pre-bundle", type=Path, default=PRE_BUNDLE)
    o.add_argument("--tasks-dir", type=Path, default=TASKS_DIR)
    o.add_argument("--benchmarks-dir", type=Path, default=BENCH_DIR)
    o.add_argument("--catalog-dir", type=Path, default=CATALOGS)
    o.add_argument("--exclude", action="append", help="name=path (default: the SFT v3 files)")
    o.add_argument("--midtrain-glob", default=MIDTRAIN_GLOB)
    o.add_argument("--seed", type=int, default=42)
    o.set_defaults(func=cmd_pool)
    s = sub.add_parser("select")
    s.add_argument("--pool", type=Path, required=True)
    s.add_argument("--cti-run", type=Path, required=True)
    s.add_argument("--general-run", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--n-samples", type=int, default=8)
    s.add_argument("--max-total-tokens", type=int, default=8192)
    s.add_argument("--long-share", type=float, default=0.5)
    s.add_argument("--target-rows", type=int, default=3200, help="RL steps x prompts per step (100 x 32)")
    s.add_argument("--min-rows", type=int, default=2000)
    s.add_argument("--min-complete", type=float, default=0.95)
    s.add_argument("--keep-held-out", action="store_true")
    s.add_argument("--keep-postcutoff", action="store_true")
    s.add_argument("--caps-config", type=Path, default=ROOT / "configs/stage4_sft.yaml")
    s.add_argument("--exclude", action="append", help="name=path (default: the SFT v3 files)")
    s.add_argument("--midtrain-glob", default=MIDTRAIN_GLOB)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_select)
    a = p.parse_args()
    if a.cmd == "pool" and not (a.out or a.dump_candidates):
        p.error("pool needs --out or --dump-candidates")
    a.func(a)


if __name__ == "__main__":
    main()
