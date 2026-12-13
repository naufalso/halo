"""RLVR v2 SDPG/GRPO smoke and hardness prescreen (scale-up, Dec 10).

Subcommands (CPU ones on prod through srun or sbatch, never on the login node):

  sample        From the RLVR v2 item file write, into a new folder:
                  smoke_items.jsonl: the smoke list in the trainer view (KEEP_FIELDS), fixed counts per stratum
                    (SMOKE_COUNTS, 384 rows = 12 steps x 32 prompts), each stratum in seeded hash order;
                  prescreen_cti.jsonl and prescreen_general.jsonl: every CTI row of the weak tasks (t12, t13, t14,
                    t20) and a --rest-n stratified sample of the other rows (--floor rows per stratum, the rest in
                    proportion to stratum size by largest remainder), rows unchanged;
                  manifest.json (git state, input sha256, counts).
                A stratum is the task, except general_mcq, which is split by reward kind.
  general       Inside a GPU job beside a vLLM server: N replies per general row with the RL rollout sampling
                (the gate's request settings), each scored by cybercti.rl_reward (ReplyScorer.score_general, the
                training reward). Rows are appended to replies.jsonl.partial as they finish.
  report        The prescreen table: per stratum, prompts with every reply at reward 0, every reply at reward 1,
                a flat partial reward, and reward spread (the GRPO-usable pool under reward_mode score), the same
                by the pass rule, and the usable pool extrapolated to the full file (stratum size x usable share).
                CTI replies come from the gate's cybercti.eval predictions, scored exactly as the reward scores
                them; the pass rule is cybercti.rl_reward.PASS_CFG.
  smoke-report  Per arm and step for the smoke runs: s/step, reward mean, share of all-0 and all-1 groups, mean
                completion tokens, OPD metrics; scorer errors per reward kind; peak GPU memory; whether the arms saw
                the same prompts per step; and t12/t14 completions of one arm beside the other arm's same prompts.

Every output file is created new (mode "x"); nothing is overwritten.
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import glob
import hashlib
import json
import math
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cybercti.provenance import git_info, sha256_file  # noqa: E402

KEEP_FIELDS = ("id", "task", "prompt", "reward_ref", "base_n_pass", "base_n")  # as stage5_rl_build_train_items.py
WEAK_TASKS = ("t12", "t13", "t14", "t20")
CTI_OTHER = ("t01", "t02", "t03", "t04", "t05", "t06", "t07", "t08", "t09", "t15", "t16", "t17", "t18", "t19", "t21")
SMOKE_COUNTS = {
    **{t: 10 for t in CTI_OTHER}, "t04": 15, "t05": 15,
    "t12": 32, "t13": 24, "t14": 40, "t20": 24,
    "general_math": 32, "general_mcq:boxed_exact": 16, "general_mcq:mcq_letter": 32, "general_if": 24,
}
DICT_RE = re.compile(r"(\{'[^{}]*(?:\{[^{}]*\}[^{}]*)*\})")


def kind_of(row: dict) -> str:
    if not row["task"].startswith("general"):
        return "cybercti"
    return json.loads(row["reward_ref"])["kind"]


def stratum(row: dict) -> str:
    return f"general_mcq:{kind_of(row)}" if row["task"] == "general_mcq" else row["task"]


def hkey(seed: int, tag: str, rid: str) -> str:
    return hashlib.sha256(f"{seed}:{tag}:{rid}".encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def provenance() -> dict:
    commit, dirty = git_info()
    return {"git_commit": commit, "git_dirty": dirty, "argv": sys.argv}


# ---------------------------------------------------------------------------------------------------- sample
def largest_remainder(sizes: dict[str, int], total: int) -> dict[str, int]:
    whole = sum(sizes.values())
    raw = {k: total * v / whole for k, v in sizes.items()}
    out = {k: math.floor(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (out[k] - raw[k], k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def cmd_sample(a: argparse.Namespace) -> None:
    rows = read_jsonl(a.items)
    by = collections.defaultdict(list)
    for r in rows:
        by[stratum(r)].append(r)
    for k in by:
        by[k].sort(key=lambda r: hkey(a.seed, "smoke_v2", r["id"]))
    missing = sorted(set(SMOKE_COUNTS) ^ set(by))
    if missing:
        sys.exit(f"strata differ from SMOKE_COUNTS: {missing}")
    a.out.mkdir(parents=True, exist_ok=False)

    smoke = []
    for k, n in sorted(SMOKE_COUNTS.items()):
        if len(by[k]) < n:
            sys.exit(f"{k}: {len(by[k])} rows < {n}")
        smoke += by[k][:n]
    smoke.sort(key=lambda r: hkey(a.seed, "smoke_v2_order", r["id"]))
    write_jsonl(a.out / "smoke_items.jsonl", [{f: r.get(f) for f in KEEP_FIELDS} for r in smoke])

    weak = [r for k in WEAK_TASKS for r in by[k]]
    rest = {k: v for k, v in by.items() if k not in WEAK_TASKS}
    alloc = {k: min(a.floor, len(v)) for k, v in rest.items()}
    extra = largest_remainder({k: len(v) - alloc[k] for k, v in rest.items()}, a.rest_n - sum(alloc.values()))
    alloc = {k: alloc[k] + extra[k] for k in alloc}
    pre = list(weak)
    for k, v in rest.items():
        v2 = sorted(v, key=lambda r: hkey(a.seed, "prescreen_v2", r["id"]))
        pre += v2[: alloc[k]]
    cti = [r for r in pre if not r["task"].startswith("general")]
    gen = sorted((r for r in pre if r["task"].startswith("general")), key=lambda r: hkey(a.seed, "gen", r["id"]))
    write_jsonl(a.out / "prescreen_cti.jsonl", cti)
    write_jsonl(a.out / "prescreen_general.jsonl", gen)

    manifest = {
        **provenance(), "seed": a.seed,
        "items": {"path": str(a.items), "sha256": sha256_file(a.items), "rows": len(rows)},
        "strata_sizes": {k: len(v) for k, v in sorted(by.items())},
        "smoke": {"rows": len(smoke), "per_stratum": dict(sorted(SMOKE_COUNTS.items())),
                  "per_kind": dict(collections.Counter(kind_of(r) for r in smoke)),
                  "sha256": sha256_file(a.out / "smoke_items.jsonl")},
        "prescreen": {"weak_tasks_all_rows": list(WEAK_TASKS), "rest_n": a.rest_n, "floor": a.floor,
                      "per_stratum": {**{k: len(by[k]) for k in WEAK_TASKS}, **dict(sorted(alloc.items()))},
                      "cti_rows": len(cti), "general_rows": len(gen),
                      "cti_sha256": sha256_file(a.out / "prescreen_cti.jsonl"),
                      "general_sha256": sha256_file(a.out / "prescreen_general.jsonl")},
    }
    with open(a.out / "manifest.json", "x", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")
    print(json.dumps({k: manifest[k] for k in ("smoke", "prescreen")}, indent=1))


# --------------------------------------------------------------------------------------------------- general
def cmd_general(a: argparse.Namespace) -> None:
    from openai import OpenAI

    from cybercti.eval.runner import _extract_message_content, _extract_reasoning
    from cybercti.rl_reward import ReplyScorer, general_ref

    rows = [r for i, r in enumerate(read_jsonl(a.rows)) if i % a.n_shards == a.shard]
    a.out_dir.mkdir(parents=True, exist_ok=False)
    part = a.out_dir / "replies.jsonl.partial"
    scorer = ReplyScorer(a.catalog_dir)
    client = OpenAI(base_url=a.base_url, api_key="local", timeout=3600, max_retries=2)
    extra = json.loads(a.extra_body)
    lock = threading.Lock()
    print(f"shard {a.shard}/{a.n_shards}: {len(rows)} rows x {a.n_samples} samples", flush=True)

    def one(row: dict, k: int) -> dict:
        ref = general_ref(row["reward_ref"])
        seed = a.seed * 1000 + k  # as cybercti.eval
        out = {"id": row["id"], "task": row["task"], "kind": ref["kind"], "sample_idx": k, "seed": seed}
        try:
            resp = client.chat.completions.create(model=a.model, messages=row["prompt"], temperature=a.temperature,
                                                  max_tokens=a.max_tokens, seed=seed, extra_body=extra)
            ch = resp.choices[0]
            content, reasoning = _extract_message_content(resp), _extract_reasoning(ch.message)
            res = scorer.score_general(ref, reasoning, content, ch.finish_reason)
            usage = getattr(resp, "usage", None)
            out.update(score=res["score"], correct=res["correct"], passed=res["passed"],
                       finish_reason=ch.finish_reason, parse_failed=res["parse_failed"],
                       scorer_error=res["scorer_error"], api_error=None,
                       completion_tokens=getattr(usage, "completion_tokens", None),
                       reasoning_chars=len(reasoning or ""), reasoning_head=(reasoning or "")[:600],
                       completion=content)
        except Exception as exc:  # noqa: BLE001 - booked as a 0 row with the error, as the eval does
            out.update(score=0.0, correct=False, passed=False, finish_reason=None, parse_failed=False,
                       scorer_error=None, api_error=f"{type(exc).__name__}: {exc}"[:500])
        return out

    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.concurrency) as ex, open(part, "a", encoding="utf-8") as fh:
        futs = [ex.submit(one, r, k) for r in rows for k in range(a.n_samples)]
        for f in as_completed(futs):
            row = f.result()
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                done += 1
                if done % 500 == 0:
                    print(f"[{time.time() - t0:7.0f}s] {done}/{len(futs)}", flush=True)
    part.rename(a.out_dir / "replies.jsonl")
    meta = {**provenance(), "rows": str(a.rows), "rows_sha256": sha256_file(a.rows), "shard": a.shard,
            "n_shards": a.n_shards, "n_samples": a.n_samples, "temperature": a.temperature,
            "max_tokens": a.max_tokens, "extra_body": extra, "seconds": round(time.time() - t0, 1)}
    with open(a.out_dir / "meta.json", "x", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
        fh.write("\n")
    print(f"done {done} replies in {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------- report
def latest_rows(files: list[tuple[int, str, Path]], key) -> list[dict]:
    """One row per key; a finished file wins over a .partial, and within each kind the later job wins."""
    by: dict = {}
    for _, _, p in sorted(files, key=lambda x: (x[0], x[1])):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                by[key(r)] = r
    return list(by.values())


def run_files(run: Path, names: tuple[str, str]) -> list[tuple[int, str, Path]]:
    out = []
    for d in sorted(glob.glob(str(run / "*"))):
        for rank, name in enumerate(names):
            p = Path(d) / name
            if p.exists():
                out.append((rank, d, p))
    return out


def group_stats(rs: list[dict], passed) -> dict:
    sc = [float(r["score"]) for r in rs]
    npass = sum(1 for r in rs if passed(r))
    return {"n": len(rs), "all0": all(s == 0 for s in sc), "all1": all(s >= 1.0 for s in sc),
            "flat": max(sc) == min(sc), "pass0": npass == 0, "pass_all": npass == len(rs),
            "api_err": sum(r.get("api_error") is not None for r in rs),
            "scorer_err": sum(r.get("scorer_error") is not None for r in rs),
            "trunc": sum(r.get("finish_reason") == "length" for r in rs), "score_mean": statistics.fmean(sc)}


def cmd_report(a: argparse.Namespace) -> None:
    from cybercti.data.stage4 import passes
    from cybercti.rl_reward import PASS_CFG

    full = read_jsonl(a.items)
    size = collections.Counter(stratum(r) for r in full)
    sampled = read_jsonl(a.sample_dir / "prescreen_cti.jsonl") + read_jsonl(a.sample_dir / "prescreen_general.jsonl")
    strat_of = {r["id"]: stratum(r) for r in sampled}

    cti = latest_rows(run_files(a.cti_run, ("predictions_seed42.jsonl.partial", "predictions_seed42.jsonl")),
                      lambda r: (r["id"], int(r["sample_idx"])))
    gen = latest_rows(run_files(a.general_run, ("replies.jsonl.partial", "replies.jsonl")),
                      lambda r: (r["id"], int(r["sample_idx"])))
    per_item = collections.defaultdict(list)
    for r in cti + gen:
        if r["id"] in strat_of:
            per_item[r["id"]].append(r)

    def passed(r: dict) -> bool:
        return bool(r["passed"]) if "kind" in r else passes(r, PASS_CFG)

    stats = {i: group_stats(rs, passed) for i, rs in per_item.items()}
    order = list(WEAK_TASKS) + list(CTI_OTHER) + ["general_math", "general_mcq:boxed_exact",
                                                   "general_mcq:mcq_letter", "general_if"]
    table, tot = {}, collections.Counter()
    for s in order:
        ids = [i for i, k in strat_of.items() if k == s]
        comp = [stats[i] for i in ids if i in stats and stats[i]["n"] >= a.n_samples]
        n = len(comp)
        c = {k: sum(1 for d in comp if d[k]) for k in ("all0", "all1", "flat", "pass0", "pass_all")}
        mixed = n - c["flat"]
        pmixed = n - c["pass0"] - c["pass_all"]
        d = {
            "full_rows": size[s], "sampled": len(ids), "complete": n,
            "reward_all0": c["all0"], "reward_all1": c["all1"], "reward_flat_partial": c["flat"] - c["all0"] - c["all1"],
            "reward_spread": mixed, "pass_0of8": c["pass0"], "pass_8of8": c["pass_all"], "pass_mixed": pmixed,
            "share_all0": c["all0"] / n if n else None, "share_all1": c["all1"] / n if n else None,
            "share_spread": mixed / n if n else None, "share_pass_mixed": pmixed / n if n else None,
            "score_mean": statistics.fmean(stats[i]["score_mean"] for i in ids if i in stats) if comp else None,
            "api_errors": sum(stats[i]["api_err"] for i in ids if i in stats),
            "scorer_errors": sum(stats[i]["scorer_err"] for i in ids if i in stats),
            "truncated_replies": sum(stats[i]["trunc"] for i in ids if i in stats),
        }
        d["usable_extrapolated"] = round(size[s] * d["share_spread"]) if n else None
        d["usable_pass_extrapolated"] = round(size[s] * d["share_pass_mixed"]) if n else None
        table[s] = d
        for k in ("full_rows", "sampled", "complete", "reward_all0", "reward_all1", "reward_flat_partial",
                  "reward_spread", "pass_0of8", "pass_8of8", "pass_mixed", "usable_extrapolated",
                  "usable_pass_extrapolated", "api_errors", "scorer_errors", "truncated_replies"):
            tot[k] += d[k] or 0
    report = {**provenance(), "items": str(a.items), "sample_dir": str(a.sample_dir), "cti_run": str(a.cti_run),
              "general_run": str(a.general_run), "n_samples": a.n_samples, "pass_cfg": PASS_CFG,
              "per_stratum": table, "total": dict(tot)}
    with open(a.out, "x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
        fh.write("\n")
    hdr = ("stratum", "full", "n", "all0", "all1", "flat_p", "spread", "usable_est", "p0of8", "p8of8", "pmixed",
           "pusable_est", "score", "trunc", "err")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "---|" * len(hdr))
    for s in order + ["total"]:
        d = table.get(s) or tot
        n = d["complete"]

        def pc(x: int) -> str:
            return f"{100 * x / n:.0f}%" if n else "-"

        sm = d.get("score_mean")
        print(f"| {s} | {d['full_rows']} | {n} | {pc(d['reward_all0'])} | {pc(d['reward_all1'])} | "
              f"{pc(d['reward_flat_partial'])} | {pc(d['reward_spread'])} | {d['usable_extrapolated']} | "
              f"{pc(d['pass_0of8'])} | {pc(d['pass_8of8'])} | {pc(d['pass_mixed'])} | {d['usable_pass_extrapolated']} | "
              f"{'' if sm is None else f'{sm:.3f}'} | {d['truncated_replies']} | {d['api_errors'] + d['scorer_errors']} |")
    print(f"wrote {a.out}")


# ---------------------------------------------------------------------------------------------- smoke-report
def num(v: Any) -> Any:
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def train_steps(log: Path) -> list[dict]:
    out = []
    for line in log.read_text(errors="replace").splitlines():
        for m in DICT_RE.finditer(line):
            try:
                d = ast.literal_eval(m.group(1))
            except (ValueError, SyntaxError):
                continue
            if isinstance(d, dict) and "loss" in d:
                out.append({k: num(v) for k, v in d.items()})
    return out


def cmd_smoke_report(a: argparse.Namespace) -> None:
    sample = {r["id"]: r for r in read_jsonl(a.sample)}
    kind = {i: kind_of(r) for i, r in sample.items()}
    arms = dict(x.split("=", 1) for x in a.arm)
    report: dict = {**provenance(), "sample": str(a.sample), "arms": {}}
    step_ids: dict[str, dict[int, set]] = {}
    for name, logs in arms.items():
        logs = Path(logs)
        steps = train_steps(logs / "train.log")
        rows = []
        for f in sorted(glob.glob(str(logs / "rewards/rewards_rank*.jsonl"))):
            rows += read_jsonl(Path(f))
        groups = collections.defaultdict(list)
        for r in rows:
            groups[(r["global_step"], r["id"])].append(r)
        by_step = collections.defaultdict(list)
        for (st, _), g in groups.items():
            by_step[st].append(g)
        step_ids[name] = {st: {g[0]["id"] for g in gs} for st, gs in by_step.items()}
        per_step = []
        for i, st in enumerate(sorted(by_step)):
            gs = by_step[st]
            flat = [g for g in gs if len(g) > 1]
            rs = [r for g in gs for r in g]
            d = {"global_step": st, "prompts": len(gs), "completions": len(rs),
                 "reward_mean": statistics.fmean(r["reward"] for r in rs),
                 "share_all0": sum(all(r["reward"] == 0 for r in g) for g in flat) / max(1, len(flat)),
                 "share_all1": sum(all(r["reward"] >= 1 for r in g) for g in flat) / max(1, len(flat)),
                 "share_flat": sum(len({r["reward"] for r in g}) == 1 for g in flat) / max(1, len(flat)),
                 "mean_tokens": statistics.fmean(r["n_tokens"] for r in rs),
                 "truncated": sum(r["finish_reason"] == "length" for r in rs)}
            if i < len(steps):
                s = steps[i]
                for k in ("step_time", "loss", "grad_norm", "learning_rate", "frac_reward_zero_std",
                          "completions/mean_length", "opd_loss", "opd_beta", "entropy", "phase_time/rollout_s"):
                    if k in s:
                        d[k] = s[k]
            per_step.append(d)
        err = collections.defaultdict(lambda: [0, 0])
        rew = collections.defaultdict(list)
        for r in rows:
            k = kind.get(r["id"], "unknown")
            err[k][0] += r["scorer_error"] is not None
            err[k][1] += 1
            rew[k].append(r["reward"])
        err_samples = [r["scorer_error"] for r in rows if r["scorer_error"]][:5]
        peak: dict[str, float] = collections.defaultdict(float)
        with open(logs / "gpu_mem.csv", encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if len(row) >= 4 and row[1].strip().isdigit():
                    peak[row[1].strip()] = max(peak[row[1].strip()], float(row[3].split()[0]))
        times = [s["step_time"] for s in steps if isinstance(s.get("step_time"), float)]
        hints = []
        for f in sorted(glob.glob(str(logs / "rewards/sdpg_hints_rank*.jsonl"))):
            hints += read_jsonl(Path(f))
        report["arms"][name] = {
            "logs": str(logs), "steps_logged": len(steps), "completions": len(rows),
            "s_per_step_mean": statistics.fmean(times) if times else None,
            "s_per_step_mean_after_first": statistics.fmean(times[1:]) if len(times) > 1 else None,
            "peak_gpu_mem_mib": dict(peak), "per_step": per_step,
            "scorer_errors_by_kind": {k: {"errors": v[0], "completions": v[1]} for k, v in sorted(err.items())},
            "reward_mean_by_kind": {k: statistics.fmean(v) for k, v in sorted(rew.items())},
            "scorer_error_samples": err_samples,
            "sdpg_hints": {"rows": len(hints), "with_hint": sum(h["has_hint"] for h in hints),
                           "no_hint_by_kind": dict(collections.Counter(h["kind"] or "cybercti" for h in hints
                                                                       if not h["has_hint"])),
                           "examples": [h for h in hints if h["has_hint"]][:3]} if hints else None,
        }
        arm = report["arms"][name]
        print(f"\n== {name}: steps {len(steps)}, completions {len(rows)}, s/step mean {arm['s_per_step_mean']}, "
              f"after step 1 {arm['s_per_step_mean_after_first']}")
        print("peak MiB", dict(peak))
        print("scorer errors by kind", json.dumps(arm["scorer_errors_by_kind"]))
        print("reward mean by kind", json.dumps({k: round(v, 3) for k, v in arm["reward_mean_by_kind"].items()}))
        if hints:
            print("sdpg hints", json.dumps({k: v for k, v in arm["sdpg_hints"].items() if k != "examples"}))
            for h in arm["sdpg_hints"]["examples"]:
                print("  hint", json.dumps(h, ensure_ascii=False)[:500])
        print("| step | s/step | reward | all0 | all1 | flat | tokens | trunc | lr | opd_loss | opd_beta |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for d in per_step:
            print(f"| {d['global_step']} | {d.get('step_time', '')} | {d['reward_mean']:.3f} | {d['share_all0']:.2f} | "
                  f"{d['share_all1']:.2f} | {d['share_flat']:.2f} | {d['mean_tokens']:.0f} | {d['truncated']} | "
                  f"{d.get('learning_rate', '')} | {d.get('opd_loss', '')} | {d.get('opd_beta', '')} |")
    names = list(arms)
    if len(names) == 2:
        x, y = (step_ids[n] for n in names)
        same = {st: x.get(st) == y.get(st) for st in sorted(set(x) | set(y))}
        report["same_prompts_per_step"] = same
        print("\nsame prompt set per step:", same)
    out = Path(a.out)
    with open(out, "x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=str)
        fh.write("\n")
    print(f"wrote {out}")


def cmd_show(a: argparse.Namespace) -> None:
    """Print completions of the given tasks from one arm's completion parquets, the other arm's for the same
    prompts beside them (by prompt text), with the reward log's reasoning length."""
    import pandas as pd

    sample = {r["id"]: r for r in read_jsonl(a.sample)}
    arms = dict(x.split("=", 1) for x in a.arm)

    def load(run: str) -> pd.DataFrame:
        files = sorted(glob.glob(str(Path(run) / "completions" / "*.parquet")))
        return pd.concat([pd.read_parquet(f).assign(_file=Path(f).name) for f in files], ignore_index=True)

    dfs = {n: load(r) for n, r in arms.items()}
    first = next(iter(dfs.values()))
    print("columns:", list(first.columns))
    pcol = next(c for c in ("prompt", "prompts") if c in first.columns)
    ccol = next(c for c in ("completion", "completions") if c in first.columns)
    want = {i for i, r in sample.items() if r["task"] in a.tasks}
    key_of = {}
    for i in want:
        last_user = sample[i]["prompt"][-1]["content"]
        key_of[last_user[-200:]] = i
    shown = 0
    main_name = a.main
    df = dfs[main_name]
    for idx in reversed(range(len(df))):
        text = str(df.iloc[idx][pcol])
        rid = next((v for k, v in key_of.items() if k in text), None)
        if rid is None:
            continue
        key_of = {k: v for k, v in key_of.items() if v != rid}
        print(f"\n######## {main_name} {df.iloc[idx]['_file']} {rid} ({sample[rid]['task']})")
        gold = json.loads(sample[rid]["reward_ref"]).get("answer")
        print(f"gold: {gold}")
        extra = {c: df.iloc[idx][c] for c in df.columns if c not in (pcol, ccol, "_file")}
        print("fields:", {k: (str(v)[:80]) for k, v in extra.items()})
        comp = str(df.iloc[idx][ccol])
        print(f"--- completion ({len(comp)} chars), head:\n{comp[: a.head]}\n--- tail:\n{comp[-a.tail:]}")
        for other, odf in dfs.items():
            if other == main_name:
                continue
            m = odf[odf[pcol].astype(str).str.contains(re.escape(sample[rid]["prompt"][-1]["content"][-200:]))]
            for j in range(min(1, len(m))):
                oc = str(m.iloc[j][ccol])
                print(f"--- {other} same prompt ({len(oc)} chars), head:\n{oc[: a.head // 2]}\n--- tail:\n{oc[-a.tail:]}")
        shown += 1
        if shown >= a.n:
            break


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--items", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--rest-n", type=int, default=3000)
    s.add_argument("--floor", type=int, default=50)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_sample)
    g = sub.add_parser("general")
    g.add_argument("--rows", type=Path, required=True)
    g.add_argument("--out-dir", type=Path, required=True)
    g.add_argument("--base-url", required=True)
    g.add_argument("--model", default="ckpt")
    g.add_argument("--catalog-dir", default="$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs")
    g.add_argument("--shard", type=int, default=0)
    g.add_argument("--n-shards", type=int, default=1)
    g.add_argument("--n-samples", type=int, default=8)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--temperature", type=float, default=1.0)
    g.add_argument("--max-tokens", type=int, default=8192)
    g.add_argument("--concurrency", type=int, default=256)
    g.add_argument("--extra-body", default='{"top_k": -1, "top_p": 1.0, "min_p": 0.0}')
    g.set_defaults(func=cmd_general)
    r = sub.add_parser("report")
    r.add_argument("--items", type=Path, required=True)
    r.add_argument("--sample-dir", type=Path, required=True)
    r.add_argument("--cti-run", type=Path, required=True)
    r.add_argument("--general-run", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--n-samples", type=int, default=8)
    r.set_defaults(func=cmd_report)
    m = sub.add_parser("smoke-report")
    m.add_argument("--sample", type=Path, required=True)
    m.add_argument("--arm", action="append", required=True, help="name=<run>.joblogs")
    m.add_argument("--out", type=Path, required=True)
    m.set_defaults(func=cmd_smoke_report)
    w = sub.add_parser("show")
    w.add_argument("--sample", type=Path, required=True)
    w.add_argument("--arm", action="append", required=True, help="name=<run dir with completions/>")
    w.add_argument("--main", required=True)
    w.add_argument("--tasks", nargs="+", default=["t14", "t12"])
    w.add_argument("--n", type=int, default=5)
    w.add_argument("--head", type=int, default=2500)
    w.add_argument("--tail", type=int, default=800)
    w.set_defaults(func=cmd_show)
    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
