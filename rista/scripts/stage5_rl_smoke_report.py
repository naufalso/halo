"""Stage 5 RL smoke report (worker L, step 5): numbers from one smoke run's logs. Run in the Halo image (transformers).

Reads <run>.joblogs/: train.log (TRL step metrics and Halo phase times), rewards/rewards_rank*.jsonl (one line per
completion from the reward adapter), gpu_mem.csv (nvidia-smi every 5 s), rewards/processed_prompts.jsonl (the trainer's
rendered prompts). Prints and writes <run>.joblogs/smoke_report.json:
  - per step: wall time from the log, phase times, reward mean and std, TRL's zero-std group share, clipped ratio,
    entropy, importance-sampling ratio, loss, grad norm, cybercti/* rates;
  - per task: completions, reward mean, within-group std, groups with all-equal reward, pass rate, parse failures,
    truncation, empty answers, completion tokens p50/p90/max;
  - peak GPU memory per GPU;
  - the trainer's rendered prompts against the base template with enable_thinking=True (token ids).
Usage: python scripts/stage5_rl_smoke_report.py <run>.joblogs [--train-gpus 0,1,2,3]
"""

from __future__ import annotations

import ast
import collections
import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

BASE = "$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DICT_RE = re.compile(r"(\{'[^{}]*(?:\{[^{}]*\}[^{}]*)*\})")


def q(v: list[float], p: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


def step_metrics(log: Path) -> list[dict]:
    out = []
    for line in log.read_text(errors="replace").splitlines():
        for m in DICT_RE.finditer(line):
            try:
                d = ast.literal_eval(m.group(1))
            except (ValueError, SyntaxError):
                continue
            if isinstance(d, dict) and ("loss" in d or any(str(k).startswith("rewards/") for k in d)):
                out.append(d)
    return out


def main() -> None:
    logs = Path(sys.argv[1])
    report: dict = {"run": str(logs)}
    steps = step_metrics(logs / "train.log")
    keep = ("loss", "grad_norm", "learning_rate", "reward", "reward_std", "frac_reward_zero_std",
            "completions/mean_length", "completions/max_length", "completions/clipped_ratio", "entropy",
            "sampling/importance_sampling_ratio/mean", "sampling/sampling_logp_difference/mean", "num_tokens",
            "step_time", "epoch")
    report["steps"] = [{k: v for k, v in d.items() if k in keep or k.startswith(("phase_time/", "cybercti/",
                                                                                   "rewards/"))} for d in steps]
    print(f"steps logged: {len(steps)}")
    for i, d in enumerate(report["steps"]):
        print(i + 1, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}))

    rows = []
    for f in sorted(glob.glob(str(logs / "rewards/rewards_rank*.jsonl"))):
        rows += [json.loads(line) for line in open(f, encoding="utf-8")]
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)
    groups = collections.defaultdict(list)
    group_task = {}
    for r in rows:
        groups[(r["global_step"], r["id"])].append(r["reward"])
        group_task[(r["global_step"], r["id"])] = r["task"]
    task_tab = {}
    print(f"\ncompletions scored: {len(rows)}")
    print(f"{'task':5s} {'n':>4s} {'reward':>7s} {'grp_std':>7s} {'flat_grp':>8s} {'pass':>5s} {'parse_f':>7s} "
          f"{'trunc':>5s} {'empty':>5s} {'tok_p50':>7s} {'tok_p90':>7s} {'tok_max':>7s}")
    for t in sorted(by_task):
        rs = by_task[t]
        gstd = [statistics.pstdev(v) for k, v in groups.items() if group_task[k] == t and len(v) > 1]
        toks = [x["n_tokens"] for x in rs]
        task_tab[t] = {
            "n": len(rs), "reward_mean": statistics.fmean(x["reward"] for x in rs),
            "group_std_mean": statistics.fmean(gstd) if gstd else None,
            "flat_groups": sum(1 for s in gstd if s == 0), "groups": len(gstd),
            "pass_rate": statistics.fmean(x["passed"] for x in rs),
            "parse_fail_rate": statistics.fmean(bool(x["parse_failed"]) for x in rs),
            "truncated_rate": statistics.fmean(x["finish_reason"] == "length" for x in rs),
            "empty_answer_rate": statistics.fmean(x["answer_chars"] == 0 for x in rs),
            "tokens_p50": q(toks, 0.5), "tokens_p90": q(toks, 0.9), "tokens_max": max(toks),
            "scorer_errors": sum(x["scorer_error"] is not None for x in rs),
        }
        sets = [x for x in rs if x.get("n_pred") is not None]
        if sets:
            task_tab[t]["ids_per_reply"] = statistics.fmean(x["n_pred"] for x in sets)
            wrong = [x["n_pred"] * (1 - x["precision"]) for x in sets if x.get("precision") is not None]
            task_tab[t]["wrong_ids_per_reply"] = statistics.fmean(wrong) if wrong else None
        d = task_tab[t]
        print(f"{t:5s} {d['n']:4d} {d['reward_mean']:7.3f} {d['group_std_mean'] or 0:7.3f} "
              f"{d['flat_groups']:4d}/{d['groups']:<3d} {d['pass_rate']:5.2f} {d['parse_fail_rate']:7.3f} "
              f"{d['truncated_rate']:5.2f} {d['empty_answer_rate']:5.2f} {d['tokens_p50']:7d} {d['tokens_p90']:7d} "
              f"{d['tokens_max']:7d}")
    report["per_task"] = task_tab
    if rows:
        allstd = [statistics.pstdev(v) for v in groups.values() if len(v) > 1]
        report["overall"] = {
            "completions": len(rows), "reward_mean": statistics.fmean(r["reward"] for r in rows),
            "pass_rate": statistics.fmean(r["passed"] for r in rows),
            "parse_fail_rate": statistics.fmean(bool(r["parse_failed"]) for r in rows),
            "truncated_rate": statistics.fmean(r["finish_reason"] == "length" for r in rows),
            "channel_counts": dict(collections.Counter(r["channel"] for r in rows)),
            "groups": len(allstd), "flat_groups": sum(1 for s in allstd if s == 0),
            "tokens_p50": q([r["n_tokens"] for r in rows], 0.5),
            "tokens_p90": q([r["n_tokens"] for r in rows], 0.9),
            "tokens_max": max(r["n_tokens"] for r in rows),
        }
        print("overall", json.dumps(report["overall"]))

    peak = collections.defaultdict(float)
    with open(logs / "gpu_mem.csv", encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if len(row) < 4 or not row[1].strip().isdigit():
                continue
            peak[row[1].strip()] = max(peak[row[1].strip()], float(row[3].split()[0]))
    report["peak_gpu_mem_mib"] = dict(peak)
    print("peak GPU memory (MiB, nvidia-smi 5 s samples):", dict(peak))

    pp = logs / "rewards" / "processed_prompts.jsonl"
    if not pp.exists():
        pp = logs / "processed_prompts.jsonl"
    if pp.exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(BASE)
        items = {}
        for f in sorted(glob.glob("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/rl/smoke/*.jsonl")):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                items[r["id"]] = r["prompt"]
        ok = bad = 0
        for line in open(pp, encoding="utf-8"):
            r = json.loads(line)
            text = tok.apply_chat_template(items[r["id"]], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=True)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            if ids == r["input_ids"] and text == r["prompt"]:
                ok += 1
            else:
                bad += 1
        report["trainer_prompt_check"] = {"match": ok, "mismatch": bad}
        print(f"trainer-path prompts equal to the eval render: {ok} match, {bad} mismatch")
    (logs / "smoke_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
