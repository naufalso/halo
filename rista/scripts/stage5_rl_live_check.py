"""Live stop-rule and health checker for Stage 5 online GRPO runs (CPU only).

Reads `<run>.joblogs/rewards/rewards_rank*.jsonl`, `<run>.joblogs/train.log`, and the start checkpoint's
hardness-gate report (`items_<name>.report.json`), then checks the section 4 stop rules in `outputs/stage5/rl/plan.md`:
  - Format (10-step window, per task): parse_fail_rate, truncated_rate, empty_answer_rate > 2x gate rate AND > 1%
  - t14 IDs (10-step window and overall): ids_per_reply and wrong_ids_per_reply <= 1.25x gate baseline
  - Answer collapse (10-step window, per task): max single answer share <= 25% (reports top_count/total)
  - Scorer errors == 0
Also prints per-step reward, entropy, IS logp diff, and wall-time metrics from train.log.
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import re
import statistics
from pathlib import Path

DICT_RE = re.compile(r"(\{'[^{}]*(?:\{[^{}]*\}[^{}]*)*\})")


def parse_train_log(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    out = []
    for line in log_path.read_text(errors="replace").splitlines():
        for m in DICT_RE.finditer(line):
            try:
                d = ast.literal_eval(m.group(1))
            except (ValueError, SyntaxError):
                continue
            if isinstance(d, dict) and ("loss" in d or any(str(k).startswith("rewards/") for k in d)):
                out.append(d)
    return out


def load_reward_rows(logs_dir: Path) -> list[dict]:
    rows = []
    for path in sorted(glob.glob(str(logs_dir / "rewards/rewards_rank*.jsonl"))):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def check_format(window_rows: list[dict], gate_tasks: dict[str, dict]) -> list[dict]:
    by_task = collections.defaultdict(list)
    for r in window_rows:
        by_task[r["task"]].append(r)
    alerts = []
    for t in sorted(by_task):
        rs = by_task[t]
        n = len(rs)
        base = gate_tasks.get(t, {})
        rates = {
            "parse_fail_rate": sum(bool(r["parse_failed"]) for r in rs) / n,
            "truncated_rate": sum(r["finish_reason"] == "length" for r in rs) / n,
            "empty_answer_rate": sum(r["answer_chars"] == 0 for r in rs) / n,
        }
        for key, val in rates.items():
            bval = float(base.get(key) or 0.0)
            if val > 0.01 and val > 2.0 * bval:
                alerts.append({
                    "rule": "format",
                    "task": t,
                    "metric": key,
                    "n": n,
                    "value": round(val, 4),
                    "baseline": round(bval, 4),
                    "limit": round(max(0.01, 2.0 * bval), 4),
                })
    return alerts


def t14_stats(rows: list[dict]) -> dict | None:
    sets = [r for r in rows if r["task"] == "t14" and r.get("n_pred") is not None]
    if not sets:
        return None
    n_pred = [float(r["n_pred"]) for r in sets]
    wrong = [float(r["n_pred"]) * (1.0 - float(r["precision"])) for r in sets if r.get("precision") is not None]
    return {
        "n": len(sets),
        "ids_per_reply": statistics.fmean(n_pred),
        "wrong_ids_per_reply": statistics.fmean(wrong) if wrong else None,
    }


def check_collapse(window_rows: list[dict]) -> list[dict]:
    by_task = collections.defaultdict(list)
    for r in window_rows:
        ans = (r.get("answer_head") or "").strip()
        by_task[r["task"]].append(ans)
    findings = []
    for t in sorted(by_task):
        answers = by_task[t]
        counts = collections.Counter(answers)
        top_ans, top_n = counts.most_common(1)[0]
        share = top_n / len(answers)
        if share > 0.25:
            findings.append({
                "task": t,
                "top_count": top_n,
                "total": len(answers),
                "share": round(share, 4),
                "top_head": top_ans[:120],
            })
    return findings


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path, required=True, help="Path to <run>.joblogs")
    ap.add_argument("--gate-report", type=Path, required=True, help="Path to items_<name>.report.json")
    ap.add_argument("--window", type=int, default=10, help="Trailing global_step window size")
    ap.add_argument("--max-step", type=int, default=None, help="Optional filter: global_step < max_step")
    args = ap.parse_args()

    gate = json.loads(args.gate_report.read_text(encoding="utf-8"))
    gate_tasks = gate.get("per_task", {})
    train_steps = parse_train_log(args.logs / "train.log")
    rows = load_reward_rows(args.logs)
    if args.max_step is not None:
        rows = [r for r in rows if r.get("global_step") is not None and int(r["global_step"]) < args.max_step]

    print(f"train.log steps: {len(train_steps)} | reward rows: {len(rows)}")
    if train_steps:
        print("recent train.log steps (up to last 5):")
        for idx, d in enumerate(train_steps[-5:], start=max(1, len(train_steps) - 4)):
            keys = ("loss", "reward", "reward_std", "frac_reward_zero_std", "entropy",
                    "sampling/sampling_logp_difference/mean", "completions/clipped_ratio",
                    "cybercti/pass_rate", "cybercti/parse_fail_rate", "cybercti/truncated_rate",
                    "phase_time/rollout_s", "step_time")
            summary = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k in keys}
            print(f"  log#{idx}: {json.dumps(summary)}")

    if not rows:
        print("no reward rows yet")
        return

    steps_present = sorted({int(r["global_step"]) for r in rows if r.get("global_step") is not None})
    win_steps = set(steps_present[-args.window :])
    win_rows = [r for r in rows if r.get("global_step") is not None and int(r["global_step"]) in win_steps]
    scorer_errs = sum(r.get("scorer_error") is not None for r in rows)
    print(f"logged global_steps: {steps_present[0]}..{steps_present[-1]} ({len(steps_present)} steps); "
          f"window={sorted(win_steps)[0]}..{sorted(win_steps)[-1]} ({len(win_rows)} rows); scorer_errors={scorer_errs}")

    # Overall and window summary
    for label, sub in (("overall", rows), (f"last_{len(win_steps)}_steps", win_rows)):
        n = len(sub)
        print(
            f"  [{label}] n={n} reward={statistics.fmean(r['reward'] for r in sub):.4f} "
            f"pass={statistics.fmean(r['passed'] for r in sub):.4f} "
            f"parse_f={statistics.fmean(bool(r['parse_failed']) for r in sub):.4f} "
            f"trunc={statistics.fmean(r['finish_reason'] == 'length' for r in sub):.4f} "
            f"empty={statistics.fmean(r['answer_chars'] == 0 for r in sub):.4f}"
        )

    fmt_alerts = check_format(win_rows, gate_tasks)
    print(f"format alerts (>2x gate & >1% in window): {len(fmt_alerts)}")
    for a in fmt_alerts:
        print("  ALERT format:", json.dumps(a))

    base_t14 = gate_tasks.get("t14", {})
    base_ids = base_t14.get("ids_per_reply")
    base_wrong = base_t14.get("wrong_ids_per_reply")
    for label, sub in (("overall", rows), (f"last_{len(win_steps)}_steps", win_rows)):
        st = t14_stats(sub)
        if st:
            id_ratio = (st["ids_per_reply"] / base_ids) if base_ids else None
            w_ratio = (st["wrong_ids_per_reply"] / base_wrong) if (base_wrong and st["wrong_ids_per_reply"] is not None) else None
            flag = ((id_ratio is not None and id_ratio > 1.25) or (w_ratio is not None and w_ratio > 1.25))
            print(
                f"  t14 [{label}] n={st['n']} ids/rep={st['ids_per_reply']:.3f} (base={base_ids:.3f}, ratio={id_ratio:.3f}) "
                f"wrong/rep={st['wrong_ids_per_reply']:.3f} (base={base_wrong:.3f}, ratio={w_ratio:.3f}) "
                f"STOP={flag}"
            )

    collapse = check_collapse(win_rows)
    print(f"answer collapse >25% in window: {len(collapse)} task(s)")
    for c in collapse:
        print("  COLLAPSE:", json.dumps(c, ensure_ascii=False))


if __name__ == "__main__":
    main()
