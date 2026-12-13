"""How many hinted rows survive each filter of an SFT build, and the hinted share per task and
overall (coordinator, Dec 6: v2.2h = v2.2 plus worker W's teacher_hint1 rows, all v2.2 rules, no
hint cap; report the hinted share). Measurement only: reads the build and assembly outputs.

Steps per task, for the hinted run:
  exported       replies in the run snapshot (W's own filters already applied)
  passing        replies that pass the builder's pass rule (SFT-pool items)
  excluded       passing replies the builder never chooses, by reason (catalog name judged against
                 20.1 and 17.1, post-cutoff list, post-cutoff content, block references, ...)
  chosen         traces before the caps (an item gets a hinted trace only when no unhinted
                 reply of a higher-priority run is clean)
  after caps     traces after the gold-answer and task caps
  assembled      rows left after the 13-gram decontamination and the test-CVE (record ID) check
  tok25          rows in the token-capped file (the token cap keeps every CTI row)

Usage: python scripts/stage4_hinted_survival.py --run teacher_hint1 --run-dir <snapshot> \
    --sft-dir outputs/stage4/v2/sft/v2.2h --final-dir outputs/stage4/v2/sft_final/v2.2h \
    --tok-dir outputs/stage4/v2/sft_final/v2.2h-tok25 --out <report.json> [--md <report.md>]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--sft-dir", type=Path, required=True)
    ap.add_argument("--final-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--md", type=Path, default=None)
    args = ap.parse_args(argv)
    _, replies, _ = s4.load_run(args.run_dir)
    exported = collections.Counter(r["task"] for v in replies.values() for r in v.values())
    build = json.loads((args.sft_dir / "build_report.json").read_text(encoding="utf-8"))
    hits = {(h["id"], h["sample_idx"]) for h in read(args.final_dir / "decontam_hits.jsonl") if h.get("part") == "cti"}
    cti = [r for r in read(args.sft_dir / "cti_traces.jsonl") if r["source"] == args.run]
    final = {(r["id"], r["sample_idx"]) for r in read(args.final_dir / "sft_train.jsonl") if r["source"] == args.run}
    tok = json.loads((args.tok_dir / "token_cap_report.json").read_text(encoding="utf-8"))
    tok_rows = [r for r in read(args.tok_dir / "sft_train.jsonl") if r["source"] == args.run]
    if any(r.get("hinted") is not True for r in cti + tok_rows):
        raise SystemExit(f"a {args.run} row lacks hinted: true")
    per_task = {}
    for t in sorted(set(exported) | {r["task"] for r in cti}, key=lambda t: int(t[1:])):
        st = build["tasks"].get(t, {})
        pr = st.get("per_run", {}).get(args.run, {})
        lost = [r for r in cti if r["task"] == t and (r["id"], r["sample_idx"]) not in final]
        n13 = sum(1 for r in lost if (r["id"], r["sample_idx"]) in hits)
        rows_t = tok["rows_by_task_source"].get(t, {})
        tok_t = tok["trained_tokens_by_task_source"].get(t, {})
        per_task[t] = {
            "exported": exported[t],
            "passing": pr.get("passing", 0),
            "excluded": pr.get("excluded", {}),
            "passing_not_excluded": pr.get("passing_not_excluded", 0),
            "chosen_before_caps": st.get("traces_before_caps_by_run", {}).get(args.run, 0),
            "after_caps": st.get("traces_final_by_run", {}).get(args.run, 0),
            "removed_13gram": n13,
            "removed_test_cve_or_other": len(lost) - n13,
            "tok25_rows": rows_t.get(args.run, 0),
            "tok25_task_rows": sum(rows_t.values()),
            "hinted_share_rows": round(rows_t.get(args.run, 0) / max(1, sum(rows_t.values())), 4),
            "hinted_share_tokens": round(tok_t.get(args.run, 0) / max(1, sum(tok_t.values())), 4),
        }
    cti_tasks = [t for t in tok["rows_by_task_source"] if not t.startswith("general")]
    n_cti = sum(sum(tok["rows_by_task_source"][t].values()) for t in cti_tasks)
    k_cti = sum(sum(tok["trained_tokens_by_task_source"][t].values()) for t in cti_tasks)
    n_h = sum(tok["rows_by_task_source"][t].get(args.run, 0) for t in cti_tasks)
    k_h = sum(tok["trained_tokens_by_task_source"][t].get(args.run, 0) for t in cti_tasks)
    overall = {"hinted_rows": n_h, "cti_rows": n_cti, "all_rows": len(read(args.tok_dir / "sft_train.jsonl")),
               "hinted_share_of_cti_rows": round(n_h / max(1, n_cti), 4),
               "hinted_trained_tokens": k_h, "cti_trained_tokens": k_cti,
               "hinted_share_of_cti_tokens": round(k_h / max(1, k_cti), 4),
               "hinted_share_of_all_tokens": round(k_h / max(1, tok["trained_tokens"]["total"]), 4)}
    rep = {"run": args.run, "run_dir": str(args.run_dir), "per_task": per_task, "overall": overall}
    args.out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    if args.md:
        lines = [("| task | exported | passing | excluded (reason) | not excluded | chosen | after caps | "
                  "13-gram | test CVE | tok25 rows | share of task rows | share of task tokens |"),
                 "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t, x in per_task.items():
            ex = ", ".join(f"{k} {v}" for k, v in x["excluded"].items()) or "0"
            lines.append(f"| {t} | {x['exported']} | {x['passing']} | {ex} | {x['passing_not_excluded']} | "
                         f"{x['chosen_before_caps']} | {x['after_caps']} | {x['removed_13gram']} | "
                         f"{x['removed_test_cve_or_other']} | {x['tok25_rows']} | {x['hinted_share_rows']:.1%} | "
                         f"{x['hinted_share_tokens']:.1%} |")
        o = overall
        lines += ["", (f"Overall: {o['hinted_rows']:,} hinted rows of {o['cti_rows']:,} CTI rows "
                       f"({o['hinted_share_of_cti_rows']:.1%}); {o['hinted_trained_tokens']:,} of "
                       f"{o['cti_trained_tokens']:,} CTI trained tokens ({o['hinted_share_of_cti_tokens']:.1%}), "
                       f"{o['hinted_share_of_all_tokens']:.1%} of all trained tokens.")]
        args.md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
