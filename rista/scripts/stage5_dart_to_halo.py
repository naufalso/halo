"""Stage 5 comparison: MINERVA's DART SFT parquet to Halo SFT rows (baseline arm only).

MINERVA's data has no license and is fenced: the output stays outside git, under
$PROJECT_DIR/workspace/external/minerva_baseline/halo/, and is used only for the baseline
arm. Their text is not changed.

Row format (the Stage 4 SFT card): {"messages": [{"role", "content", "reasoning"}], "id",
"task", "source", "sample_idx"}.
  system    = system_prompt
  user      = prompt
  assistant = content response_final, reasoning response_analysis
Rows with an empty response_analysis are dropped and counted (coordinator decision, Dec 6:
train DART thinking on like ours, do not mix modes). Rows with an empty response_final, or
with a Gemma chat-template marker in any turn, are dropped and counted too.

The script also records how their own columns relate (messages against system_prompt,
prompt and response; response against analysis plus final), so the report shows the split
we train on is theirs. Runs in the main .venv (pyarrow) on a compute node.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
from pathlib import Path

import pyarrow.parquet as pq

MARKERS = ("<|channel>", "<channel|>", "<|turn>", "<turn|>", "<|think|>")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        repo = Path(__file__).resolve().parents[1]
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42, help="unused: the conversion is deterministic")
    args = ap.parse_args()

    rows = pq.read_table(args.input).to_pylist()
    c: collections.Counter = collections.Counter()
    seps: collections.Counter = collections.Counter()
    dropped: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    kept_task: collections.Counter = collections.Counter()
    kept_trace: collections.Counter = collections.Counter()
    uids = collections.Counter(r["uid"] for r in rows)
    examples: dict[str, str] = {}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as out:
        for i, r in enumerate(rows):
            c["rows_in"] += 1
            system, prompt = r["system_prompt"], r["prompt"]
            analysis, final, response = r["response_analysis"] or "", r["response_final"] or "", r["response"] or ""
            msgs = r.get("messages") or []
            roles = tuple(m["role"] for m in msgs)
            c[f"messages_roles={'/'.join(roles)}"] += 1
            if len(msgs) == 3:
                c["messages_system_eq_system_prompt"] += msgs[0]["content"] == system
                c["messages_user_eq_prompt"] += msgs[1]["content"] == prompt
                c["messages_assistant_eq_response"] += msgs[2]["content"] == response
            c["response_eq_response_raw"] += response == (r["response_raw"] or "")
            if analysis and response.startswith(analysis) and response.endswith(final) and \
                    len(analysis) + len(final) <= len(response):
                c["response_eq_analysis_sep_final"] += 1
                seps[response[len(analysis):len(response) - len(final)]] += 1
            c[f"final_reward={r['final_reward']}"] += 1

            reason = None
            if not analysis.strip():
                reason = "empty_analysis"
            elif not final.strip():
                reason = "empty_final"
            elif any(m in t for t in (system, prompt, analysis, final) for m in MARKERS):
                reason = "template_marker"
            if reason:
                dropped[reason][f"trace_source={r['trace_source']}"] += 1
                dropped[reason][f"task={r['task']}"] += 1
                c[f"dropped_{reason}"] += 1
                examples.setdefault(reason, f"uid {r['uid']} final {final[:120]!r}")
                continue

            rid = r["uid"] if uids[r["uid"]] == 1 else f"{r['uid']}#{r['accepted_rank']}"
            row = {
                "messages": [
                    {"role": "system", "content": system, "reasoning": None},
                    {"role": "user", "content": prompt, "reasoning": None},
                    {"role": "assistant", "content": final, "reasoning": analysis},
                ],
                "id": rid,
                "task": r["task"],
                "source": f"minerva_dart:{r['trace_source']}",
                "sample_idx": int(r["accepted_rank"]),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            c["rows_out"] += 1
            kept_task[r["task"]] += 1
            kept_trace[r["trace_source"]] += 1
    tmp.replace(args.output)

    ids_out = c["rows_out"]
    report = {
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "output": str(args.output),
        "output_sha256": sha256_file(args.output),
        "git_commit": git_commit(),
        "seed": args.seed,
        "uid_unique": sum(1 for v in uids.values() if v == 1),
        "uid_repeated": sum(1 for v in uids.values() if v > 1),
        "counts": dict(sorted(c.items())),
        "response_separator_top": [[repr(k), v] for k, v in seps.most_common(5)],
        "dropped": {k: dict(sorted(v.items())) for k, v in dropped.items()},
        "dropped_example": examples,
        "kept_by_task": dict(kept_task.most_common()),
        "kept_by_trace_source": dict(kept_trace.most_common()),
        "rows_out": ids_out,
    }
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("rows_out", "counts", "dropped", "response_separator_top")}, indent=1))


if __name__ == "__main__":
    main()
