"""Stage 4 Task D, step 3: filter Gemma's general replies into SFT rows (CPU).

Filters, in order, with counts per task at each step:
1. finish_reason == "stop", non-empty reasoning and non-empty reply.
2. Answer check: math replies must match the reference (MATH-500 parser and comparator);
   stem replies must match when the row has a checkable reference (option letter or a
   short answer), others are kept unchecked; chat is not checked.
3. One reply per prompt (math has two samples; the lowest passing sample_idx is kept).
4. 13-gram decontamination with cybercti.data.dedup (exact, 13-gram, MinHash checks)
   against every file in data/processed/benchmarks and every CTI *_test.jsonl, on the
   prompt text. A second run checks the reply text the same way.
5. Exact-duplicate prompts (normalized prompt text, across all three sources).
Then the mix is drawn (seeded) toward the target shares, and general_sft.jsonl,
chat_read_sample.jsonl, report.md and sources_fragment.yaml are written.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from cybercti.data.dedup import run_dedup
from cybercti.schema import ChatMessage, Item, ItemMeta

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_general_common import (
    DATASETS,
    check_answer,
    git_state,
    norm_prompt,
    read_jsonl,
    script_hashes,
    write_jsonl,
)

REPO = Path(__file__).resolve().parents[1]
TASKS = ("general_math", "general_stem", "general_chat")


def pct(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    a = np.array(values)
    return {
        "n": len(values),
        "p50": int(np.percentile(a, 50)),
        "p90": int(np.percentile(a, 90)),
        "p99": int(np.percentile(a, 99)),
        "max": int(a.max()),
        "mean": int(a.mean()),
    }


def to_item(row: dict[str, Any], text_field: str) -> Item:
    """An Item for the dedup checks. ``prompt`` holds the user turns or the reply text."""
    if text_field == "prompt":
        prompt = [
            ChatMessage(role=m["role"], content=m["content"] or " ") for m in row["messages"]
        ]
    else:
        prompt = [ChatMessage(role="user", content=row["content"] or " ")]
    return Item(
        id=f"{row['id']}#{row['sample_idx']}",
        task=row["task"],
        split="train",
        prompt=prompt,
        answer=json.dumps({"answer": row.get("reference") or ""}),
        meta=ItemMeta(
            source=row["source"], source_id=row["id"], license="see sources_fragment.yaml",
            generator_version="stage4_general",
        ),
    )


def dedup_check(
    rows: list[dict[str, Any]], text_field: str, against: list[str], out_dir: Path,
    seed: int, workers: int,
) -> tuple[set[str], dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / f"general_{text_field}_items.jsonl"
    with train_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(to_item(r, text_field).to_jsonl_line() + "\n")
    report = run_dedup(
        train_patterns=[str(train_path)], against_patterns=against, out_dir=out_dir,
        workers=workers, seed=seed,
    )
    # Only matches against benchmark or test files count. Within-file duplicates
    # (train_exact) are left to the exact-duplicate step, which runs after this one.
    all_removed = read_jsonl(out_dir / "removed_ids.jsonl")
    removed = [r for r in all_removed if not r["reason"].startswith("train_")]
    by_reason = Counter(r["reason"] for r in removed)
    by_file = Counter(Path(r["matched_file"]).name for r in removed if r.get("matched_file"))
    ids = {r["id"] for r in removed}
    return ids, {
        "removed": len(removed),
        "by_reason": dict(by_reason),
        "by_matched_file": dict(by_file.most_common()),
        "totals": report["totals"],
        "examples": removed[:10],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--math-format", choices=["json", "boxed"], default="boxed")
    ap.add_argument("--target-total", type=int, default=2400)
    ap.add_argument("--share-math", type=float, default=0.45)
    ap.add_argument("--share-stem", type=float, default=0.25)
    ap.add_argument("--share-chat", type=float, default=0.30)
    ap.add_argument("--benchmarks", default="$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks/*.jsonl")
    ap.add_argument("--cti-tests", default="$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks/*_test.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=16128,
                    help="Halo max_length 16,384 minus a 256-token template margin")
    ap.add_argument("--gpu-job", default="")
    ap.add_argument("--gpu-hours", default="")
    ap.add_argument("--gpu-note", default="")
    ap.add_argument("--mix", choices=["shares", "verified_first"], default="shares",
                    help="shares: v0 target shares; verified_first: checked stem only, then all math, then chat")
    args = ap.parse_args()

    out = args.out_dir
    rng = random.Random(args.seed)
    stream = json.loads((out / "prompts" / "stream_report.json").read_text())
    # The file may still be growing (a build at a fixed time while generation runs), so a
    # truncated last line is skipped.
    gen_rows = []
    with (out / "generations" / "generations.jsonl.partial").open(encoding="utf-8") as fh:
        for line in fh:
            try:
                gen_rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    # Keep the last row per (id, sample_idx); errored rows were retried on resubmit.
    latest: dict[tuple[str, int], dict] = {}
    for r in gen_rows:
        latest[(r["id"], r["sample_idx"])] = r
    rows = sorted(latest.values(), key=lambda r: (r["task"], r["id"], r["sample_idx"]))
    prompt_counts = {
        t: sum(1 for _ in (out / "prompts" / f"prompts_{s}.jsonl").open())
        for t, s in zip(TASKS, ("math", "stem", "chat"))
    }

    steps: list[tuple[str, Counter]] = []

    def record(name: str, rs: list[dict]) -> None:
        steps.append((name, Counter(r["task"] for r in rs)))

    record("replies returned (no API error)", [r for r in rows if r["error"] is None])
    rows = [r for r in rows if r["error"] is None]
    finish = Counter((r["task"], r["finish_reason"]) for r in rows)
    rows = [r for r in rows if r["finish_reason"] == "stop"]
    record("finish_reason == stop", rows)
    rows = [r for r in rows if (r["reasoning"] or "").strip() and (r["content"] or "").strip()]
    record("non-empty reasoning and reply", rows)

    # Answer check.
    math_examples: dict[str, list] = {"accepted": [], "rejected": []}
    stem_kind = Counter()
    comma_rule: Counter = Counter()
    kept = []
    for r in rows:
        if r["task"] == "general_chat":
            kept.append(r)
            continue
        fmt = args.math_format if r["task"] == "general_math" else "boxed"
        res = check_answer(
            r["content"], r["reference"], fmt=fmt, ref_kind=r["ref_kind"], strict_commas=True
        )
        r["check"] = res
        if res.get("comma_rule"):
            comma_rule[(r["task"], "list_reference")] += 1
            if res.get("comma_rule_changed"):
                comma_rule[(r["task"], "outcome_changed")] += 1
        if r["task"] == "general_stem":
            stem_kind[(r["ref_kind"], res["correct"])] += 1
        if r["task"] == "general_math":
            bucket = "accepted" if res["correct"] else "rejected"
            math_examples[bucket].append(
                {"id": r["id"], "sample_idx": r["sample_idx"], "reference": r["reference"],
                 "reply": r["content"][:300], "pred": res.get("pred"),
                 "pred_norm": res.get("pred_norm"), "gold_norm": res.get("gold_norm"),
                 "error": res.get("error")}
            )
        if res["correct"] is not False:
            kept.append(r)
    rows = kept
    record("answer matches reference (math; stem where checkable)", rows)

    # One reply per prompt.
    by_id: dict[str, dict] = {}
    for r in rows:
        if r["id"] not in by_id or r["sample_idx"] < by_id[r["id"]]["sample_idx"]:
            by_id[r["id"]] = r
    rows = sorted(by_id.values(), key=lambda r: (r["task"], r["id"]))
    record("one reply per prompt", rows)

    # Decontamination on prompts, then on replies.
    against = []
    for flag, pattern in (("--benchmarks", args.benchmarks), ("--cti-tests", args.cti_tests)):
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"{flag} pattern matched no files: {pattern}")
        against += files
    dd_dir = out / "dedup"
    removed_p, dd_prompt = dedup_check(rows, "prompt", against, dd_dir / "prompt", args.seed, args.workers)
    dd_prompt["by_task"] = dict(Counter(r["task"] for r in rows if f"{r['id']}#{r['sample_idx']}" in removed_p))
    rows = [r for r in rows if f"{r['id']}#{r['sample_idx']}" not in removed_p]
    record("decontamination: prompt text", rows)
    removed_r, dd_reply = dedup_check(rows, "reply", against, dd_dir / "reply", args.seed, args.workers)
    dd_reply["by_task"] = dict(Counter(r["task"] for r in rows if f"{r['id']}#{r['sample_idx']}" in removed_r))
    rows = [r for r in rows if f"{r['id']}#{r['sample_idx']}" not in removed_r]
    record("decontamination: reply text", rows)

    # Exact-duplicate prompts across sources.
    seen = set()
    dedup_rows = []
    for r in rows:
        key = norm_prompt("\n".join(m["content"] for m in r["messages"] if m["role"] == "user"))
        if key in seen:
            continue
        seen.add(key)
        dedup_rows.append(r)
    rows = dedup_rows
    record("exact-duplicate prompts removed", rows)

    # Halo drops rows longer than the training max_length (16,384); drop them here so the
    # mix counts are what trains. Prompt plus completion tokens as vLLM counted them, with
    # a margin for the training template's rendering of the thought channel.
    def _total(r: dict) -> int:
        u = r.get("usage") or {}
        return (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)

    rows = [r for r in rows if _total(r) <= args.max_len]
    record(f"total tokens <= {args.max_len}", rows)

    # Mix.
    avail = {t: [r for r in rows if r["task"] == t] for t in TASKS}
    stem_unchecked_dropped = 0
    if args.mix == "verified_first":
        # v1 rule (coordinator, Dec 6): stem keeps only rows whose answer matched a
        # reference; unchecked stem rows are dropped, since about a quarter of them may be
        # wrong. Freed slots go to math first (all verified math rows), then chat.
        kept_stem = [r for r in avail["general_stem"] if (r.get("check") or {}).get("correct") is True]
        stem_unchecked_dropped = len(avail["general_stem"]) - len(kept_stem)
        avail["general_stem"] = kept_stem
        take = {"general_stem": len(kept_stem)}
        take["general_math"] = min(len(avail["general_math"]), args.target_total - take["general_stem"])
        take["general_chat"] = min(
            len(avail["general_chat"]),
            args.target_total - take["general_stem"] - take["general_math"],
        )
        want = dict(take)
    else:
        shares = {"general_math": args.share_math, "general_stem": args.share_stem,
                  "general_chat": args.share_chat}
        want = {t: round(shares[t] * args.target_total) for t in TASKS}
        take = {t: min(want[t], len(avail[t])) for t in TASKS}
        short = args.target_total - sum(take.values())
        for t in TASKS:  # fill a shortfall from tasks with spare rows, math first
            spare = len(avail[t]) - take[t]
            add = min(spare, max(short, 0))
            take[t] += add
            short -= add
    final = []
    for t in TASKS:
        pool = sorted(avail[t], key=lambda r: r["id"])
        final.extend(rng.sample(pool, take[t]))
    rng.shuffle(final)

    sft = []
    lengths: dict[str, list[int]] = defaultdict(list)
    for r in final:
        msgs = [{"role": m["role"], "content": m["content"], "reasoning": None} for m in r["messages"]]
        msgs.append({"role": "assistant", "content": r["content"].strip(),
                     "reasoning": r["reasoning"].strip()})
        sft.append({"messages": msgs, "id": r["id"], "task": r["task"], "source": r["source"],
                    "sample_idx": int(r["sample_idx"])})
        u = r.get("usage") or {}
        tot = (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)
        lengths[r["task"]].append(tot)
        lengths["all"].append(tot)
    # Every assistant turn must carry reasoning (Stage 5 renders rows without it differently).
    no_reasoning = sum(1 for s in sft if not (s["messages"][-1]["reasoning"] or "").strip())
    assert no_reasoning == 0, f"{no_reasoning} rows without reasoning"
    write_jsonl(out / "general_sft.jsonl", sft)
    # Shortfall of the generation run (a time cut): prompts with no reply at all, and
    # math prompts that got only their first sample.
    replied: dict[str, set] = defaultdict(set)
    for r in latest.values():
        if r.get("error") is None:
            replied[r["id"]].add(r["sample_idx"])
    shortfall = {}
    for t, sname in zip(TASKS, ("math", "stem", "chat")):
        ids = [p["id"] for p in read_jsonl(out / "prompts" / f"prompts_{sname}.jsonl")]
        shortfall[t] = {
            "prompts": len(ids),
            "no_reply": sum(1 for i in ids if not replied.get(i)),
            "one_sample_only": sum(1 for i in ids if replied.get(i) == {0}),
            "two_samples": sum(1 for i in ids if len(replied.get(i, ())) >= 2),
        }

    chat_rows = sorted([s for s in sft if s["task"] == "general_chat"], key=lambda s: s["id"])
    chat_sample = random.Random(args.seed + 1).sample(chat_rows, min(100, len(chat_rows)))
    write_jsonl(out / "chat_read_sample.jsonl", chat_sample)

    ex_rng = random.Random(args.seed + 2)
    math_show = {
        k: ex_rng.sample(v, min(20, len(v))) for k, v in math_examples.items()
    }
    (out / "math_check_examples.json").write_text(json.dumps(math_show, indent=1, ensure_ascii=False))

    # Generation statistics (all returned replies).
    gen_stats = defaultdict(Counter)
    for r in latest.values():
        u = r.get("usage") or {}
        gen_stats[r["task"]]["replies"] += 1
        gen_stats[r["task"]]["completion_tokens"] += u.get("completion_tokens") or 0
        gen_stats[r["task"]]["prompt_tokens"] += u.get("prompt_tokens") or 0

    summary = {
        "built_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git": git_state(REPO),
        "scripts_sha256": script_hashes(sorted(Path(__file__).parent.glob("stage4_general_*.py"))),
        "args": {k: str(v) for k, v in vars(args).items()},
        "prompts": prompt_counts,
        "steps": [(n, dict(c)) for n, c in steps],
        "finish_reason": {f"{t}:{f}": n for (t, f), n in finish.items()},
        "stem_check": {f"{k}:{c}": n for (k, c), n in stem_kind.items()},
        "comma_rule": {f"{t}:{k}": n for (t, k), n in comma_rule.items()},
        "dedup_prompt": dd_prompt,
        "dedup_reply": dd_reply,
        "mix": {t: take[t] for t in TASKS},
        "mix_target": want,
        "mix_rule": args.mix,
        "stem_unchecked_dropped_by_mix": stem_unchecked_dropped,
        "rows_without_reasoning": no_reasoning,
        "shortfall": shortfall,
        "stem_unchecked_in_mix": sum(1 for r in final if r["task"] == "general_stem" and r.get("ref_kind") == "none"),
        "stem_checked_in_mix": sum(1 for r in final if r["task"] == "general_stem" and r.get("ref_kind") != "none"),
        "available_after_filters": {t: len(avail[t]) for t in TASKS},
        "token_lengths": {k: pct(v) for k, v in lengths.items()},
        "generation_tokens": {t: dict(c) for t, c in gen_stats.items()},
        "revisions": stream["revisions"],
        "fetched_utc": stream["fetched_utc"],
    }
    (out / "build_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    write_report(out, summary, stream, math_show, args)
    write_fragment(out, summary, stream)
    print(json.dumps({k: summary[k] for k in ("steps", "mix", "token_lengths")}, indent=1))


def write_report(out: Path, s: dict, stream: dict, math_show: dict, args: argparse.Namespace) -> None:
    L = []
    L.append("# Stage 4 Task D: general SFT data (Nemotron prompts, Gemma replies)\n")
    L.append(f"Built {s['built_utc']} at commit `{s['git']['commit']}` "
             f"(uncommitted Task D files: {len(s['git']['dirty_paths'])}; their sha256 are in build_summary.json). Seed {args.seed}.\n")
    L.append("## Sources and revisions\n")
    for repo, rev in s["revisions"].items():
        L.append(f"- `{repo}` at `{rev}`, fetched {s['fetched_utc']}.")
    L.append("")
    L.append("## Mix rule\n")
    if s["mix_rule"] == "verified_first":
        L.append(
            "Rule `verified_first` (v1, set by the Stage 4 coordinator on Dec 6): stem keeps only "
            "rows whose answer matched a reference; stem rows with no checkable reference are "
            f"dropped ({s['stem_unchecked_dropped_by_mix']} rows), because on the checkable rows "
            "Gemma matched about 73% and SFT would teach the wrong answers with confident "
            "reasoning. The freed slots go to math first (every verified math row), then chat. "
            "The previous build (target shares 45/25/30, unchecked stem rows included) is kept as "
            "general_sft_v0.jsonl and report_v0.md.\n"
        )
    else:
        L.append(
            f"Rule `shares`: target shares math {args.share_math}, stem {args.share_stem}, chat "
            f"{args.share_chat} of {args.target_total}; a shortfall is filled from tasks with "
            "spare rows, math first.\n"
        )
    L.append("## Licenses\n")
    L.append(
        "- nvidia/Nemotron-Post-Training-Dataset-v1 (math, stem): CC-BY-4.0. Prompts only; the "
        "dataset's DeepSeek-R1 and Qwen3 replies are not used.\n"
        "- nvidia/Nemotron-SFT-Instruction-Following-Chat-v4 (chat): OpenMDW-1.1, with prompts "
        "derived from WildChat-1M (ODC-By-1.0) and LMArena (CC-BY-4.0). The user approved its use "
        "on Dec 5 21:00; OpenMDW-1.1 is not on the allowed list in docs/06. Prompts only.\n"
        "- Replies: Gemma 4 26B-A4B (`google/gemma-4-26B-A4B-it` at "
        "`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`), Apache-2.0 (configs/models.yaml).\n"
    )
    L.append("## Streaming (prompts/stream_report.json)\n")
    m, st, ch = stream["math"], stream["stem"], stream["chat"]
    L.append(
        f"- Math: {m['counts'].get('rows_read', 0):,} rows read from {len(m['row_groups_read'])} "
        f"shards (the first rows of one random row group each) gave {m['kept']:,} unique prompts; "
        f"skipped: {m['counts']}.\n"
        f"- Stem: {st['counts'].get('rows_read', 0):,} rows read gave {st['kept']:,} unique "
        f"prompts; the split stores one row per DeepSeek-R1 sample, so most rows repeat a prompt "
        f"(skipped: {st['counts']}). Reference kinds: {st['ref_kind']} (`none` means no "
        "expected_answer).\n"
        f"- Chat: {ch['counts'].get('rows_streamed', 0):,} rows from {ch['n_offsets']} random "
        f"{ch['chunk_bytes'] // (1 << 20)} MB byte ranges of {ch['file']} "
        f"({ch['counts'].get('bytes_read', 0) / 1e6:.0f} MB read); {ch['kept']:,} kept. Rejected: "
        f"{ch['rejected']}. The personal-data, harm and length filters ran on the whole "
        "conversation up to its last user turn, not only the first turn used as the prompt, so "
        "they were stricter than needed.\n"
    )
    L.append("## Prompt construction\n")
    L.append(
        "- Math: the dataset card template (\"Solve the following math problem. Explain your "
        "reasoning and put the final answer in \\boxed{}.\"). The last balanced `\\boxed{}` in "
        "the reply is compared with `metadata.expected_answer` by `score_math_exact` (the "
        "MATH-500 comparator: our canonical form, the MATH authors' string equivalence, or "
        "numeric equality within 1e-6). Before that comparator both sides get a typography-only cleanup: "
        "`\\( \\)`, `\\[ \\]` and `$` delimiters, a trailing period, `\\dfrac`/`\\tfrac` and LaTeX "
        "spacing commands are removed (845 of 3,113 streamed references carry `\\( \\)`). "
        "`_canonical_math` strips commas, so `12` would match `(1,2)`; in this build a "
        "reference with a comma outside braces (a list or tuple, not a thousands separator) is "
        "compared part by part in order instead. The shared scorer is unchanged. The MATH-500 "
        "benchmark prompt is not used in training.\n"
        "- Stem: the card template plus a request for a boxed final answer. A reference that is "
        "an option letter, on a prompt with lettered options, is compared by letter; other "
        "references of at most 40 characters go through the math comparator; longer ones are "
        "not checked.\n"
        "- Chat: only the first user turn of each v4 conversation (the WildChat or LMArena "
        "seed prompt). The later turns are dropped: the follow-up user turns are simulated and "
        "the earlier assistant turns were written by Kimi-K2.6, Qwen3.5 and Gemma4-E4B, and "
        "Halo's SFT default (`train_on_last_assistant_only: false`) would train on them. Every "
        "trained token in these rows is Gemma 4 26B-A4B's own.\n"
    )
    L.append("## Counts at each step\n")
    L.append("| Step | math | stem | chat | total |\n|---|---|---|---|---|")
    L.append("| prompts selected | " + " | ".join(str(s["prompts"][t]) for t in TASKS)
             + f" | {sum(s['prompts'].values())} |")
    for name, c in s["steps"]:
        L.append(f"| {name} | " + " | ".join(str(c.get(t, 0)) for t in TASKS)
                 + f" | {sum(c.values())} |")
    L.append("| final mix | " + " | ".join(str(s["mix"][t]) for t in TASKS)
             + f" | {sum(s['mix'].values())} |")
    L.append("| target | " + " | ".join(str(s["mix_target"][t]) for t in TASKS)
             + f" | {sum(s['mix_target'].values())} |")
    L.append("")
    L.append("Generation shortfall (the generation job stopped before all second math samples): "
             + "; ".join(f"{t}: {v['prompts']} prompts, {v['no_reply']} with no reply, "
                         f"{v['one_sample_only']} with one sample, {v['two_samples']} with two"
                         for t, v in s["shortfall"].items())
             + ". Prompts with no reply are absent from the data; math prompts with one sample "
             "had one chance at the answer check instead of two.\n")
    L.append(f"Assistant turns without reasoning in general_sft.jsonl: {s['rows_without_reasoning']}.\n")
    L.append("")
    L.append(f"Finish reasons: `{s['finish_reason']}`.\n")
    L.append(f"Stem answer check by reference kind (kind:correct): `{s['stem_check']}`. "
             "Rows of kind `none` have no checkable reference and are kept unchecked.\n")
    L.append(f"Stem rows in the final mix: {s['stem_checked_in_mix']} checked against a reference, "
             f"{s['stem_unchecked_in_mix']} unchecked (no expected_answer in the source row).\n")
    L.append(f"Comma rule (list or tuple references compared part by part): `{s['comma_rule']}`.\n")
    val_path = out / "prompts" / "checker_validation.json"
    if val_path.exists():
        v = json.loads(val_path.read_text())
        L.append(
            f"Checker validation on the dataset's own DeepSeek-R1 replies (math, boxed answer vs "
            f"expected_answer): {v['accepted_before']}/{v['checked']} accepted by `score_math_exact` "
            f"alone, {v['accepted_after']}/{v['checked']} after the cleanup; {v['no_boxed']} replies "
            "had no `\\boxed{}`. Examples in prompts/checker_validation.json.\n"
        )
    L.append("## Decontamination\n")
    for key, label in (("dedup_prompt", "Prompt text"), ("dedup_reply", "Reply text")):
        d = s[key]
        L.append(f"- {label}: removed {d.get('removed_against_only', d['removed'])}; "
                 f"by reason {d['by_reason']}; by matched file {d['by_matched_file']}.")
    L.append("")
    L.append("## Token lengths (prompt plus completion tokens as vLLM counted them)\n")
    L.append("| Task | n | p50 | p90 | p99 | max |\n|---|---|---|---|---|---|")
    for k, v in s["token_lengths"].items():
        if v.get("n"):
            L.append(f"| {k} | {v['n']} | {v['p50']} | {v['p90']} | {v['p99']} | {v['max']} |")
    L.append("")
    L.append("## Generation\n")
    L.append(f"GPU job {args.gpu_job or 'see generations/run_*.txt'}; GPU hours {args.gpu_hours or 'see slurm accounting'}.")
    if args.gpu_note:
        L.append(args.gpu_note)
    for t, c in s["generation_tokens"].items():
        L.append(f"- {t}: {c['replies']} replies, {c['completion_tokens']:,} completion tokens.")
    L.append("")
    L.append("## Math answer check: 20 accepted and 20 rejected\n")
    for k in ("accepted", "rejected"):
        L.append(f"### {k}\n")
        L.append("| reference | Gemma answer | error |\n|---|---|---|")
        for e in math_show[k]:
            ref = str(e["reference"]).replace("|", "\\|").replace("\n", " ")[:80]
            pred = str(e["pred"]).replace("|", "\\|").replace("\n", " ")[:80]
            L.append(f"| `{ref}` | `{pred}` | {e.get('error') or ''} |")
        L.append("")
    (out / "report.md").write_text("\n".join(L) + "\n")


def write_fragment(out: Path, s: dict, stream: dict) -> None:
    fetched = s["fetched_utc"][:10]
    v1 = DATASETS["v1"]["repo"]
    ifc = DATASETS["ifc_v4"]["repo"]
    lines = [
        "# Stage 4 Task D sources, for the coordinator to merge into data/manifests/sources.yaml.",
        "sources:",
        "- name: nvidia_nemotron_post_training_v1_math_stem",
        f"  url: https://huggingface.co/datasets/{v1}",
        "  version: v1 (splits math, stem; prompts only)",
        f"  revision: {s['revisions'][v1]}",
        f"  fetched: '{fetched}'",
        "  license: CC-BY-4.0",
        "  train_ok: true",
        f"  rows_streamed: {{math: {stream['math']['counts'].get('rows_read', 0)}, stem: {stream['stem']['counts'].get('rows_read', 0)}}}",
        f"  rows_used: {{math: {s['mix']['general_math']}, stem: {s['mix']['general_stem']}}}",
        "  note: Prompts only. Replies are Gemma 4 26B-A4B's own; the dataset's DeepSeek-R1 replies are not used.",
        "- name: nvidia_nemotron_sft_if_chat_v4_chat",
        f"  url: https://huggingface.co/datasets/{ifc}",
        "  version: v4 (split chat; prompts only)",
        f"  revision: {s['revisions'][ifc]}",
        f"  fetched: '{fetched}'",
        "  license: OpenMDW-1.1; prompts derived from WildChat-1M (ODC-By-1.0) and LMArena (CC-BY-4.0)",
        "  train_ok: true  # approved by the user on Dec 5 21:00 (OpenMDW-1.1 is not on the docs/06 allowed list)",
        f"  rows_streamed: {stream['chat']['counts'].get('rows_streamed', 0)}",
        f"  rows_used: {s['mix']['general_chat']}",
        "  note: Prompts only, after personal-data and quality filters. Replies are Gemma 4 26B-A4B's own.",
    ]
    (out / "sources_fragment.yaml").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
