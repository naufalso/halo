"""Build the Stage 4 CTI SFT traces from one or more sampling runs (work item A; SFT v2).

Applies decisions 1 and 2 (docs/stages/04_data_augmentation.md) with the settings in the config
(configs/stage4_sft.yaml for v1, configs/stage4_sft_v2.yaml for several runs). Replies of all
runs are merged per item; each reply keeps its run name (the row's "source"). Rules, in order:
  - pass rule (decision 1) per reply (t21 multiple choice: the correct letter; t20 NER: ner_f1
    at or above t20_min_f1); only items complete in their run (all n_samples replies)
    count, except in runs with require_complete false (teacher runs)
  - SFT pool: split tasks halve the items of the split-pool runs (r1) by hash, other tasks use
    every sampled item; no item of the RL holdout lists gets a row (dropped and asserted;
    rl_holdout is one file or a list of paths and globs, each of which must match a file)
  - never chosen: replies whose reasoning or reply misnames a catalog entry (per-run
    catalog_flags; and, with flags made by --post-cutoff-content, replies stating post-cutoff
    ATT&CK content that their prompt does not state), replies of a prompt-variant run that refer
    to the added block, replies that carry a chat-template marker, and (switch
    post_cutoff_exclusions) replies whose item gold
    uses ATT&CK facts from after the cutoff (scripts/stage4_postcutoff_labels.py: rule a drops
    the item, rule b drops t14 replies naming a mitigation outside the pre-cutoff list)
  - per item: up to traces_many distinct replies when at least many_pass_rate of the item's
    replies in counts_for_rate runs pass (and are not excluded), else up to traces_few;
    lower run priority first, then hash order
  - answer caps (and the t06 assigner cap) at each task's final size, then the task cap; the
    answer cap counts answer_cap_key[task] of meta.extra in place of the answer where set (t21:
    answer_id), with answer_share_by_task overriding the share per task
SFT rows of a prompt-variant run get the original prompt (from an original-prompt run).

Writes, under --out:
  cti_traces.jsonl       SFT rows (messages with reasoning on the assistant turn), source = run
  item_stats.jsonl       per item: pool, replies, passes and kept replies per run
  item_ids.jsonl         one line {"id", "task"} per item with a row (sorted by id)
  never_solved_all.jsonl SFT-pool items with no passing reply in any run (Stage 3 item format)
  no_clean_trace.jsonl   SFT-pool items that pass but whose passing replies are all excluded
  never_solved.jsonl, hint_quotas.json   the v1 hint lists (quota-limited), kept for v1 configs
  r1_item_stats.jsonl    v1 configs only: the v1 per-item file read by stage4_rl_prompts.py
  build_report.json      counts per task and run at each step, lengths, hashes, git commit, config

--dump-passing writes passing_<run>.jsonl instead: every passing reply of SFT-pool items as an
SFT row, without caps or exclusions (input to scripts/stage4_catalog_check.py).

Usage: python scripts/stage4_build_sft.py --out <dir> [--config configs/stage4_sft_v2.yaml]
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4
from cybercti.provenance import code_fingerprint, git_info, sha256_file

# APIs a teacher reply may come from (row field source_api; the reply's provider).
TEACHER_APIS = ("mistral", "nebius")


def quantiles(vals: list[int]) -> dict:
    if not vals:
        return {}
    v = sorted(vals)
    q = lambda p: v[min(len(v) - 1, int(p * len(v)))]
    return {
        "n": len(v),
        "sum": sum(v),
        "p50": q(0.5),
        "p90": q(0.9),
        "p99": q(0.99),
        "max": v[-1],
    }


def load_runs(specs: list[dict]) -> tuple[dict, dict, dict, dict]:
    """Original-prompt items, replies by item and (run, sample_idx), per-run report, variant items."""
    items: dict[str, dict] = {}
    variant_items: dict[str, dict[str, dict]] = {}
    replies: dict[str, dict[tuple[str, int], dict]] = collections.defaultdict(dict)
    report: dict[str, dict] = {}
    for spec in specs:
        run_dir = Path(spec["dir"])
        it_r, rows_r, files = s4.load_run(run_dir)
        n = spec.get("n_samples")
        used = incomplete = no_item = 0
        for i, v in rows_r.items():
            if i not in it_r:
                no_item += 1
                continue
            if spec["require_complete"] and len(v) != int(n):
                incomplete += 1
                continue
            for s, r in v.items():
                if bool(r.get("hinted")) != spec["hinted"]:
                    # A hinted reply saw a suggested answer: it must never enter as an unhinted one.
                    raise SystemExit(f"{spec['name']} {i} {s}: reply hinted={r.get('hinted')!r} but the run says hinted={spec['hinted']}")
                replies[i][(spec["name"], s)] = r
            used += 1
        if spec["prompt_variant"]:
            variant_items[spec["name"]] = it_r
        else:
            for i, it in it_r.items():
                if i in items and items[i]["prompt"] != it["prompt"]:
                    raise SystemExit(f"{spec['name']}: item {i} has another prompt than in an earlier run")
                items.setdefault(i, it)
        sel = run_dir / "selection.json"
        report[spec["name"]] = {
            "dir": str(run_dir),
            "spec": spec,
            "prediction_files": {str(p): sha256_file(p) for p in files},
            "selection_json_sha256": sha256_file(sel) if sel.exists() else None,
            "items_selected": len(it_r),
            "items_used": used,
            "items_incomplete": incomplete,
            "replies_without_item": no_item,
            "replies_used": sum(len(v) for i, v in rows_r.items() if i in it_r)
            if not spec["require_complete"]
            else used * int(n),
        }
    return items, dict(replies), report, variant_items


def check_variants(items: dict, variant_items: dict, report: dict) -> None:
    """Each prompt-variant item has an original-prompt record, and its prompt is that prompt with
    text added to the end of the system turn only."""
    for run, its in variant_items.items():
        bad, missing = 0, 0
        for i, it in its.items():
            orig = items.get(i)
            if orig is None:
                missing += 1
                continue
            a, b = orig["prompt"], it["prompt"]
            ok = len(a) == len(b) and all(
                x["role"] == y["role"]
                and (
                    x["content"] == y["content"]
                    or (x["role"] == "system" and y["content"].startswith(x["content"] + "\n\n"))
                )
                for x, y in zip(a, b, strict=True)
            )
            bad += not ok
        report[run]["variant_items_without_original"] = missing
        report[run]["variant_prompt_mismatch"] = bad
        if missing or bad:
            raise SystemExit(
                f"{run}: {missing} items have no original-prompt record, {bad} prompts differ from "
                "the original by more than the system block"
            )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/stage4_sft.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    ap.add_argument("--dump-passing", nargs="+", default=None, metavar="RUN",
                    help="write every passing SFT-pool reply of these runs (catalog-check input) and stop")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="use only these runs of the config (e.g. r1 to check against v1)")
    args = ap.parse_args(argv)

    cfg, base_cfg = s4.load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    legacy = "runs" not in cfg
    specs = s4.run_specs(cfg)
    if args.runs:
        unknown = set(args.runs) - {r["name"] for r in specs}
        if unknown:
            raise SystemExit(f"--runs names runs not in the config: {sorted(unknown)}")
        specs = [r for r in specs if r["name"] in args.runs]
        cfg["runs_used"] = list(args.runs)
    runs = {r["name"]: r for r in specs}
    order = {r["name"]: k for k, r in enumerate(specs)}
    many_rate = s4.many_pass_rate(cfg, specs)
    patterns = list(cfg.get("block_reference_patterns") or [])
    if any(r["prompt_variant"] for r in specs) and not patterns:
        raise SystemExit("a prompt-variant run needs block_reference_patterns")
    commit, dirty = git_info()

    items, replies, run_report, variant_items = load_runs(specs)
    check_variants(items, variant_items, run_report)

    # SFT pool per task.
    # rl_holdout: one file, or a list of paths or globs (scale-up: every RL list and the RLVR v2
    # reserve); each pattern must match a file.
    rl_ids: set[str] = set()
    rl_files: dict[str, int] = {}
    if cfg.get("rl_holdout"):
        rl_ids, rl_files = s4.load_id_lists(cfg["rl_holdout"])
    split_runs = set(s4.split_pool_runs(cfg, specs))
    by_task: dict[str, list[str]] = collections.defaultdict(list)
    for i in sorted(replies):
        by_task[items[i]["task"]].append(i)
    # Full-coverage variant (flagged): every sampled item, the Stage 5 RL candidates included, may
    # get rows. The RL list itself does not change; the report counts the RL items with rows.
    uses_rl = bool(cfg.get("sft_uses_rl_items"))
    pools: dict[str, set[str]] = {}
    pool_notes: dict[str, dict] = {}
    for t, ids in by_task.items():
        if t in cfg["split_tasks"] and not uses_rl:
            base = [i for i in ids if any(k[0] in split_runs for k in replies[i])]
            pool = s4.sft_pool(t, base, cfg)
        else:
            base = ids
            pool = set(ids) if uses_rl else s4.sft_pool(t, ids, cfg)
        rl_hit = pool & rl_ids
        pools[t] = pool if uses_rl else pool - rl_ids
        pool_notes[t] = {
            "split_base_items": len(base),
            "outside_split_base": len(ids) - len(base),
            "rl_holdout_removed": 0 if uses_rl else len(rl_hit),
            "rl_items_in_pool": len(rl_hit) if uses_rl else 0,
        }

    if args.dump_passing:
        args.out.mkdir(parents=True, exist_ok=True)
        fos = {r: open(args.out / f"passing_{r}.jsonl", "w", encoding="utf-8") for r in args.dump_passing}  # noqa: SIM115
        counts = collections.Counter()
        for t in sorted(by_task):
            for i in by_task[t]:
                if i not in pools[t]:
                    continue
                for (run, s) in sorted(replies[i], key=lambda k: (order[k[0]], k[1])):
                    r = replies[i][(run, s)]
                    if run in fos and s4.passes(r, cfg):
                        fos[run].write(json.dumps(s4.sft_row(items[i], r, run), ensure_ascii=False) + "\n")
                        counts[run] += 1
        for fo in fos.values():
            fo.close()
        print(json.dumps({"passing_rows": counts}, indent=1))
        return

    # Replies never chosen: catalog misnaming (per run), block references, template markers.
    exclude: dict[tuple[str, str, int], str] = {}
    checked: dict[str, set[tuple[str, int]]] = {}
    flag_report: dict[str, dict] = {}
    for spec in specs:
        path = spec.get("catalog_flags")
        if not path:
            raise SystemExit(f"run {spec['name']} has no catalog_flags: run stage4_catalog_check.py on it first")
        wrong, seen = s4.load_catalog_flags(path)
        checked[spec["name"]] = seen
        for i, s in wrong:
            exclude[(spec["name"], i, s)] = "catalog_name"
        # Post-cutoff ATT&CK content in the reasoning or reply, not stated in the prompt (flag files
        # made with --post-cutoff-content; SFT v2.2). Older flag files carry none.
        late = s4.load_post_cutoff_content(path)
        for i, s in late:
            exclude.setdefault((spec["name"], i, s), "post_cutoff_content")
        flag_report[spec["name"]] = {"path": str(path), "sha256": sha256_file(Path(path)),
                                     "rows": len(seen), "wrong": len(wrong)}
        if late:
            flag_report[spec["name"]]["post_cutoff_content"] = len(late)
    # Post-cutoff labels (switch post_cutoff_exclusions; coordinator decision, Dec 6): replies of
    # items whose gold uses ATT&CK facts from after the cutoff (scripts/stage4_postcutoff_labels.py).
    pc_path = cfg.get("post_cutoff_exclusions")
    pc_recs = s4.load_post_cutoff(pc_path) if pc_path else {}
    pc_hits: dict[str, dict[str, collections.Counter]] = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter))
    block_hits: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for i, rs in replies.items():
        for (run, s), r in rs.items():
            if not s4.passes(r, cfg):
                continue
            pc = s4.post_cutoff_reason(pc_recs.get(i), r) if pc_recs else None
            if pc:
                pc_hits[items[i]["task"]][run][pc] += 1
            elif i in pc_recs and pc_recs[i].get("exempt"):
                pc_hits[items[i]["task"]][run]["exempt_" + pc_recs[i]["exempt"]] += 1
            if (run, i, s) in exclude:
                continue
            if pc:
                exclude[(run, i, s)] = "post_cutoff_label"
                continue
            if s4.has_template_marker(r.get("reasoning")) or s4.has_template_marker(r.get("completion")):
                exclude[(run, i, s)] = "template_marker"
                continue
            if runs[run]["prompt_variant"]:
                hits = s4.block_references((r.get("reasoning") or "") + "\n" + (r.get("completion") or ""),
                                           patterns)
                for p in hits:
                    block_hits[run][p] += 1
                if hits:
                    exclude[(run, i, s)] = "block_reference"
    pc_excl: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for (run, i, _s), why in exclude.items():
        if why == "post_cutoff_label":
            pc_excl[items[i]["task"]][run] += 1

    stats: dict[str, dict] = {}
    pre: dict[str, list[dict]] = {}
    never_items: dict[str, list[str]] = {}
    no_clean: dict[str, list[str]] = {}
    item_stats = []
    for t in sorted(by_task):
        ids = by_task[t]
        pool = pools[t]
        traces, never, unclean = [], [], []
        hist: collections.Counter = collections.Counter()
        excl: collections.Counter = collections.Counter()
        run_counts: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0, 0, 0])
        run_excl: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for i in ids:
            tr, info = s4.item_traces_multi(items[i], replies[i], cfg, runs, exclude, many_rate)
            in_pool = i in pool
            item_stats.append({"id": i, "task": t, "pool": "sft" if in_pool else "rl",
                               **{k: v for k, v in info.items() if k not in ("excluded", "excluded_by_run")},
                               "excluded": dict(info["excluded"]), "traces": len(tr)})
            if not in_pool:
                continue
            hist[f"{info['rate_pass']}/{info['rate_n']}"] += 1
            excl.update(info["excluded"])
            for run, c in info["excluded_by_run"].items():
                run_excl[run].update(c)
            for run, c in info["per_run"].items():
                rc = run_counts[run]
                rc[0] += 1
                rc[1] += c[0]
                rc[2] += c[1]
                rc[3] += c[2]
            if info["n_pass"] == 0:
                never.append(i)
            elif info["n_clean"] == 0:
                unclean.append(i)
            traces.extend(tr)
        pre[t] = traces
        never_items[t] = never
        no_clean[t] = unclean
        stats[t] = {
            "items": len(ids),
            "sft_pool": len(pool),
            "rl_pool": len(ids) - len(pool),
            **pool_notes[t],
            "sft_pool_solved": len(pool) - len(never),
            "never_solved": len(never),
            "solved_no_clean_reply": len(unclean),
            "items_with_trace_before_caps": len({x["id"] for x in traces}),
            "traces_before_caps": len(traces),
            "traces_before_caps_by_run": dict(collections.Counter(x["run"] for x in traces)),
            "excluded_passing_replies": dict(excl),
            "distinct_gold": len({x["gold"] for x in traces}),
            "per_run": {r: {**dict(zip(("items", "replies", "passing", "passing_not_excluded"), c, strict=True)),
                            "excluded": dict(sorted(run_excl[r].items()))}
                        for r, c in sorted(run_counts.items())},
            "pass_histogram": dict(sorted(hist.items())),
        }

    capped_each = {t: s4.fill(t, v, len(v), cfg) for t, v in pre.items()}
    hold_path = cfg.get("hold_unhinted_from")
    if hold_path:
        # v2.2h option C: unhinted traces exactly as in the base build, hinted ones added after them.
        with open(hold_path, encoding="utf-8") as fh:
            held_rows = [json.loads(x) for x in fh]
        final, limit = s4.hold_and_add_hinted(pre, cfg, held_rows)
    else:
        final, limit = s4.apply_task_cap(capped_each, cfg)

    # Write SFT rows.
    args.out.mkdir(parents=True, exist_ok=True)
    lens, shape = [], collections.Counter()
    api_count: collections.Counter = collections.Counter()
    kept_count: dict[str, int] = {}
    # Token sums of the written rows by task and run, from the replies' usage (prompt, completion,
    # and completion split into reasoning and reply where reasoning_tokens is recorded).
    tokens: dict[str, dict[str, collections.Counter]] = collections.defaultdict(dict)
    with open(args.out / "cti_traces.jsonl", "w", encoding="utf-8") as fo:
        for t in sorted(final):
            k = 0
            for x in sorted(final[t], key=lambda x: (x["id"], order[x["run"]], x["sample_idx"])):
                r = replies[x["id"]][(x["run"], x["sample_idx"])]
                if (x["id"], x["sample_idx"]) not in checked[x["run"]]:
                    raise SystemExit(f"{x['run']} {x['id']} {x['sample_idx']}: chosen reply was not catalog-checked")
                if x["id"] in rl_ids and not uses_rl:
                    raise SystemExit(f"RL holdout item {x['id']} would get an SFT row")
                row = s4.sft_row(items[x["id"]], r, x["run"])
                if runs[x["run"]]["teacher"]:
                    # Which API produced a teacher reply (coordinator, Dec 6: a later public
                    # version may have to drop rows of one API).
                    api = str(r.get("provider") or "").lower()
                    if api not in TEACHER_APIS:
                        raise SystemExit(f"{x['run']} {x['id']} {x['sample_idx']}: unknown teacher API {api!r}")
                    row["source_api"] = api
                    api_count[(t, x["run"], api)] += 1
                if runs[x["run"]]["hinted"]:
                    row["hinted"] = True
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                u = r.get("usage") or {}
                lens.append(int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0))
                tok = tokens[t].setdefault(x["run"], collections.Counter())
                tok["rows"] += 1
                tok["prompt"] += int(u.get("prompt_tokens") or 0)
                tok["completion"] += int(u.get("completion_tokens") or 0)
                if u.get("reasoning_tokens") is None:
                    tok["rows_without_reasoning_tokens"] += 1
                else:
                    tok["reasoning"] += int(u["reasoning_tokens"])
                    tok["reply"] += int(u.get("completion_tokens") or 0) - int(u["reasoning_tokens"])
                c = r["completion"].strip()
                shape[
                    "bare_json"
                    if c.startswith("{") and c.endswith("}")
                    else "fenced_json"
                    if c.startswith("```") and c.endswith("```")
                    else "other"
                ] += 1
                k += 1
            kept_count[t] = k
            stats[t]["traces_after_answer_caps"] = len(capped_each[t])
            stats[t]["traces_final"] = k
            stats[t]["traces_final_by_run"] = dict(collections.Counter(x["run"] for x in final[t]))
            stats[t]["items_with_trace_final"] = len({x["id"] for x in final[t]})
            stats[t]["rl_items_with_trace_final"] = len({x["id"] for x in final[t]} & rl_ids)
            stats[t]["second_traces_final"] = sum(1 for x in final[t] if x["rank"] >= 1)
            stats[t]["removed_by_answer_caps"] = len(pre[t]) - len(capped_each[t])
            stats[t]["removed_by_task_cap"] = len(capped_each[t]) - k
            stats[t]["items_by_traces_final"] = {
                str(n): c for n, c in sorted(collections.Counter(
                    collections.Counter(x["id"] for x in final[t]).values()).items())}
            stats[t]["tokens_final_by_run"] = {run: dict(c) for run, c in sorted(tokens[t].items())}

    # The v1 hint quota lists (quota-limited), and the full lists for the teacher worker.
    quotas = s4.hint_quotas(
        kept_count,
        {t: len(v) for t, v in never_items.items()},
        {t: stats[t]["sft_pool"] for t in stats},
        cfg,
    ) if "hint_share" in cfg else {t: 0 for t in kept_count}
    over = float(cfg.get("hint_overgenerate", 1.0))
    n_never_out = 0
    with open(args.out / "never_solved.jsonl", "w", encoding="utf-8") as fo:
        for t in sorted(never_items):
            want = math.ceil(quotas[t] * over)
            for i in sorted(never_items[t], key=lambda i: s4.h(cfg["seed"], "hint", i))[:want]:
                fo.write(json.dumps(items[i], ensure_ascii=False) + "\n")
                n_never_out += 1
    (args.out / "hint_quotas.json").write_text(
        json.dumps(
            {
                "quota": quotas,
                "overgenerate": over,
                "total_quota": sum(quotas.values()),
                "cti_traces": sum(kept_count.values()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for name, lists in (("never_solved_all.jsonl", never_items), ("no_clean_trace.jsonl", no_clean)):
        with open(args.out / name, "w", encoding="utf-8") as fo:
            for t in sorted(lists):
                for i in sorted(lists[t]):
                    fo.write(json.dumps(items[i], ensure_ascii=False) + "\n")
    with open(args.out / "item_stats.jsonl", "w", encoding="utf-8") as fo:
        for r in item_stats:
            fo.write(json.dumps(r) + "\n")
    # Items with a row (the Stage 3 item id, as in the rows' "id"), e.g. for the SFT Stage 1
    # builder's --stage2-row-files.
    row_items = {x["id"]: t for t, v in final.items() for x in v}
    with open(args.out / "item_ids.jsonl", "w", encoding="utf-8") as fo:
        for i in sorted(row_items):
            fo.write(json.dumps({"id": i, "task": row_items[i]}) + "\n")
    if legacy:  # the v1 per-item file, read by scripts/stage4_rl_prompts.py
        with open(args.out / "r1_item_stats.jsonl", "w", encoding="utf-8") as fo:
            for st in item_stats:
                i = st["id"]
                scores = [float(replies[i][k].get("score") or 0.0) for k in sorted(replies[i])]
                fo.write(json.dumps({"id": i, "task": st["task"], "pool": st["pool"], "n_pass": st["n_pass"],
                                     "n": st["n"], "scores": scores,
                                     "mixed": max(scores) - min(scores) > 0}) + "\n")

    total = sum(kept_count.values())
    for t, st in stats.items():
        st["share_final"] = round(kept_count[t] / max(1, total), 4)
        st["hint_quota"] = quotas[t]
        tl = [int((replies[x["id"]][(x["run"], x["sample_idx"])].get("usage") or {}).get("completion_tokens") or 0)
              for x in final[t]]
        st["median_completion_tokens"] = int(statistics.median(tl)) if tl else None
    report = {
        "config": str(args.config),
        "config_sha256": sha256_file(args.config),
        "extends": {"path": str(base_cfg), "sha256": sha256_file(base_cfg)} if base_cfg else None,
        "settings": cfg,
        "git_commit": commit,
        "git_dirty": dirty,
        "git_code_fingerprint": code_fingerprint(),
        "runs": run_report,
        "split_pool_runs": sorted(split_runs),
        "many_pass_rate": many_rate,
        "rl_holdout": {"path": cfg.get("rl_holdout"), "items": len(rl_ids),
                       "sha256": sha256_file(Path(cfg["rl_holdout"])) if isinstance(cfg.get("rl_holdout"), str) else None,
                       "files": {f: {"ids": n, "sha256": sha256_file(Path(f))} for f, n in rl_files.items()}},
        "sft_uses_rl_items": uses_rl,
        "rl_items_with_rows": sum(1 for v in final.values() for i in {x["id"] for x in v} if i in rl_ids),
        "items_with_replies": len(replies),
        "task_limit": limit,
        **({"hold_unhinted_from": {"path": str(hold_path), "sha256": sha256_file(Path(hold_path))}} if hold_path else {}),
        "cti_traces": total,
        "traces_before_caps": sum(len(v) for v in pre.values()),
        "traces_after_answer_caps": sum(len(v) for v in capped_each.values()),
        "excluded_passing_replies": dict(collections.Counter(exclude.values())),
        "teacher_rows_by_task_run_api": {f"{t}:{run}:{api}": n for (t, run, api), n in sorted(api_count.items())},
        "post_cutoff": {
            "path": pc_path, "sha256": sha256_file(Path(pc_path)) if pc_path else None,
            "items": dict(collections.Counter(f"{r['task']}:rule_{r['rule']}" + ("_exempt" if r.get("exempt") else "")
                                              for r in pc_recs.values())),
            # Every passing reply the rule hits, by task, run and reason (also those another
            # filter already excluded), and the passing replies kept by the exemption
            # (exempt_post_cutoff_id_in_prompt: the ID is stated in the item's own prompt); the
            # drops it makes are excluded_passing_replies.post_cutoff_label.
            "passing_replies_hit": {t: {run: dict(c) for run, c in sorted(v.items())} for t, v in sorted(pc_hits.items())},
            "excluded_by_task_run": {t: dict(sorted(c.items())) for t, c in sorted(pc_excl.items())},
        },
        "catalog_flags": flag_report,
        "block_reference_patterns": patterns,
        "block_reference_hits": {r: dict(c) for r, c in block_hits.items()},
        "never_solved_sft_pool": sum(len(v) for v in never_items.values()),
        "solved_no_clean_reply_sft_pool": sum(len(v) for v in no_clean.values()),
        "never_solved_written": n_never_out,
        "hint_total_quota": sum(quotas.values()),
        "trace_tokens_prompt_plus_completion": quantiles(lens),
        "tokens_final": dict(sum((c for v in tokens.values() for c in v.values()), collections.Counter())),
        "reply_shape": dict(shape),
        "tasks": stats,
    }
    (args.out / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in (
        "items_with_replies", "task_limit", "cti_traces", "traces_before_caps", "traces_after_answer_caps",
        "excluded_passing_replies", "never_solved_sft_pool", "solved_no_clean_reply_sft_pool",
        "trace_tokens_prompt_plus_completion", "tokens_final", "reply_shape")}, indent=1))
    print("task items sft_pool never no_clean before_caps after_answer_caps final share items_final")
    for t in sorted(stats):
        s = stats[t]
        print(t, s["items"], s["sft_pool"], s["never_solved"], s["solved_no_clean_reply"], s["traces_before_caps"],
              s["traces_after_answer_caps"], s["traces_final"], s["share_final"], s["items_with_trace_final"])


if __name__ == "__main__":
    main()
