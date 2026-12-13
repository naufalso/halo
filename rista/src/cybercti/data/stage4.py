"""Stage 4 selection logic shared by the SFT builder (work item A) and the RL list (work item F).

Decisions 1 and 2 in docs/stages/04_data_augmentation.md; settings in configs/stage4_sft.yaml.
Every random choice is a sha256 of (seed, purpose, ids), so results do not depend on file or
dict order and the builder and the RL script agree on the same split.
"""

from __future__ import annotations

import collections
import glob
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

# t21 (catalog multiple choice, mcq scorer) passes on the correct letter, score 1.0.
SINGLE_ANSWER = {"t01", "t02", "t03", "t07", "t08", "t09", "t12", "t15", "t16", "t19", "t21"}
CVSS = {"t05", "t06"}
SET_TASKS = {"t04", "t13", "t14", "t17"}
NER_TASKS = {"t20"}  # ner_f1 at or above cfg["t20_min_f1"]
EPS = 1e-9


def h(*parts: Any) -> str:
    return hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()


def prediction_files(run_dir: Path) -> list[Path]:
    """The final predictions file of each shard folder (a .partial only if the shard never finished)."""
    out = []
    for d in sorted(glob.glob(f"{run_dir}/shard_*-*/")):
        fin = Path(d) / "predictions_seed42.jsonl"
        part = Path(str(fin) + ".partial")
        if fin.exists():
            out.append(fin)
        elif part.exists():
            out.append(part)
    return out


def load_run(
    run_dir: Path,
) -> tuple[dict[str, dict], dict[str, dict[int, dict]], list[Path]]:
    """Items (from the shard inputs) and replies by item id and sample index."""
    items: dict[str, dict] = {}
    for f in sorted(glob.glob(f"{run_dir}/shard_??.jsonl")):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                it = json.loads(line)
                items[it["id"]] = it
    rows: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    files = prediction_files(run_dir)
    for f in files:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                rows[r["id"]][int(r["sample_idx"])] = r
    return items, dict(rows), files


def _set_precision_recall(details: dict) -> tuple[float, float]:
    """t13 details hold only pred and gold; invalid predictions count as wrong."""
    pred, gold = set(details.get("pred") or []), set(details.get("gold") or [])
    if not pred:
        return 0.0, 0.0
    hit = len(pred & gold)
    return hit / len(pred), (hit / len(gold) if gold else 0.0)


def passes(row: dict, cfg: dict) -> bool:
    """Decision 1 pass rule for one reply."""
    if (
        row.get("finish_reason") != "stop"
        or row.get("parse_failed")
        or row.get("api_error")
    ):
        return False
    if row.get("scorer_error"):
        return False
    if (
        not (row.get("reasoning") or "").strip()
        or not (row.get("completion") or "").strip()
    ):
        return False
    task = row["task"]
    details = row.get("details") or {}
    score = row.get("score") or 0.0
    if task in SINGLE_ANSWER:
        return score >= 1.0 - EPS
    if task in CVSS:
        return bool(row.get("correct"))  # exact vector against any valid gold vector
    if task in SET_TASKS or task == "t18":
        if "precision" in details and "recall" in details:
            prec, rec = float(details["precision"]), float(details["recall"])
        else:
            prec, rec = _set_precision_recall(details)
        need = float(cfg["t18_min_precision"]) if task == "t18" else 1.0
        return prec >= need - EPS and rec >= float(cfg["set_min_recall"]) - EPS
    if task in NER_TASKS:
        # Exact span-and-type set F1 (ner_f1); the threshold is a required config key, so a
        # config made before t20 existed never passes t20 replies by accident.
        if "t20_min_f1" not in cfg:
            raise ValueError("t20 replies need t20_min_f1 in the config")
        return score >= float(cfg["t20_min_f1"]) - EPS
    raise ValueError(f"no pass rule for task {task}")


def sft_pool(task: str, ids: list[str], cfg: dict) -> set[str]:
    """Decision 2: split tasks give half their sampled items (hash order) to SFT; others give all."""
    if task in cfg["sft_only_tasks"]:
        return set(ids)
    if task not in cfg["split_tasks"]:
        raise ValueError(f"task {task} is in neither split_tasks nor sft_only_tasks")
    order = sorted(ids, key=lambda i: h(cfg["seed"], "split", i))
    return set(order[: len(order) // 2])


def cap_gold(item: dict, cfg: dict) -> str:
    """The value the gold-answer cap counts for an item: its answer, or, for a task named in
    answer_cap_key, that field of the item's meta.extra (t21: answer_id, the catalog entry the
    correct option names, since its answers are only the letters A to D)."""
    key = (cfg.get("answer_cap_key") or {}).get(item["task"])
    if not key:
        return item["answer"]
    val = ((item.get("meta") or {}).get("extra") or {}).get(key)
    if val is None or str(val) == "":
        raise ValueError(f"{item['id']}: answer_cap_key {key!r} is missing from meta.extra")
    return str(val)


def answer_share(task: str, cfg: dict) -> float:
    """Gold-answer cap of a task: answer_share_by_task if it names the task, else
    answer_share_budgeted (sft_only_tasks) or answer_share_whole."""
    by_task = cfg.get("answer_share_by_task") or {}
    if task in by_task:
        return float(by_task[task])
    return float(cfg["answer_share_budgeted"] if task in cfg["sft_only_tasks"] else cfg["answer_share_whole"])


def item_traces(
    item: dict,
    replies: dict[int, dict],
    cfg: dict,
    exclude: set[tuple[str, int]] | None = None,
) -> tuple[list[dict], int]:
    """Passing replies chosen for one SFT-pool item, and the item's pass count out of n.
    Replies in `exclude` (id, sample_idx) still count as passes but are never chosen."""
    passing = [s for s, r in replies.items() if passes(r, cfg)]
    ok = sorted(
        (s for s in passing if not exclude or (item["id"], s) not in exclude),
        key=lambda s: h(cfg["seed"], "pick", item["id"], s),
    )
    many, few = int(cfg.get("traces_many", 1)), int(cfg.get("traces_few", 2))
    take = min(many if len(ok) >= int(cfg["many_pass_min"]) else few, len(ok))
    out = []
    for rank, s in enumerate(ok[:take]):
        out.append(
            {
                "id": item["id"],
                "task": item["task"],
                "sample_idx": s,
                "rank": rank,
                "hash": h(cfg["seed"], "cap", item["id"], s),
                "gold": cap_gold(item, cfg),
                "assigner": ((item.get("meta") or {}).get("extra") or {}).get(
                    "gold_source"
                ),
            }
        )
    return out, len(passing)


# ---------------------------------------------------------------- several sampling runs (SFT v2)
#
# A config either has the v1 single-run keys (run_dir, n_samples, catalog_flags) or a `runs`
# list. Each run is one folder in the sampling-run format (shard_XX.jsonl inputs and
# shard_XX-<job>/predictions_seed42.jsonl replies). A reply is identified by (run, item id,
# sample_idx). Keys of a run:
#   name, dir, n_samples     as in v1; n_samples is the replies per item of a complete item
#   catalog_flags            flags_<run>.jsonl of scripts/stage4_catalog_check.py on every passing
#                            reply of the run (required when building)
#   require_complete         only items with exactly n_samples replies count (default true;
#                            false for teacher runs, whose items have a varying number of replies)
#   prompt_variant           the run asked a changed prompt (the t14 mitigation catalog); SFT rows
#                            take the original prompt from another run, and replies that refer to
#                            the added block are never chosen (block_reference_patterns)
#   counts_for_rate          the run's replies count toward the item's pass rate, which sets the
#                            traces per item (default: true for original-prompt runs that are not
#                            teacher runs)
#   priority                 lower first when choosing among an item's replies (default 0)
#   legacy_hash              keep the v1 hash inputs (seed, purpose, id, sample_idx) so that r1
#                            alone gives the v1 traces byte for byte; other runs add the run name
#   teacher                  replies come from another model (default false)
#   hinted                   replies were written with a suggested answer in view (teacher_hint
#                            runs); their rows carry "hinted": true, they never count for the pass
#                            rate, and every reply must say "hinted": true itself (default false)


def load_config(path: str | Path) -> tuple[dict, Path | None]:
    """A Stage 4 SFT config and the base config it extends, if any (`extends: <path>`: the keys
    of this file replace the base config's keys, one level deep)."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    base = cfg.pop("extends", None)
    if not base:
        return cfg, None
    return {**yaml.safe_load(Path(base).read_text(encoding="utf-8")), **cfg}, Path(base)


def run_specs(cfg: dict) -> list[dict]:
    """The sampling runs of a config, with defaults filled in."""
    if "runs" in cfg:
        specs = [dict(r) for r in cfg["runs"]]
    else:
        specs = [
            {
                "name": "r1",
                "dir": cfg["run_dir"],
                "n_samples": cfg["n_samples"],
                "catalog_flags": cfg.get("catalog_flags"),
                "legacy_hash": True,
            }
        ]
    seen: set[str] = set()
    for r in specs:
        if r["name"] in seen:
            raise ValueError(f"run {r['name']} listed twice")
        seen.add(r["name"])
        r.setdefault("prompt_variant", None)
        r.setdefault("teacher", False)
        r.setdefault("require_complete", not r["teacher"])
        r.setdefault("counts_for_rate", r["prompt_variant"] is None and not r["teacher"])
        r.setdefault("priority", 0)
        r.setdefault("legacy_hash", False)
        r.setdefault("hinted", False)
        if r["hinted"] and r["counts_for_rate"]:
            raise ValueError(f"run {r['name']}: a hinted run cannot count for the pass rate")
        if r["require_complete"] and not r.get("n_samples"):
            raise ValueError(f"run {r['name']} needs n_samples")
    if sum(1 for r in specs if r["legacy_hash"]) > 1:
        raise ValueError("at most one run keeps the v1 hash inputs")
    return specs


def split_pool_runs(cfg: dict, specs: list[dict]) -> list[str]:
    """Runs whose items define the 50/50 split of split_tasks (r1, where they were sampled whole)."""
    return list(cfg.get("split_pool_runs") or [specs[0]["name"]])


def many_pass_rate(cfg: dict, specs: list[dict]) -> float:
    """Share of an item's replies (in counts_for_rate runs) that must pass, after the catalog filter,
    for the item to give traces_many traces instead of traces_few. v1 configs give many_pass_min
    out of n_samples (6 of 8 = 0.75)."""
    if "many_pass_rate" in cfg:
        return float(cfg["many_pass_rate"])
    return int(cfg["many_pass_min"]) / int(specs[0]["n_samples"])


def load_catalog_flags(path: str | Path) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    """(id, sample_idx) of replies whose reasoning or reply misnames a catalog entry, and of every
    reply the check saw, from a flags_<label>.jsonl of scripts/stage4_catalog_check.py."""
    wrong, seen = set(), set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            f = json.loads(line)
            key = (f["id"], int(f["sample_idx"]))
            seen.add(key)
            if int(f.get("n_wrong") or 0) > 0:
                wrong.add(key)
    return wrong, seen


def load_post_cutoff_content(path: str | Path) -> set[tuple[str, int]]:
    """(id, sample_idx) of replies whose reasoning or reply states post-cutoff ATT&CK content that
    their own prompt does not state (n_post_cutoff of scripts/stage4_catalog_check.py with
    --post-cutoff-content); empty for flag files made without that option."""
    out = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            f = json.loads(line)
            if int(f.get("n_post_cutoff") or 0) > 0:
                out.add((f["id"], int(f["sample_idx"])))
    return out


def load_id_lists(spec: str | list[str]) -> tuple[set[str], dict[str, int]]:
    """Item IDs of every file matching rl_holdout (one path or glob, or a list of them; each line
    a JSON object with "id"), and the IDs per file. Every pattern must match a file, so a wrong
    path never holds out nothing."""
    pats = [spec] if isinstance(spec, str) else list(spec)
    ids: set[str] = set()
    per_file: dict[str, int] = {}
    for pat in pats:
        hits = sorted(glob.glob(str(pat)))
        if not hits:
            raise ValueError(f"rl_holdout pattern matches no file: {pat}")
        for f in hits:
            with open(f, encoding="utf-8") as fh:
                fid = {json.loads(ln)["id"] for ln in fh if ln.strip()}
            ids |= fid
            per_file[f] = len(fid)
    return ids, per_file


def reply_hash(seed: Any, purpose: str, item_id: str, run: dict, s: int) -> str:
    if run["legacy_hash"]:
        return h(seed, purpose, item_id, s)
    return h(seed, purpose, item_id, run["name"], s)


def block_references(text: str, patterns: list[str]) -> list[str]:
    """The patterns (case-insensitive regexes) that occur in a reply of a prompt-variant run."""
    return [p for p in patterns if re.search(p, text or "", flags=re.IGNORECASE)]


def load_post_cutoff(path: str | Path) -> dict[str, dict]:
    """Records of scripts/stage4_postcutoff_labels.py by item id."""
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                r = json.loads(ln)
                out[r["id"]] = r
    return out


def post_cutoff_reason(rec: dict | None, reply: dict) -> str | None:
    """Why a reply is dropped under the post-cutoff rule, or None. Rule a drops every reply of the
    item; rule b drops a reply whose predicted set names anything outside the allowed list (and,
    to stay drop-only and safe, a reply with no predicted set to check). Exempt records (the
    post-cutoff ID is stated in the item's own prompt) drop nothing."""
    if rec is None or rec.get("exempt"):
        return None
    if rec["rule"] == "a":
        return "post_cutoff_item"
    pred = (reply.get("details") or {}).get("pred")
    if pred is None:
        return "post_cutoff_unverifiable"
    return "post_cutoff_mitigation" if set(pred) - set(rec["allowed"]) else None


def item_traces_multi(
    item: dict,
    replies: dict[tuple[str, int], dict],
    cfg: dict,
    runs: dict[str, dict],
    exclude: dict[tuple[str, str, int], str] | None = None,
    many_rate: float = 0.75,
) -> tuple[list[dict], dict]:
    """Passing replies chosen for one SFT-pool item over several runs, and the item's counts.

    replies: (run, sample_idx) -> reply. exclude: (run, id, sample_idx) -> reason; excluded
    replies still count as passes but are never chosen. Replies are chosen by run priority, then
    hash order; a reply with the same reasoning and reply text as one already chosen is skipped
    when cfg distinct_text is true (default). The item gives traces_many traces when at least
    many_rate of its replies in counts_for_rate runs pass and are not excluded, else up to
    traces_few."""
    seed, iid = cfg["seed"], item["id"]
    exclude = exclude or {}
    passing = [k for k in replies if passes(replies[k], cfg)]
    clean = [k for k in passing if (k[0], iid, k[1]) not in exclude]
    ordered = sorted(
        clean,
        key=lambda k: (runs[k[0]]["priority"], reply_hash(seed, "pick", iid, runs[k[0]], k[1])),
    )
    if cfg.get("distinct_text", True):
        seen: set[tuple[str, str]] = set()
        uniq = []
        for k in ordered:
            r = replies[k]
            txt = ((r.get("reasoning") or "").strip(), (r.get("completion") or "").strip())
            if txt not in seen:
                seen.add(txt)
                uniq.append(k)
        ordered = uniq
    rate_n = sum(1 for k in replies if runs[k[0]]["counts_for_rate"])
    rate_clean = sum(1 for k in clean if runs[k[0]]["counts_for_rate"])
    many_n, few_n = int(cfg.get("traces_many", 1)), int(cfg.get("traces_few", 2))
    many = rate_n > 0 and rate_clean / rate_n >= many_rate - EPS
    take = min(many_n if many else few_n, len(ordered))
    out = []
    for rank, (run, s) in enumerate(ordered[:take]):
        out.append(
            {
                "id": iid,
                "task": item["task"],
                "run": run,
                "sample_idx": s,
                "rank": rank,
                "hash": reply_hash(seed, "cap", iid, runs[run], s),
                "gold": cap_gold(item, cfg),
                "assigner": ((item.get("meta") or {}).get("extra") or {}).get("gold_source"),
                "hinted": bool(runs[run].get("hinted")),
            }
        )
    per_run: dict[str, list[int]] = {}
    for k in replies:
        c = per_run.setdefault(k[0], [0, 0, 0])
        c[0] += 1
    for k in passing:
        per_run[k[0]][1] += 1
    for k in clean:
        per_run[k[0]][2] += 1
    info = {
        "n": len(replies),
        "n_pass": len(passing),
        "n_clean": len(clean),
        "n_distinct_clean": len(ordered),
        "rate_n": rate_n,
        "rate_pass": sum(1 for k in passing if runs[k[0]]["counts_for_rate"]),
        "rate_clean": rate_clean,
        "many": many,
        "per_run": per_run,  # run -> [replies, passing, passing and not excluded]
        "excluded": collections.Counter(
            exclude[(k[0], iid, k[1])] for k in passing if (k[0], iid, k[1]) in exclude
        ),
        # The same per run, for the hinted run's filter counts (report only).
        "excluded_by_run": {
            run: dict(collections.Counter(exclude[(k[0], iid, k[1])] for k in passing
                                          if k[0] == run and (k[0], iid, k[1]) in exclude))
            for run in {k[0] for k in passing}
        },
    }
    return out, info


def fill(task: str, traces: list[dict], limit: int, cfg: dict) -> list[dict]:
    """Traces kept for a task under a size limit; the gold-answer cap (and the t06 assigner cap)
    hold at the final size. First traces of items go before second traces, then hash order; with
    hinted_fill_last, every unhinted trace goes before every hinted one."""
    share = answer_share(task, cfg)
    last = bool(cfg.get("hinted_fill_last"))
    ordered = sorted(traces, key=lambda x: (last and x.get("hinted", False), x["rank"], x["hash"]))
    size = min(limit, len(ordered))
    while True:
        acap = max(1, math.floor(float(share) * size))
        gcap = max(1, math.floor(float(cfg["t06_assigner_share"]) * size))
        seen_a: collections.Counter = collections.Counter()
        seen_g: collections.Counter = collections.Counter()
        keep: list[dict] = []
        for x in ordered:
            if len(keep) >= size:
                break
            if seen_a[x["gold"]] >= acap:
                continue
            if task == "t06" and seen_g[x["assigner"]] >= gcap:
                continue
            seen_a[x["gold"]] += 1
            seen_g[x["assigner"]] += 1
            keep.append(x)
        if len(keep) == size:
            return keep
        size = len(keep)


def apply_task_cap(
    by_task: dict[str, list[dict]], cfg: dict
) -> tuple[dict[str, list[dict]], int]:
    """Largest total T with sum over tasks of fill(t, share * T) >= T (water-filling)."""
    share = float(cfg["task_share"])
    total = sum(len(v) for v in by_task.values())
    lo, hi = 0, total
    while lo < hi:
        mid = (lo + hi + 1) // 2
        got = sum(
            len(fill(t, v, math.floor(share * mid), cfg)) for t, v in by_task.items()
        )
        if got >= mid:
            lo = mid
        else:
            hi = mid - 1
    limit = math.floor(share * lo)
    return {t: fill(t, v, limit, cfg) for t, v in by_task.items()}, limit


def hold_and_add_hinted(
    by_task: dict[str, list[dict]], cfg: dict, held_rows: list[dict]
) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Option C of v2.2h (coordinator, Dec 6): every unhinted trace exactly as in a base build
    (held_rows, its cti_traces.jsonl), so the pair base/hinted differs only by hinted rows. A task
    with hinted traces keeps all its held traces and adds hinted ones after them, under the
    gold-answer cap at the new size. All such tasks share one limit L, the largest with
    L <= floor(task_share * final total); tasks without hinted traces keep their held traces, caps
    not re-applied. With one hinted task this is the limit 0.25 * (total of the other tasks) for
    task_share 0.2."""
    share = float(cfg["task_share"])
    held = {(r["source"], r["id"], int(r["sample_idx"])) for r in held_rows}
    base_n = collections.Counter(r["task"] for r in held_rows)
    if set(base_n) - set(by_task):
        raise ValueError(f"held tasks without traces: {sorted(set(base_n) - set(by_task))}")
    unh: dict[str, list[dict]] = {}
    hin: dict[str, list[dict]] = {}
    for t, v in by_task.items():
        unh[t] = [x for x in v if not x.get("hinted") and (x["run"], x["id"], int(x["sample_idx"])) in held]
        if len(unh[t]) != base_n[t]:
            raise ValueError(f"{t}: {len(unh[t])} of the {base_n[t]} held traces found among this build's traces")
        hin[t] = [x for x in v if x.get("hinted")]
    grow = [t for t in by_task if hin[t]]
    fixed_total = sum(base_n[t] for t in by_task if t not in grow)

    def build(limit: int) -> dict[str, list[dict]]:
        out = {t: unh[t] for t in by_task if t not in grow}
        for t in grow:
            keep = fill(t, unh[t] + hin[t], limit, {**cfg, "hinted_fill_last": True})
            got = {(x["run"], x["id"], x["sample_idx"]) for x in keep}
            if any((x["run"], x["id"], x["sample_idx"]) not in got for x in unh[t]):
                raise ValueError(f"{t}: the caps would drop a held trace")
            out[t] = keep
        return out

    if not grow:
        return build(0), {}
    if share >= 1:
        return build(max(len(unh[t]) + len(hin[t]) for t in grow)), {t: 0 for t in grow}
    lo = max(base_n[t] for t in grow)
    hi = max(len(unh[t]) + len(hin[t]) for t in grow)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        total = fixed_total + sum(len(v) for t, v in build(mid).items() if t in grow)
        if mid <= math.floor(share * total):
            lo = mid
        else:
            hi = mid - 1
    return build(lo), {t: lo for t in grow}


def hint_quotas(
    kept: dict[str, int], never: dict[str, int], pool: dict[str, int], cfg: dict
) -> dict[str, int]:
    """Hint traces per task: only tasks in hint_tasks (all tasks when the key is absent), at most
    hint_task_share of the task (so at most kept/3 at 25%), at most hint_share of all CTI traces,
    and no more than the task's never-solved items. Slots go one at a time to the task with the
    lowest share of its SFT pool covered."""
    ts = float(cfg["hint_task_share"])
    allowed = set(cfg.get("hint_tasks") or kept)
    cap_t = {
        t: min(never.get(t, 0), math.floor(ts / (1 - ts) * kept[t]))
        if t in allowed
        else 0
        for t in kept
    }
    budget = math.floor(float(cfg["hint_share"]) * sum(kept.values()))
    quota = {t: 0 for t in kept}
    while budget > 0:
        open_tasks = [t for t in kept if quota[t] < cap_t[t]]
        if not open_tasks:
            break
        t = min(open_tasks, key=lambda t: ((kept[t] + quota[t]) / max(1, pool[t]), t))
        quota[t] += 1
        budget -= 1
    return quota


def sft_row(item: dict, reply: dict, source: str) -> dict:
    """One SFT row in the format agreed with Stage 5 (every message has role, content, reasoning)."""
    msgs = [
        {"role": m["role"], "content": m["content"], "reasoning": None}
        for m in item["prompt"]
    ]
    msgs.append(
        {
            "role": "assistant",
            "content": reply["completion"],
            "reasoning": reply["reasoning"],
        }
    )
    return {
        "messages": msgs,
        "id": item["id"],
        "task": item["task"],
        "source": source,
        "sample_idx": int(reply["sample_idx"]),
    }


TEMPLATE_MARKERS = ("<|channel>", "<channel|>", "<|turn>", "<turn|>", "<|think|>")


def has_template_marker(text: str) -> bool:
    return any(m in (text or "") for m in TEMPLATE_MARKERS)
