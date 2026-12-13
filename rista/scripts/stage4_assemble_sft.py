"""Assemble, decontaminate and document the Stage 4 SFT mix (work item G).

Inputs: the CTI traces of work item A, optional hint traces (work item B, already filtered by
their keep rule) and optional general rows (work item D), all in the SFT row format agreed with
Stage 5. Steps:
  1. Schema check of every row (columns, message keys and types, reasoning on the last turn).
  2. Hint caps: at most hint_share of the CTI traces overall and hint_task_share of a task.
  3. Word 13-gram check against every benchmark and CTI test item (user turns plus substantive
     answers; label-only answers such as IDs or vectors are skipped, as in cybercti.data.dedup).
     General rows are checked whole. CTI and hint rows are frozen train items that Stage 3 already
     deduplicated, so only the reasoning and reply are checked, minus 13-grams copied from the
     row's own prompt. 13-grams made only of CVSS vector tokens are ignored. Per-file template
     13-grams (in at least max(3, 1% + 1) of a file's items) are ignored on both sides; on the SFT
     side per task. Rows with any remaining shared 13-gram are removed and listed.
  3b. Rows whose prompt names a CVE that any test or benchmark file names are removed too.
  4. Exact duplicate removal (normalized user text plus reply).
  5. General rows capped at general_share of the final mix; task share re-checked.
  6. Hash-ordered shuffle; writes sft_train.jsonl, assembly_report.json, decontam_hits.jsonl and
     manifest_fragment.yaml under --out. The dataset card is written at the freeze.

Usage: python scripts/stage4_assemble_sft.py --cti outputs/stage4/sft/v1/cti_traces.jsonl \
    [--hints ...] [--general ...] --out outputs/stage4/sft_final/v1
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cybercti.data import stage4 as s4
from cybercti.data.dedup import (
    _LABEL_ONLY_ANSWER_KEYS,
    _compute_raw_ngram_hashes,
    _template_df_threshold,
    compute_ngram_hashes,
    normalize_exact,
    tokenize_for_ngrams,
    tokens_to_hashes,
)
from cybercti.provenance import code_fingerprint, git_info, sha256_file

ROW_KEYS = {"messages", "id", "task", "source", "sample_idx"}
# Teacher rows also say which API produced the reply (v2; a later public version may drop one).
OPTIONAL_ROW_KEYS = {"source_api", "hinted"}
MSG_KEYS = {"role", "content", "reasoning"}
DEFAULT_AGAINST = [
    "$PROJECT_DIR/workspace/CyberCTI/data/processed/benchmarks/*.jsonl",
    "$PROJECT_DIR/workspace/CyberCTI/data/processed/stage3/2025-07-01/tasks/*_test.jsonl",
]
NGRAM = 13
MAX_DOC_FREQ = 0.01


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def check_row(r: dict) -> str | None:
    if not ROW_KEYS <= set(r) <= ROW_KEYS | OPTIONAL_ROW_KEYS:
        return f"columns {sorted(r)}"
    if "source_api" in r and not isinstance(r["source_api"], str):
        return "source_api must be a string"
    if "hinted" in r and r["hinted"] is not True:
        return "hinted, when present, must be true"
    if (
        not isinstance(r["id"], str)
        or not isinstance(r["task"], str)
        or not isinstance(r["source"], str)
    ):
        return "id, task and source must be strings"
    if not isinstance(r["sample_idx"], int) or isinstance(r["sample_idx"], bool):
        return "sample_idx must be an int"
    msgs = r["messages"]
    if not isinstance(msgs, list) or len(msgs) < 2:
        return "messages must hold at least a prompt turn and a reply"
    for m in msgs:
        if set(m) != MSG_KEYS:
            return f"message keys {sorted(m)}"
        if not isinstance(m["content"], str):
            return "content must be a string"
    for m in msgs[:-1]:
        if m["reasoning"] is not None:
            return "reasoning must be null before the last turn"
        if m["role"] not in ("system", "user"):
            return f"prompt turn role {m['role']} (single-turn rows only)"
    last = msgs[-1]
    if (
        last["role"] != "assistant"
        or not (last["reasoning"] or "").strip()
        or not last["content"].strip()
    ):
        return "last turn must be an assistant turn with reasoning and content"
    if s4.has_template_marker(last["reasoning"]) or s4.has_template_marker(
        last["content"]
    ):
        return "chat-template marker in the reply"
    return None


# Tokens of CVSS vectors. A 13-gram with CVSS_MIN or more of these is a vector (perhaps with a
# word or two around it) and says nothing about text overlap; the dry run showed "with av n ac l
# pr n ui n s u c n" style hits against AthenaBench CKT. Ordinary prose rarely has 9 such tokens.
CVSS_MIN = 9
CVSS_TOKENS = frozenset(
    [
        "cvss",
        "av",
        "ac",
        "at",
        "pr",
        "ui",
        "s",
        "c",
        "i",
        "a",
        "vc",
        "vi",
        "va",
        "sc",
        "si",
        "sa",
        "n",
        "l",
        "h",
        "p",
        "r",
        "u",
        "x",
        "e",
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
        "6",
        "7",
        "8",
        "9",
    ]
)
# Answers made only of label IDs are not text; same rule as cybercti.data.dedup, plus t18 claims.
LABEL_KEYS = _LABEL_ONLY_ANSWER_KEYS | {"claims", "answer"}


def ngrams(text: str) -> np.ndarray:
    """Unique 13-gram hashes of a text, without n-grams mostly made of CVSS vector tokens."""
    toks = tokenize_for_ngrams(text)
    if len(toks) < NGRAM:
        return np.empty(0, dtype=np.uint64)
    h1, _ = _compute_raw_ngram_hashes(tokens_to_hashes(toks), NGRAM)
    is_cvss = np.fromiter(
        (t in CVSS_TOKENS for t in toks), dtype=np.int32, count=len(toks)
    )
    cs = np.concatenate([[0], np.cumsum(is_cvss)])
    keep = (cs[NGRAM:] - cs[:-NGRAM]) < CVSS_MIN
    return np.unique(h1[keep])


def substantive_answer(answer: object) -> str:
    """The answer text if it is prose or a rule (80+ characters, 10+ words), else empty."""
    text = str(answer or "")
    try:
        parsed = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        parsed = None
    if isinstance(parsed, dict) and set(parsed).issubset(LABEL_KEYS):
        return ""
    if len(normalize_exact(text)) < 80 or len(tokenize_for_ngrams(text)) < 10:
        return ""
    return text


def doc_freq_templates(per_doc: list[np.ndarray]) -> set[int]:
    thr = _template_df_threshold(len(per_doc), MAX_DOC_FREQ)
    if thr is None or not per_doc:
        return set()
    allv = np.concatenate(per_doc) if per_doc else np.empty(0, dtype=np.uint64)
    vals, counts = np.unique(allv, return_counts=True)
    return set(vals[counts >= thr].tolist())


class Against:
    """Sorted unique non-template 13-grams of the against files, with the first file of each."""

    def __init__(self, patterns: list[str]):
        # Every pattern must match a file, so a wrong path never builds an empty index.
        if not patterns:
            raise FileNotFoundError("no --against patterns: decontamination would check nothing")
        files: set[str] = set()
        for pat in patterns:
            hits = glob.glob(pat)
            if not hits:
                raise FileNotFoundError(f"--against pattern matched no files: {pat}")
            files.update(hits)
        self.files = sorted(files)
        keys, owners = [], []
        self.stats = {}
        for fi, f in enumerate(self.files):
            docs = []
            for it in read_jsonl(Path(f)):
                user = "\n".join(
                    m.get("content") or ""
                    for m in it.get("prompt") or []
                    if m.get("role") == "user"
                )
                docs.append(ngrams(user + "\n" + substantive_answer(it.get("answer"))))
            tpl = doc_freq_templates(docs)
            allv = (
                np.unique(np.concatenate(docs))
                if docs
                else np.empty(0, dtype=np.uint64)
            )
            if tpl:
                allv = allv[
                    ~np.isin(allv, np.fromiter(tpl, dtype=np.uint64, count=len(tpl)))
                ]
            keys.append(allv)
            owners.append(np.full(len(allv), fi, dtype=np.int32))
            self.stats[Path(f).name] = {
                "items": len(docs),
                "template_ngrams": len(tpl),
                "ngrams": len(allv),
            }
        k = np.concatenate(keys) if keys else np.empty(0, dtype=np.uint64)
        o = np.concatenate(owners) if owners else np.empty(0, dtype=np.int32)
        self.keys, first = np.unique(k, return_index=True)
        self.owner = o[first]

    def lookup(self, grams: np.ndarray) -> dict[int, str]:
        """Shared 13-grams of one row, each with the name of an against file that holds it."""
        if len(grams) == 0 or len(self.keys) == 0:
            return {}
        pos = np.searchsorted(self.keys, grams)
        pos[pos >= len(self.keys)] = 0
        hit = self.keys[pos] == grams
        return {
            int(g): Path(self.files[self.owner[p]]).name
            for g, p in zip(grams[hit], pos[hit], strict=True)
        }


def row_text(r: dict) -> str:
    msgs = r["messages"]
    user = "\n".join(m["content"] for m in msgs if m["role"] == "user")
    return user + "\n" + (msgs[-1]["reasoning"] or "") + "\n" + msgs[-1]["content"]


def row_grams(part: str, r: dict) -> np.ndarray:
    """13-grams to check. CTI and hint prompts are frozen train items that Stage 3 already
    deduplicated against every test and benchmark item, so for those rows only what the model
    wrote is checked, minus 13-grams it copied from its own prompt. General rows are checked whole."""
    if part == "general":
        return ngrams(row_text(r))
    msgs = r["messages"]
    user = ngrams("\n".join(m["content"] for m in msgs if m["role"] == "user"))
    reply = ngrams((msgs[-1]["reasoning"] or "") + "\n" + msgs[-1]["content"])
    return reply[~np.isin(reply, user)]


def shared_spans(text: str, hits: set[int], limit: int = 3) -> list[str]:
    toks = tokenize_for_ngrams(text)
    out = []
    for i in range(len(toks) - NGRAM + 1):
        win = toks[i : i + NGRAM]
        if int(compute_ngram_hashes(tokens_to_hashes(win), NGRAM)[0][0]) in hits:
            out.append(" ".join(win))
            if len(out) >= limit:
                break
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/stage4_sft.yaml"))
    ap.add_argument("--cti", type=Path, required=True)
    ap.add_argument("--hints", type=Path, default=None)
    ap.add_argument(
        "--hint-quotas",
        type=Path,
        default=None,
        help="hint_quotas.json of the SFT build",
    )
    ap.add_argument("--general", type=Path, default=None)
    ap.add_argument("--against", nargs="*", default=DEFAULT_AGAINST)
    ap.add_argument(
        "--general-share",
        type=float,
        default=0.25,
        help="maximum share of general rows",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=None, help="override the config seed")
    args = ap.parse_args(argv)

    cfg, _ = s4.load_config(args.config)  # follows `extends` (v2-large)
    if args.seed is not None:
        cfg["seed"] = args.seed
    seed = cfg["seed"]
    commit, dirty = git_info()
    inputs = {"cti": args.cti, "hints": args.hints, "general": args.general}
    rows: dict[str, list[dict]] = {
        k: read_jsonl(p) if p else [] for k, p in inputs.items()
    }
    report: dict = {
        "inputs": {
            k: {"path": str(p), "sha256": sha256_file(p), "rows": len(rows[k])}
            for k, p in inputs.items()
            if p
        }
    }

    # 1. schema
    bad = collections.Counter()
    for k, part in list(rows.items()):
        keep = []
        for r in part:
            err = check_row(r)
            if err:
                bad[f"{k}: {err}"] += 1
            else:
                keep.append(r)
        rows[k] = keep
    report["schema_rejects"] = dict(bad)

    # 2. hint caps (hash order within each task)
    n_cti = len(rows["cti"])
    cti_task = collections.Counter(r["task"] for r in rows["cti"])
    ts = float(cfg["hint_task_share"])
    hint_budget = math.floor(float(cfg["hint_share"]) * n_cti)
    allowed = set(cfg.get("hint_tasks") or cti_task)
    quota = (
        json.loads(args.hint_quotas.read_text(encoding="utf-8"))["quota"]
        if args.hint_quotas
        else None
    )
    kept_h, per_task = [], collections.Counter()
    off_list = collections.Counter()
    for r in sorted(
        rows["hints"], key=lambda r: s4.h(seed, "hintcap", r["id"], r["sample_idx"])
    ):
        t = r["task"]
        if t not in allowed:
            off_list[t] += 1
            continue
        cap_t = math.floor(ts / (1 - ts) * cti_task[t])
        if quota is not None:
            cap_t = min(cap_t, int(quota.get(t, 0)))
        if len(kept_h) >= hint_budget or per_task[t] >= cap_t:
            continue
        per_task[t] += 1
        kept_h.append(r)
    report["hints"] = {
        "in": len(rows["hints"]),
        "kept": len(kept_h),
        "budget": hint_budget,
        "quota_file": str(args.hint_quotas) if args.hint_quotas else None,
        "dropped_task_not_in_hint_tasks": dict(off_list),
        "per_task": dict(per_task),
    }
    rows["hints"] = kept_h

    # 3. 13-gram decontamination
    against = Against(args.against)
    report["against"] = {
        "files": len(against.files),
        "ngrams": len(against.keys),
        "per_file": against.stats,
    }
    all_rows = [(k, r) for k in ("cti", "hints", "general") for r in rows[k]]
    grams = [row_grams(k, r) for k, r in all_rows]
    by_task: dict[str, list[int]] = collections.defaultdict(list)
    for i, (_, r) in enumerate(all_rows):
        by_task[r["task"]].append(i)
    sft_tpl: set[int] = set()
    for idxs in by_task.values():
        sft_tpl |= doc_freq_templates([grams[i] for i in idxs])
    removed, hit_rows = set(), []
    hit_by = collections.Counter()
    for i, (k, r) in enumerate(all_rows):
        found = {
            g: fn for g, fn in against.lookup(grams[i]).items() if g not in sft_tpl
        }
        hits = set(found)
        if hits:
            removed.add(i)
            fnames = sorted(set(found.values()))
            for fn in fnames:
                hit_by[f"{k}:{r['task']}->{fn}"] += 1
            hit_rows.append(
                {
                    "part": k,
                    "id": r["id"],
                    "task": r["task"],
                    "sample_idx": r["sample_idx"],
                    "n_shared": len(hits),
                    "against": fnames,
                    "spans": shared_spans(row_text(r), hits),
                }
            )
    # Report only: the same check on whole CTI and hint rows, prompts included (Stage 3 already
    # deduplicated the prompts with templates counted on its full train files, so a small SFT
    # task can show boilerplate hits here that Stage 3 treated as templates).
    full = {
        i: ngrams(row_text(r)) for i, (k, r) in enumerate(all_rows) if k != "general"
    }
    full_tpl: set[int] = set()
    for idxs in by_task.values():
        full_tpl |= doc_freq_templates([full[i] for i in idxs if i in full])
    strict_rows = []
    for i, g in full.items():
        found = {x: fn for x, fn in against.lookup(g).items() if x not in full_tpl}
        if found:
            k, r = all_rows[i]
            strict_rows.append(
                {
                    "part": k,
                    "id": r["id"],
                    "task": r["task"],
                    "sample_idx": r["sample_idx"],
                    "n_shared": len(found),
                    "against": sorted(set(found.values())),
                    "spans": shared_spans(row_text(r), set(found)),
                }
            )
    strict_rows.sort(key=lambda x: -x["n_shared"])
    report["decontam_prompt_included_report_only"] = {
        "rows_with_hits": len(strict_rows),
        "by_task": dict(collections.Counter(x["task"] for x in strict_rows)),
        "n_shared_ge_10": sum(1 for x in strict_rows if x["n_shared"] >= 10),
    }
    # Rows whose prompt names a CVE that any test or benchmark file names (Stage 3 removed only
    # items whose subject CVE was held out; this also drops incidental mentions).
    cve_re = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE)
    test_cves: set[str] = set()
    for f in against.files:
        test_cves |= {
            m.upper() for m in cve_re.findall(Path(f).read_text(encoding="utf-8"))
        }
    cve_drop = collections.Counter()
    for i, (k, r) in enumerate(all_rows):
        if i in removed:
            continue
        user = "\n".join(m["content"] for m in r["messages"] if m["role"] == "user")
        if {m.upper() for m in cve_re.findall(user)} & test_cves:
            removed.add(i)
            cve_drop[f"{k}:{r['task']}"] += 1
    report["test_cve_in_prompt_removed"] = dict(cve_drop)
    report["decontam"] = {
        "ngram": NGRAM,
        "template_max_doc_freq": MAX_DOC_FREQ,
        "sft_template_ngrams": len(sft_tpl),
        "rows_removed": len(removed),
        "by_part_task_file": dict(hit_by),
    }

    # 4. exact duplicates
    seen, dup = set(), 0
    clean: dict[str, list[dict]] = {"cti": [], "hints": [], "general": []}
    for i, (k, r) in enumerate(all_rows):
        if i in removed:
            continue
        msgs = r["messages"]
        key = (
            normalize_exact(
                "\n".join(m["content"] for m in msgs if m["role"] == "user")
            )
            + "\x00"
            + normalize_exact(msgs[-1]["content"])
        )
        if (
            key in seen and k != "cti"
        ):  # CTI items may hold two traces with the same reply
            dup += 1
            continue
        seen.add(key)
        clean[k].append(r)
    report["exact_duplicates_removed"] = dup

    # 5. general share and task share
    n_task_rows = len(clean["cti"]) + len(clean["hints"])
    gs = float(args.general_share)
    g_cap = math.floor(gs / (1 - gs) * n_task_rows) if gs < 1 else len(clean["general"])
    gen = sorted(
        clean["general"], key=lambda r: s4.h(seed, "gen", r["id"], r["sample_idx"])
    )[:g_cap]
    # Task share cap re-applied at the final size (water-filling, hash order within a task;
    # CTI rows are kept before hint rows).
    by_t: dict[str, list[dict]] = collections.defaultdict(list)
    for r in clean["cti"] + clean["hints"]:
        by_t[r["task"]].append(r)
    share = float(cfg["task_share"])
    lo, hi = 0, max((len(v) for v in by_t.values()), default=0)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        tot = sum(min(len(v), mid) for v in by_t.values())
        if mid <= share * tot:
            lo = mid
        else:
            hi = mid - 1
    # CTI rows come from several runs in v2 (source = run name): a row is CTI by the input it came
    # from, not by its source. r1 rows keep the v1 hash inputs; other runs add the source, since
    # an item can have rows with the same sample_idx from two runs.
    trimmed = collections.Counter()
    cti_rows = {id(r) for r in clean["cti"]}
    trim_parts = lambda r: (  # noqa: E731
        (r["id"], r["sample_idx"]) if r["source"] == "r1" else (r["source"], r["id"], r["sample_idx"])
    )
    for t, v in by_t.items():
        if len(v) > lo:
            v.sort(
                key=lambda r: (
                    id(r) not in cti_rows,
                    s4.h(seed, "trim", *trim_parts(r)),
                )
            )
            for r in v[lo:]:
                trimmed[t] += 1
                clean["cti" if id(r) in cti_rows else "hints"].remove(r)
    report["task_share"] = {"cap": share, "limit": lo, "trimmed": dict(trimmed)}
    n_task_rows = len(clean["cti"]) + len(clean["hints"])
    g_cap = math.floor(gs / (1 - gs) * n_task_rows) if gs < 1 else len(clean["general"])
    gen = sorted(
        clean["general"], key=lambda r: s4.h(seed, "gen", r["id"], r["sample_idx"])
    )[:g_cap]
    task_counts = collections.Counter(r["task"] for r in clean["cti"] + clean["hints"])
    report["general"] = {
        "available": len(clean["general"]),
        "cap": g_cap,
        "kept": len(gen),
        "by_task": dict(collections.Counter(r["task"] for r in gen)),
    }
    report["cti_task_share_max"] = (
        max(task_counts.values()) / max(1, n_task_rows) if task_counts else 0
    )

    # 6. write
    final = clean["cti"] + clean["hints"] + gen
    final.sort(
        key=lambda r: s4.h(seed, "shuffle", r["source"], r["id"], r["sample_idx"])
    )
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "sft_train.jsonl"
    with open(out_file, "w", encoding="utf-8") as fo:
        for r in final:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(
        args.out / "decontam_prompt_included_top.jsonl", "w", encoding="utf-8"
    ) as fo:
        fo.writelines(
            json.dumps(h, ensure_ascii=False) + "\n" for h in strict_rows[:200]
        )
    with open(args.out / "decontam_hits.jsonl", "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(h, ensure_ascii=False) + "\n" for h in hit_rows)
    counts = {
        "rows": len(final),
        "cti": len(clean["cti"]),
        "hints": len(clean["hints"]),
        "general": len(gen),
        "by_task": dict(sorted(collections.Counter(r["task"] for r in final).items())),
        "by_source": dict(
            sorted(collections.Counter(r["source"] for r in final).items())
        ),
    }
    report.update(
        {
            "config": str(args.config),
            "config_sha256": sha256_file(args.config),
            "seed": seed,
            "git_commit": commit,
            "git_dirty": dirty,
            "git_code_fingerprint": code_fingerprint(),
            "output": {"path": str(out_file), "sha256": sha256_file(out_file)},
            "counts": counts,
        }
    )
    (args.out / "assembly_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    manifest = {
        "name": "cybercti-sft-v1",
        "local_path": str(out_file),
        "sha256": sha256_file(out_file),
        "rows": len(final),
        "git_commit": commit,
        "git_dirty": dirty,
        "seed": seed,
        "models": {"gemma": f"{cfg['model']}@{cfg['model_revision']}"},
        "inputs": {k: v["sha256"] for k, v in report["inputs"].items()},
    }
    (args.out / "manifest_fragment.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "counts": counts,
                "schema_rejects": report["schema_rejects"],
                "hints": report["hints"],
                "decontam": report["decontam"],
                "exact_duplicates_removed": dup,
                "general": report["general"],
                "cti_task_share_max": report["cti_task_share_max"],
                "git_dirty": dirty,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
