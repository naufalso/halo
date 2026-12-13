"""Build the RLVR v2 item file for Halo online GRPO / SDPG: CTI items plus verifiable general prompts.

Rows have the Stage 5 trainer-view keys (`id`, `task`, `prompt` as a message list, `reward_ref`, `base_n_pass`,
`base_n`) plus `answer` (the plain gold string, for an SDPG hint; empty for ifeval rows), `source` and `bucket`.
Train with `prompt_field: prompt`, `answer_field: reward_ref` and the `cybercti` reward term
(scripts/stage5_rl_online.py, which also gives SDPG the plain gold as its hint).

Sources, in priority order (a later row whose ID or normalized prompt was already taken is dropped):
  1. every row of the prior RL list (items_v2_clean), copied as is;
  2. the RLVR v2 reserve (Stage 3 items): every item of every task, except tasks named in --cap, which take at most
     that many items in seeded hash order (sha256 of seed, "rlvr_v2_cap", id). Dropped rows (duplicates, SFT overlap,
     prompt length) do not count toward the cap. reward_ref is `make_reward_ref(item)`, read by our eval scorer;
  3. the general pool, kept only where a reward kind of `cybercti.rl_reward` verifies it:
     - `general_math` (kind boxed_exact, Halo's `accuracy` rule): `math_rl` rows whose pool gold is a plain number
       with no comma (lists such as `9,11,25` and thousands separators are left out); a boxed instruction is appended
       when the prompt has none;
     - `general_mcq`: multiple-choice rows with a gold letter among at least two options. A prompt that asks for
       `\\boxed{}` gets kind boxed_exact; any other gets kind mcq_letter with the one answer format the prompt states
       (`detect_mcq_format`); a prompt stating none or several is left out;
     - `general_if` (kind ifeval): `if_rl` rows whose instruction ids are all handled by the repo's IFEval checker
       and whose kwargs carry exactly the keys the checker reads for each id (`IFEVAL_KWARGS`), except rows with
       `language:response_language` (langdetect is not in the Halo trainer image);
     - structured-output rows (JSON schema) are left out: no reward checks them.
The normalized prompt is the last user turn, whitespace collapsed and lower-cased (scaleup_check_stage_overlap.py).
Rows sharing an ID or a normalized prompt with any --exclude file are dropped too; for general rows both the pool
text and the final text are compared. With --prompt-tokens (from scripts/scaleup_rlvr_v2_prompt_tokens.py on the
--dump-candidates file), rows whose rendered prompt is longer than --max-prompt-tokens are dropped.

Checks: every CTI row's own gold through `ReplyScorer.score_reply` with reasoning and a stop (the reward path);
every boxed_exact gold in `\\boxed{}` and every mcq_letter gold in its stated format through `ReplyScorer.score_general`
(1.0), plus a wrong letter in the same format (0.0). ifeval rows have no gold reply; an empty reply must score 0.

Writes under --out (refuses to overwrite): rlvr_v2_items.jsonl (all rows, hash-shuffled), rlvr_v2_items_cti.jsonl,
rlvr_v2_items_general.jsonl, rlvr_v2_dropped.jsonl, rlvr_v2_gold_check.jsonl (rows that failed) and
rlvr_v2_report.json.

Usage: python scripts/scaleup_build_rlvr_v2.py --out <dir> [--seed 42] [--cap t04=3000 --cap t05=2500]
       [--exclude name=<jsonl> ...] [--prompt-tokens <jsonl> --max-prompt-tokens 4096]
       python scripts/scaleup_build_rlvr_v2.py --dump-candidates <jsonl>   (every candidate row's id and prompt)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scaleup_check_stage_overlap import prompt_text

from cybercti.provenance import git_info, sha256_file
from cybercti.rl_reward import (
    GENERAL_KIND,
    IFEVAL_KIND,
    MCQ_FORMATS,
    MCQ_KIND,
    ReplyScorer,
    detect_mcq_format,
    general_ref,
    make_general_reward_ref,
    make_reward_ref,
)
from cybercti.schema import Item

DATA = Path("$PROJECT_DIR/workspace/CyberCTI")
V2 = DATA / "outputs/stage5/rl/items_v2_clean.jsonl"
RESERVE = DATA / "outputs/scaleup/rlvr_v2_final/reserved_items.jsonl"
GENERAL = DATA / "data/raw/scaleup/general/rlvr_v2_general_pool.jsonl"
CATALOGS = DATA / "data/raw/catalogs"
EXCLUDE = {
    "sft_stage1": DATA / "outputs/scaleup/sft_stage1_final/sft_stage1.jsonl",
    "sft_stage1_cc": DATA / "outputs/scaleup/sft_stage1_final/sft_stage1_annoctr_cc_by_sa.jsonl",
    "sft_stage2": DATA / "outputs/scaleup/sft_stage2/final/cti_traces_ts25-tok25/sft_train.jsonl",
}
CAPS = {"t04": 3000, "t05": 2500}
BOXED_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
NUMBER = re.compile(r"^-?\d+(\.\d+)?$")
ROW_KEYS = ("id", "task", "prompt", "reward_ref", "base_n_pass", "base_n", "answer", "source", "bucket")
LETTERS = "ABCDEFGHIJ"

# Per instruction id the repo's IFEval checker handles: (kwargs keys it reads, keys a row must carry). A row is kept
# only if each instruction's non-null kwargs keys are within the first set and cover the second, so the checker
# never falls back to a default value.
IFEVAL_KWARGS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    k: (frozenset(read), frozenset(need)) for k, read, need in [
        ("punctuation:no_comma", (), ()),
        ("detectable_format:number_highlighted_sections", ("num_highlights",), ("num_highlights",)),
        ("detectable_format:number_bullet_lists", ("num_bullets",), ("num_bullets",)),
        ("detectable_format:json_format", (), ()),
        ("detectable_format:title", (), ()),
        ("detectable_format:multiple_sections", ("section_spliter", "num_sections"), ("section_spliter", "num_sections")),
        ("detectable_format:constrained_response", (), ()),
        ("detectable_content:number_placeholders", ("num_placeholders",), ("num_placeholders",)),
        ("detectable_content:postscript", ("postscript_marker",), ("postscript_marker",)),
        ("keywords:existence", ("keywords",), ("keywords",)),
        ("keywords:frequency", ("keyword", "frequency", "relation"), ("keyword", "frequency", "relation")),
        ("keywords:forbidden_words", ("forbidden_words",), ("forbidden_words",)),
        ("keywords:letter_frequency", ("letter", "let_frequency", "let_relation"),
         ("letter", "let_frequency", "let_relation")),
        ("length_constraints:number_words", ("num_words", "relation"), ("num_words", "relation")),
        ("length_constraints:number_sentences", ("num_sentences", "relation"), ("num_sentences", "relation")),
        ("length_constraints:number_paragraphs", ("num_paragraphs", "relation"), ("num_paragraphs",)),
        ("length_constraints:nth_paragraph_first_word", ("nth_paragraph", "first_word", "num_paragraphs"),
         ("nth_paragraph", "first_word")),
        ("change_case:english_lowercase", (), ()),
        ("change_case:english_capital", (), ()),
        ("change_case:capital_word_frequency", ("capital_frequency", "capital_relation"),
         ("capital_frequency", "capital_relation")),
        ("startend:end_checker", ("end_phrase",), ("end_phrase",)),
        ("startend:quotation", (), ()),
        ("combination:repeat_prompt", ("prompt_to_repeat",), ("prompt_to_repeat",)),
        ("combination:two_responses", (), ()),
        ("language:response_language", ("language",), ("language",)),
    ]
}
# Ids the checker handles but the Halo trainer image cannot run: language detection imports langdetect, which the
# image (halo_hopper-1.3.0) does not have, so every reply would book a scorer error and score 0.
IFEVAL_NOT_IN_HALO_IMAGE = frozenset({"language:response_language"})
RELATION_KEYS = ("relation", "let_relation", "capital_relation")
RELATIONS = {"less than", "at least"}


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def hkey(seed: int, purpose: str, row_id: str) -> str:
    return hashlib.sha256(f"{seed}:{purpose}:{row_id}".encode()).hexdigest()


def v2_row(r: dict[str, Any]) -> dict[str, Any]:
    ref = json.loads(r["reward_ref"])
    return {**{k: r[k] for k in ("id", "task", "prompt", "reward_ref", "base_n_pass", "base_n")},
            "answer": ref["answer"], "source": "stage5_items_v2_clean", "bucket": "cti"}


def reserve_row(it: dict[str, Any]) -> dict[str, Any]:
    return {"id": it["id"], "task": it["task"], "prompt": it["prompt"], "reward_ref": make_reward_ref(it),
            "base_n_pass": None, "base_n": None, "answer": it["answer"], "source": "rlvr_v2_reserve",
            "bucket": "cti"}


def ifeval_kwargs_problem(ids: list[str], kwargs: list[dict[str, Any] | None]) -> str | None:
    """Why the repo's IFEval checker cannot score these instructions as written, or None."""
    if not ids or len(ids) != len(kwargs):
        return "general_if_rl_bad_instruction_list"
    for iid, kw in zip(ids, kwargs, strict=True):
        if iid not in IFEVAL_KWARGS:
            return "general_if_rl_id_not_in_checker"
        if iid in IFEVAL_NOT_IN_HALO_IMAGE:
            return "general_if_rl_language_needs_langdetect"
        read, need = IFEVAL_KWARGS[iid]
        keys = {k for k, v in (kw or {}).items() if v is not None}
        if not keys <= read or not need <= keys:
            return "general_if_rl_kwargs_not_read_by_checker"
        if any(k in keys and str(kw[k]) not in RELATIONS for k in RELATION_KEYS):
            return "general_if_rl_unknown_relation"
    return None


def general_row(g: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """The trainer row of one pool row, or None and the reason it is left out."""
    bucket = g["bucket"]
    msgs = [dict(m) for m in g["messages"]]
    if not msgs or msgs[-1]["role"] != "user":
        return None, "general_last_turn_not_user"
    prov = {"bucket": bucket, "dataset": g["dataset"], "source": g["source"], "license": g["license"]}
    if bucket == "if_rl":
        ids, kws = list(g.get("instruction_id_list") or []), list(g.get("kwargs") or [])
        why = ifeval_kwargs_problem(ids, kws)
        if why:
            return None, why
        kws = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in kws]
        task, kind, gold = "general_if", IFEVAL_KIND, ""
        ref = make_general_reward_ref(g["id"], task, gold, kind=kind, instruction_id_list=ids, kwargs=kws, **prov)
    elif g.get("schema_str") is not None:
        return None, "general_structured_output_no_reward"
    elif bucket == "math_rl":
        gold = str(g.get("expected_answer") or "").strip()
        if not gold:
            return None, "general_no_gold"
        if "," in gold or "$" in gold:
            return None, "general_math_gold_list_or_comma"
        if not NUMBER.match(gold):
            return None, "general_math_gold_not_plain_number"
        if "boxed" not in msgs[-1]["content"]:
            msgs[-1]["content"] = msgs[-1]["content"].rstrip() + BOXED_SUFFIX
        task = "general_math"
        ref = make_general_reward_ref(g["id"], task, gold, kind=GENERAL_KIND, **prov)
    elif bucket == "mcqa_structured":
        gold = str(g.get("expected_answer") or "").strip()
        letters = {k for o in (g.get("options") or []) for k in o}
        if len(letters) < 2:
            return None, "general_mcq_under_two_options"
        if gold not in letters:
            return None, "general_mcq_gold_not_an_option"
        text = "\n".join(m["content"] for m in msgs)
        task = "general_mcq"
        if "boxed" in text:
            ref = make_general_reward_ref(g["id"], task, gold, kind=GENERAL_KIND, **prov)
        else:
            fmt = detect_mcq_format(text)
            if fmt is None:
                return None, "general_mcq_format_unknown_or_ambiguous"
            ref = make_general_reward_ref(g["id"], task, gold, kind=MCQ_KIND, format=fmt, **prov)
    else:
        return None, "general_unknown_bucket"
    return {"id": g["id"], "task": task, "prompt": msgs, "reward_ref": ref, "base_n_pass": None, "base_n": None,
            "answer": gold, "source": g["source"], "bucket": bucket}, None


def load_exclude(paths: dict[str, Path]) -> tuple[set[str], set[str]]:
    ids: set[str] = set()
    prompts: set[str] = set()
    for p in paths.values():
        for r in read_jsonl(p):
            ids.add(str(r["id"]))
            t = prompt_text(r)
            if t:
                prompts.add(t)
    return ids, prompts


class Picker:
    """Keeps rows in the order offered; drops a row whose ID or normalized prompt was taken or is excluded, or whose
    prompt is over the token limit."""

    def __init__(self, ex_ids: set[str], ex_prompts: set[str], tokens: dict[str, int] | None = None,
                 max_tokens: int | None = None):
        self.ex_ids, self.ex_prompts = ex_ids, ex_prompts
        self.tokens, self.max_tokens = tokens, max_tokens
        self.ids: set[str] = set()
        self.prompts: set[str] = set()
        self.rows: list[dict[str, Any]] = []
        self.dropped: list[dict[str, Any]] = []

    def offer(self, row: dict[str, Any], extra_texts: Iterable[str] = ()) -> bool:
        texts = {t for t in [prompt_text(row), *extra_texts] if t}
        reason = None
        if not texts:
            reason = "no_user_prompt"
        elif self.tokens is not None and row["id"] not in self.tokens:
            raise SystemExit(f"{row['id']}: no prompt token count; rerun the token script on --dump-candidates")
        elif self.tokens is not None and self.tokens[row["id"]] > self.max_tokens:
            reason = f"prompt_over_{self.max_tokens}_tokens"
        elif row["id"] in self.ex_ids:
            reason = "id_in_exclude_file"
        elif texts & self.ex_prompts:
            reason = "prompt_in_exclude_file"
        elif row["id"] in self.ids:
            reason = "duplicate_id"
        elif texts & self.prompts:
            reason = "duplicate_prompt"
        if reason:
            self.dropped.append({"id": row["id"], "task": row["task"], "source": row["source"], "reason": reason})
            return False
        self.ids.add(row["id"])
        self.prompts |= texts
        self.rows.append(row)
        return True


def candidates(v2: Iterable[dict], reserve: Iterable[dict], general: Iterable[dict]) -> Iterator[dict]:
    """Every row the build could keep, before dedup, caps and length: v2, then the reserve, then the general rows."""
    for r in v2:
        yield v2_row(r)
    for it in reserve:
        yield reserve_row(it)
    for g in general:
        row, _ = general_row(g)
        if row is not None:
            yield row


def build(v2: Iterable[dict], reserve: Iterable[dict], general: Iterable[dict], caps: dict[str, int], seed: int,
          ex_ids: set[str], ex_prompts: set[str], tokens: dict[str, int] | None = None,
          max_tokens: int | None = None) -> tuple[list[dict], list[dict], dict[str, Any]]:
    pick = Picker(ex_ids, ex_prompts, tokens, max_tokens)
    for r in v2:
        pick.offer(v2_row(r))
    reserve = sorted(reserve, key=lambda it: hkey(seed, "rlvr_v2_cap", it["id"]))
    taken: collections.Counter = collections.Counter()
    over_cap: collections.Counter = collections.Counter()
    for it in reserve:
        t = it["task"]
        if t in caps and taken[t] >= caps[t]:
            over_cap[t] += 1
            continue
        if pick.offer(reserve_row(it)):
            taken[t] += 1
    filtered: collections.Counter = collections.Counter()
    kinds: collections.Counter = collections.Counter()
    for g in general:
        row, why = general_row(g)
        if row is None:
            filtered[f"{g['bucket']}:{why}"] += 1
            continue
        if pick.offer(row, extra_texts=[prompt_text({"messages": g["messages"]}) or ""]):
            ref = json.loads(row["reward_ref"])
            kinds[f"{row['task']}:{ref['kind']}" + (f":{ref['format']}" if ref["kind"] == MCQ_KIND else "")] += 1
    rows = sorted(pick.rows, key=lambda r: hkey(seed, "train", r["id"]))
    stats = {"reserve_over_cap": dict(over_cap), "reserve_taken_capped_tasks": {t: taken[t] for t in caps},
             "general_filtered": dict(sorted(filtered.items())), "general_kept_by_kind": dict(sorted(kinds.items()))}
    return rows, pick.dropped, stats


def gold_replies(ref: dict[str, Any]) -> tuple[str | None, str | None]:
    """A reply with the gold in the row's stated form, and one with a wrong letter or number (None for ifeval)."""
    kind, gold = ref["kind"], str(ref["answer"])
    if kind == GENERAL_KIND:
        wrong = next(x for x in LETTERS if x != gold) if gold in LETTERS else str(float(gold) + 1)
        return "\\boxed{" + gold + "}", "\\boxed{" + wrong + "}"
    if kind == MCQ_KIND:
        tpl = MCQ_FORMATS[ref["format"]][2]
        wrong = next(x for x in LETTERS if x != gold)
        return tpl.format(L=gold), tpl.format(L=wrong)
    return None, None


def gold_check(rows: list[dict], scorer: ReplyScorer) -> tuple[dict[str, dict], list[dict]]:
    """Per task: rows scored, rows at score 1.0, rows passing (and for general rows, a wrong answer scoring 0);
    and the rows that failed."""
    per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    bad = []
    for r in rows:
        gen = general_ref(r["reward_ref"])
        c = per[r["task"]]
        c["n"] += 1
        if gen is not None and gen["kind"] == IFEVAL_KIND:
            empty = scorer.score_general(gen, "gold check", "", "stop")
            c["ifeval_no_gold_reply"] += 1
            c["ifeval_empty_reply_scores_0"] += empty["score"] == 0.0
            if empty["score"] != 0.0:
                bad.append({"id": r["id"], "task": r["task"], "problem": "empty reply scored above 0"})
            continue
        if gen is not None:
            right, wrong = gold_replies(gen)
            res = scorer.score_general(gen, "gold check", right, "stop")
            w = scorer.score_general(gen, "gold check", wrong, "stop")
            c["wrong_scores_0"] += w["score"] == 0.0
            ok_wrong = w["score"] == 0.0
        else:
            item = Item.model_validate(json.loads(r["reward_ref"]))
            res = scorer.score_reply(item, "gold check", item.answer, "stop")
            ok_wrong = True
        c["score_1"] += res["score"] >= 1.0 - 1e-9
        c["passed"] += bool(res["passed"])
        if res["score"] < 1.0 - 1e-9 or not res["passed"] or not ok_wrong:
            bad.append({"id": r["id"], "task": r["task"], "score": res["score"], "passed": res["passed"],
                        "wrong_ok": ok_wrong, "scorer_error": res.get("scorer_error"), "details": res.get("details")})
    return {t: dict(c) for t, c in sorted(per.items())}, bad


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with open(path, "x", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v2", type=Path, default=V2)
    ap.add_argument("--reserve", type=Path, default=RESERVE)
    ap.add_argument("--general", type=Path, default=GENERAL)
    ap.add_argument("--catalog-dir", type=Path, default=CATALOGS)
    ap.add_argument("--cap", action="append", default=None, help="task=N, repeatable (default t04=3000 t05=2500)")
    ap.add_argument("--exclude", action="append", default=None, help="name=path (default: the three SFT files)")
    ap.add_argument("--dump-candidates", type=Path, help="write every candidate row's id and prompt, then stop")
    ap.add_argument("--prompt-tokens", type=Path, help="jsonl of {id, n_tokens} for every candidate")
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    a = ap.parse_args(argv)

    if a.dump_candidates:
        cands = candidates(read_jsonl(a.v2), read_jsonl(a.reserve), read_jsonl(a.general))
        write_jsonl(a.dump_candidates, ({"id": r["id"], "prompt": r["prompt"]} for r in cands))
        print("wrote", a.dump_candidates)
        return
    if a.out is None:
        raise SystemExit("--out is required unless --dump-candidates is given")
    caps = {k: int(v) for k, v in (s.split("=", 1) for s in a.cap)} if a.cap else dict(CAPS)
    exclude = {k: Path(v) for k, v in (s.split("=", 1) for s in a.exclude)} if a.exclude else dict(EXCLUDE)
    a.out.mkdir(parents=True, exist_ok=True)
    names = ["rlvr_v2_items.jsonl", "rlvr_v2_items_cti.jsonl", "rlvr_v2_items_general.jsonl",
             "rlvr_v2_dropped.jsonl", "rlvr_v2_gold_check.jsonl", "rlvr_v2_report.json"]
    for n in names:
        if (a.out / n).exists():
            raise SystemExit(f"{a.out / n} exists; refusing to overwrite")
    tokens = None
    if a.prompt_tokens:
        tokens = {r["id"]: int(r["n_tokens"]) for r in read_jsonl(a.prompt_tokens)}

    ex_ids, ex_prompts = load_exclude(exclude)
    rows, dropped, stats = build(read_jsonl(a.v2), list(read_jsonl(a.reserve)), read_jsonl(a.general), caps,
                                 a.seed, ex_ids, ex_prompts, tokens, a.max_prompt_tokens if tokens else None)
    for r in rows:
        if list(r) != list(ROW_KEYS) or not r["reward_ref"] or not r["prompt"]:
            raise SystemExit(f"bad row {r['id']}")
        if not str(r["answer"]).strip() and r["task"] != "general_if":
            raise SystemExit(f"empty gold {r['id']}")
    gold, bad = gold_check(rows, ReplyScorer(a.catalog_dir))

    cti = [r for r in rows if r["bucket"] == "cti"]
    gen = [r for r in rows if r["bucket"] != "cti"]
    out = {n: a.out / n for n in names}
    write_jsonl(out["rlvr_v2_items.jsonl"], rows)
    write_jsonl(out["rlvr_v2_items_cti.jsonl"], cti)
    write_jsonl(out["rlvr_v2_items_general.jsonl"], gen)
    write_jsonl(out["rlvr_v2_dropped.jsonl"], dropped)
    write_jsonl(out["rlvr_v2_gold_check.jsonl"], bad)

    commit, dirty = git_info()
    by_task = collections.Counter(r["task"] for r in rows)
    inputs = {"items_v2_clean": a.v2, "reserve": a.reserve, "general_pool": a.general, **exclude}
    if a.prompt_tokens:
        inputs["prompt_tokens"] = a.prompt_tokens
    report = {
        "git_commit": commit, "git_dirty": dirty, "argv": sys.argv, "seed": a.seed, "caps": caps,
        "max_prompt_tokens": a.max_prompt_tokens if tokens else None,
        "inputs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in inputs.items()},
        "outputs": {n: {"path": str(out[n]), "sha256": sha256_file(out[n])} for n in names[:5]},
        "rows": {"total": len(rows), "cti": len(cti), "general": len(gen)},
        "by_task": dict(sorted(by_task.items())),
        "by_source": dict(sorted(collections.Counter(r["source"] for r in rows).items())),
        "by_bucket": dict(sorted(collections.Counter(r["bucket"] for r in rows).items())),
        "by_task_source": {t: dict(sorted(collections.Counter(r["source"] for r in rows if r["task"] == t).items()))
                           for t in sorted(by_task)},
        "dropped_by_reason": dict(sorted(collections.Counter(f"{d['source']}:{d['task']}:{d['reason']}"
                                                             for d in dropped).items())),
        **stats,
        "exclude_files": {"ids": len(ex_ids), "prompts": len(ex_prompts)},
        "gold_check": {"per_task": gold, "rows_failed": len(bad)},
        "row_keys": list(ROW_KEYS),
    }
    with open(a.out / "rlvr_v2_report.json", "x", encoding="utf-8") as fh:
        fh.write(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("rows", "by_task", "by_bucket", "dropped_by_reason",
                                             "reserve_over_cap", "general_filtered", "general_kept_by_kind")},
                     indent=1))
    print("gold check rows failed:", len(bad))
    print("items sha256", report["outputs"]["rlvr_v2_items.jsonl"]["sha256"])


if __name__ == "__main__":
    main()
