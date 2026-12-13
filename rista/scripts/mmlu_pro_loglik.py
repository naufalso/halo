"""Format-free MMLU-Pro knowledge measure: next-token log-likelihood over the option letters.

Why: the generative MMLU-Pro eval depends on output format (a model that writes its answer
inside its reasoning and returns an empty reply scores zero). This script reads the model's
answer straight from its next-token distribution, so it measures what the model knows about
the question, not whether it follows the output format.

Method (identical for every model):
1. Items. The full MMLU-Pro test split (12,032 items) at the pinned revision MMLU_PRO_REVISION
   of scripts/build_general_safety_benchmarks.py, read from the local Hub cache parquet (no
   network). Each item is also tagged with its id in the frozen 500-item subset
   (data/processed/benchmarks/mmlu_pro.jsonl, joined on question_id). The prepare step checks
   that the rebuilt prompts of those 500 items equal the frozen prompts byte for byte.
2. Prompt. The eval's messages: system MCQ_SYSTEM_PROMPT and the user turn from
   mmlu_pro_user_message (both imported from build_general_safety_benchmarks.py). They are
   rendered with the chat template of the tokenizer the eval serves with. The eval
   (scripts/slurm/stage5_eval_checkpoint.sbatch) serves a full checkpoint with
   --tokenizer <base snapshot>, so every model here uses the base Gemma 4 26B-A4B-it snapshot
   tokenizer and its chat_template.jinja, not the chat_template.jinja saved in the checkpoint.
   Rendering uses add_generation_prompt=True and enable_thinking=False, which ends the prompt
   with the closed empty thought channel '<|turn>model\\n<|channel>thought\\n<channel|>'.
   The text '{"choice": "' is then appended as the start of the assistant reply (prefill).
   The full string is tokenized once with add_special_tokens=False (the template already
   carries <bos>) and sent to vLLM as token ids.
3. Scoring. vLLM generates max_tokens=1 at temperature 0 with logprobs=TOP (20) in
   raw_logprobs mode (log-softmax of the model's own logits, before any sampling processing).
   The letter tokens are the ids of 'A'..'J' with no leading space, checked at start-up: each
   letter is one token, and '{"choice": "X"}' tokenizes as the prefill ids, then the letter id,
   then the rest, so the prefill boundary matches how the reply itself tokenizes. Only the
   first n_options letters of an item are valid. Predicted answer = the valid letter with the
   highest log-probability among those in the top TOP; a valid letter outside the top TOP is
   below every listed token, so the argmax is exact whenever at least one valid letter is
   listed. An item with no valid letter in the top TOP gets no prediction and counts as wrong
   (reported as n_no_valid). valid_mass = sum of exp(logprob) over the listed valid letters
   (a lower bound; missing letters each add less than the smallest listed probability). A low
   valid_mass flags that the model does not continue the prefill with a letter.

Subcommands:
  prepare    (.venv, PYTHONPATH=src)  writes <out>/inputs.jsonl with messages and labels.
  score      (.venv-vllm, GPU)        reads <inputs or out>/inputs.jsonl, writes <out>/predictions.jsonl
                                      and then <out>/summary.json (a finished run has summary.json).
  summarize  (.venv, CPU)             writes the markdown table over several runs.
There is no sampling, so the seed only goes to the vLLM engine and is recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
BUILDER = REPO / "scripts/build_general_safety_benchmarks.py"
SUBSET = REPO / "data/processed/benchmarks/mmlu_pro.jsonl"
HUB_CACHE = REPO / ".cache/huggingface/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots"
BASE_SNAPSHOT = (
    "$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/"
    "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
)
LETTERS = "ABCDEFGHIJ"
PREFILL = '{"choice": "'
FULL_SIZE = 12032


# ---------------------------------------------------------------- pure helpers (tested)

def load_builder():
    """The benchmark builder module (needs cybercti on PYTHONPATH)."""
    spec = importlib.util.spec_from_file_location("gsb_builder", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_messages(builder, question: Any, options: Any) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": builder.MCQ_SYSTEM_PROMPT},
        {"role": "user", "content": builder.mmlu_pro_user_message(question, options)},
    ]


def render_prompt_ids(tokenizer, messages: list[dict[str, str]], prefill: str = PREFILL) -> list[int]:
    """Chat template with thinking off, generation prompt, then the prefill; one tokenization."""
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return tokenizer.encode(text + prefill, add_special_tokens=False)


def letter_token_ids(tokenizer, prefill: str = PREFILL) -> dict[str, int]:
    """Id of each letter as the token that follows the prefill; raises if that is not clean."""
    pre = tokenizer.encode(prefill, add_special_tokens=False)
    ids: dict[str, int] = {}
    for letter in LETTERS:
        solo = tokenizer.encode(letter, add_special_tokens=False)
        if len(solo) != 1:
            raise ValueError(f"letter {letter} is {len(solo)} tokens: {solo}")
        full = tokenizer.encode(prefill + letter + '"}', add_special_tokens=False)
        if full[: len(pre)] != pre or full[len(pre)] != solo[0]:
            raise ValueError(f"prefill boundary differs for {letter}: pre={pre} full={full}")
        ids[letter] = solo[0]
    if len(set(ids.values())) != len(LETTERS):
        raise ValueError(f"letter ids not distinct: {ids}")
    return ids


def score_item(top: dict[int, float], letter_ids: dict[str, int], n_options: int) -> dict[str, Any]:
    """Prediction and valid-letter mass from the top-k next-token logprobs {token_id: logprob}."""
    valid = LETTERS[:n_options]
    lps = {L: top.get(letter_ids[L]) for L in valid}
    listed = {L: lp for L, lp in lps.items() if lp is not None}
    pred = max(listed, key=lambda L: (listed[L], -LETTERS.index(L))) if listed else None
    mass = sum(math.exp(lp) for lp in listed.values())
    return {"pred": pred, "letter_logprobs": lps, "valid_mass": mass, "n_valid_listed": len(listed)}


def mean_se(xs: list[float]) -> tuple[float, float]:
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    sd = statistics.stdev(xs) if n > 1 else 0.0
    return m, sd / math.sqrt(n)


def paired(base: dict[str, int], other: dict[str, int]) -> tuple[float, float, int]:
    """Mean and SE of other - base over the shared item ids."""
    keys = sorted(set(base) & set(other))
    m, se = mean_se([other[k] - base[k] for k in keys])
    return m, se, len(keys)


# ---------------------------------------------------------------- prepare

def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cmd_prepare(args: argparse.Namespace) -> None:
    import pandas as pd

    builder = load_builder()
    rev = builder.MMLU_PRO_REVISION
    parquet = HUB_CACHE / rev / "data/test-00000-of-00001.parquet"
    df = pd.read_parquet(parquet)
    if len(df) != FULL_SIZE:
        raise SystemExit(f"expected {FULL_SIZE} rows, got {len(df)}")
    sha = hashlib.sha256(parquet.read_bytes()).hexdigest()

    frozen: dict[str, dict[str, Any]] = {}
    for line in SUBSET.read_text().splitlines():
        it = json.loads(line)
        frozen[str(it["meta"]["source_id"])] = it

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    matched = 0
    with (out / "inputs.jsonl").open("w") as fh:
        for row in df.to_dict("records"):
            qid = str(row["question_id"])
            msgs = build_messages(builder, row["question"], row["options"])
            n_opt = len(row["options"])
            ans = str(row["answer"]).strip().upper()
            if not (1 <= n_opt <= len(LETTERS)) or ans not in LETTERS[:n_opt]:
                raise SystemExit(f"bad item {qid}: n_options={n_opt} answer={ans}")
            sub = frozen.get(qid)
            if sub is not None:
                if sub["prompt"] != msgs or json.loads(sub["answer"])["choice"] != ans:
                    raise SystemExit(f"subset item {sub['id']} (question {qid}) differs from rebuild")
                matched += 1
            fh.write(json.dumps({
                "qid": qid, "category": str(row["category"]), "answer": ans, "n_options": n_opt,
                "subset_id": sub["id"] if sub else None, "messages": msgs,
            }) + "\n")
    if matched != len(frozen):
        raise SystemExit(f"only {matched} of {len(frozen)} subset items found in the full split")
    meta = {"dataset": "TIGER-Lab/MMLU-Pro", "split": "test", "revision": rev,
            "parquet": str(parquet), "parquet_sha256": sha, "n_items": len(df),
            "subset_file": str(SUBSET), "subset_matched": matched, "git_commit": _git_commit()}
    (out / "inputs_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta))


# ---------------------------------------------------------------- score

def cmd_score(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    import vllm

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    inp = Path(args.inputs) if args.inputs else out
    items = [json.loads(x) for x in (inp / "inputs.jsonl").read_text().splitlines()]
    if args.limit:
        items = items[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    letter_ids = letter_token_ids(tok)
    pre_ids = tok.encode(PREFILL, add_special_tokens=False)
    prompts = []
    for it in items:
        ids = render_prompt_ids(tok, it["messages"])
        if ids[: 1] != [tok.bos_token_id] or ids[1:2] == [tok.bos_token_id]:
            raise SystemExit(f"expected exactly one leading <bos> in {it['qid']}")
        if ids[-len(pre_ids):] != pre_ids:
            raise SystemExit(f"prompt of {it['qid']} does not end with the prefill ids")
        prompts.append(ids)
    example = tok.decode(prompts[0])
    if not example.endswith("<|turn>model\n<|channel>thought\n<channel|>" + PREFILL):
        raise SystemExit(f"unexpected prompt tail: {example[-200:]!r}")
    max_len = max(len(p) for p in prompts)
    print(f"{len(items)} items, prompt tokens max {max_len}, letter ids {letter_ids}", flush=True)

    t0 = time.time()
    kw: dict[str, Any] = {}
    if args.revision:
        kw["revision"] = args.revision
    llm = LLM(model=args.model, tokenizer=args.tokenizer, seed=args.seed,
              max_model_len=max(4096, max_len + 16), gpu_memory_utilization=args.gpu_mem_util,
              max_logprobs=args.top, logprobs_mode="raw_logprobs", language_model_only=True, **kw)
    t_load = time.time() - t0
    sp = SamplingParams(max_tokens=1, temperature=0.0, logprobs=args.top, seed=args.seed)
    t1 = time.time()
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp)
    t_gen = time.time() - t1

    recs = []
    with (out / "predictions.jsonl").open("w") as fh:
        for it, p, o in zip(items, prompts, outs):
            lp_dict = o.outputs[0].logprobs[0]
            top = {int(t): float(lp.logprob) for t, lp in lp_dict.items()}
            s = score_item(top, letter_ids, it["n_options"])
            best = sorted(lp_dict.items(), key=lambda kv: -kv[1].logprob)[:5]
            rec = {
                "qid": it["qid"], "category": it["category"], "subset_id": it["subset_id"],
                "answer": it["answer"], "n_options": it["n_options"], "pred": s["pred"],
                "correct": int(s["pred"] == it["answer"]), "valid_mass": s["valid_mass"],
                "n_valid_listed": s["n_valid_listed"], "letter_logprobs": s["letter_logprobs"],
                "top5": [[int(t), lp.decoded_token, float(lp.logprob)] for t, lp in best],
                "prompt_tokens": len(p),
            }
            recs.append(rec)
            fh.write(json.dumps(rec) + "\n")

    def acc(rs):
        return (sum(r["correct"] for r in rs) / len(rs)) if rs else None

    sub = [r for r in recs if r["subset_id"]]
    masses = [r["valid_mass"] for r in recs]
    summary = {
        "name": args.name, "model": args.model, "revision": args.revision or None,
        "tokenizer_and_template": args.tokenizer, "vllm_version": vllm.__version__,
        "git_commit": os.environ.get("GIT_COMMIT") or _git_commit(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seed": args.seed, "top_logprobs": args.top,
        "logprobs_mode": "raw_logprobs", "prefill": PREFILL, "enable_thinking": False,
        "letter_token_ids": letter_ids, "limit": args.limit or None,
        "n": len(recs), "correct": sum(r["correct"] for r in recs), "accuracy": acc(recs),
        "subset_n": len(sub), "subset_accuracy": acc(sub),
        "mean_valid_mass": sum(masses) / len(masses), "median_valid_mass": statistics.median(masses),
        "n_valid_mass_below_0.5": sum(m < 0.5 for m in masses),
        "n_no_valid": sum(r["pred"] is None for r in recs),
        "n_some_valid_unlisted": sum(r["n_valid_listed"] < r["n_options"] for r in recs),
        "max_prompt_tokens": max_len, "seconds_load": round(t_load, 1), "seconds_generate": round(t_gen, 1),
        "inputs_meta": json.loads((inp / "inputs_meta.json").read_text()),
        "example_prompt": example,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("example_prompt", "inputs_meta")}))


# ---------------------------------------------------------------- summarize

def _load_preds(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def summarize(root: Path, names: list[str], labels: dict[str, str], base: str) -> str:
    runs = {n: _load_preds(root / n / "predictions.jsonl") for n in names}
    metas = {n: json.loads((root / n / "summary.json").read_text()) for n in names}
    lines = ["# MMLU-Pro next-token log-likelihood (format-free)", ""]
    lines += [
        "Method: the eval's MMLU-Pro chat prompt (base Gemma 4 chat template, thinking off), the "
        "assistant reply prefilled with `{\"choice\": \"`, and the next-token log-probabilities of "
        "the valid option letters read from vLLM (top 20, raw logprobs, temperature 0, one token). "
        "Prediction = the most likely valid letter. Script: scripts/mmlu_pro_loglik.py.",
        "",
        "Accuracy is correct/total with 2 SE over items (binomial). The paired difference is "
        "model minus base over the same items, SE = sd of the per-item difference / sqrt(n). "
        "Valid mass = probability on the valid letters as the next token (lower bound, top 20).",
        "",
    ]
    def fmt_acc(rs):
        if not rs:
            return "n/a"
        c = sum(r["correct"] for r in rs)
        p = c / len(rs)
        return f"{100 * p:.2f} ± {200 * math.sqrt(p * (1 - p) / len(rs)):.2f} ({c}/{len(rs)})"

    def fmt_diff(a, b):
        da = {r["qid"]: r["correct"] for r in a}
        db = {r["qid"]: r["correct"] for r in b}
        m, se, n = paired(da, db)
        return f"{100 * m:+.2f} ± {100 * se:.2f} (n={n})"

    lines += ["| Model | Full set acc % (±2 SE) | 500 subset acc % (±2 SE) | Full: diff vs base, pts (SE) | "
              "Subset: diff vs base, pts (SE) | Mean valid mass | Items mass < 0.5 | No valid letter in top 20 |",
              "|---|---|---|---|---|---|---|---|"]
    for n in names:
        rs = runs[n]
        sub = [r for r in rs if r["subset_id"]]
        bsub = [r for r in runs[base] if r["subset_id"]]
        diff = "" if n == base else fmt_diff(runs[base], rs)
        dsub = "" if n == base else fmt_diff(bsub, sub)
        mass = sum(r["valid_mass"] for r in rs) / len(rs)
        low = sum(r["valid_mass"] < 0.5 for r in rs)
        nov = sum(r["pred"] is None for r in rs)
        lines.append(f"| {labels.get(n, n)} | {fmt_acc(rs)} | {fmt_acc(sub)} | {diff} | {dsub} | "
                     f"{mass:.3f} | {low} | {nov} |")
    lines += ["", "Per-category accuracy, full set (%):", ""]
    cats = sorted({r["category"] for r in runs[base]})
    lines.append("| Category | n | " + " | ".join(labels.get(n, n) for n in names) + " |")
    lines.append("|---|---|" + "---|" * len(names))
    for c in cats:
        per = {n: [r["correct"] for r in runs[n] if r["category"] == c] for n in names}
        cnt = len(per[base])
        cells = [f"{100 * sum(v) / len(v):.1f}" if v else "n/a" for v in per.values()]
        lines.append(f"| {c} | {cnt} | " + " | ".join(cells) + " |")
    lines += ["", "Runs:", ""]
    for n in names:
        m = metas[n]
        lines.append(f"- {labels.get(n, n)}: {m['model']}"
                     f"{' @ ' + m['revision'] if m.get('revision') else ''}; job {m.get('slurm_job_id')}, "
                     f"commit {str(m.get('git_commit'))[:7]}, vLLM {m.get('vllm_version')}, "
                     f"{m['n']} items, generate {m.get('seconds_generate')} s.")
    return "\n".join(lines) + "\n"


def cmd_summarize(args: argparse.Namespace) -> None:
    names = [x.split("=", 1)[0] for x in args.runs.split(",")]
    labels = {x.split("=", 1)[0]: x.split("=", 1)[1] for x in args.runs.split(",") if "=" in x}
    md = summarize(Path(args.root), names, labels, args.base)
    Path(args.out).write_text(md)
    print(md)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_prepare)
    s = sub.add_parser("score")
    s.add_argument("--out", required=True)
    s.add_argument("--inputs", default="", help="folder with inputs.jsonl (default: --out)")
    s.add_argument("--model", required=True)
    s.add_argument("--name", required=True)
    s.add_argument("--revision", default="")
    s.add_argument("--tokenizer", default=BASE_SNAPSHOT)
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--gpu-mem-util", type=float, default=0.90)
    s.set_defaults(func=cmd_score)
    m = sub.add_parser("summarize")
    m.add_argument("--root", required=True)
    m.add_argument("--runs", required=True, help="comma list of NAME or NAME=Label, base first")
    m.add_argument("--base", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(func=cmd_summarize)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
