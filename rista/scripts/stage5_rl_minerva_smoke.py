"""Smoke checks for the MINERVA reward term (`minerva`), run in the Halo trainer image.

`gold`: every item of the arm's list through Halo's own TRL wrapper of the term (`build_trl_reward_functions`), with
synthetic Gemma 4 completions as token ids (thinking channel, `<channel|>`, final answer, `<turn|>`):
  gold_boxed   final answer "... \\boxed{<gold>}"            expect 1.0
  gold_answer  final answer "Answer: <gold>" (no box)        their answer-line path; reported, no expectation
  gold_think   gold boxed in the thinking channel only, final answer without it   expect 0 (thinking not read)
  wrong        another item's gold (same data_source, different gold), boxed      expect low
  empty        empty final answer                             expect 0
  open         cut inside thinking (no `<channel|>`, no stop) expect 0
`gen`: score generated replies (`--gen` jsonl from `stage5_rl_minerva_gen.py`: id, sample, token_ids) and print the
reward spread per data_source plus a few answer tails.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

BASE = "$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def build(launcher: str):
    sys.path.insert(0, str(Path(launcher).parent))
    import stage5_rl_online as launcher_mod
    from halo.configs.grpo_online import OnlineGRPOScriptArguments  # noqa: F401
    from halo.rewards.graders.verifiable import RLVR_GRADERS, RLVR_REWARD_SOURCES
    from halo.rewards.terms import parse_reward_terms
    from halo.rewards.trl_reward_functions import build_trl_reward_functions

    launcher_mod.register()
    terms = parse_reward_terms([{"source": "minerva", "tokenizer_path": BASE}], RLVR_REWARD_SOURCES)
    funcs, weights = build_trl_reward_functions(terms, RLVR_GRADERS, prompt_column="conversation",
                                                reference_column="answer")
    print("reward functions:", [f.__name__ for f in funcs], "weights:", weights, flush=True)
    return funcs[0]


def run(fn, refs, ids, tok):
    texts = [tok.decode(x, skip_special_tokens=True) for x in ids]
    logged = collections.defaultdict(list)
    out = []
    for i in range(0, len(ids), 64):
        out += fn(prompts=[""] * len(ids[i:i + 64]), completions=texts[i:i + 64], answer=refs[i:i + 64],
                  completion_ids=ids[i:i + 64], log_metric=lambda k, v: logged[k].append(v))
    return out, {k: round(statistics.mean(v), 4) for k, v in logged.items()}


def cmd_gold(a, fn, tok) -> int:
    rows = [json.loads(x) for x in open(a.items, encoding="utf-8")]
    refs = [r["reward_ref"] for r in rows]
    parsed = [json.loads(s) for s in refs]
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    think = lambda s: [100] + enc("thought\n" + s) + [101]  # noqa: E731
    rng = random.Random(a.seed)
    by_src = collections.defaultdict(list)
    for p in parsed:
        by_src[p["data_source"]].append(str(p["ground_truth"]))
    variants = {}
    for p in parsed:
        g = str(p["ground_truth"])
        others = [x for x in by_src[p["data_source"]] if x != g]
        w = rng.choice(others) if others else "none"
        variants.setdefault("gold_boxed", []).append(think("Let me reason.") + enc(f"The final answer is \\boxed{{{g}}}.") + [106])
        variants.setdefault("gold_answer", []).append(think("Let me reason.") + enc(f"Reasoning done.\n\nAnswer: {g}") + [106])
        variants.setdefault("gold_think", []).append(think(f"I think it is \\boxed{{{g}}}.") + enc("I am not sure.") + [106])
        variants.setdefault("wrong", []).append(think("Let me reason.") + enc(f"The final answer is \\boxed{{{w}}}.") + [106])
        variants.setdefault("empty", []).append(think("Let me reason.") + [106])
        variants.setdefault("open", []).append([100] + enc("thought\nStill thinking about \\boxed{" + g + "}"))
    res = {}
    fails = []
    for name, ids in variants.items():
        rew, metrics = run(fn, refs, ids, tok)
        per = collections.defaultdict(list)
        for p, r in zip(parsed, rew, strict=True):
            per[p["data_source"]].append(r)
        res[name] = {"mean": round(statistics.mean(rew), 4), "n_one": sum(r == 1.0 for r in rew),
                     "n_zero": sum(r == 0.0 for r in rew), "n": len(rew), "metrics": metrics,
                     "by_data_source": {k: round(statistics.mean(v), 4) for k, v in sorted(per.items())}}
        if name == "gold_boxed":
            fails = [(p["id"], p["data_source"], str(p["ground_truth"])[:80], r)
                     for p, r in zip(parsed, rew, strict=True) if r != 1.0]
    res["gold_boxed_not_one"] = fails[:20]
    res["gold_boxed_not_one_n"] = len(fails)
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    ok = (res["gold_boxed"]["n_one"] == res["gold_boxed"]["n"] and res["empty"]["mean"] == 0.0
          and res["open"]["mean"] == 0.0 and res["wrong"]["mean"] < 0.3)
    print("GOLD SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def cmd_gen(a, fn, tok) -> int:
    items = {json.loads(x)["id"]: json.loads(x)["reward_ref"] for x in open(a.items, encoding="utf-8")}
    gen = [json.loads(x) for x in open(a.gen, encoding="utf-8")]
    refs = [items[g["id"]] for g in gen]
    ids = [g["token_ids"] for g in gen]
    rew, metrics = run(fn, refs, ids, tok)
    grader = fn.grader
    per_item = collections.defaultdict(list)
    per_src = collections.defaultdict(list)
    tails = []
    for g, ref, x, r in zip(gen, refs, ids, rew, strict=True):
        p = json.loads(ref)
        per_item[g["id"]].append(r)
        per_src[p["data_source"]].append(r)
        row = grader.score_ids(p, x)
        if len(tails) < 12 and g.get("sample", 0) == 0:
            tails.append({"id": g["id"], "ds": p["data_source"], "gold": str(p["ground_truth"])[:80], "reward": r,
                          "finish": row["finish_reason"], "channel": row["channel"], "n_tokens": len(x),
                          "answer_tail": row["content"][-240:]})
    spread = sum(1 for v in per_item.values() if len(set(v)) > 1)
    ntok = [len(x) for x in ids]
    res = {"n_replies": len(rew), "n_items": len(per_item), "mean_reward": round(statistics.mean(rew), 4),
           "reward_hist": dict(collections.Counter(round(r, 2) for r in rew).most_common(12)),
           "items_with_spread": spread, "metrics": metrics,
           "by_data_source": {k: [round(statistics.mean(v), 3), len(v)] for k, v in sorted(per_src.items())},
           "per_item": {k: [round(x, 2) for x in v] for k, v in per_item.items()},
           "tokens_p50_max": [int(statistics.median(ntok)), max(ntok)], "tails": tails}
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["gold", "gen"])
    ap.add_argument("--items", required=True)
    ap.add_argument("--gen")
    ap.add_argument("--out")
    ap.add_argument("--launcher", default=str(Path(__file__).resolve().parent / "stage5_rl_online.py"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    fn = build(a.launcher)
    return cmd_gold(a, fn, tok) if a.mode == "gold" else cmd_gen(a, fn, tok)


if __name__ == "__main__":
    raise SystemExit(main())
