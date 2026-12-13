"""Stage 5 RL CPU checks in the Halo trainer image (worker L, steps 1 and 4). Run by scripts/slurm/stage5_rl_checks.sbatch.

Subcommands:
  parity  Reward adapter against the eval. Recorded base-model replies (Stage 4 r1 and rlfull sampling, scored
          by the eval runner) are turned back into the token ids the model emitted
          (`<|channel>thought\\n{reasoning}<channel|>{answer}<turn|>`; no `<turn|>` for a `length` reply; only
          `<|channel>thought\\n{reasoning}` for a reply cut in its reasoning) and fed through Halo's own TRL reward
          wrapper built from the `cybercti` term. Checks, per task: adapter score == direct scorer call on the
          recorded answer (adapter correctness), adapter pass == decision 1 pass rule on the recorded row, and
          direct score == recorded score (scorer drift since the recording, reported, not failed).
  render  Rollout prompt against the eval prompt for every RL item: Halo's `render_generation_prompt` with the
          training config's tokenizer and forced template (the trainer's path) against the base snapshot's
          template with `enable_thinking=True` (the eval's vLLM path), as text and as token ids. Also writes the
          rows wrapped with a dummy assistant turn for worker T's `stage5_check_eval_prompts.py`, and prompt
          token lengths per task.
  trl     TRL's reward-function call, printed from the installed source.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import inspect
import json
import math
import statistics
import sys
from pathlib import Path

S4 = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage4")
BASE = "$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
CATALOGS = "$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs"
PASS_CFG = {"set_min_recall": 0.5, "t18_min_precision": 0.9}


def stable(*parts) -> int:
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16)


def sample_rows(run_dir: Path, per_task: int, keep_mod: int) -> tuple[list[dict], dict[str, dict]]:
    rows: list[dict] = []
    seen = collections.Counter()
    for f in sorted(glob.glob(str(run_dir / "shard_*-*/predictions_seed42.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if seen[r["task"]] >= per_task or stable(r["id"], r["sample_idx"]) % keep_mod:
                    continue
                seen[r["task"]] += 1
                rows.append(r)
    want = {r["id"] for r in rows}
    items = {}
    for f in sorted(glob.glob(str(run_dir / "shard_??.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                it = json.loads(line)
                if it["id"] in want:
                    items[it["id"]] = it
    return rows, items


def emitted_ids(tok, r: dict) -> list[int]:
    reasoning, content, finish = r.get("reasoning"), r.get("completion") or "", r.get("finish_reason")
    if reasoning is None:
        text = content
    elif finish == "length" and not content.strip():
        text = "<|channel>thought\n" + reasoning
    else:
        text = "<|channel>thought\n" + reasoning + "<channel|>" + content
    if finish == "stop":
        text += "<turn|>"
    return tok(text, add_special_tokens=False)["input_ids"]


def cmd_parity(a) -> int:
    from transformers import AutoTokenizer

    sys.path.insert(0, a.repo_src)
    from cybercti.catalogs import CatalogBundle
    from cybercti.data.stage4 import passes
    from cybercti.rl_reward import make_reward_ref
    from cybercti.schema import Item
    from cybercti.scoring import score as score_item

    sys.path.insert(0, str(Path(a.launcher).parent))
    import stage5_rl_online as launcher
    from halo.configs.grpo_online import OnlineGRPOScriptArguments  # noqa: F401  (imports the source table)
    from halo.rewards.graders.verifiable import RLVR_GRADERS, RLVR_REWARD_SOURCES
    from halo.rewards.terms import parse_reward_terms
    from halo.rewards.trl_reward_functions import build_trl_reward_functions

    launcher.register()
    terms = parse_reward_terms([{"source": "cybercti", "catalog_dir": CATALOGS, "tokenizer_path": BASE}],
                               RLVR_REWARD_SOURCES)
    funcs, weights = build_trl_reward_functions(terms, RLVR_GRADERS, prompt_column="conversation",
                                                reference_column="answer")
    print("reward functions:", [f.__name__ for f in funcs], "weights:", weights, "type:", type(funcs[0]).__name__)
    reward_fn = funcs[0]
    tok = AutoTokenizer.from_pretrained(BASE)
    catalogs = CatalogBundle.load_default(CATALOGS)
    logged: dict[str, list[float]] = collections.defaultdict(list)

    def log_metric(k, v):
        logged[k].append(v)

    stats = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)
    for name, run_dir in (("r1", S4 / "sampling/r1"), ("rlfull", S4 / "v2/sampling/rlfull")):
        rows, items = sample_rows(run_dir, a.per_task, a.keep_mod)
        rows = [r for r in rows if r["id"] in items and not r.get("api_error")]
        refs = [make_reward_ref(items[r["id"]]) for r in rows]
        ids = [emitted_ids(tok, r) for r in rows]
        texts = [tok.decode(x, skip_special_tokens=True) for x in ids]
        rewards = []
        for i in range(0, len(rows), 64):
            rewards += reward_fn(prompts=[""] * len(rows[i:i + 64]), completions=texts[i:i + 64],
                                 answer=refs[i:i + 64], completion_ids=ids[i:i + 64], log_metric=log_metric)
        grader = reward_fn.grader
        for r, ref, x, rew in zip(rows, refs, ids, rewards, strict=True):
            item = Item.model_validate(json.loads(ref))
            direct = score_item(item, r.get("completion") or "", catalogs=catalogs,
                                reasoning_separated=r.get("reasoning") is not None,
                                truncated=r.get("finish_reason") == "length")
            from cybercti.rl_reward import split_completion
            parts = split_completion(x, lambda t: tok.decode(t, skip_special_tokens=True))
            adapted = grader.scorer.score_reply(item, parts["reasoning"], parts["content"], parts["finish_reason"])
            rec_pass = passes(r, PASS_CFG)
            direct_row = dict(r, score=direct.score, correct=direct.correct, parse_failed=direct.parse_failed,
                              details=direct.details, scorer_error=None)
            direct_pass = passes(direct_row, PASS_CFG)
            key = f"{name}:{r['task']}"
            s = stats[key]
            s["rows"] += 1
            s["adapter_eq_direct"] += math.isclose(rew, direct.score, abs_tol=1e-12)
            s["adapter_pass_eq_direct_pass"] += adapted["passed"] == direct_pass
            s["direct_eq_recorded"] += math.isclose(direct.score, float(r.get("score") or 0.0), abs_tol=1e-12)
            s["direct_pass_eq_recorded_pass"] += direct_pass == rec_pass
            s["finish_eq"] += parts["finish_reason"] == (r.get("finish_reason") or "stop")
            s["recorded_pass"] += rec_pass
            s["adapter_pass"] += adapted["passed"]
            if not math.isclose(rew, direct.score, abs_tol=1e-12) or adapted["passed"] != direct_pass:
                if len(examples[key]) < 3:
                    examples[key].append({"id": r["id"], "sample_idx": r["sample_idx"], "adapter": rew,
                                          "direct": direct.score, "adapter_pass": adapted["passed"],
                                          "direct_pass": direct_pass, "finish": r.get("finish_reason"),
                                          "adapter_answer": parts["content"][:200],
                                          "recorded_answer": (r.get("completion") or "")[:200]})
    fail = 0
    print(f"{'run:task':12s} {'rows':>5s} {'adapter=direct':>14s} {'pass=pass':>9s} {'direct=recorded':>15s} "
          f"{'pass=rec_pass':>13s} {'finish=':>7s} {'rec_pass':>8s} {'adp_pass':>8s}")
    for key in sorted(stats):
        s = stats[key]
        ok = s["adapter_eq_direct"] == s["rows"] and s["adapter_pass_eq_direct_pass"] == s["rows"]
        fail += not ok
        print(f"{key:12s} {s['rows']:5d} {s['adapter_eq_direct']:14d} {s['adapter_pass_eq_direct_pass']:9d} "
              f"{s['direct_eq_recorded']:15d} {s['direct_pass_eq_recorded_pass']:13d} {s['finish_eq']:7d} "
              f"{s['recorded_pass']:8d} {s['adapter_pass']:8d} {'' if ok else 'MISMATCH'}")
    for key, ex in sorted(examples.items()):
        print("examples", key, json.dumps(ex, ensure_ascii=False)[:1500])
    print("logged metric keys:", sorted(logged))
    Path(a.out).write_text(json.dumps({k: dict(v) for k, v in stats.items()} | {"examples": examples}, indent=1))
    print("PARITY", "PASS" if not fail else f"FAIL ({fail} task groups)")
    return 1 if fail else 0


def cmd_render(a) -> int:
    from transformers import AutoTokenizer

    from halo.data.chat_render import render_generation_prompt
    from halo.data.conversation import as_conversation, fold_system_into_conversation

    tok_train = AutoTokenizer.from_pretrained(a.train_model)
    tok_train.chat_template = Path(a.train_template).read_text()
    tok_base = AutoTokenizer.from_pretrained(BASE)
    counts = collections.Counter()
    lengths = collections.defaultdict(list)
    first_bad = {}
    wrapped = open(a.wrapped_out, "w", encoding="utf-8")
    for line in open(a.items, encoding="utf-8"):
        it = json.loads(line)
        msgs = fold_system_into_conversation(list(as_conversation(it["prompt"])), None, model_supports_system_role=True)
        halo_text = render_generation_prompt(tok_train, msgs)
        eval_text = tok_base.apply_chat_template(it["prompt"], tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=True)
        h_ids = tok_train(halo_text, add_special_tokens=False)["input_ids"]
        e_ids = tok_base(eval_text, add_special_tokens=False)["input_ids"]
        ok_text, ok_ids = halo_text == eval_text, h_ids == e_ids
        counts[(it["task"], ok_text and ok_ids)] += 1
        lengths[it["task"]].append(len(h_ids))
        if not (ok_text and ok_ids) and it["task"] not in first_bad:
            k = next((i for i, (x, y) in enumerate(zip(halo_text, eval_text)) if x != y),
                     min(len(halo_text), len(eval_text)))
            first_bad[it["task"]] = {"id": it["id"], "at": k, "halo": halo_text[max(0, k - 100):k + 100],
                                     "eval": eval_text[max(0, k - 100):k + 100], "ok_text": ok_text, "ok_ids": ok_ids}
        wrapped.write(json.dumps({"id": it["id"], "messages": it["prompt"] + [
            {"role": "assistant", "content": "{\"x\": 1}", "reasoning": "check"}]}) + "\n")
    wrapped.close()
    bad = sum(c for (t, ok), c in counts.items() if not ok)
    print(f"{'task':5s} {'items':>6s} {'match':>6s} {'p50':>6s} {'p90':>6s} {'p99':>6s} {'max':>6s} {'>1024':>6s} "
          f"{'>2048':>6s} {'>4096':>6s}")
    for t in sorted(lengths):
        L = sorted(lengths[t])
        q = lambda p: L[min(len(L) - 1, int(p * len(L)))]  # noqa: E731
        print(f"{t:5s} {len(L):6d} {counts[(t, True)]:6d} {q(0.5):6d} {q(0.9):6d} {q(0.99):6d} {L[-1]:6d} "
              f"{sum(x > 1024 for x in L):6d} {sum(x > 2048 for x in L):6d} {sum(x > 4096 for x in L):6d}")
    for t, d in first_bad.items():
        print("first mismatch", t, json.dumps(d, ensure_ascii=False))
    Path(a.out).write_text(json.dumps({"counts": {f"{t}:{ok}": c for (t, ok), c in counts.items()},
                                       "lengths": {t: {"p50": statistics.median(v), "max": max(v)} for t, v in
                                                   lengths.items()}, "first_bad": first_bad}, indent=1))
    print("RENDER CHECK", "PASS" if not bad else f"FAIL ({bad} items)")
    return 1 if bad else 0


def cmd_trl(a) -> int:
    from trl import GRPOTrainer

    print(inspect.getsource(GRPOTrainer._calculate_rewards))
    src = inspect.getsource(GRPOTrainer._generate_and_score_completions)
    for i, line in enumerate(src.splitlines()):
        if any(k in line for k in ("decode", "completion_ids_list", "_calculate_rewards", "completions_text",
                                   "is_conversational(")):
            print(i, line)
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("parity")
    p.add_argument("--repo-src", required=True)
    p.add_argument("--launcher", required=True)
    p.add_argument("--per-task", type=int, default=400)
    p.add_argument("--keep-mod", type=int, default=7)
    p.add_argument("--out", required=True)
    r = sub.add_parser("render")
    r.add_argument("--items", required=True)
    r.add_argument("--train-model", required=True)
    r.add_argument("--train-template", required=True)
    r.add_argument("--wrapped-out", required=True)
    r.add_argument("--out", required=True)
    sub.add_parser("trl")
    a = ap.parse_args()
    sys.exit({"parity": cmd_parity, "render": cmd_render, "trl": cmd_trl}[a.cmd](a))


if __name__ == "__main__":
    main()
