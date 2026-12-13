"""Reward adapter for the MINERVA plain-GRPO arm: MINERVA's own reward on Gemma 4 rollouts.

MINERVA's code has no licence, so nothing of it is copied here: the adapter imports their reward at run time from
the local checkout (`$PROJECT_DIR/workspace/external/minerva_baseline/repo`, commit 6e19415):
`rlvr/verl/utils/reward_score/reward_minerva.py` (`reward_minerva(data_source, solution_str, ground_truth,
extra_info)`, the function their plain-GRPO scripts pass to verl as `custom_reward_function`), which calls
`minerva/reward.py`. The `cvss` package their CVSS reward needs is read from the local `pydeps` folder next to the
checkout (already present; nothing is installed).

What their reward reads, and what this adapter hands it:
- verl gives their function the decoded response. For Gemma 4 the response has a thinking channel and a final
  answer. TRL decodes with special tokens skipped, which drops the channel markers, so the adapter splits the
  completion on the sampled token ids with `cybercti.rl_reward.split_completion` (as our RL adapter and our eval do)
  and hands their function the final answer text only (the text after `<channel|>`). The thinking channel is never
  scored. A completion cut inside its thinking (open channel) has an empty answer and scores 0. A completion with
  no channel markers is handed over whole.
- Their parser is unchanged: on train rows (`extra_info.split == "train"`, every item here) it takes the last
  `\\boxed{...}`, else a task-specific "Answer:" line where one exists, with the generic fallback off.
- Rows carry MINERVA's `data_source`, `ground_truth` and `extra_info` as JSON in the answer column (`reward_ref`,
  built by `scripts/stage5_rl_minerva_items.py`).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cybercti.rl_reward import split_completion

MINERVA_REPO = "$PROJECT_DIR/workspace/external/minerva_baseline/repo"
MINERVA_PYDEPS = "$PROJECT_DIR/workspace/external/minerva_baseline/pydeps"
BOXED = re.compile(r"\\boxed\s*\{")

_LOCK = threading.Lock()
_FN = None


def load_reward_minerva(repo: str = MINERVA_REPO, pydeps: str = MINERVA_PYDEPS):
    """Import MINERVA's `reward_minerva` function from their checkout (once per process)."""
    global _FN
    with _LOCK:
        if _FN is not None:
            return _FN
        rs = Path(repo) / "rlvr/verl/utils/reward_score"
        for p in (pydeps, str(rs), repo):
            if p and p not in sys.path:
                sys.path.append(p)

        def load(name: str, path: Path):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        # Their wrapper first tries `from rlvr.verl.utils.reward_score.myreward_boxed import ...`, which would run
        # verl's package __init__ (torch, ray). Registering their helper module under that name (and the plain name
        # of their fallback import) keeps the import to the two files the reward uses.
        boxed = load("myreward_boxed", rs / "myreward_boxed.py")
        sys.modules["rlvr.verl.utils.reward_score.myreward_boxed"] = boxed
        mod = load("minerva_reward_minerva", rs / "reward_minerva.py")
        if getattr(mod, "minerva_reward", None) is None:
            raise ImportError("MINERVA reward_minerva.py could not import minerva.reward")
        mod.minerva_reward._require_cvss_v31()  # fail at start, not on the first CVSS row
        _FN = mod.reward_minerva
        return _FN


def score_answer(ref: dict[str, Any], answer: str) -> float:
    """MINERVA's reward for one answer text (the final answer channel)."""
    fn = load_reward_minerva()
    res = fn(ref["data_source"], answer, ref["ground_truth"], ref.get("extra_info"))
    if isinstance(res, dict):
        res = res.get("score", 0.0)
    return float(res)


METRIC_KEYS = ("boxed_rate", "zero_rate", "truncated_rate", "empty_answer_rate", "no_reasoning_rate",
               "reward_error_rate", "open_channel_rate", "no_channel_rate")


class MinervaGrader:
    """A TRL reward function body (same call shape as `cybercti.rl_reward.CyberCTIGrader`)."""

    def __init__(self, tokenizer_path: str, repo: str = MINERVA_REPO, pydeps: str = MINERVA_PYDEPS):
        load_reward_minerva(repo, pydeps)
        self.tokenizer_path = tokenizer_path
        self._tok = None
        self._calls = 0
        self._lock = threading.Lock()
        self._refs: dict[str, dict] = {}
        log_dir = os.environ.get("CYBERCTI_RL_LOG_DIR")
        rank = os.environ.get("RANK", "0")
        self.log_path = Path(log_dir) / f"rewards_rank{rank}.jsonl" if log_dir else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _decode(self, ids: list[int]) -> str:
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.tokenizer_path)
        return self._tok.decode(ids, skip_special_tokens=True)

    def ref(self, s: str) -> dict:
        r = self._refs.get(s)
        if r is None:
            r = self._refs[s] = json.loads(s)
        return r

    def score_ids(self, ref: dict, ids: Sequence[int]) -> dict[str, Any]:
        parts = split_completion(ids, self._decode)
        content = parts["content"] or ""
        err = None
        try:
            reward = score_answer(ref, content) if content.strip() else 0.0
        except Exception as exc:  # noqa: BLE001 - a reward crash scores 0 and is counted
            reward, err = 0.0, f"{type(exc).__name__}: {exc}"
        return {"id": ref["id"], "task": ref["task"], "data_source": ref["data_source"], "reward": reward,
                "finish_reason": parts["finish_reason"], "channel": parts["channel"], "n_tokens": len(ids),
                "boxed": bool(BOXED.search(content)), "reasoning": parts["reasoning"], "content": content,
                "reward_error": err}

    def __call__(self, prompts: Sequence[Any] = (), completions: Sequence[Any] = (), **kwargs: Any) -> list[float]:
        answers = kwargs.get("answer")
        ids_list = kwargs.get("completion_ids")
        if answers is None or ids_list is None:
            raise ValueError(f"minerva reward needs 'answer' and 'completion_ids' (got kwargs {sorted(kwargs)})")
        if not (len(answers) == len(ids_list) == len(completions)):
            raise ValueError(f"length mismatch: {len(answers)} answers, {len(ids_list)} ids, {len(completions)} texts")
        with self._lock:
            self._calls += 1
            call = self._calls
        t0 = time.time()
        rows = [self.score_ids(self.ref(a), ids) for a, ids in zip(answers, ids_list, strict=True)]
        rewards = [r["reward"] for r in rows]
        n = max(1, len(rows))
        metrics = {
            "boxed_rate": sum(r["boxed"] for r in rows) / n,
            "zero_rate": sum(r["reward"] == 0.0 for r in rows) / n,
            "truncated_rate": sum(r["finish_reason"] == "length" for r in rows) / n,
            "empty_answer_rate": sum(not r["content"].strip() for r in rows) / n,
            "no_reasoning_rate": sum(not (r["reasoning"] or "").strip() for r in rows) / n,
            "reward_error_rate": sum(r["reward_error"] is not None for r in rows) / n,
            "open_channel_rate": sum(r["channel"] == "open" for r in rows) / n,
            "no_channel_rate": sum(r["channel"] == "none" for r in rows) / n,
        }
        log_metric = kwargs.get("log_metric")
        if callable(log_metric):
            for key in METRIC_KEYS:
                log_metric(f"minerva/{key}", metrics[key])
        if self.log_path:
            step = getattr(kwargs.get("trainer_state"), "global_step", None)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps({
                        "call": call, "global_step": step, "id": r["id"], "task": r["task"],
                        "data_source": r["data_source"], "reward": r["reward"], "boxed": r["boxed"],
                        "finish_reason": r["finish_reason"], "channel": r["channel"], "n_tokens": r["n_tokens"],
                        "reasoning_chars": len(r["reasoning"] or ""), "answer_chars": len(r["content"]),
                        "reward_error": r["reward_error"], "answer_head": r["content"][-300:],
                        "scoring_s": round(time.time() - t0, 3), "ts": round(time.time(), 3),
                    }, ensure_ascii=False) + "\n")
        return rewards
