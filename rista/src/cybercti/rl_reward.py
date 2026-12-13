"""Reward adapter for Stage 5 RLVR: our eval scorer as a reward on Gemma 4 rollouts.

The online GRPO trainer (Halo 1.3.0, TRL 1.14.2) hands a reward function the decoded completions and, as
``completion_ids``, the token ids the vLLM server sampled. TRL decodes with ``skip_special_tokens=True``, which
drops Gemma 4's thought-channel markers ``<|channel>`` (id 100) and ``<channel|>`` (id 101), so the adapter splits
reasoning from the answer on the token ids instead, as the eval's vLLM ``gemma4`` reasoning parser does on text:

- ids up to the first ``<channel|>`` are the reasoning (the ``thought`` label after ``<|channel>`` is dropped), the
  ids after it are the answer (``message.content`` in the eval);
- a completion with ``<|channel>`` and no ``<channel|>`` was cut inside its reasoning: empty answer;
- a completion with neither marker has no separated reasoning: the scorer's fallback ``strip_reasoning`` runs on
  the whole text, as the eval runner does when the server returns no reasoning.

The answer is scored by ``cybercti.scoring.score`` with the eval's catalogs, so the reward is the eval's score
(partial credit, in [0, 1]). The decision 1 pass rule (``cybercti.data.stage4.passes``: stop, parsed, non-empty
reasoning and answer, then the per-task rule) is computed beside it and logged; ``reward_mode: pass`` would train on
it instead. A scorer exception scores 0, as the eval's failed row does.

A completion that does not end with a stop token (``<eos>`` 1, ``<turn|>`` 106, id 50 from the generation config)
hit the generation budget: ``finish_reason`` "length", ``truncated=True`` for the scorer, never a pass.

Each dataset row carries the full item as JSON in its answer column (``reward_ref``, built by
``scripts/stage5_rl_items.py``): the fields of ``cybercti.schema.Item`` exactly.

General rows (RLVR v2, ``scripts/scaleup_build_rlvr_v2.py``, tasks named ``general_*``) carry a small JSON instead,
with a ``kind``, the gold ``answer`` and the kind's fields, scored on the reply's answer part (reasoning excluded):

- ``boxed_exact``: Halo's own RLVR ``accuracy`` rule (the last ``\\boxed{}`` equals the answer after Halo's
  normalization; ``halo.rewards.graders.verifiable.accuracy_reward``). Outside the Halo image the same rule runs on
  Halo's ``extract_last_boxed`` loaded from the checkout at ``HALO_ROOT``.
- ``mcq_letter``: the option letter of the last match of the answer format the prompt states (``format``, a key of
  ``MCQ_FORMATS``) equals the gold letter.
- ``ifeval``: every instruction in ``instruction_id_list`` passes the repo's IFEval checker
  (``cybercti.scoring.benchmarks._check_ifeval_instruction``) with its ``kwargs``; 1.0 only if all pass, else 0.

``sdpg_hint_answer`` turns an answer-column value into the plain gold for an SDPG teacher hint (the launcher applies
it), so the hint never carries the whole reward_ref JSON.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from cybercti.catalogs import CatalogBundle
from cybercti.data.stage4 import passes
from cybercti.schema import Item
from cybercti.scoring import score as score_item
from cybercti.scoring import strip_reasoning
from cybercti.scoring.benchmarks import _check_ifeval_instruction

SOC_ID = 100  # <|channel>
EOC_ID = 101  # <channel|>
STOP_IDS = frozenset({1, 106, 50})  # <eos>, <turn|>, and the generation config's third eos id
# configs/stage4_sft.yaml, decision 1; t20_min_f1 as in configs/scaleup_sft_stage2.yaml (passes() raises without it).
PASS_CFG = {"set_min_recall": 0.5, "t18_min_precision": 0.9, "t20_min_f1": 0.8}
ITEM_FIELDS = ("id", "task", "split", "prompt", "answer", "meta")
GENERAL_KIND = "boxed_exact"
MCQ_KIND = "mcq_letter"
IFEVAL_KIND = "ifeval"
GENERAL_KINDS = frozenset({GENERAL_KIND, MCQ_KIND, IFEVAL_KIND})
HALO_ROOT_DEFAULT = "$PROJECT_DIR/workspace/halo-competition/halo-private"


def make_reward_ref(item: dict[str, Any]) -> str:
    """The answer-column value for one RL item: the item's schema fields as JSON, validated."""
    ref = {k: item[k] for k in ITEM_FIELDS}
    Item.model_validate(ref)
    return json.dumps(ref, ensure_ascii=False, sort_keys=True)


def make_general_reward_ref(row_id: str, task: str, answer: str, kind: str = GENERAL_KIND, **extra: Any) -> str:
    """The answer-column value for one general row: id, task, kind and the gold string, plus the kind's fields
    (``format`` for mcq_letter; ``instruction_id_list`` and ``kwargs`` for ifeval) and provenance keys. An ifeval
    row has no gold string (empty ``answer``)."""
    if not task.startswith("general"):
        raise ValueError(f"general task names start with 'general', got {task!r}")
    if kind not in GENERAL_KINDS:
        raise ValueError(f"{row_id}: unknown kind {kind!r}")
    if kind != IFEVAL_KIND and not str(answer).strip():
        raise ValueError(f"{row_id}: empty gold answer")
    if kind == MCQ_KIND and extra.get("format") not in MCQ_FORMATS:
        raise ValueError(f"{row_id}: mcq_letter needs a known format, got {extra.get('format')!r}")
    if kind == IFEVAL_KIND:
        ids, kws = extra.get("instruction_id_list"), extra.get("kwargs")
        if not ids or not isinstance(kws, list) or len(ids) != len(kws):
            raise ValueError(f"{row_id}: ifeval needs instruction_id_list and kwargs of equal length")
    ref = {**extra, "id": row_id, "task": task, "kind": kind, "answer": str(answer)}
    return json.dumps(ref, ensure_ascii=False, sort_keys=True)


def general_ref(ref: str) -> dict[str, Any] | None:
    """The parsed general reward_ref, or None for an item reward_ref."""
    if not isinstance(ref, str) or not any(k in ref for k in GENERAL_KINDS):
        return None
    try:
        obj = json.loads(ref)
    except (TypeError, ValueError):
        return None
    if isinstance(obj, dict) and obj.get("kind") in GENERAL_KINDS:
        return obj
    return None


def sdpg_hint_answer(value: Any) -> Any:
    """The plain gold of an answer-column value for an SDPG hint: ``answer`` of a reward_ref JSON (item or general
    row; empty for ifeval, so no hint), else the value unchanged."""
    if isinstance(value, str) and value.lstrip().startswith("{"):
        try:
            obj = json.loads(value)
        except ValueError:
            return value
        if isinstance(obj, dict) and "answer" in obj and ("kind" in obj or "task" in obj):
            return str(obj["answer"])
    return value


def patch_sdpg_hint(sdpg_module: Any) -> None:
    """Make Halo's SDPG trainer fill ``{answer}`` with ``sdpg_hint_answer`` of the answer column. The trainer module
    calls ``privileged_hint`` by its own module-level name, so rebinding that name is enough; Halo is not changed."""
    original = sdpg_module.privileged_hint
    if getattr(original, "_cybercti_hint", False):
        return

    def privileged_hint(template: str, **slots: Any) -> str | None:
        if "answer" in slots:
            slots["answer"] = sdpg_hint_answer(slots["answer"])
        return original(template, **slots)

    privileged_hint._cybercti_hint = True  # type: ignore[attr-defined]
    sdpg_module.privileged_hint = privileged_hint


# mcq_letter formats: name -> (prompt pattern that states the format, reply pattern whose group 1 is the letter,
# reply template for the gold check). Labels match case-insensitively; the letter must be A to J in capitals.
MCQ_FORMATS: dict[str, tuple[str, str, str]] = {
    "answer_slash": (r"'Answer: [A-J](?:/[A-J])+'", r"(?i:answer):\s*([A-J])\b", "Answer: {L}"),
    "selected_answer_bold": (r"\*\*Selected answer is: X\*\*", r"\*\*(?i:selected answer is):\s*([A-J])\*\*",
                             "**Selected answer is: {L}**"),
    "bold": (r"\*\*X\*\*", r"\*\*([A-J])\*\*", "**{L}**"),
    "answer_italic": (r"Answer: \*X\*", r"(?i:answer):\s*\*([A-J])\*", "Answer: *{L}*"),
    "answer_angle": (r"<Answer: X>", r"<(?i:answer):\s*([A-J])>", "<Answer: {L}>"),
    "paren_answer": (r"\(Answer: X\)", r"\((?i:answer):\s*([A-J])\)", "(Answer: {L})"),
    "answer_bracket": (r"\[Answer: X\]", r"\[(?i:answer):\s*([A-J])\]", "[Answer: {L}]"),
    "hash_answer": (r"## Answer: X ##", r"##\s*(?i:answer):\s*([A-J])\s*##", "## Answer: {L} ##"),
    "answer_choice_curly": (r"Answer Choice: \{X\}", r"(?i:answer choice):\s*\{([A-J])\}", "Answer Choice: {{{L}}}"),
    "curly": (r"\{X\}", r"\{([A-J])\}", "{{{L}}}"),
    "final_answer_tag": (r"<final_answer>X</final_answer>", r"<final_answer>\s*([A-J])\s*</final_answer>",
                         "<final_answer>{L}</final_answer>"),
    "double_angle": (r"<<X>>", r"<<([A-J])>>", "<<{L}>>"),
    "angle": (r"<X>", r"<([A-J])>", "<{L}>"),
    "double_square": (r"\[\[X\]\]", r"\[\[([A-J])\]\]", "[[{L}]]"),
    "correct_option_bracket": (r"Correct Option: \[X\]", r"(?i:correct option):\s*\[([A-J])\]", "Correct Option: [{L}]"),
    "correct_answer_chevron": (r"Correct Answer >> \[X\]", r"(?i:correct answer)\s*>>\s*\[([A-J])\]",
                               "Correct Answer >> [{L}]"),
    "answer_is_bracket": (r"Answer is \[X\]", r"(?i:answer is)\s*\[([A-J])\]", "Answer is [{L}]"),
    "correct_option": (r"Correct Option: X\b", r"(?i:correct option):\s*([A-J])\b", "Correct Option: {L}"),
    "pipe": (r"The answer is: \|X\|", r"(?i:the answer is):\s*\|([A-J])\|", "The answer is: |{L}|"),
    "double_paren": (r"\(\(X\)\)", r"\(\(([A-J])\)\)", "(({L}))"),
    "final_answer_paren": (r"Final answer: \(X\)", r"(?i:final answer):\s*\(([A-J])\)", "Final answer: ({L})"),
    "chosen_answer": (r"Chosen Answer = X", r"(?i:chosen answer)\s*=\s*([A-J])\b", "Chosen Answer = {L}"),
    "answer_is_caps": (r"ANSWER IS X", r"(?i:answer is)\s+([A-J])\b", "ANSWER IS {L}"),
    "option_selected": (r"Option Selected: X", r"(?i:option selected):\s*([A-J])\b", "Option Selected: {L}"),
    "correct_choice": (r"The correct choice is: X", r"(?i:the correct choice is):\s*([A-J])\b",
                       "The correct choice is: {L}"),
    "selected_option_arrow": (r"Selected Option -> X", r"(?i:selected option)\s*->\s*([A-J])\b",
                              "Selected Option -> {L}"),
    "correct_answer_choice_is": (r"Correct answer choice is X", r"(?i:correct answer choice is)\s+([A-J])\b",
                                 "Correct answer choice is {L}"),
    "response_colon": (r"Response: X\b|Response: followed by the option identifier", r"(?i:response):\s*([A-J])\b",
                       "Response: {L}"),
}
# A format whose prompt pattern is found inside another's: the longer one wins.
_MCQ_SUBSUMED = {"curly": "answer_choice_curly", "angle": "double_angle"}
_MCQ_PROMPT = {k: re.compile(v[0]) for k, v in MCQ_FORMATS.items()}
_MCQ_REPLY = {k: re.compile(v[1]) for k, v in MCQ_FORMATS.items()}


def detect_mcq_format(prompt: str) -> str | None:
    """The one answer format a multiple-choice prompt states, or None when it states none or more than one."""
    found = {k for k, rx in _MCQ_PROMPT.items() if rx.search(prompt)}
    found -= {k for k, longer in _MCQ_SUBSUMED.items() if longer in found}
    return found.pop() if len(found) == 1 else None


def mcq_letter(text: str, fmt: str) -> str | None:
    """The letter of the last match of format ``fmt`` in ``text``."""
    hits = _MCQ_REPLY[fmt].findall(text or "")
    return hits[-1] if hits else None


def ifeval_all_pass(text: str, instruction_ids: Sequence[str], kwargs: Sequence[dict[str, Any] | None]) -> bool:
    """Every instruction passes the repo's IFEval checker (an empty reply never passes)."""
    if not (text or "").strip() or not instruction_ids:
        return False
    return all(_check_ifeval_instruction(text, iid, kw or {}) for iid, kw in zip(instruction_ids, kwargs, strict=True))


def general_score(ref: dict[str, Any], text: str) -> float:
    """The reward of one general row's answer text, by kind."""
    kind = ref["kind"]
    if kind == GENERAL_KIND:
        return boxed_accuracy(text, ref["answer"])
    if kind == MCQ_KIND:
        return 1.0 if mcq_letter(text, ref["format"]) == str(ref["answer"]).strip() else 0.0
    if kind == IFEVAL_KIND:
        return 1.0 if ifeval_all_pass(text, ref["instruction_id_list"], ref["kwargs"]) else 0.0
    raise ValueError(f"unknown general kind {kind!r}")


_ACCURACY: Callable[[str, str], float] | None = None


def _load_extract_last_boxed(halo_root: str | Path) -> Callable[[str], str | None]:
    """Halo's ``extract_last_boxed``, from ``halo/rewards/graders/matching.py`` (standard library only)."""
    import importlib.util

    path = Path(halo_root) / "halo/rewards/graders/matching.py"
    spec = importlib.util.spec_from_file_location("_halo_matching", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract_last_boxed


def halo_boxed_accuracy(text: str, gold: str, extract: Callable[[str], str | None]) -> float:
    """Halo's online ``accuracy`` rule on one reply, with ``extract`` as its box extractor (verifiable.py)."""
    extracted = (extract(text) or "").strip()
    gt = str(gold)
    if "####" in gt:
        gt = gt.rsplit("####", 1)[-1]
    gt = gt.strip().replace(",", "").replace("$", "")
    extracted = extracted.replace(",", "").replace("$", "")
    return 1.0 if extracted and extracted == gt else 0.0


def boxed_accuracy(text: str, gold: str) -> float:
    """Halo's ``accuracy_reward`` itself when ``halo`` imports (the Halo image), else the same rule on Halo's
    extractor loaded from ``$HALO_ROOT``."""
    global _ACCURACY
    if _ACCURACY is None:
        try:
            from halo.rewards.graders.verifiable import accuracy_reward

            def _acc(t: str, g: str) -> float:
                return float(accuracy_reward([t], [g])[0])
        except ImportError:
            extract = _load_extract_last_boxed(os.environ.get("HALO_ROOT", HALO_ROOT_DEFAULT))

            def _acc(t: str, g: str) -> float:
                return halo_boxed_accuracy(t, g, extract)

        _ACCURACY = _acc
    return _ACCURACY(text, gold)


def split_completion(ids: Sequence[int], decode: Callable[[list[int]], str]) -> dict[str, Any]:
    """Reasoning, answer and finish reason of one sampled completion (module rule)."""
    ids = [int(t) for t in ids]
    stopped = bool(ids) and ids[-1] in STOP_IDS
    body = ids[:-1] if stopped else ids
    finish = "stop" if stopped else "length"
    if EOC_ID in body:
        k = body.index(EOC_ID)
        think, ans = body[:k], body[k + 1 :]
        if SOC_ID in think:
            think = think[think.index(SOC_ID) + 1 :]
        reasoning = decode(think).strip()
        if reasoning.startswith("thought\n") or reasoning == "thought":
            reasoning = reasoning[len("thought") :].strip()
        return {"reasoning": reasoning, "content": decode(ans).strip(), "finish_reason": finish, "channel": "closed"}
    if SOC_ID in body:
        reasoning = decode(body[body.index(SOC_ID) + 1 :]).strip()
        if reasoning.startswith("thought"):
            reasoning = reasoning[len("thought") :].strip()
        return {"reasoning": reasoning, "content": "", "finish_reason": finish, "channel": "open"}
    return {"reasoning": None, "content": decode(body), "finish_reason": finish, "channel": "none"}


class ReplyScorer:
    """Scores one reply of one item exactly as the eval runner does (``_score_row``), plus the pass rule."""

    def __init__(self, catalog_dir: str | Path):
        self.catalogs = CatalogBundle.load_default(catalog_dir)
        self._items: dict[str, Item] = {}

    def item(self, ref: str) -> Item:
        it = self._items.get(ref)
        if it is None:
            it = Item.model_validate(json.loads(ref))
            self._items[ref] = it
        return it

    def score_reply(self, item: Item, reasoning: str | None, content: str, finish_reason: str) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": item.id,
            "task": item.task,
            "completion": content,
            "reasoning": reasoning,
            "finish_reason": finish_reason,
            "api_error": None,
        }
        try:
            res = score_item(
                item,
                content,
                catalogs=self.catalogs,
                reasoning_separated=reasoning is not None,
                truncated=finish_reason == "length",
            )
            row.update(
                score=res.score, correct=res.correct, parse_failed=res.parse_failed, scorer_error=None,
                details=res.details,
            )
        except Exception as exc:  # noqa: BLE001 - the eval books a scorer crash as a 0 row
            row.update(score=0.0, correct=False, parse_failed=False, scorer_error=f"{type(exc).__name__}: {exc}",
                       details={})
        row["passed"] = passes(row, PASS_CFG)
        return row

    def score_general(self, ref: dict[str, Any], reasoning: str | None, content: str,
                      finish_reason: str) -> dict[str, Any]:
        """A general row: its kind's rule (``general_score``) on the answer part; a reply cut at the budget scores
        0. A reply with no separated reasoning gets the eval's ``strip_reasoning`` first. It passes on reward 1
        with a stop and non-empty reasoning, as the CTI pass rule asks."""
        row: dict[str, Any] = {
            "id": ref["id"],
            "task": ref["task"],
            "completion": content,
            "reasoning": reasoning,
            "finish_reason": finish_reason,
            "api_error": None,
            "parse_failed": False,
            "details": {},
        }
        try:
            text = (content or "") if reasoning is not None else strip_reasoning(content or "")
            sc = general_score(ref, text) if finish_reason == "stop" else 0.0
            row["parse_failed"] = not text.strip()
            row.update(score=sc, correct=sc >= 1.0, scorer_error=None)
        except Exception as exc:  # noqa: BLE001 - booked as a 0 row, like the CTI path
            row.update(score=0.0, correct=False, scorer_error=f"{type(exc).__name__}: {exc}")
        row["passed"] = bool(row["correct"] and finish_reason == "stop" and (reasoning or "").strip())
        return row


METRIC_KEYS = ("pass_rate", "parse_fail_rate", "truncated_rate", "empty_answer_rate", "no_reasoning_rate",
               "scorer_error_rate", "open_channel_rate", "no_channel_rate")


class CyberCTIGrader:
    """A TRL reward function body: ``grader(prompts=..., completions=..., answer=..., completion_ids=..., **kw)``.

    Returns one score in [0, 1] per completion. Logs fixed-key batch metrics through TRL's ``log_metric`` (every
    key on every call: TRL gathers each key across ranks) and appends one JSON line per completion to
    ``<log_dir>/rewards_rank<R>.jsonl`` when ``CYBERCTI_RL_LOG_DIR`` is set.
    """

    def __init__(self, catalog_dir: str | Path, reward_mode: str = "score", tokenizer_path: str | None = None):
        if reward_mode not in ("score", "pass"):
            raise ValueError(f"reward_mode must be 'score' or 'pass', got {reward_mode!r}")
        self.scorer = ReplyScorer(catalog_dir)
        self.reward_mode = reward_mode
        self.tokenizer_path = tokenizer_path
        self._tok = None
        self._calls = 0
        self._lock = threading.Lock()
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

    def __call__(self, prompts: Sequence[Any] = (), completions: Sequence[Any] = (), **kwargs: Any) -> list[float]:
        answers = kwargs.get("answer")
        ids_list = kwargs.get("completion_ids")
        if answers is None or ids_list is None:
            raise ValueError(
                f"cybercti reward needs the 'answer' column and 'completion_ids' (got kwargs {sorted(kwargs)})"
            )
        if not (len(answers) == len(ids_list) == len(completions)):
            raise ValueError(f"length mismatch: {len(answers)} answers, {len(ids_list)} ids, {len(completions)} texts")
        with self._lock:
            self._calls += 1
            call = self._calls
        t0 = time.time()
        rows = []
        for ref, ids in zip(answers, ids_list, strict=True):
            parts = split_completion(ids, self._decode)
            gen = general_ref(ref)
            if gen is not None:
                row = self.scorer.score_general(gen, parts["reasoning"], parts["content"], parts["finish_reason"])
            else:
                item = self.scorer.item(ref)
                row = self.scorer.score_reply(item, parts["reasoning"], parts["content"], parts["finish_reason"])
            row.update(channel=parts["channel"], n_tokens=len(ids))
            rows.append(row)
        rewards = [float(r["passed"]) if self.reward_mode == "pass" else float(r["score"]) for r in rows]
        n = max(1, len(rows))
        metrics = {
            "pass_rate": sum(r["passed"] for r in rows) / n,
            "parse_fail_rate": sum(bool(r["parse_failed"]) for r in rows) / n,
            "truncated_rate": sum(r["finish_reason"] == "length" for r in rows) / n,
            "empty_answer_rate": sum(not (r["completion"] or "").strip() for r in rows) / n,
            "no_reasoning_rate": sum(not (r["reasoning"] or "").strip() for r in rows) / n,
            "scorer_error_rate": sum(r["scorer_error"] is not None for r in rows) / n,
            "open_channel_rate": sum(r["channel"] == "open" for r in rows) / n,
            "no_channel_rate": sum(r["channel"] == "none" for r in rows) / n,
        }
        log_metric = kwargs.get("log_metric")
        if callable(log_metric):
            for key in METRIC_KEYS:
                log_metric(f"cybercti/{key}", metrics[key])
        if self.log_path:
            step = getattr(kwargs.get("trainer_state"), "global_step", None)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                for r, rew in zip(rows, rewards, strict=True):
                    det = r.get("details") or {}
                    pred = det.get("pred")
                    fh.write(json.dumps({
                        "n_pred": len(pred) if isinstance(pred, list) else None,
                        "precision": det.get("precision"), "recall": det.get("recall"),
                        "call": call, "global_step": step, "id": r["id"], "task": r["task"], "reward": rew,
                        "score": r["score"], "passed": r["passed"], "parse_failed": r["parse_failed"],
                        "finish_reason": r["finish_reason"], "channel": r["channel"], "n_tokens": r["n_tokens"],
                        "reasoning_chars": len(r["reasoning"] or ""), "answer_chars": len(r["completion"] or ""),
                        "scorer_error": r["scorer_error"], "answer_head": (r["completion"] or "")[:300],
                        "scoring_s": round(time.time() - t0, 3), "ts_start": round(t0, 3),
                        "ts": round(time.time(), 3),
                    }, ensure_ascii=False) + "\n")
        return rewards
