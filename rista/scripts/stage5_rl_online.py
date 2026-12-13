#!/usr/bin/env python
"""Stage 5 RL launcher: Halo's online GRPO script with the `cybercti` reward term registered (run in the Halo image).

Halo's online arm builds its reward functions from a fixed table of term sources (accuracy, format, judge,
reward_model, whitecircle) and has no hook for a Python reward. This launcher adds one source, `cybercti`, whose
grader is `cybercti.rl_reward.CyberCTIGrader` (our eval scorer on the reply's answer), by adding it to Halo's
source and grader tables in place (the config class and the script read the same dict objects), then runs
`scripts/training/grpo/online.py` unchanged. The Halo checkout is not modified.

For SDPG, the teacher hint's `{answer}` is the plain gold of the reward_ref (`patch_sdpg_hint`), not the JSON, and each
hint is logged to `$CYBERCTI_RL_LOG_DIR/sdpg_hints_rank<R>.jsonl` (`log_sdpg_hints`).

It also writes, from rank 0, the rendered train prompts the trainer will send to vLLM
(`$CYBERCTI_RL_LOG_DIR/processed_prompts.jsonl`: item id, prompt text, prompt token ids), for the render check.

Config term:
    rewards:
      - source: cybercti
        catalog_dir: $PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs
        tokenizer_path: <base snapshot>
        reward_mode: score        # or pass (decision 1 pass rule as a 0/1 reward)
Usage (in the image, cwd /workspace = Halo checkout):
    torchrun --nproc_per_node=4 <repo>/scripts/stage5_rl_online.py <config.yaml>
"""

from __future__ import annotations

import importlib.util
import json
import os
import threading
from dataclasses import dataclass
from typing import ClassVar

from halo.rewards.graders import verifiable
from halo.rewards.terms import RewardTerm

HALO_ONLINE = "/workspace/scripts/training/grpo/online.py"


@dataclass(frozen=True, kw_only=True)
class CyberCTITerm(RewardTerm):
    """Our eval scorer's score in [0, 1] for the reply's answer (`reward_mode: score`), or the pass rule (`pass`)."""

    source: ClassVar[str] = "cybercti"

    name: str = "cybercti"
    catalog_dir: str = "$PROJECT_DIR/workspace/CyberCTI/data/raw/catalogs"
    tokenizer_path: str = (
        "$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    )
    reward_mode: str = "score"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.reward_mode not in ("score", "pass"):
            raise ValueError(f"{self.owner}: reward_mode must be 'score' or 'pass'")

    @property
    def reads_answer(self) -> bool:
        return True


@dataclass(frozen=True, kw_only=True)
class MinervaTerm(RewardTerm):
    """MINERVA's own reward (`reward_minerva`, imported from their local checkout) on the reply's final answer.
    Only for the MINERVA plain-GRPO baseline arm (`cybercti.rl_reward_minerva`)."""

    source: ClassVar[str] = "minerva"

    name: str = "minerva"
    minerva_repo: str = "$PROJECT_DIR/workspace/external/minerva_baseline/repo"
    pydeps: str = "$PROJECT_DIR/workspace/external/minerva_baseline/pydeps"
    tokenizer_path: str = (
        "$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
    )

    @property
    def reads_answer(self) -> bool:
        return True


def _grader(term: CyberCTITerm):
    from cybercti.rl_reward import CyberCTIGrader

    return CyberCTIGrader(term.catalog_dir, term.reward_mode, term.tokenizer_path)


def _minerva_grader(term: MinervaTerm):
    from cybercti.rl_reward_minerva import MinervaGrader

    return MinervaGrader(term.tokenizer_path, term.minerva_repo, term.pydeps)


def register() -> None:
    verifiable.RLVR_GRADERS[CyberCTITerm] = _grader
    verifiable.RLVR_REWARD_SOURCES[CyberCTITerm.source] = CyberCTITerm
    verifiable.RLVR_GRADERS[MinervaTerm] = _minerva_grader
    verifiable.RLVR_REWARD_SOURCES[MinervaTerm.source] = MinervaTerm


def load_online_module():
    spec = importlib.util.spec_from_file_location("halo_online_grpo", HALO_ONLINE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wrap_process_dataset(mod) -> None:
    """Dump the rendered train prompts once, from global rank 0, then return the processed splits unchanged."""
    original = mod.process_dataset

    def process_dataset(args, tokenizer, ds):
        out = original(args, tokenizer, ds)
        log_dir = os.environ.get("CYBERCTI_RL_LOG_DIR")
        if log_dir and os.environ.get("RANK", "0") == "0" and "train" in out:
            # A processor wraps the tokenizer for a multimodal checkpoint; its positional argument is images.
            tok = getattr(tokenizer, "tokenizer", tokenizer)
            try:
                os.makedirs(log_dir, exist_ok=True)
                with open(os.path.join(log_dir, "processed_prompts.jsonl"), "w", encoding="utf-8") as fh:
                    for row in out["train"]:
                        ref = json.loads(row["answer"])
                        ids = tok(text=row["prompt"], add_special_tokens=False)["input_ids"]
                        fh.write(json.dumps({"id": ref["id"], "task": ref["task"], "prompt": row["prompt"],
                                             "n_tokens": len(ids), "input_ids": ids}) + "\n")
            except Exception as exc:  # noqa: BLE001 - the dump is a check, never a reason to stop the run
                print(f"[stage5_rl_online] prompt dump failed: {type(exc).__name__}: {exc}", flush=True)
        return out

    mod.process_dataset = process_dataset


def log_sdpg_hints(sdpg_module, path: str) -> None:
    """Record every teacher hint the SDPG trainer builds (one line per rollout row: the row's id and task from the
    reward_ref, whether a hint was made, its text cut to 400 characters), so a run shows what the teacher saw.
    Only the SDPG trainer calls `privileged_hint`, so a GRPO run writes nothing. A failed write never stops the run."""
    inner = sdpg_module.privileged_hint
    lock = threading.Lock()
    state = {"n": 0}

    def privileged_hint(template: str, **slots):
        hint = inner(template, **slots)
        try:
            raw = slots.get("answer")
            try:
                ref = json.loads(raw) if isinstance(raw, str) else {}
            except ValueError:
                ref = {}
            with lock:
                state["n"] += 1
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"call": state["n"], "id": ref.get("id"), "task": ref.get("task"),
                                         "kind": ref.get("kind"), "has_hint": hint is not None,
                                         "hint": None if hint is None else hint[:400]}, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001 - the log is a check, never a reason to stop the run
            print(f"[stage5_rl_online] hint log failed: {type(exc).__name__}: {exc}", flush=True)
        return hint

    privileged_hint._cybercti_hint = True
    sdpg_module.privileged_hint = privileged_hint


def patch_sdpg_hint() -> None:
    """SDPG fills its teacher hint from the answer column, which here is the whole reward_ref JSON. Rebind the SDPG
    trainer module's `privileged_hint` so `{answer}` gets the plain gold (`cybercti.rl_reward.sdpg_hint_answer`).
    With CYBERCTI_RL_LOG_DIR set, each hint is also logged to `sdpg_hints_rank<R>.jsonl` there."""
    from halo.trainers.distillation import sdpg

    from cybercti.rl_reward import patch_sdpg_hint as patch

    patch(sdpg)
    log_dir = os.environ.get("CYBERCTI_RL_LOG_DIR")
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        log_sdpg_hints(sdpg, os.path.join(log_dir, f"sdpg_hints_rank{os.environ.get('RANK', '0')}.jsonl"))


def main() -> None:
    register()
    patch_sdpg_hint()
    mod = load_online_module()
    wrap_process_dataset(mod)
    mod.with_distributed_teardown(mod.main)()


if __name__ == "__main__":
    main()
