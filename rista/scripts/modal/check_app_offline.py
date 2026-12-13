#!/usr/bin/env python
"""Import scripts/modal/halo_pipeline.py with the Modal client and list its functions, images, volumes and secrets,
without contacting Modal (run in .venv-modal on a CPU node with the network namespace cut, or at least with
MODAL_SERVER_URL pointing nowhere). Then print the local plan of a chain (no Modal call).

Usage: python scripts/modal/check_app_offline.py [--chain configs/modal/chain_rehearsal.yaml --tag x --max-steps 10]
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
import typing
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", default="configs/modal/chain_rehearsal.yaml")
    ap.add_argument("--tag", default="offline-check")
    ap.add_argument("--stages", default="")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--app", choices=("halo", "eval"), default="halo",
                    help="halo: scripts/modal/halo_pipeline.py; eval: scripts/modal/eval_pipeline.py (no chain plan)")
    a = ap.parse_args()
    import modal
    from modal._utils.async_utils import synchronizer

    fname = "halo_pipeline" if a.app == "halo" else "eval_pipeline"
    spec = importlib.util.spec_from_file_location(fname, REPO / f"scripts/modal/{fname}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    app = mod.app
    images = f"halo image {mod.HALO_IMAGE}; vllm image {mod.VLLM_IMAGE}" if a.app == "halo" else "eval image"
    print(f"modal {modal.__version__}; app {app.name}; {images}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        functions = app.registered_functions
        entrypoints = app.registered_entrypoints
    for name, fn in functions.items():
        s = synchronizer._translate_in(fn)._spec
        vols = {str(k): getattr(v, "_name", None) or type(v).__name__ for k, v in (s.volumes or {}).items()}
        secrets = [getattr(x, "_name", None) or repr(x) for x in s.secrets]
        print(f"function {name}: gpu={s.gpus} cpu={s.cpu} memory_mib={s.memory} volumes={vols} "
              f"secrets={len(secrets)} image={type(s.image).__name__}")
    print(f"local entrypoints: {sorted(entrypoints)}")
    # The Modal CLI turns entrypoint parameters into --flags; it parses only scalar types.
    smoke_flags = {"run_prepare": {"chain"},
                   "run_train_chain": {"chain", "tag", "stages", "max_steps", "run_name_suffix",
                                       "set_aside_stopped"},
                   "run_train_from_ckpt": {"run", "tag", "max_steps", "run_name_suffix", "out_suffix",
                                           "set_aside_stopped"},
                   "run_eval_ckpt": {"run_name", "ckpt", "inputs_local", "inputs_volume", "parts", "seeds", "only"}}
    for name, ep in sorted(entrypoints.items()):
        raw = synchronizer._translate_in(ep).info.raw_f
        sig = inspect.signature(raw)
        hints = typing.get_type_hints(raw)
        bad = [p for p in sig.parameters if hints.get(p) not in (str, int, float, bool)]
        print(f"entrypoint {name}{sig}")
        lacking = smoke_flags.get(name, set()) - set(sig.parameters)
        if bad or lacking:
            print(f"BAD entrypoint {name}: non-scalar {bad}, missing {sorted(lacking)}")
            return 1
    want = ({"prepare", "train_chain", "train_from_ckpt", "rl"} | ({"rl_rollout_server"} if mod.ENABLE_RL_SERVER else set())) if a.app == "halo" else {"eval_ckpt"}
    missing = want - set(functions)
    if missing:
        print(f"MISSING functions {missing}")
        return 1
    if a.app == "eval":
        print(f"timeout: eval_ckpt {mod.EVAL_TIMEOUT_S} s; tokenizer {mod.TOKENIZER_DIR}")
        print("APP CHECK PASS")
        return 0
    # timeouts are module constants passed to the decorators
    print(f"timeouts: prepare {mod.PREPARE_TIMEOUT_S} s, train_chain {mod.TRAIN_TIMEOUT_S} s, rl {mod.RL_TIMEOUT_S} s")
    sys.path.insert(0, str(REPO / "src"))
    mod._local_plan(a.chain, a.tag, a.stages, a.max_steps)
    print("APP CHECK PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
