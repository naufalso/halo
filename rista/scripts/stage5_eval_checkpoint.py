"""Stage 5 dev-set evaluation of a Gemma 4 26B-A4B checkpoint (LoRA adapter or full).

Subcommands, run by scripts/slurm/stage5_eval_checkpoint.sbatch inside one GPU job:

  prepare     Check the Stage 3 dev files against data/manifests/datasets.yaml, write a
              seeded per-task capped subset (cybercti.eval.subsets rank rule) and, if asked,
              a fixed slice of the Stage 2 general and safety benchmarks; record git commit,
              checkpoint path and adapter hashes in run_meta.json.
  patch-lora  Copy a PEFT LoRA adapter so that vLLM applies it like transformers does
              (see the note below); optionally scale lora_B (route check only).
  merge       Fold a LoRA adapter into the base weights (W += alpha/r * B @ A) without peft,
              writing a full checkpoint directory; --check-only maps keys and shapes only.
  logprobs    Prompt logprobs of fixed texts from a running server, for the route check.
  compare-logprobs
              Compare logprob files from `logprobs` against a reference model.
  report      Per-task scores, mean over tasks, parse-failure and truncation rates, and a
              paired comparison against a reference run made with the same settings.

Why patch-lora exists: Gemma 4 26B-A4B sets `attention_k_eq_v`. Its full-attention layers
(5, 11, 17, 23, 29) have no v_proj; transformers feeds the k_proj output, LoRA delta
included, to V. vLLM 0.32 packs q/k/v into one qkv_proj and copies the base K weights into
the V slot, but its LoRA loader puts the k_proj delta into the K slot only. Unpatched, the
served model differs from the trained one on those layers without any error. The patched
copy adds v_proj LoRA tensors equal to the k_proj ones on exactly those layers.

Only stdlib is imported at module level; subcommands import what they need, so prepare and
report run in the main .venv and patch-lora and merge in .venv-vllm (torch, safetensors).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
MAIN_REPO = Path("$PROJECT_DIR/workspace/CyberCTI")
CUTOFF = "2025-07-01"
DEV_DIR = MAIN_REPO / "data/processed/stage3" / CUTOFF / "tasks"
DEV_REL = f"data/processed/stage3/{CUTOFF}/tasks"
BENCH_DIR = MAIN_REPO / "data/processed/benchmarks"
GENERAL = ("ifeval", "mmlu_pro", "math500", "bfcl", "refusal_set")
# MINERVA Table 1 suite, the part we have processed (LANCE, ElasticRule and SOCEval missing).
T1 = ("athenabench_ckt", "cybermetric_500", "athenabench_rcm", "athenabench_vsp",
      "athenabench_ate", "athenabench_rms", "aptner_ner", "annoctr_ner", "azerg_ner")
# Extra CTI suite: CTIBench and AthenaBench TAA (MINERVA has no TAA column).
CTI = ("ctibench_mcq", "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa",
       "athenabench_taa")
EXT_SEED = 42  # fixed, like GENERAL_SEED
MINERVA_ITEMS = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval/_minerva/items.jsonl")
PARTS = ("dev", "general", "t1", "cti", "minerva", "stix", "test", "final", "test19", "mmlu_full")
# Final full-set suite: every item of the 20 external benchmarks plus the Sigma test files (t10, t11).
FINAL_EXTRA = ("sigmahq_t10_test", "sigmahq_t11_test")
# The one-shot Stage 3 TEST split: only these two tasks, every item, and a part of its own
# (never combined with other parts). The dev guards below stay in place.
TEST_TASKS = tuple(f"t{n:02d}" for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 16, 17, 18, 19))
TEST_ALL_ITEMS = ("t13", "t14")  # every item; the other tasks are capped like dev (--cap, seed)
# MINERVA's AnnoCTR and AZERG columns: four AZERG-format subtasks (scripts/build_azerg_stix_eval.py).
STIX_ITEMS = Path("$PROJECT_DIR/workspace/CyberCTI-stage4/outputs/stage5/eval/_data/azerg_stix/processed/stix_items.jsonl")
STAGE2_SLICE = REPO / "configs/subsets/all_cap500_seed42.json"
# Full MMLU-Pro test split (scripts/build_mmlu_pro_full.py): the items file lives outside git; this
# committed manifest holds its path and sha256, checked before the file is scored (PARTS=mmlu_full).
# MMLU_FULL_MANIFEST (env) points the part at another manifest, e.g. a retry file of timed-out items.
MMLU_FULL_MANIFEST = Path(os.environ.get("MMLU_FULL_MANIFEST") or REPO / "configs/eval/mmlu_pro_full.manifest.json")
GENERAL_SEED = 42  # fixed: the slice must stay inside Stage 2's cap500 seed-42 picks
BASE_ID = "google/gemma-4-26B-A4B-it"
BASE_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
BASE_SNAPSHOT = Path(
    f"$PROJECT_DIR/hf_home/hub/models--google--gemma-4-26B-A4B-it/snapshots/{BASE_REV}"
)
LORA_PREFIX = "base_model.model."
LORA_KEY = re.compile(r"^(?P<mod>.+)\.lora_(?P<ab>[AB])\.weight$")
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- prepare


def _manifest_hashes(path: Path) -> dict[str, str]:
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {
        str(e["local_path"]): str(e["sha256"])
        for e in raw.get("datasets", []) or []
        if isinstance(e, dict) and e.get("local_path") and e.get("sha256")
    }


def dev_files() -> list[Path]:
    files = sorted(DEV_DIR.glob("t*_dev.clean.jsonl"))
    if not files:
        raise SystemExit(f"no dev files in {DEV_DIR}")
    for f in files:
        if "_test" in f.name or not f.name.endswith("_dev.clean.jsonl"):
            raise SystemExit(f"refusing non-dev file {f}")
    return files


def test_files() -> list[Path]:
    files = [DEV_DIR / f"{t}_test.jsonl" for t in TEST_TASKS]
    for f in files:
        if not f.exists():
            raise SystemExit(f"missing test file {f}")
    return files


def checkpoint_record(ckpt: str | None, kind: str, model_id: str | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"kind": kind, "path": ckpt}
    if kind == "base":
        rec.update(model=model_id or BASE_ID, revision=None if model_id else BASE_REV)
        return rec
    path = Path(str(ckpt))
    if not path.is_dir():
        raise SystemExit(f"checkpoint {path} is not a directory")
    if kind == "lora":
        cfg = path / "adapter_config.json"
        weights = path / "adapter_model.safetensors"
        rec["adapter_config_sha256"] = sha256_file(cfg)
        rec["adapter_model_sha256"] = sha256_file(weights)
        rec["adapter_config"] = {
            k: v
            for k, v in json.loads(cfg.read_text()).items()
            if k in ("r", "lora_alpha", "target_modules", "use_rslora", "use_dora", "peft_version",
                     "base_model_name_or_path", "modules_to_save", "bias")
        }
    else:
        for name in ("config.json", "model.safetensors.index.json"):
            if (path / name).exists():
                rec[f"{name}_sha256"] = sha256_file(path / name)
        rec["weight_files"] = {
            p.name: p.stat().st_size for p in sorted(path.glob("*.safetensors"))
        }
    trainer_state = path / "trainer_state.json"
    if trainer_state.exists():
        rec["trainer_state_sha256"] = sha256_file(trainer_state)
        state = json.loads(trainer_state.read_text())
        rec["global_step"] = state.get("global_step")
    return rec


def _check_general_slice(manifest: dict[str, Any]) -> None:
    """Every picked general item must be in the Stage 2 cap500 seed-42 slice of the same file."""
    stage2 = {e["benchmark"]: e for e in json.loads(STAGE2_SLICE.read_text())["benchmarks"]}
    for e in manifest["benchmarks"]:
        ref = stage2.get(e["benchmark"])
        if ref is None:
            raise SystemExit(f"{e['benchmark']} is not in {STAGE2_SLICE.name}")
        if ref["source_sha256"] != e["source_sha256"]:
            raise SystemExit(f"{e['benchmark']}: file differs from the Stage 2 slice source")
        if ref["subset_ids"] is not None:
            picked = set(e["subset_ids"] or [])
            if not picked <= set(ref["subset_ids"]):
                raise SystemExit(f"{e['benchmark']}: pick leaves the Stage 2 slice")


def window(man: dict[str, Any], skip: int, cap: int, seed: int, exclude: set[str]) -> dict[str, Any]:
    """Confirmation sample. ``man`` comes from a build that kept every item. Per file, rank the
    items by the same sha256 rule, drop the first ``skip`` (the selection set, i.e. the cap-skip
    pick), drop the ids in ``exclude`` (overlap lists), and keep the next ``cap``. Rewrites the
    subset files (source order) and their manifest entries, and counts the kept items that lie
    inside the Stage 2 cap500 slice."""
    stage2 = {e["benchmark"]: e for e in json.loads(STAGE2_SLICE.read_text())["benchmarks"]}

    def rank(k: tuple[str, str]) -> str:
        return hashlib.sha256(f"{seed}:{k[0]}:{k[1]}".encode()).hexdigest()

    for e in man["benchmarks"]:
        raw = [ln for ln in Path(e["source"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [(ln, json.loads(ln)) for ln in raw]
        ranked = sorted(((str(r["task"]), str(r["id"])) for _, r in rows), key=rank)
        rest = ranked[skip:]
        cand = [k for k in rest if k[1] not in exclude]
        win = set(cand[:cap])
        kept = [(ln, r) for ln, r in rows if (str(r["task"]), str(r["id"])) in win]
        sub = Path(e["subset"])
        ids = [r["id"] for _, r in kept]
        if kept:
            sub.write_text("\n".join(ln for ln, _ in kept) + "\n", encoding="utf-8")
        else:
            sub.unlink(missing_ok=True)
        s2 = (stage2.get(e["benchmark"]) or {}).get("subset_ids")
        e.update({"subset_rows": len(kept), "subset_sha256": sha256_file(sub) if kept else None,
                  "subset_ids": ids, "selection_rows": min(skip, len(ranked)),
                  "excluded_overlap": len(rest) - len(cand),
                  "in_stage2_slice": len(ids) if s2 is None else len(set(ids) & set(s2))})
    man["rule"] += (f"; confirmation window: drop the first {skip} (the selection set) and the "
                    f"overlap ids, keep the next {cap}")
    man["cap"], man["skip"] = cap, skip
    man["benchmarks"] = [e for e in man["benchmarks"] if e["subset_rows"]]
    if man["benchmarks"]:
        (Path(man["benchmarks"][0]["subset"]).parents[1] / "manifest.json").write_text(
            json.dumps(man, indent=2) + "\n", encoding="utf-8")
    return man


def cmd_prepare(args: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "src"))
    from cybercti.eval.subsets import build
    from cybercti.provenance import code_fingerprint, git_info

    out: Path = args.out
    if (out / "run_meta.json").exists():
        raise SystemExit(f"{out} already holds a run; pick a new RUN_NAME")
    parts = [p for p in args.parts.split(",") if p]
    exclude: set[str] = set()
    for p in args.exclude:  # overlap lists (one id per line, # comments), confirmation windows only
        exclude |= {ln.strip() for ln in Path(p).read_text().splitlines() if ln.strip() and not ln.startswith("#")}
    if not parts or set(parts) - set(PARTS):
        raise SystemExit(f"--parts must be a subset of {','.join(PARTS)}")
    dev = None
    dev_hashes = {}
    files: list[Path] = []
    test = None
    test_hashes: dict[str, str] = {}
    final = None
    if "final" in parts:
        if parts != ["final"]:
            raise SystemExit("the final part runs alone")
        names = (*T1, *CTI, *GENERAL, *FINAL_EXTRA)
        # CTI lists athenabench_taa and ctibench_taa too: 20 external benchmarks plus t10, t11.
        final = build(",".join(str(BENCH_DIR / f"{b}.jsonl") for b in names), cap=10**7,
                      seed=EXT_SEED, out_dir=out / "inputs/final")
        shutil.rmtree(out / "inputs/final/rest", ignore_errors=True)
        (out / "inputs/final_benchmarks.txt").write_text(
            ",".join(e["subset"] for e in final["benchmarks"]) + "\n")
    mmlu_full = None
    if "mmlu_full" in parts:
        if parts != ["mmlu_full"]:
            raise SystemExit("the mmlu_full part runs alone")
        mf = json.loads(MMLU_FULL_MANIFEST.read_text())
        src = Path(mf["path"])
        if sha256_file(src) != mf["sha256"]:
            raise SystemExit(f"{src}: sha256 does not match {MMLU_FULL_MANIFEST}")
        man = build(str(src), cap=10**7, seed=EXT_SEED, out_dir=out / "inputs/mmlu_full")
        shutil.rmtree(out / "inputs/mmlu_full/rest", ignore_errors=True)
        (out / "inputs/mmlu_full_benchmarks.txt").write_text(
            ",".join(e["subset"] for e in man["benchmarks"]) + "\n")
        mmlu_full = {"items": str(src), "items_sha256": mf["sha256"], "manifest": str(MMLU_FULL_MANIFEST),
                     "rows": sum(e["subset_rows"] for e in man["benchmarks"])}
    test19 = None
    if "test19" in parts:
        # stage3_test_cap300: the Stage 3 frozen test split for all 19 tasks, at most 300 items per task, in the
        # same rank order as the R9 test run (t01 to t09, t12, t15 to t19 are identical to that run's subset;
        # t13 and t14 are capped here, their first 300 by the same ranking; t10 and t11 are the Sigma test files).
        expected = _manifest_hashes(REPO / "data/manifests/datasets.yaml")
        for f in test_files():
            sha = sha256_file(f)
            want = expected.get(f"{DEV_REL}/{f.name}")
            if want is None or sha != want:
                raise SystemExit(f"{f.name}: sha256 {sha} does not match the manifest ({want})")
        files = [*test_files(), *(BENCH_DIR / f"{b}.jsonl" for b in FINAL_EXTRA)]
        test19 = build(",".join(str(f) for f in files), cap=300, seed=EXT_SEED, out_dir=out / "inputs/test19")
        shutil.rmtree(out / "inputs/test19/rest", ignore_errors=True)
        (out / "inputs/test19_benchmarks.txt").write_text(
            ",".join(e["subset"] for e in test19["benchmarks"]) + "\n")
    if "test" in parts:
        if parts != ["test"]:
            raise SystemExit("the test part runs alone (one shot); do not combine it with other parts")
        # One shot per checkpoint: the ledger sits next to the run directories.
        ledger = out.parent / "_test_ledger.jsonl"
        who = args.ckpt or f"{args.kind}:{BASE_ID}"
        if json.loads(args.settings or "{}").get("thinking") == "off":
            who += ":thinking-off"  # the same checkpoint may run once per mode
        # TEST_SEED_OF=<first run name>: a later seed of the same shot (same checkpoint, same mode)
        lines = ledger.read_text().splitlines() if ledger.exists() else []
        seed_of = os.environ.get("TEST_SEED_OF", "")
        cont = bool(seed_of) and any(json.loads(ln)["model"] == who and json.loads(ln)["run"] == seed_of
                                     for ln in lines if ln.strip())
        if not cont and ledger.exists() and any(json.loads(ln)["model"] == who
                                   for ln in ledger.read_text().splitlines() if ln.strip()):
            raise SystemExit(f"{who} already ran the test split (see {ledger}); it is run once")
        expected = _manifest_hashes(REPO / "data/manifests/datasets.yaml")
        tfiles = test_files()
        for f in tfiles:
            sha = sha256_file(f)
            want = expected.get(f"{DEV_REL}/{f.name}")
            if want is None or sha != want:
                raise SystemExit(f"{f.name}: sha256 {sha} does not match the manifest ({want})")
            test_hashes[f.name] = sha
        whole = [f for f in tfiles if f.name.split("_")[0] in TEST_ALL_ITEMS]
        capped = [f for f in tfiles if f not in whole]
        test = {"benchmarks": []}
        for sub, group, cap in (("test", capped, args.cap), ("test_all", whole, 10**7)):
            part = build(",".join(str(f) for f in group), cap=cap, seed=args.seed,
                         out_dir=out / "inputs" / sub)
            shutil.rmtree(out / "inputs" / sub / "rest", ignore_errors=True)
            test["benchmarks"] += part["benchmarks"]
        (out / "inputs/test_benchmarks.txt").write_text(
            ",".join(e["subset"] for e in test["benchmarks"]) + "\n")
        with (open(os.devnull, "w") if cont else ledger.open("a", encoding="utf-8")) as fh:
            fh.write(json.dumps({"model": who, "run": out.name, "files": test_hashes}) + "\n")
    if "dev" in parts:
        expected = _manifest_hashes(REPO / "data/manifests/datasets.yaml")
        files = dev_files()
        for f in files:
            sha = sha256_file(f)
            want = expected.get(f"{DEV_REL}/{f.name}")
            if want is None or sha != want:
                raise SystemExit(f"{f.name}: sha256 {sha} does not match the manifest ({want})")
            dev_hashes[f.name] = sha
        dev = build(",".join(str(f) for f in files), cap=args.cap, seed=args.seed,
                    out_dir=out / "inputs/dev")
        shutil.rmtree(out / "inputs/dev/rest", ignore_errors=True)
        dev_paths = [e["subset"] for e in dev["benchmarks"]]
        (out / "inputs/dev_benchmarks.txt").write_text(",".join(dev_paths) + "\n")

    ext: dict[str, Any] = {}
    for part, names in (("t1", T1), ("cti", CTI)):
        if part not in parts:
            continue
        if not 0 < args.ext_cap <= 500 or args.ext_skip < 0:
            raise SystemExit("--ext-cap must be 1 to 500 (the Stage 2 slice), --ext-skip at least 0")
        man = build(",".join(str(BENCH_DIR / f"{b}.jsonl") for b in names),
                    cap=10**7 if args.ext_skip else args.ext_cap, seed=EXT_SEED,
                    out_dir=out / f"inputs/{part}")
        shutil.rmtree(out / f"inputs/{part}/rest", ignore_errors=True)
        if args.ext_skip:
            man = window(man, args.ext_skip, args.ext_cap, EXT_SEED, exclude)
        else:
            _check_general_slice(man)
        (out / f"inputs/{part}_benchmarks.txt").write_text(
            ",".join(e["subset"] for e in man["benchmarks"]) + "\n")
        ext[part] = {
            "cap": args.ext_cap, "seed": EXT_SEED, "skip": args.ext_skip,
            "exclude": {p: sha256_file(Path(p)) for p in args.exclude} if args.ext_skip else {},
            "excluded_overlap": {e["benchmark"]: e.get("excluded_overlap") for e in man["benchmarks"]},
            "in_stage2_slice": {e["benchmark"]: e.get("in_stage2_slice") for e in man["benchmarks"]},
            "subset_sha256": {e["benchmark"]: e["subset_sha256"] for e in man["benchmarks"]},
            "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]] for e in man["benchmarks"]},
        }
    if "stix" in parts:
        sx = Path(args.stix_items)
        if not sx.exists():
            raise SystemExit(f"{sx} missing; run scripts/build_azerg_stix_eval.py first")
        n = sum(1 for ln in sx.open(encoding="utf-8") if ln.strip())
        ext["stix"] = {"items": str(sx), "items_sha256": sha256_file(sx), "rows": n}
    if "minerva" in parts:
        items = Path(args.minerva_items)
        if not items.exists():
            raise SystemExit(f"{items} missing; run stage5_minerva_eval.py convert first")
        n = sum(1 for ln in items.open(encoding="utf-8") if ln.strip())
        ext["minerva"] = {"items": str(items), "items_sha256": sha256_file(items), "rows": n}

    general = None
    if "general" in parts and args.general_cap > 0:
        if args.general_cap > 500:
            raise SystemExit("--general-cap must be at most 500 (the Stage 2 slice)")
        general = build(",".join(str(BENCH_DIR / f"{b}.jsonl") for b in GENERAL),
                        cap=10**7 if args.general_skip else args.general_cap, seed=GENERAL_SEED,
                        out_dir=out / "inputs/general")
        shutil.rmtree(out / "inputs/general/rest", ignore_errors=True)
        if args.general_skip:
            general = window(general, args.general_skip, args.general_cap, GENERAL_SEED, exclude)
        else:
            _check_general_slice(general)
        (out / "inputs/general_benchmarks.txt").write_text(
            ",".join(e["subset"] for e in general["benchmarks"]) + "\n"
        )

    commit, dirty = git_info()
    meta = {
        "git_commit": commit,
        "git_dirty": dirty,
        "git_code_fingerprint": code_fingerprint(),
        "seed": args.seed,
        "checkpoint": checkpoint_record(args.ckpt, args.kind, args.model_id),
        "base_model": {"id": BASE_ID, "revision": BASE_REV},
        "settings": json.loads(args.settings) if args.settings else {},
        "parts": parts,
        "dev": None if dev is None else {
            "cap": args.cap,
            "seed": args.seed,
            "source_sha256": dev_hashes,
            "subset_sha256": {e["benchmark"]: e["subset_sha256"] for e in dev["benchmarks"]},
            "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]] for e in dev["benchmarks"]},
        },
        "final": None if final is None else {
            "split": "every item of 20 external benchmarks plus sigmahq t10, t11 test files",
            "subset_sha256": {e["benchmark"]: e["subset_sha256"] for e in final["benchmarks"]},
            "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]] for e in final["benchmarks"]},
        },
        "mmlu_full": mmlu_full,
        "test19": None if test19 is None else {
            "split": "stage3 test, all 19 tasks, cap 300 per task (t10, t11 from the Sigma test files)",
            "subset_sha256": {e["benchmark"]: e["subset_sha256"] for e in test19["benchmarks"]},
            "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]] for e in test19["benchmarks"]},
        },
        "test": None if test is None else {
            "split": "stage3 test: t13 and t14 every item, other tasks capped (cap, seed)",
            "cap": args.cap,
            "seed": args.seed,
            "source_sha256": test_hashes,
            "subset_sha256": {e["benchmark"]: e["subset_sha256"] for e in test["benchmarks"]},
            "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]] for e in test["benchmarks"]},
        },
        "general": None if general is None else {
            "cap": args.general_cap,
            "skip": args.general_skip,
            "seed": GENERAL_SEED,
            "subset_sha256": {e["benchmark"]: e["subset_sha256"] for e in general["benchmarks"]},
            "rows": {e["benchmark"]: [e["subset_rows"], e["rows"]] for e in general["benchmarks"]},
        },
        **{p: ext.get(p) for p in ("t1", "cti", "minerva", "stix")},
    }
    write_json(out / "run_meta.json", meta)
    n_dev = sum(e["subset_rows"] for e in dev["benchmarks"]) if dev else 0
    n_gen = sum(e["subset_rows"] for e in general["benchmarks"]) if general else 0
    n_ext = {p: (sum(r[0] for r in v["rows"].values()) if "rows" in v and isinstance(v["rows"], dict)
                 else v.get("rows")) for p, v in ext.items()}
    print(f"parts {parts}; dev items {n_dev} in {len(files)} tasks; general items {n_gen}; "
          f"external {n_ext}; commit {commit[:7]} dirty={dirty}")


# ------------------------------------------------------------------------ LoRA tools


def _text_config(base: Path) -> dict[str, Any]:
    cfg = json.loads((base / "config.json").read_text())
    return cfg.get("text_config", cfg)


def k_eq_v_layers(base: Path) -> list[int]:
    """Layers whose V is the k_proj output (transformers Gemma4 `use_alternative_attention`)."""
    tc = _text_config(base)
    if not tc.get("attention_k_eq_v"):
        return []
    n = int(tc["num_hidden_layers"]) - int(tc.get("num_kv_shared_layers") or 0)
    return [i for i, t in enumerate(tc["layer_types"][:n]) if t != "sliding_attention"]


def _load_adapter(adapter: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    from safetensors.torch import load_file

    cfg = json.loads((adapter / "adapter_config.json").read_text())
    problems = []
    if cfg.get("peft_type") != "LORA":
        problems.append(f"peft_type {cfg.get('peft_type')}")
    for flag in ("use_dora", "lora_bias"):
        if cfg.get(flag):
            problems.append(flag)
    if cfg.get("bias", "none") != "none" or cfg.get("modules_to_save"):
        problems.append("bias or modules_to_save")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        problems.append("rank_pattern/alpha_pattern")
    targets = cfg["target_modules"]
    targets = [targets] if isinstance(targets, str) else list(targets)
    if not set(targets) <= set(PROJ):
        problems.append(f"target_modules {targets} beyond {PROJ}")
    if problems:
        raise SystemExit(f"unsupported adapter config: {problems}")
    return cfg, load_file(str(adapter / "adapter_model.safetensors"))


def _pairs(tensors: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """{module path without 'base_model.model.': {'A': tensor, 'B': tensor}}"""
    pairs: dict[str, dict[str, Any]] = defaultdict(dict)
    for key, t in tensors.items():
        m = LORA_KEY.match(key)
        if not m or not key.startswith(LORA_PREFIX):
            raise SystemExit(f"unexpected adapter tensor {key}")
        pairs[m["mod"][len(LORA_PREFIX):]][m["ab"]] = t
    broken = [k for k, v in pairs.items() if set(v) != {"A", "B"}]
    if broken:
        raise SystemExit(f"LoRA modules without both A and B: {broken[:3]}")
    return pairs


def cmd_patch_lora(args: argparse.Namespace) -> None:
    from safetensors.torch import save_file

    cfg, tensors = _load_adapter(args.adapter)
    pairs = _pairs(tensors)
    layers = k_eq_v_layers(args.base) if not args.no_kv_patch else []
    added = []
    for i in layers:
        hits = [m for m in pairs if re.search(rf"\.layers\.{i}\.self_attn\.k_proj$", m)]
        if len(hits) > 1:
            raise SystemExit(f"layer {i}: several k_proj modules {hits}")
        for kmod in hits:
            vmod = kmod[: -len("k_proj")] + "v_proj"
            if vmod in pairs:
                raise SystemExit(f"{vmod} has LoRA weights, but layer {i} has no v_proj in "
                                 "transformers; refusing to guess")
            for ab in ("A", "B"):
                tensors[f"{LORA_PREFIX}{vmod}.lora_{ab}.weight"] = (
                    pairs[kmod][ab].clone().contiguous())
            added.append(vmod)
    if args.scale_b != 1.0:
        for key in list(tensors):
            if key.endswith(".lora_B.weight"):
                tensors[key] = (tensors[key].float() * args.scale_b).to(tensors[key].dtype)
    targets = cfg["target_modules"]
    targets = [targets] if isinstance(targets, str) else list(targets)
    if added and "v_proj" not in targets:
        cfg["target_modules"] = sorted({*targets, "v_proj"})
    args.out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.out / "adapter_model.safetensors"), metadata={"format": "pt"})
    write_json(args.out / "adapter_config.json", cfg)
    info = {
        "source": str(args.adapter),
        "source_adapter_config_sha256": sha256_file(args.adapter / "adapter_config.json"),
        "source_adapter_model_sha256": sha256_file(args.adapter / "adapter_model.safetensors"),
        "k_eq_v_layers": layers,
        "v_proj_added": added,
        "scale_b": args.scale_b,
        "out_adapter_model_sha256": sha256_file(args.out / "adapter_model.safetensors"),
    }
    write_json(args.out / "patch_info.json", info)
    print(f"patched adapter in {args.out}: {len(added)} v_proj modules added on layers "
          f"{layers}, lora_B scale {args.scale_b}")


def cmd_merge(args: argparse.Namespace) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    cfg, tensors = _load_adapter(args.adapter)
    pairs = _pairs(tensors)
    r = int(cfg["r"])
    scale = float(cfg["lora_alpha"]) / (math.sqrt(r) if cfg.get("use_rslora") else r)
    scale *= args.scale_b
    index = json.loads((args.base / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    targets = {f"{mod}.weight": mod for mod in pairs}
    missing = sorted(k for k in targets if k not in weight_map)
    if missing:
        raise SystemExit(f"{len(missing)} LoRA modules have no base weight, e.g. {missing[:3]}")
    by_file: dict[str, list[str]] = defaultdict(list)
    for key, fname in weight_map.items():
        by_file[fname].append(key)
    # Shapes first: a mismatch should fail before any large read or write.
    for fname, keys in by_file.items():
        with safe_open(str(args.base / fname), framework="pt") as fh:
            for key in keys:
                if key in targets:
                    p = pairs[targets[key]]
                    shape = tuple(fh.get_slice(key).get_shape())
                    want = (p["B"].shape[0], p["A"].shape[1])
                    if shape != want or p["A"].shape[0] != r or p["B"].shape[1] != r:
                        raise SystemExit(f"{key}: base {shape}, LoRA B@A {want}")
    print(f"merge plan: {len(targets)} modules, scale {scale}, all keys and shapes match")
    if args.check_only:
        return
    need = sum((args.base / f).stat().st_size for f in by_file)
    args.out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.out).free
    if free < need * 1.05:
        raise SystemExit(f"{args.out}: {free / 1e9:.1f} GB free, need {need / 1e9:.1f} GB")
    shard_limit = int(args.shard_gb * 1e9)
    new_map: dict[str, str] = {}
    shard: dict[str, Any] = {}
    size = 0
    shard_names: list[str] = []
    done: set[str] = set()

    def flush() -> None:
        nonlocal shard, size
        if not shard:
            return
        name = f"model-merged-{len(shard_names) + 1:05d}.safetensors"
        save_file(shard, str(args.out / name), metadata={"format": "pt"})
        shard_names.append(name)
        for k in shard:
            new_map[k] = name
        shard, size = {}, 0

    for fname in sorted(by_file):
        with safe_open(str(args.base / fname), framework="pt") as fh:
            for key in sorted(by_file[fname]):
                t = fh.get_tensor(key)
                if key in targets:
                    p = pairs[targets[key]]
                    delta = (p["B"].float() @ p["A"].float()) * scale
                    t = (t.float() + delta).to(t.dtype)
                    done.add(key)
                shard[key] = t.contiguous()
                size += t.numel() * t.element_size()
                if size >= shard_limit:
                    flush()
    flush()
    if done != set(targets):
        raise SystemExit(f"merged {len(done)} of {len(targets)} modules")
    total = sum((args.out / n).stat().st_size for n in shard_names)
    write_json(args.out / "model.safetensors.index.json",
               {"metadata": {"total_size": total}, "weight_map": dict(sorted(new_map.items()))})
    for f in args.base.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != (
                "model.safetensors.index.json"):
            shutil.copy2(f, args.out / f.name)
    write_json(args.out / "merge_info.json", {
        "base": str(args.base),
        "adapter": str(args.adapter),
        "adapter_config_sha256": sha256_file(args.adapter / "adapter_config.json"),
        "adapter_model_sha256": sha256_file(args.adapter / "adapter_model.safetensors"),
        "scale": scale,
        "scale_b": args.scale_b,
        "modules": len(done),
        "torch": torch.__version__,
    })
    print(f"merged {len(done)} modules into {args.out} ({total / 1e9:.1f} GB, "
          f"{len(shard_names)} shards)")


# ------------------------------------------------------------------- route check


def _post(url: str, body: dict[str, Any]) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read())


def check_texts(dev_dir: Path, per_task: int, max_chars: int) -> list[dict[str, str]]:
    """Fixed texts: each item's system and user turns plus its gold answer, from dev files."""
    texts = []
    for f in sorted(dev_dir.glob("t*_dev.clean.jsonl")):
        if "_test" in f.name:
            raise SystemExit(f"refusing {f}")
        with f.open(encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                if n >= per_task:
                    break
                row = json.loads(line)
                turns = "\n\n".join(m["content"] for m in row["prompt"])
                answer = json.dumps(row.get("answer"), ensure_ascii=False)
                texts.append({"id": row["id"], "text": (turns[: max_chars] + "\n\n" + answer)})
    return texts


def cmd_render_sft(args: argparse.Namespace) -> None:
    """Render SFT rows with the hub chat template (thinking on, reasoning in the thought
    channel) and record where the assistant span starts, for in-format logprob checks."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.base))
    rows = [json.loads(ln) for ln in args.sft.read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    # One row per task first, then file order, so the texts cover the task mix.
    seen: set[str] = set()
    order = [i for i, r in enumerate(rows)
             if not (r.get("task") in seen or seen.add(r.get("task")))]
    order += [i for i in range(len(rows)) if i not in order]
    ids, tokens, starts = [], [], []
    for i in order:
        msgs = rows[i]["messages"]
        if msgs[-1]["role"] != "assistant":
            continue
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=True)
        full = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=True)
        if not full.startswith(prompt) or "<|channel>thought\n" not in full[len(prompt):]:
            raise SystemExit(f"row {i}: assistant render does not extend the prompt with a "
                             "thought channel")
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        if f_ids[: len(p_ids)] != p_ids:
            raise SystemExit(f"row {i}: prompt tokens are not a prefix of the full render")
        if len(f_ids) > args.max_tokens:
            continue
        ids.append(str(rows[i].get("id", i)))
        tokens.append(f_ids)
        starts.append(len(p_ids))
        if len(ids) == args.n:
            break
    span = sum(len(t) - s for t, s in zip(tokens, starts, strict=True))
    write_json(args.out, {"source": str(args.sft), "source_sha256": sha256_file(args.sft),
                          "ids": ids, "tokens": tokens, "score_from": starts,
                          "example": tok.decode(tokens[0][starts[0] - 8: starts[0] + 40])})
    print(f"rendered {len(ids)} rows, {span} assistant tokens (max_tokens {args.max_tokens})")


def cmd_logprobs(args: argparse.Namespace) -> None:
    models = args.models.split(",")
    score_from = None
    if args.tokens_file:
        rendered = json.loads(args.tokens_file.read_text())
        text_ids, token_ids, score_from = (rendered["ids"], rendered["tokens"],
                                           rendered["score_from"])
    else:
        texts = check_texts(args.dev_dir, args.per_task, args.max_chars)
        text_ids = [t["id"] for t in texts]
        token_ids = [
            _post(f"{args.base_url}/tokenize", {"model": models[0], "prompt": t["text"]})[
                "tokens"]
            for t in texts
        ]
    out: dict[str, Any] = {"models": {}, "ids": text_ids, "tokens": token_ids,
                           "score_from": score_from}
    for model in models:
        rows = []
        for ids in token_ids:
            resp = _post(f"{args.base_url}/v1/completions", {
                "model": model, "prompt": ids, "max_tokens": 1, "temperature": 0,
                "prompt_logprobs": 1,
            })
            plp = resp["choices"][0]["prompt_logprobs"]
            lps = [None if d is None else float(d[str(tok)]["logprob"])
                   for tok, d in zip(ids, plp, strict=True)]
            rows.append(lps)
        out["models"][model + args.suffix] = rows
        print(f"{model}: {sum(len(r) for r in rows)} prompt tokens")
    write_json(args.out, out)


def cmd_compare_logprobs(args: argparse.Namespace) -> None:
    models: dict[str, list[list[float | None]]] = {}
    ids = None
    for f in args.files:
        data = json.loads(Path(f).read_text())
        if ids is not None and (data["ids"], data["tokens"]) != ids:
            raise SystemExit("logprob files cover different texts or tokens")
        ids = (data["ids"], data["tokens"])
        starts = data.get("score_from") or [0] * len(data["ids"])
        models.update(data["models"])
    ref = models[args.ref]
    span = "assistant span only" if any(starts) else "all tokens"
    lines = [f"Reference: `{args.ref}`; {len(ids[0]) if ids else 0} texts; {span}.", "",
             "| model | tokens | mean abs diff | max abs diff | mean logprob |",
             "| --- | ---: | ---: | ---: | ---: |"]
    result = {}
    for name, rows in models.items():
        diffs, vals = [], []
        for a, b, s in zip(rows, ref, starts, strict=True):
            if len(a) != len(b):
                raise SystemExit(f"{name}: token count differs from {args.ref}")
            for x, y in zip(a[s:], b[s:], strict=True):
                if x is not None and y is not None:
                    diffs.append(abs(x - y))
                    vals.append(x)
        mean_d = sum(diffs) / len(diffs)
        result[name] = {"tokens": len(diffs), "mean_abs_diff": mean_d, "max_abs_diff": max(diffs),
                        "mean_logprob": sum(vals) / len(vals)}
        lines.append(f"| {name} | {len(diffs)} | {mean_d:.5f} | {max(diffs):.4f} | "
                     f"{sum(vals) / len(vals):.4f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        write_json(Path(args.out).with_suffix(".json"), {"ref": args.ref, "models": result})


def cmd_hf_logprobs(args: argparse.Namespace) -> None:
    """Ground truth in transformers: base weights, adapter applied unmerged by forward hooks
    on each LoRA module (delta = scale * B(A(x)), as peft's LoRA Linear computes it), so V on
    the K=V layers comes from transformers' own attention code. Compares the first
    --n-texts texts with the vLLM logprob files given in --against."""
    import torch
    from transformers import AutoModelForImageTextToText

    ref = json.loads(Path(args.against[0]).read_text())
    token_ids = ref["tokens"][: args.n_texts]
    model = AutoModelForImageTextToText.from_pretrained(str(args.base), dtype=torch.bfloat16)
    model = model.to("cuda").eval()
    modules = dict(model.named_modules())

    def run(tag: str) -> list[list[float | None]]:
        rows = []
        with torch.no_grad():
            for ids in token_ids:
                x = torch.tensor([ids], device="cuda")
                logits = model(input_ids=x).logits.float()[0]
                lp = torch.log_softmax(logits, dim=-1)
                got = lp[:-1].gather(1, x[0, 1:, None])[:, 0].tolist()
                rows.append([None, *got])
        print(f"{tag}: {sum(len(r) for r in rows)} tokens")
        return rows

    out = {"hf_base": run("hf_base")}
    cfg, tensors = _load_adapter(args.adapter)
    pairs = _pairs(tensors)
    r = int(cfg["r"])
    scale = float(cfg["lora_alpha"]) / (math.sqrt(r) if cfg.get("use_rslora") else r)
    hooks = []
    for mod, p in pairs.items():
        if mod not in modules:
            raise SystemExit(f"transformers model has no module {mod}")
        a = p["A"].to("cuda", torch.bfloat16)
        b = p["B"].to("cuda", torch.bfloat16)

        def hook(_m, inp, output, a=a, b=b):
            return output + (inp[0].to(a.dtype) @ a.T @ b.T) * scale

        hooks.append(modules[mod].register_forward_hook(hook))
    print(f"hooked {len(hooks)} LoRA modules, scale {scale}")
    out["hf_lora"] = run("hf_lora")
    for h in hooks:
        h.remove()

    vllm_models: dict[str, list] = {}
    for f in args.against:
        data = json.loads(Path(f).read_text())
        if data["tokens"][: args.n_texts] != token_ids:
            raise SystemExit(f"{f}: tokens differ")
        vllm_models.update({k: v[: args.n_texts] for k, v in data["models"].items()})
    lines = [f"transformers {args.n_texts} texts vs vLLM, mean / max abs logprob diff (nats)", "",
             "| transformers | vLLM | tokens | mean abs diff | max abs diff |",
             "| --- | --- | ---: | ---: | ---: |"]
    result = {}
    for hname, hrows in out.items():
        for vname, vrows in sorted(vllm_models.items()):
            starts = (ref.get("score_from") or [0] * len(token_ids))[: args.n_texts]
            d = [abs(x - y) for hr, vr, s in zip(hrows, vrows, starts, strict=True)
                 for x, y in zip(hr[s:], vr[s:], strict=True) if x is not None and y is not None]
            result[f"{hname}|{vname}"] = {"tokens": len(d), "mean": sum(d) / len(d),
                                          "max": max(d)}
            lines.append(f"| {hname} | {vname} | {len(d)} | {sum(d) / len(d):.5f} | "
                         f"{max(d):.4f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    args.out.write_text(text)
    write_json(args.out.with_suffix(".json"), {"scale": scale, "pairs": result,
                                               "logprobs": out, "tokens": token_ids})


# -------------------------------------------------------------------------- report


def _rows(run_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for f in sorted(run_dir.glob("predictions_seed*.jsonl")):
        with f.open(encoding="utf-8") as fh:
            rows.extend(json.loads(ln) for ln in fh if ln.strip())
    return rows


def _task_table(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per task: item means over seeds, per-seed means, parse and truncation counts."""
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[str(r["task"])].append(r)
    table = {}
    for task, trows in sorted(by_task.items()):
        items: dict[str, list[float]] = defaultdict(list)
        seeds: dict[int, list[float]] = defaultdict(list)
        for r in trows:
            items[str(r["id"])].append(float(r["score"]))
            seeds[int(r["seed"])].append(float(r["score"]))
        seed_means = [sum(v) / len(v) for _, v in sorted(seeds.items())]
        table[task] = {
            "items": len(items),
            "rows": len(trows),
            "mean": sum(float(r["score"]) for r in trows) / len(trows),
            "seed_std": statistics.stdev(seed_means) if len(seed_means) > 1 else 0.0,
            "parse_fail_rate": sum(1 for r in trows if r.get("parse_failed")) / len(trows),
            "trunc_rate": sum(1 for r in trows if r.get("finish_reason") == "length") / len(trows),
            "api_errors": sum(1 for r in trows if r.get("api_error")),
            "scorer_errors": sum(1 for r in trows if r.get("scorer_error")),
            "item_means": {k: sum(v) / len(v) for k, v in items.items()},
        }
    return table


def _paired(run: dict[str, Any], ref: dict[str, Any]) -> tuple[float, float]:
    """Mean paired item difference (run - ref) and its standard error."""
    if set(run["item_means"]) != set(ref["item_means"]):
        raise SystemExit("run and reference cover different items")
    d = [run["item_means"][k] - ref["item_means"][k] for k in sorted(run["item_means"])]
    se = statistics.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else 0.0
    return sum(d) / len(d), se


COMPARE_KEYS = ("temperature", "extra_body", "max_tokens", "n_samples", "reasoning_parser")


def _comparable(run: Path, ref: Path, part: str) -> list[str]:
    problems = []
    rm, fm = (json.loads((p / "run_meta.json").read_text()) for p in (run, ref))
    if (rm.get(part) or {}).get("subset_sha256") != (fm.get(part) or {}).get("subset_sha256"):
        problems.append(f"{part} subset files differ")
    rs, fs = (json.loads((p / part / "summary.json").read_text()) for p in (run, ref))
    for k in COMPARE_KEYS:
        if rs["config"].get(k) != fs["config"].get(k):
            problems.append(f"{k}: {rs['config'].get(k)} vs {fs['config'].get(k)}")
    if rs["seeds"] != fs["seeds"]:
        problems.append(f"seeds {rs['seeds']} vs {fs['seeds']}")
    return problems


def _part_report(run: Path, ref: Path | None, part: str) -> tuple[list[str], dict[str, Any]]:
    table = _task_table(_rows(run / part))
    if not table:
        return [f"No predictions in {run / part}."], {}
    summary = json.loads((run / part / "summary.json").read_text())
    ref_table = None
    problems: list[str] = []
    if ref is not None:
        problems = _comparable(run, ref, part)
        if not problems:
            ref_table = _task_table(_rows(ref / part))
    head = "| task | items | rows | score | seed std | parse fail | truncated |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    if ref_table:
        head += " ref score | delta | 2 SE | flag |"
        sep += " ---: | ---: | ---: | --- |"
    lines = [head, sep]
    out: dict[str, Any] = {"tasks": {}}
    deltas, ses = [], []
    for task, t in table.items():
        line = (f"| {task} | {t['items']} | {t['rows']} | {t['mean']:.4f} | {t['seed_std']:.4f} | "
                f"{t['parse_fail_rate']:.2%} | {t['trunc_rate']:.2%} |")
        entry = {k: v for k, v in t.items() if k != "item_means"}
        if ref_table:
            rt = ref_table[task]
            delta, se = _paired(t, rt)
            flag = "changed" if abs(delta) > 2 * se and abs(delta) > 1 / t["items"] else ""
            line += f" {rt['mean']:.4f} | {delta:+.4f} | {2 * se:.4f} | {flag} |"
            entry.update(ref_mean=rt["mean"], delta=delta, se=se, flag=flag)
            deltas.append(delta)
            ses.append(se)
        lines.append(line)
        out["tasks"][task] = entry
    n_tasks = len(table)
    mean_tasks = sum(t["mean"] for t in table.values()) / n_tasks
    all_rows = sum(t["rows"] for t in table.values())
    pf = sum(t["parse_fail_rate"] * t["rows"] for t in table.values()) / all_rows
    tr = sum(t["trunc_rate"] * t["rows"] for t in table.values()) / all_rows
    item_mean = sum(t["mean"] * t["rows"] for t in table.values()) / all_rows
    out.update(mean_over_tasks=mean_tasks, mean_over_rows=item_mean, parse_fail_rate=pf,
               trunc_rate=tr, rows=all_rows, tasks_n=n_tasks,
               api_errors=sum(t["api_errors"] for t in table.values()),
               scorer_errors=sum(t["scorer_errors"] for t in table.values()),
               seeds=summary["seeds"], config=summary["config"])
    lines.append("")
    lines.append(f"Mean over {n_tasks} tasks: **{mean_tasks:.4f}**; mean over {all_rows} rows "
                 f"{item_mean:.4f}; parse failures {pf:.2%}; truncated {tr:.2%}; API errors "
                 f"{out['api_errors']}; scorer errors {out['scorer_errors']}.")
    if ref_table:
        d_all = sum(deltas) / n_tasks
        se_all = math.sqrt(sum(s * s for s in ses)) / n_tasks
        ref_mean = sum(t["mean"] for t in ref_table.values()) / n_tasks
        out.update(ref_mean_over_tasks=ref_mean, delta_over_tasks=d_all, se_over_tasks=se_all)
        lines.append(f"Reference mean over tasks {ref_mean:.4f}; delta {d_all:+.4f} "
                     f"(2 SE {2 * se_all:.4f}).")
    elif ref is not None:
        lines.append(f"No comparison with {ref}: {'; '.join(problems)}.")
        out["not_comparable"] = problems
    return lines, out


def cmd_report(args: argparse.Namespace) -> None:
    run: Path = args.run
    meta = json.loads((run / "run_meta.json").read_text())
    ck = meta["checkpoint"]
    md = [f"# Stage 5 checkpoint eval: {run.name}", "",
          f"- Checkpoint: `{ck.get('path') or ck.get('model')}` (kind `{ck['kind']}`"
          + (f", step {ck['global_step']}" if ck.get("global_step") is not None else "") + ")",
          f"- Adapter config sha256: `{ck.get('adapter_config_sha256')}`" if ck["kind"] == "lora"
          else (f"- Model: `{ck.get('model')}` (hosted API)" if ck.get("revision") is None and ck["kind"] == "base"
                else f"- Base: `{BASE_ID}@{BASE_REV[:12]}`"),
          f"- Git commit `{meta['git_commit']}` (dirty `{meta['git_dirty']}`), seed {meta['seed']}",
          f"- Settings: `{json.dumps(meta.get('settings', {}))}`",
          f"- Reference: `{args.ref}`" if args.ref else "- Reference: none", ""]
    result: dict[str, Any] = {"run": str(run), "ref": str(args.ref) if args.ref else None}
    titles = (("dev", "Stage 3 dev sets"), ("test", "Stage 3 TEST split (one shot, 17 tasks)"),
              ("general", "Stage 2 general and safety slice"),
              ("t1", "MINERVA Table 1 suite (processed part), our serving and scorers"),
              ("cti", "CTIBench and AthenaBench TAA"),
              ("mmlu_full", "MMLU-Pro full test split"))
    for part, title in titles:
        if not (run / part / "summary.json").exists():
            if meta.get(part):
                md += [f"## {title}", "", f"Missing: {run / part}/summary.json.", ""]
            continue
        lines, res = _part_report(run, args.ref, part)
        md += [f"## {title}", "", *lines, ""]
        result[part] = res
    mdir = run / "minerva/scored"
    if (mdir / "summary.md").exists():
        md += ["## MINERVA dev (their prompts and reward code)", "",
               *(mdir / "summary.md").read_text().splitlines()[2:], ""]
        s = json.loads((mdir / "summary.json").read_text())
        result["minerva"] = {k: v for k, v in s.items() if k not in ("tasks", "data_sources")}
    elif meta.get("minerva"):
        md += ["## MINERVA dev", "", f"Missing: {mdir}/summary.md.", ""]
    sfile = run / "stix/scored/summary.json"
    if sfile.exists():
        s = json.loads(sfile.read_text())
        md += ["## AnnoCTR and AZERG, MINERVA task (four AZERG-format subtasks)", "",
               "| subtask | items | passages | score (2 SE, clustered by passage) | parse fail |",
               "| --- | ---: | ---: | ---: | ---: |",
               *[f"| {t} | {v['items']} | {v['passages']} | {100 * v['mean']:.1f} ({200 * v['se']:.1f}) | "
                 f"{100 * v['parse_fail']:.1f}% |" for t, v in s["tasks"].items()],
               "", *[f"- {b}: subtask mean {100 * v['mean']:.1f} (2 SE {200 * v['se']:.1f}); lenient parse "
                     f"{100 * s['lenient'][b]['mean']:.1f}" for b, v in s["benchmarks"].items()], ""]
        result["stix"] = {"benchmarks": s["benchmarks"], "lenient": s["lenient"]}
    elif meta.get("stix"):
        md += ["## AnnoCTR and AZERG, MINERVA task", "", "Missing: stix/scored/summary.json.", ""]
    md += [("Flag rule: `changed` when the paired item-level delta exceeds both 2 standard "
           "errors and 1/items. Item scores are averaged over seeds before pairing."), ""]
    (run / "report.md").write_text("\n".join(md))
    write_json(run / "report.json", result)
    print("\n".join(md))


# ---------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--general-cap", type=int, default=100)
    p.add_argument("--ckpt", default=None)
    p.add_argument("--kind", choices=("base", "lora", "full"), required=True)
    p.add_argument("--model-id", default=None, help="hosted model id recorded for an API run (kind base)")
    p.add_argument("--settings", default=None, help="JSON of serving and sampling settings")
    p.add_argument("--parts", default="dev,general", help=f"subset of {','.join(PARTS)}")
    p.add_argument("--ext-cap", type=int, default=300, help="per-benchmark cap for t1 and cti")
    p.add_argument("--ext-skip", type=int, default=0,
                   help="confirmation window: drop the first N ranked items (the selection set)")
    p.add_argument("--general-skip", type=int, default=0, help="as --ext-skip, for the general slice")
    p.add_argument("--exclude", nargs="*", default=[], help="id lists left out of a confirmation window")
    p.add_argument("--minerva-items", default=str(MINERVA_ITEMS))
    p.add_argument("--stix-items", default=str(STIX_ITEMS))
    p = sub.add_parser("patch-lora")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--base", type=Path, default=BASE_SNAPSHOT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scale-b", type=float, default=1.0, help="route check only")
    p.add_argument("--no-kv-patch", action="store_true", help="route check only")
    p.add_argument("--seed", type=int, default=42, help="unused; recorded for the rule")
    p = sub.add_parser("merge")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--base", type=Path, default=BASE_SNAPSHOT)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--scale-b", type=float, default=1.0, help="route check only")
    p.add_argument("--shard-gb", type=float, default=5.0)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--seed", type=int, default=42, help="unused; recorded for the rule")
    p = sub.add_parser("logprobs")
    p.add_argument("--base-url", required=True, help="server root, without /v1")
    p.add_argument("--models", required=True, help="comma-separated served model names")
    p.add_argument("--dev-dir", type=Path, default=DEV_DIR)
    p.add_argument("--per-task", type=int, default=1)
    p.add_argument("--max-chars", type=int, default=4000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42, help="unused; texts are fixed")
    p.add_argument("--suffix", default="", help="appended to model names in the output")
    p.add_argument("--tokens-file", type=Path, default=None,
                   help="render-sft output; replaces dev texts")
    p = sub.add_parser("render-sft")
    p.add_argument("--sft", type=Path, required=True)
    p.add_argument("--base", type=Path, default=BASE_SNAPSHOT)
    p.add_argument("--n", type=int, default=17)
    p.add_argument("--max-tokens", type=int, default=7000)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42, help="unused; rows are fixed")
    p = sub.add_parser("compare-logprobs")
    p.add_argument("files", nargs="+")
    p.add_argument("--ref", required=True)
    p.add_argument("--out", default=None)
    p = sub.add_parser("hf-logprobs")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--base", type=Path, default=BASE_SNAPSHOT)
    p.add_argument("--against", nargs="+", required=True, help="vLLM logprob files")
    p.add_argument("--n-texts", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42, help="unused; no sampling")
    p = sub.add_parser("report")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ref", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cmd == "merge" and not args.check_only and args.out is None:
        ap.error("merge needs --out unless --check-only")
    {"prepare": cmd_prepare, "patch-lora": cmd_patch_lora, "merge": cmd_merge,
     "logprobs": cmd_logprobs, "compare-logprobs": cmd_compare_logprobs,
     "report": cmd_report, "hf-logprobs": cmd_hf_logprobs,
     "render-sft": cmd_render_sft}[args.cmd](args)


if __name__ == "__main__":
    main()
