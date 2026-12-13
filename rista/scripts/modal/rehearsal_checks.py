#!/usr/bin/env python
"""CPU checks for the Modal rehearsal, run in the Halo image with the Modal layout (/cache, /runs, /opt/cybercti).

bake-compare: the first N rows of a stage's first cluster JSONL and of the Hub Parquet file converted from it must
  be the same rows, and Halo's own bake (scripts/before_training/prepare_dataset.py with the stage's converted
  template settings) must give identical input_ids and labels for both. Row 0's trained span is decoded to show that
  completion-only masking keeps the prompt out of the loss.
reward-rows: cybercti.rl_reward imports in the image and the full grader (token ids in, reward out) scores one RLVR v2
  row of each reward kind (CTI item, boxed_exact, mcq_letter, ifeval) from the pinned Parquet file.

Usage (inside the image, PYTHONPATH=/workspace:/opt/cybercti/src):
  python scripts/modal/rehearsal_checks.py bake-compare --chain configs/modal/chain_rehearsal.yaml --stage midtrain \
      --tag <tag> --out /runs/<tag>/checks/midtrain
  python scripts/modal/rehearsal_checks.py reward-rows --chain configs/modal/chain_rehearsal.yaml --out <dir>
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from cybercti import halo_rerun as hr

IGNORE = -100


def _drop_none(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _drop_none(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_drop_none(v) for v in obj]
    return obj


def bake(inp: Path, out: Path, cfg: dict[str, Any], model: str, nproc: int) -> None:
    args = [sys.executable, f"{hr.HALO_ROOT}/scripts/before_training/prepare_dataset.py", "--input", str(inp),
            "--output", str(out), "--overwrite", "true", "--model_name_or_path", model,
            "--max_length", str(cfg["max_length"]), "--conversation_field", cfg["conversation_field"],
            "--chat_template", cfg["chat_template"], "--assistant_message_template",
            cfg["assistant_message_template"], "--num_shards", "1", "--num_proc", str(nproc)]
    if cfg.get("reasoning_effort_field"):
        args += ["--reasoning_effort_field", cfg["reasoning_effort_field"]]
    with open(f"{out}.log", "w") as log:
        rc = subprocess.run(args, cwd=hr.HALO_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    if rc:
        raise SystemExit(f"bake of {inp} failed (exit {rc}); log {out}.log")


def load_baked(path: Path) -> Any:
    from datasets import load_from_disk

    shards = sorted(path.glob("train/shard_*")) or [path / "train"]
    return load_from_disk(str(shards[0]))


def bake_compare(a: argparse.Namespace) -> int:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    chain = hr.load_chain(Path(a.repo) / a.chain)
    manifest = hr.load_manifest(Path(a.repo) / "data/manifests/datasets.yaml")
    ps = hr.prepare_stage_config(chain, chain.stage(a.stage), tag=a.tag, repo=a.repo, manifest=manifest)
    cluster = hr.cluster_datasets(ps.cluster_cfg)[0]
    pfile = next(f for f in ps.files if os.path.basename(cluster) in {b for b, _ in f.sources()})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    rows_j = []
    with open(cluster, encoding="utf-8") as fh:
        for line in fh:
            rows_j.append(json.loads(line))
            if len(rows_j) == a.rows:
                break
    batch = next(pq.ParquetFile(pfile.volume_path).iter_batches(batch_size=a.rows))
    import pyarrow as pa

    table = pa.Table.from_batches([batch])
    rows_p = table.to_pylist()
    same = sum(_drop_none(x) == _drop_none(y) for x, y in zip(rows_j, rows_p, strict=True))
    (out / "head.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_j))
    pq.write_table(table, out / "head.parquet")
    model = ps.cluster_cfg and hr.map_path(str(ps.cluster_cfg["model_name_or_path"]), hr.prefix_map_for(a.tag))
    if "checkpoint-LAST" in model:  # SFT stages: the tokenizer is the base model's (the checkpoint copies it)
        model = f"{hr.HF_HOME}/hub/models--google--gemma-4-26B-A4B-it/snapshots/{hr.MODEL_REVISION}"
    bake(out / "head.jsonl", out / "baked_jsonl", ps.cfg, model, a.nproc)
    bake(out / "head.parquet", out / "baked_parquet", ps.cfg, model, a.nproc)
    bj, bp = load_baked(out / "baked_jsonl"), load_baked(out / "baked_parquet")
    ids_same = bj["input_ids"] == bp["input_ids"]
    lab_same = bj["labels"] == bp["labels"]
    tok = AutoTokenizer.from_pretrained(model)
    ids, labels = bp[0]["input_ids"], bp[0]["labels"]
    trained = [t for t, lab in zip(ids, labels, strict=True) if lab != IGNORE]
    first = next(i for i, lab in enumerate(labels) if lab != IGNORE)
    report = {
        "stage": a.stage, "cluster_file": cluster, "parquet_file": pfile.volume_path, "rows": len(rows_j),
        "rows_identical": same, "baked_rows_jsonl": len(bj), "baked_rows_parquet": len(bp),
        "input_ids_identical": ids_same, "labels_identical": lab_same,
        "row0_tokens": len(ids), "row0_trained": len(trained),
        "row0_prompt_tail": tok.decode(ids[max(0, first - 12):first]),
        "row0_trained_head": tok.decode(trained[:24]), "row0_trained_tail": tok.decode(trained[-8:]),
        "template": ps.cfg["chat_template"], "reasoning_effort_field": ps.cfg.get("reasoning_effort_field"),
    }
    # Halo's completion-only rule masks the system and user turns and trains from the model-turn opener
    # `<|turn>model\n` through the closing `<turn|>` (as the Stage 5 render and mask checks found).
    report["row0_trained_spans"] = sum(1 for i, lab in enumerate(labels)
                                       if lab != IGNORE and (i == 0 or labels[i - 1] == IGNORE))
    ok = (same == len(rows_j) and ids_same and lab_same and 0 < len(trained) < len(ids)
          and report["row0_prompt_tail"].endswith("<turn|>\n")
          and report["row0_trained_head"].startswith("<|turn>model\n")
          and report["row0_trained_tail"].endswith("<turn|>"))
    report["pass"] = ok
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("BAKE COMPARE PASS" if ok else "BAKE COMPARE FAIL")
    return 0 if ok else 1


def reward_rows(a: argparse.Namespace) -> int:
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from cybercti import rl_reward
    from cybercti.rl_reward import CyberCTIGrader, general_ref

    chain = hr.load_chain(Path(a.repo) / a.chain)
    manifest = hr.load_manifest(Path(a.repo) / "data/manifests/datasets.yaml")
    (f,) = hr.resolve_dataset(manifest, "rlvr_v2", chain.datasets["rlvr_v2"])
    rows = pq.read_table(f.volume_path, columns=["id", "task", "reward_ref"]).to_pylist()
    picked: dict[str, dict] = {}
    for r in rows:
        g = general_ref(r["reward_ref"])
        kind = g["kind"] if g else "cti"
        picked.setdefault(kind, r)
        if len(picked) == 4:
            break
    model = f"{hr.HF_HOME}/hub/models--google--gemma-4-26B-A4B-it/snapshots/{hr.MODEL_REVISION}"
    tok = AutoTokenizer.from_pretrained(model)
    grader = CyberCTIGrader(f"{hr.REPO_ROOT}/catalogs", reward_mode="score", tokenizer_path=model)
    out = []
    for kind, r in sorted(picked.items()):
        g = general_ref(r["reward_ref"])
        if kind == "cti":
            answer = json.loads(r["reward_ref"])["answer"]
        elif kind == rl_reward.GENERAL_KIND:
            answer = "\\boxed{" + str(g["answer"]) + "}"
        elif kind == rl_reward.MCQ_KIND:
            answer = rl_reward.MCQ_FORMATS[g["format"]][2].format(L=g["answer"])
        else:
            answer = "This reply ignores the instructions."
        ids = ([rl_reward.SOC_ID] + tok.encode("thought\nWorking it out.", add_special_tokens=False)
               + [rl_reward.EOC_ID] + tok.encode(answer, add_special_tokens=False) + [106])
        reward = grader(prompts=["p"], completions=[answer], answer=[r["reward_ref"]], completion_ids=[ids])[0]
        out.append({"kind": kind, "id": r["id"], "task": r["task"], "reply": answer[:120], "reward": reward})
    report = {"parquet": f.volume_path, "rows": len(rows), "scored": out,
              "rl_reward_file": rl_reward.__file__}
    ok = (len(out) == 4 and all(o["reward"] == 1.0 for o in out if o["kind"] != rl_reward.IFEVAL_KIND)
          and all(isinstance(o["reward"], float) for o in out))
    report["pass"] = ok
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "reward_rows.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))
    print("REWARD ROWS PASS" if ok else "REWARD ROWS FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bake-compare", "reward-rows"):
        p = sub.add_parser(name)
        p.add_argument("--chain", required=True)
        p.add_argument("--repo", default=os.environ.get("CYBERCTI_REPO", hr.REPO_ROOT))
        p.add_argument("--out", required=True)
        if name == "bake-compare":
            p.add_argument("--stage", required=True)
            p.add_argument("--tag", required=True)
            p.add_argument("--rows", type=int, default=48)
            p.add_argument("--nproc", type=int, default=4)
    a = ap.parse_args()
    return bake_compare(a) if a.cmd == "bake-compare" else reward_rows(a)


if __name__ == "__main__":
    sys.exit(main())
