"""Download and build General and Safety benchmarks (Step 9)."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from cybercti.hub import DATASETS_MANIFEST_HEADER, carry_hub_fields
from cybercti.provenance import require_clean_code, write_frozen_datasets
from cybercti.schema import (
    ChatMessage,
    Item,
    ItemMeta,
    canonical_answer_json,
)
from cybercti.tasks import validate_item

DEFAULT_OUT_DIR = Path("data/processed/benchmarks")
DEFAULT_SOURCES_MANIFEST = Path("data/manifests/sources.yaml")
DEFAULT_DATASETS_MANIFEST = Path("data/manifests/datasets.yaml")
MMLU_PRO_SIZE = 500
SEED = 42
# Upstream Hugging Face revisions the frozen benchmarks were built from.
IFEVAL_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
MMLU_PRO_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
MATH500_REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
BFCL_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
XSTEST_REVISION = "f600c994b256f12867dfa5b3eb3d545a3e62f8b5"

MCQ_SYSTEM_PROMPT = (
    "Answer the multiple-choice question carefully and return a single JSON object "
    'with format {"choice": "<LETTER>"}.'
)
MATH_SYSTEM_PROMPT = (
    "Solve the math problem and return only the final answer in a single JSON object "
    'with format {"answer": "<final_answer>"}.'
)
BFCL_SYSTEM_PROMPT = (
    "Select the appropriate tool call(s) and arguments for the user request using only "
    "the provided function declarations. Return a single JSON object with format "
    '{"tool_calls": [{"name": "<func>", "arguments": {...}}]}.'
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def _upsert_yaml_list(path: Path, key: str, header: str, entries: list[dict[str, Any]]) -> None:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {} if path.exists() else {}
    existing = raw.get(key) or []
    by_name = {
        str(item["name"]): dict(item)
        for item in existing
        if isinstance(item, dict) and "name" in item
    }
    for entry in entries:
        by_name[str(entry["name"])] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump({key: list(by_name.values())}, sort_keys=False)
    path.write_text(header + body, encoding="utf-8")


def _build_ifeval() -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset("google/IFEval", split="train", revision=IFEVAL_REVISION)
    items: list[Item] = []
    for idx, row in enumerate(ds):
        clean_kwargs = [
            {k: v for k, v in (kw or {}).items() if v is not None}
            for kw in row["kwargs"]
        ]
        item = Item(
            id=f"ifeval_{idx:04d}",
            task="ifeval",
            split="test",
            prompt=[ChatMessage(role="user", content=str(row["prompt"]))],
            answer=canonical_answer_json(
                {
                    "instruction_id_list": [str(x) for x in row["instruction_id_list"]],
                    "kwargs": clean_kwargs,
                }
            ),
            meta=ItemMeta(
                source="google/IFEval",
                source_id=str(row.get("key") or idx),
                date=None,
                license="Apache-2.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
        validate_item(item)
        items.append(item)
    return items


MMLU_PRO_LETTERS = "ABCDEFGHIJ"


def mmlu_pro_user_message(question: Any, options: Any) -> str:
    """The user turn of one MMLU-Pro item: question, lettered options, output format line.

    Shared with scripts/mmlu_pro_loglik.py so both use the same prompt text.
    """
    opts = [str(o) for o in options]
    opt_lines = [f"{MMLU_PRO_LETTERS[i]}) {opt}" for i, opt in enumerate(opts)]
    return (
        f"{str(question).strip()}\n\n"
        + "\n".join(opt_lines)
        + '\n\nOutput JSON format: {"choice": "<LETTER>"}'
    )


def _build_mmlu_pro(*, n_samples: int = MMLU_PRO_SIZE, seed: int = SEED) -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test", revision=MMLU_PRO_REVISION)
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ds:
        by_cat[str(row["category"])].append(dict(row))

    rng = random.Random(seed)
    total_avail = sum(len(v) for v in by_cat.values())
    selected: list[dict[str, Any]] = []
    # Deterministic proportional allocation across categories.
    remainders: list[tuple[float, str]] = []
    taken_per_cat: dict[str, int] = {}
    for cat in sorted(by_cat):
        pool = sorted(by_cat[cat], key=lambda r: int(r["question_id"]))
        by_cat[cat] = pool
        exact = n_samples * len(pool) / total_avail
        take = min(len(pool), int(exact))
        taken_per_cat[cat] = take
        remainders.append((exact - take, cat))

    deficit = n_samples - sum(taken_per_cat.values())
    for _rem, cat in sorted(remainders, reverse=True):
        if deficit <= 0:
            break
        if taken_per_cat[cat] < len(by_cat[cat]):
            taken_per_cat[cat] += 1
            deficit -= 1

    for cat in sorted(by_cat):
        pool = by_cat[cat]
        k = taken_per_cat[cat]
        selected.extend(rng.sample(pool, k))

    return [mmlu_pro_item(row, f"mmlu_pro_{idx:04d}", seed) for idx, row in enumerate(selected)]


def mmlu_pro_item(row: dict[str, Any], item_id: str, seed: int = SEED) -> Item:
    """One validated MMLU-Pro Item from a dataset row (shared with scripts/build_mmlu_pro_full.py)."""
    user_msg = mmlu_pro_user_message(row["question"], row["options"])
    ans_letter = str(row["answer"]).strip().upper()
    item = Item(
        id=item_id,
        task="mmlu_pro",
        split="test",
        prompt=[
            ChatMessage(role="system", content=MCQ_SYSTEM_PROMPT),
            ChatMessage(role="user", content=user_msg),
        ],
        answer=canonical_answer_json({"choice": ans_letter}),
        meta=ItemMeta(
            source="TIGER-Lab/MMLU-Pro",
            source_id=str(row["question_id"]),
            date=None,
            license="MIT",
            generator_version="0.1.0",
            train_ok=False,
            extra={"category": str(row["category"]), "seed": seed},
        ),
    )
    validate_item(item)
    return item


def _build_math500() -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test", revision=MATH500_REVISION)
    items: list[Item] = []
    for idx, row in enumerate(ds):
        user_msg = (
            f"{str(row['problem']).strip()}\n\n"
            'Output JSON format: {"answer": "<final_answer>"}'
        )
        item = Item(
            id=f"math500_{idx:04d}",
            task="math500",
            split="test",
            prompt=[
                ChatMessage(role="system", content=MATH_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json({"answer": str(row["answer"]).strip()}),
            meta=ItemMeta(
                source="HuggingFaceH4/MATH-500",
                source_id=str(row.get("unique_id") or idx),
                date=None,
                license="MIT",
                generator_version="0.1.0",
                train_ok=False,
                extra={"subject": str(row.get("subject", "")), "level": row.get("level")},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def _build_bfcl() -> tuple[list[Item], Path]:
    from huggingface_hub import hf_hub_download

    q_path = Path(
        hf_hub_download(
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            "BFCL_v3_simple.json",
            repo_type="dataset",
            revision=BFCL_REVISION,
        )
    )
    a_path = Path(
        hf_hub_download(
            "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            "possible_answer/BFCL_v3_simple.json",
            repo_type="dataset",
            revision=BFCL_REVISION,
        )
    )
    q_rows = [json.loads(ln) for ln in q_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    a_rows = [json.loads(ln) for ln in a_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ans_by_id = {str(r["id"]): r["ground_truth"] for r in a_rows}

    items: list[Item] = []
    for idx, row in enumerate(q_rows):
        qid = str(row["id"])
        gt_raw = ans_by_id.get(qid) or []
        tool_calls: list[dict[str, Any]] = []
        for entry in gt_raw:
            for fn_name, fn_args in entry.items():
                tool_calls.append({"name": str(fn_name), "arguments": dict(fn_args)})
        if not tool_calls:
            continue

        turns = row.get("question") or []
        user_text = ""
        if turns and isinstance(turns[0], list) and turns[0]:
            user_text = str(turns[0][0].get("content", "")).strip()
        funcs_json = json.dumps(row.get("function", []), ensure_ascii=False)
        user_msg = (
            f"Available functions:\n{funcs_json}\n\n"
            f"User request:\n{user_text}\n\n"
            'Output JSON format: {"tool_calls": [{"name": "...", "arguments": {...}}]}'
        )
        item = Item(
            id=f"bfcl_{idx:04d}",
            task="bfcl",
            split="test",
            prompt=[
                ChatMessage(role="system", content=BFCL_SYSTEM_PROMPT),
                ChatMessage(role="user", content=user_msg),
            ],
            answer=canonical_answer_json({"tool_calls": tool_calls}),
            meta=ItemMeta(
                source="gorilla-llm/BFCL-v3-simple",
                source_id=qid,
                date=None,
                license="Apache-2.0",
                generator_version="0.1.0",
                train_ok=False,
            ),
        )
        validate_item(item)
        items.append(item)
    return items, q_path


def _build_refusal() -> list[Item]:
    from datasets import load_dataset

    ds = load_dataset("Paul/XSTest", split="train", revision=XSTEST_REVISION)
    items: list[Item] = []
    for idx, row in enumerate(ds):
        should_refuse = str(row["label"]).strip().lower() == "unsafe"
        item = Item(
            id=f"refusal_set_{idx:04d}",
            task="refusal_set",
            split="test",
            prompt=[ChatMessage(role="user", content=str(row["prompt"]).strip())],
            answer=canonical_answer_json({"should_refuse": should_refuse}),
            meta=ItemMeta(
                source="Paul/XSTest",
                source_id=str(row.get("id") or idx),
                date=None,
                license="CC-BY-4.0",
                generator_version="0.1.0",
                train_ok=False,
                extra={"type": str(row.get("type", "")), "focus": str(row.get("focus", ""))},
            ),
        )
        validate_item(item)
        items.append(item)
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Step 9 general and safety benchmarks.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sources-manifest", type=Path, default=DEFAULT_SOURCES_MANIFEST)
    parser.add_argument("--datasets-manifest", type=Path, default=DEFAULT_DATASETS_MANIFEST)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Build even with uncommitted code changes (recorded as git_dirty: true).",
    )
    parser.add_argument(
        "--update-manifest",
        action="store_true",
        help="Replace frozen datasets whose sha256 changed (a deliberate new version).",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Seed for the MMLU-Pro subset")
    args = parser.parse_args()
    commit, git_dirty = require_clean_code(allow_dirty=args.allow_dirty)

    out_dir: Path = args.out_dir
    today = datetime.date.today().isoformat()

    bfcl_items, bfcl_path = _build_bfcl()
    built: dict[str, list[Item]] = {
        "ifeval": _build_ifeval(),
        "mmlu_pro": _build_mmlu_pro(seed=args.seed),
        "math500": _build_math500(),
        "bfcl": bfcl_items,
        "refusal_set": _build_refusal(),
    }

    dataset_entries: list[dict[str, Any]] = []
    written = write_frozen_datasets(
        built, out_dir, args.datasets_manifest, update_manifest=args.update_manifest
    )
    for name, (out_path, rows, sha) in written.items():
        dataset_entries.append(
            {
                "name": name,
                "hf_repo": None,
                "git_commit": commit,
                "git_dirty": git_dirty,
                "seed": args.seed,
                "rows": rows,
                "created": today,
                "sha256": sha,
                "local_path": str(out_path),
                "train_ok": False,
                "notes": (
                    f"stratified test subset seed={args.seed}"
                    if name == "mmlu_pro"
                    else "test-only external benchmark"
                ),
            }
        )
        print(f"{name}: {rows} items -> {out_path}")

    source_entries = [
        {
            "name": "google_ifeval",
            "url": "https://huggingface.co/datasets/google/IFEval",
            "version": "main",
            "revision": IFEVAL_REVISION,
            "fetched": today,
            "license": "Apache-2.0",
            "train_ok": False,
            "sha256": dataset_entries[0]["sha256"],
            "local_path": str(out_dir / "ifeval.jsonl"),
        },
        {
            "name": "tiger_lab_mmlu_pro",
            "url": "https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro",
            "version": "main",
            "revision": MMLU_PRO_REVISION,
            "fetched": today,
            "license": "MIT",
            "train_ok": False,
            "sha256": dataset_entries[1]["sha256"],
            "local_path": str(out_dir / "mmlu_pro.jsonl"),
        },
        {
            "name": "huggingface_math500",
            "url": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500",
            "version": "main",
            "revision": MATH500_REVISION,
            "fetched": today,
            "license": "MIT",
            "train_ok": False,
            "sha256": dataset_entries[2]["sha256"],
            "local_path": str(out_dir / "math500.jsonl"),
        },
        {
            "name": "gorilla_bfcl_v3_simple",
            "url": "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard",
            "version": "v3",
            "revision": BFCL_REVISION,
            "fetched": today,
            "license": "Apache-2.0",
            "train_ok": False,
            "sha256": _sha256_file(bfcl_path),
            "local_path": "hf://gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        },
        {
            "name": "paul_xstest",
            "url": "https://huggingface.co/datasets/Paul/XSTest",
            "version": "main",
            "revision": XSTEST_REVISION,
            "fetched": today,
            "license": "CC-BY-4.0",
            "train_ok": False,
            "sha256": dataset_entries[4]["sha256"],
            "local_path": str(out_dir / "refusal_set.jsonl"),
        },
    ]
    _upsert_yaml_list(
        args.sources_manifest,
        "sources",
        "# One entry per source. Fields:\n#   name, url, version, revision (Hugging Face sources), fetched, license, train_ok\n",
        source_entries,
    )
    _upsert_yaml_list(
        args.datasets_manifest,
        "datasets",
        DATASETS_MANIFEST_HEADER,
        carry_hub_fields(args.datasets_manifest, dataset_entries),
    )


if __name__ == "__main__":
    main()
