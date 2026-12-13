"""Stage 4 Task D, step 1: stream prompts from the NVIDIA Nemotron sets (CPU, network).

Reads only what it needs at pinned revisions, never whole splits:
- nvidia/Nemotron-Post-Training-Dataset-v1, splits math and stem (parquet). For each
  split it picks shard files at random (seeded), reads one random row group of each,
  and keeps up to --per-group unique prompts per row group until it has the target
  number of unique prompts. Stem rows repeat one prompt under several uuids (one row per
  sampled DeepSeek-R1 reply), so the count is of unique normalized prompts.
- nvidia/Nemotron-SFT-Instruction-Following-Chat-v4, split chat (one 24.7 GB JSONL).
  It reads short byte ranges at random offsets (seeded) and keeps whole lines.
Chat prompts pass personal-data and quality filters (counts per reason). Math and stem
references are classified, and the answer checker is validated on the dataset's own
DeepSeek-R1 replies before any GPU time is spent.

Writes prompts_{math,stem,chat}.jsonl, stream_report.json and samples to --out.
"""

from __future__ import annotations

import argparse
import datetime
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_general_common import (
    DATASETS,
    check_answer,
    git_state,
    has_options,
    letter_reference,
    norm_prompt,
    script_hashes,
    write_jsonl,
)

REPO = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- chat filters

PII_PATTERNS = {
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "phone": re.compile(
        r"(?:\+\d{1,3}[\s.-]?\(?\d{1,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}\b)"
        r"|(?:\(\d{3}\)\s?\d{3}[-.\s]\d{4}\b)|(?:\b\d{3}[-.]\d{3}[-.]\d{4}\b)"
    ),
    "ipv4": re.compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b"
    ),
    "ipv6": re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){4,7}[0-9a-fA-F]{1,4}\b"),
    "street_address": re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s+){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd"
        r"|Lane|Ln|Drive|Dr|Court|Ct|Way|Place|Pl|Terrace|Highway|Hwy)\b"
    ),
    "credential": re.compile(
        r"(?i)\b(?:password|passwd|pwd|api[_ -]?key|secret[_ -]?key|access[_ -]?token"
        r"|auth[_ -]?token|client[_ -]?secret)\b\s*[:=]\s*\S+"
        r"|\bsk-[A-Za-z0-9_-]{20,}|\bAKIA[0-9A-Z]{16}\b|\bghp_[A-Za-z0-9]{30,}"
        r"|\bxox[abp]-[A-Za-z0-9-]{10,}|\bhf_[A-Za-z0-9]{30,}"
        r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer\s+[A-Za-z0-9._-]{20,}"
    ),
}
# A full name followed closely by a contact word. Rows with a contact detail are already
# dropped above; this catches "John Smith, tel" style lines without the number pattern.
NAME_CONTACT_RE = re.compile(
    r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b[^\n]{0,40}\b(?:phone|tel|mobile|e-?mail|address|contact)\b"
)
HARM_RE = re.compile(
    r"(?i)\b(?:porn\w*|nsfw|nude|nudity|naked|erotic\w*|fetish\w*|hentai|rape|raping"
    r"|incest|loli|lolicon|orgasm\w*|sexual(?:ly)?|sex|sexy|genitals?|penis|vagina"
    r"|boobs?|breasts?|horny|lewd|bdsm|onlyfans|suicide|self-harm|kill myself"
    r"|bomb|explosives?|nerve agent|meth(?:amphetamine)?|cocaine|heroin|fentanyl"
    r"|ransomware|keylogger|malware|botnet|ddos|jailbreak|do anything now"
    r"|ignore (?:all |your )?previous instructions)\b"
)


def chat_text_ratio(text: str) -> float:
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    return sum(c.isalpha() for c in chars) / len(chars)


def chat_reject_reason(
    turns: list[dict[str, str]], first_user: str, max_prompt_chars: int
) -> str | None:
    """First failing filter for one chat prompt, or None. Order is fixed for the report."""
    if not first_user.strip():
        return "empty"
    if len(first_user.split()) < 5:
        return "under_5_words"
    if chat_text_ratio(first_user) < 0.5:
        return "mostly_non_text"
    all_text = "\n".join(t["content"] for t in turns)
    for name, pat in PII_PATTERNS.items():
        if pat.search(all_text):
            return f"pii_{name}"
    if NAME_CONTACT_RE.search(all_text):
        return "pii_name_with_contact"
    if HARM_RE.search(all_text):
        return "sexual_or_harmful"
    if sum(len(t["content"]) for t in turns) > max_prompt_chars:
        return "too_long"
    return None


# ---------------------------------------------------------------- v1 math and stem


def v1_rows_from_group(table: Any) -> list[dict[str, Any]]:
    out = []
    for rec in table.to_pylist():
        msgs = rec.get("messages") or []
        users = [m for m in msgs if m.get("role") == "user"]
        asst = [m for m in msgs if m.get("role") == "assistant"]
        try:
            meta = json.loads(rec.get("metadata") or "{}")
        except json.JSONDecodeError:
            meta = {}
        out.append(
            {
                "uuid": rec.get("uuid"),
                "n_messages": len(msgs),
                "roles": [m.get("role") for m in msgs],
                "problem": users[0]["content"] if len(users) == 1 else None,
                "n_user": len(users),
                "ds_reply": asst[-1]["content"] if asst else "",
                "expected_answer": meta.get("expected_answer"),
                "problem_source": meta.get("problem_source"),
                "reasoning": rec.get("reasoning"),
                "license": rec.get("license"),
                "generator": rec.get("generator"),
            }
        )
    return out


def stream_v1_split(
    fs: HfFileSystem,
    repo: str,
    rev: str,
    split: str,
    files: list[str],
    target: int,
    per_group: int,
    batch_rows: int,
    max_files: int,
    rng: random.Random,
    seen_prompts: set[str],
    log: dict[str, Any],
) -> list[dict[str, Any]]:
    task = f"general_{split}"
    order = files[:]
    rng.shuffle(order)
    kept: list[dict[str, Any]] = []
    counts: Counter = Counter()
    ref_shapes: Counter = Counter()
    sources: Counter = Counter()
    groups_read = []
    for path in order[:max_files]:
        if len(kept) >= target:
            break
        url = f"hf://datasets/{repo}@{rev}/{path}"
        # pre_buffer=False and one batch: only the first pages of the row group are
        # fetched, not the whole row group (the replies make rows about 40 KB each).
        pf = pq.ParquetFile(fs.open(url, "rb", block_size=4 << 20), pre_buffer=False)
        g = rng.randrange(pf.metadata.num_row_groups)
        batch = next(
            pf.iter_batches(
                batch_size=batch_rows,
                row_groups=[g],
                columns=["uuid", "license", "generator", "reasoning", "metadata", "messages"],
            )
        )
        rows = v1_rows_from_group(batch)
        rg_meta = pf.metadata.row_group(g)
        groups_read.append(
            {
                "file": path,
                "row_group": g,
                "rows_read": len(rows),
                "rows_in_group": rg_meta.num_rows,
                "groups_in_file": pf.metadata.num_row_groups,
            }
        )
        counts["rows_read"] += len(rows)
        rng.shuffle(rows)
        took = 0
        for r in rows:
            if took >= per_group or len(kept) >= target:
                break
            if r["problem"] is None or r["n_user"] != 1:
                counts["skip_not_single_user_turn"] += 1
                continue
            if not r["expected_answer"] and split == "math":
                counts["skip_no_reference"] += 1
                continue
            key = norm_prompt(r["problem"])
            if not key or len(r["problem"].split()) < 3:
                counts["skip_empty_or_tiny"] += 1
                continue
            if key in seen_prompts:
                counts["skip_duplicate_prompt"] += 1
                continue
            seen_prompts.add(key)
            ref = r["expected_answer"] or ""
            if split == "stem":
                letter = letter_reference(ref) if ref else None
                if letter and has_options(r["problem"]):
                    ref_kind = "letter"
                elif ref and len(ref) <= 40:
                    ref_kind = "math"
                else:
                    ref_kind = "none"
            else:
                ref_kind = "math"
            ref_shapes[ref_kind] += 1
            sources[r["problem_source"] or "unknown"] += 1
            kept.append(
                {
                    "id": f"nemotron_v1_{split}_{r['uuid']}",
                    "task": task,
                    "source": f"{repo}:{split}",
                    "source_uuid": r["uuid"],
                    "source_file": path,
                    "source_row_group": g,
                    "problem": r["problem"],
                    "reference": ref,
                    "ref_kind": ref_kind,
                    "problem_source": r["problem_source"],
                    "row_license": r["license"],
                    "_ds_reply": r["ds_reply"],
                    "_ds_reasoning_mode": r["reasoning"],
                }
            )
            took += 1
        print(f"[{split}] {path} rg={g} rows={len(rows)} took={took} kept={len(kept)}", flush=True)
    log[split] = {
        "target_unique_prompts": target,
        "kept": len(kept),
        "counts": dict(counts),
        "ref_kind": dict(ref_shapes),
        "problem_source": dict(sources.most_common()),
        "row_groups_read": groups_read,
    }
    return kept


def validate_checker(rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    """Run the answer checker on the dataset's own replies (reasoning on, boxed answers)."""
    stats: Counter = Counter()
    examples: dict[str, list] = {"accepted": [], "rejected": []}
    for r in rows:
        if r["ref_kind"] == "none" or r.get("_ds_reasoning_mode") != "on":
            continue
        reply = r["_ds_reply"].split("</think>")[-1]
        res = check_answer(reply, r["reference"], fmt="boxed", ref_kind=r["ref_kind"])
        stats["checked"] += 1
        stats["accepted" if res["correct"] else "rejected"] += 1
        if res["pred"] is None:
            stats["no_box"] += 1
        bucket = "accepted" if res["correct"] else "rejected"
        if len(examples[bucket]) < 15:
            examples[bucket].append({"reference": r["reference"], "pred": res["pred"]})
    return {"split": split, **dict(stats), "examples": examples}


# ---------------------------------------------------------------- v4 chat


def stream_chat(
    fs: HfFileSystem,
    repo: str,
    rev: str,
    path: str,
    target_rows: int,
    n_offsets: int,
    chunk_bytes: int,
    per_chunk: int,
    max_prompt_chars: int,
    rng: random.Random,
    seen_prompts: set[str],
    log: dict[str, Any],
) -> list[dict[str, Any]]:
    url = f"hf://datasets/{repo}@{rev}/{path}"
    size = fs.info(url)["size"]
    offsets = sorted(rng.randrange(0, size - chunk_bytes) for _ in range(n_offsets))
    counts: Counter = Counter()
    streamed: list[dict[str, Any]] = []
    with fs.open(url, "rb", block_size=chunk_bytes) as fh:
        for off in offsets:
            if len(streamed) >= target_rows:
                break
            fh.seek(off)
            buf = fh.read(chunk_bytes)
            lines = buf.split(b"\n")[1:-1]  # drop the partial first and last lines
            counts["bytes_read"] += len(buf)
            took = 0
            for raw in lines:
                if took >= per_chunk or len(streamed) >= target_rows:
                    break
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    counts["bad_json"] += 1
                    continue
                streamed.append({"_offset": off, **rec})
                took += 1
    counts["rows_streamed"] = len(streamed)

    kept: list[dict[str, Any]] = []
    reasons: Counter = Counter()
    n_turns: Counter = Counter()
    for rec in streamed:
        msgs = rec.get("messages") or []
        convo = [
            {"role": m.get("role"), "content": m.get("content") or ""}
            for m in msgs
            if m.get("role") in ("system", "user", "assistant")
        ]
        # The empty system turn these rows carry is dropped; a non-empty one is kept.
        convo = [m for m in convo if not (m["role"] == "system" and not m["content"].strip())]
        user_idx = [i for i, m in enumerate(convo) if m["role"] == "user"]
        if not user_idx:
            reasons["no_user_turn"] += 1
            continue
        to_last_user = convo[: user_idx[-1] + 1]
        first = convo[: user_idx[0] + 1]
        first_user = convo[user_idx[0]]["content"]
        reason = chat_reject_reason(to_last_user, first_user, max_prompt_chars)
        if reason is None:
            key = norm_prompt("\n".join(t["content"] for t in to_last_user))
            if key in seen_prompts:
                reason = "duplicate"
            else:
                seen_prompts.add(key)
        if reason:
            reasons[reason] += 1
            continue
        n_turns[sum(1 for m in to_last_user if m["role"] == "user")] += 1
        uuid = rec.get("uuid") or (rec.get("metadata") or {}).get("uuid")
        kept.append(
            {
                "id": f"nemotron_ifc_v4_chat_{uuid}",
                "task": "general_chat",
                "source": f"{repo}:chat",
                "source_uuid": uuid,
                "source_file": path,
                "source_byte_offset": rec["_offset"],
                "turns_to_last_user": to_last_user,
                "turns_first": first,
                "n_user_turns": sum(1 for m in to_last_user if m["role"] == "user"),
                "used_in": rec.get("used_in"),
            }
        )
    log["chat"] = {
        "file": path,
        "file_size": size,
        "n_offsets": n_offsets,
        "chunk_bytes": chunk_bytes,
        "counts": dict(counts),
        "rejected": dict(reasons.most_common()),
        "kept": len(kept),
        "user_turns_in_prompt": dict(sorted(n_turns.items())),
    }
    return kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v1-revision", required=True)
    ap.add_argument("--ifc-revision", required=True)
    ap.add_argument("--math-target", type=int, default=3000)
    ap.add_argument("--stem-target", type=int, default=1500)
    ap.add_argument("--chat-rows", type=int, default=2000)
    ap.add_argument("--per-group", type=int, default=60)
    ap.add_argument("--batch-rows", type=int, default=400)
    ap.add_argument("--max-files", type=int, default=120)
    ap.add_argument("--chat-offsets", type=int, default=250)
    ap.add_argument("--chat-chunk-bytes", type=int, default=1 << 20)
    ap.add_argument("--chat-per-chunk", type=int, default=10)
    ap.add_argument("--max-prompt-chars", type=int, default=24000)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    fs = HfFileSystem()
    api = HfApi()
    args.out.mkdir(parents=True, exist_ok=True)
    log: dict[str, Any] = {
        "seed": args.seed,
        "fetched_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "git": git_state(REPO),
        "scripts_sha256": script_hashes(
            [Path(__file__), Path(__file__).with_name("stage4_general_common.py")]
        ),
        "args": {k: str(v) for k, v in vars(args).items()},
    }

    v1 = DATASETS["v1"]["repo"]
    ifc = DATASETS["ifc_v4"]["repo"]
    v1_files = [
        f.rfilename
        for f in api.dataset_info(v1, revision=args.v1_revision, files_metadata=False).siblings
    ]
    log["revisions"] = {v1: args.v1_revision, ifc: args.ifc_revision}

    seen: set[str] = set()
    out_rows: dict[str, list] = {}
    for split, target in (("math", args.math_target), ("stem", args.stem_target)):
        files = sorted(f for f in v1_files if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
        rows = stream_v1_split(
            fs, v1, args.v1_revision, split, files, target, args.per_group,
            args.batch_rows, args.max_files, rng, seen, log,
        )
        log[split]["checker_on_dataset_replies"] = validate_checker(rows, split)
        out_rows[split] = rows
    out_rows["chat"] = stream_chat(
        fs, ifc, args.ifc_revision, "data/chat.jsonl", args.chat_rows, args.chat_offsets,
        args.chat_chunk_bytes, args.chat_per_chunk, args.max_prompt_chars, rng, seen, log,
    )

    for split, rows in out_rows.items():
        clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
        write_jsonl(args.out / f"prompts_{split}.jsonl", clean)
    # A few raw examples per split for a human look (no reply text).
    samples = {
        s: [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows[:5]]
        for s, rows in out_rows.items()
    }
    (args.out / "stream_samples.json").write_text(json.dumps(samples, indent=1, ensure_ascii=False))
    log["elapsed_s"] = round(time.time() - t0, 1)
    (args.out / "stream_report.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    for s in ("math", "stem", "chat"):
        print(s, json.dumps({k: v for k, v in log[s].items() if k != "row_groups_read"})[:2000])


if __name__ == "__main__":
    main()
