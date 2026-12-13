"""Data fixes for the final rerun (docs/stages/modal_rerun.md). Run on a compute node only.

Subcommands:
  postcut   Drop rows that mention an ATT&CK technique or tactic ID created on or after the cutoff (2025-07-01).
            The ID list and the matching rule are the ones of the Dec 10 benchmark audit
            (outputs/benchmark_scaleup/audit/subject_inventory: context.json ``post_technique_ids``, TECH_RE over
            every string value of the row, JSON strings inside a value included, ``role`` and ``reasoning_effort``
            skipped, dashes unified and whitespace collapsed). Kept lines are written byte for byte, with the same
            shard names, plus SHA256SUMS and report.json. ``--count-only`` writes the report only.
  split     SFT Stage 1: rows whose rendered length is over --max-tokens are split at turn boundaries into chunks
            that fit; a row that cannot be split (one turn too long) is dropped. Halo has no per-turn loss mask
            (completion-only masking trains every model turn), so chunks never repeat an assistant turn: chunk 1 is
            the conversation from its start; a later chunk is the leading system messages plus the first user
            message (the task statement), then the next exchanges (user or tool messages and the assistant reply).
            Lengths come from the same render as the bake check follow-up (the training chat template with the
            row's reasoning_effort, tokenizer of the base model, no special tokens added; Halo drops a row of more
            than max_length tokens). Rows at or under the limit are written byte for byte.
  bakestats Packed rows, documents, tokens and trained tokens of a Halo prepare_dataset.py output, and the
            length-filter line of its log.

Seed: none needed (no sampling; the output is a deterministic function of the input).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

CUTOFF = "2025-07-01"
TECH_RE = re.compile(r"(?<![A-Za-z0-9])(T\d{4}(?:\.\d{3})?|TA\d{4})(?![A-Za-z0-9])")
DASHES = {ord(c): "-" for c in "‐‑‒–—―−﹘﹣－"}
SKIP_KEYS = {"role", "reasoning_effort"}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def fresh_dir(path: Path) -> Path:
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    path.mkdir(parents=True)
    return path


def git_meta() -> dict:
    import subprocess

    here = str(Path(__file__).resolve().parent)

    def g(*a: str) -> str:
        try:
            return subprocess.run(["git", "-C", here, *a], capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    # Inside the Halo image there may be no git: the sbatch passes the commit in RERUN_GIT_COMMIT.
    commit = g("rev-parse", "HEAD") or os.environ.get("RERUN_GIT_COMMIT", "")
    dirty = g("status", "--porcelain", "--", ".") if g("rev-parse", "HEAD") else os.environ.get("RERUN_GIT_DIRTY", "")
    return {"git_commit": commit, "git_dirty": bool(dirty and dirty != "0"),
            "host": os.uname().nodename, "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
            "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}


# ---------------------------------------------------------------------------------------------------------------------
# postcut
# ---------------------------------------------------------------------------------------------------------------------


def _walk(obj, out: list[str]) -> None:
    """Every string value of a row, including JSON documents stored inside a string (the audit's walk)."""
    if isinstance(obj, str):
        s = obj.strip()
        if s[:1] in "{[" and s[-1:] in "}]":
            try:
                _walk(json.loads(s), out)
                return
            except (ValueError, RecursionError):
                pass
        if obj:
            out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k not in SKIP_KEYS:
                _walk(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, out)


def row_text(row: dict) -> str:
    out: list[str] = []
    _walk(row, out)
    return " ¦ ".join(" ".join(s.translate(DASHES).split()) for s in out)


def message_text(row: dict) -> str:
    """Only what training renders: the messages (content and reasoning)."""
    out: list[str] = []
    _walk(row.get("messages") or [], out)
    return " ¦ ".join(" ".join(s.translate(DASHES).split()) for s in out)


_POST: frozenset[str] = frozenset()


def _init_post(ids: list[str]) -> None:
    global _POST
    _POST = frozenset(ids)


def _postcut_file(job: tuple[str, str | None]) -> dict:
    src, dst = job
    rows = kept = 0
    dropped: list[dict] = []
    by_id: collections.Counter = collections.Counter()
    by_source: collections.Counter = collections.Counter()
    outside_messages = 0
    fo = open(dst, "wb") if dst else None
    try:
        with open(src, "rb") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rows += 1
                row = json.loads(line)
                hits = set(TECH_RE.findall(row_text(row))) & _POST
                if hits:
                    in_msgs = set(TECH_RE.findall(message_text(row))) & _POST
                    outside_messages += not in_msgs
                    by_id.update(hits)
                    by_source[str(row.get("source") or "")] += 1
                    dropped.append({"id": row.get("id"), "source": row.get("source"), "ids": sorted(hits),
                                    "in_messages": sorted(in_msgs)})
                    continue
                kept += 1
                if fo:
                    fo.write(line if line.endswith(b"\n") else line + b"\n")
    finally:
        if fo:
            fo.close()
    return {"file": src, "rows": rows, "kept": kept, "dropped": len(dropped), "by_id": dict(by_id),
            "by_source": dict(by_source), "dropped_rows_hit_outside_messages_only": outside_messages,
            "dropped_list": dropped}


def cmd_postcut(a) -> None:
    ctx = json.loads(Path(a.ids_json).read_text(encoding="utf-8"))
    ids = sorted(ctx["post_technique_ids"])
    if ctx.get("cutoff") and ctx["cutoff"] != CUTOFF:
        raise SystemExit(f"context cutoff {ctx['cutoff']} is not {CUTOFF}")
    srcs = sorted(str(p) for p in Path(a.src_dir).glob(a.glob))
    if not srcs:
        raise SystemExit(f"no {a.glob} under {a.src_dir}")
    out = None if a.count_only else fresh_dir(Path(a.out_dir))
    jobs = [(s, None if out is None else str(out / Path(s).name)) for s in srcs]
    with Pool(min(a.nproc, len(jobs)), initializer=_init_post, initargs=(ids,)) as pool:
        res = pool.map(_postcut_file, jobs)
    rep_dir = Path(a.report_dir) if a.count_only else out
    rep_dir.mkdir(parents=True, exist_ok=True)
    tot_by_id: collections.Counter = collections.Counter()
    tot_by_source: collections.Counter = collections.Counter()
    for r in res:
        tot_by_id.update(r["by_id"])
        tot_by_source.update(r["by_source"])
    report = {
        "what": "rows mentioning an ATT&CK technique or tactic ID created on or after the cutoff, dropped",
        "cutoff": CUTOFF, "ids_json": a.ids_json, "ids_json_sha256": sha256_file(a.ids_json), "ids": ids,
        "rule": "TECH_RE over every string value of the row (audit subject_lib.row_text), hit if in ids",
        "src_dir": a.src_dir, "count_only": bool(a.count_only), **git_meta(),
        "rows_in": sum(r["rows"] for r in res), "rows_kept": sum(r["kept"] for r in res),
        "rows_dropped": sum(r["dropped"] for r in res),
        "dropped_rows_hit_outside_messages_only": sum(r["dropped_rows_hit_outside_messages_only"] for r in res),
        "dropped_rows_by_id": dict(tot_by_id.most_common()), "dropped_rows_by_source": dict(tot_by_source.most_common()),
        "files": [{k: v for k, v in r.items() if k != "dropped_list"} for r in res],
        "sources": {Path(s).name: sha256_file(s) for s in srcs},
    }
    with open(rep_dir / "dropped_rows.jsonl", "w", encoding="utf-8") as fo:
        for r in res:
            for d in r["dropped_list"]:
                fo.write(json.dumps({"file": Path(r["file"]).name, **d}, ensure_ascii=False) + "\n")
    if out is not None:
        sums = {Path(j[1]).name: sha256_file(j[1]) for j in jobs}
        (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
        report["outputs"] = sums
    (rep_dir / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("rows_in", "rows_kept", "rows_dropped",
                                             "dropped_rows_hit_outside_messages_only")}))


# ---------------------------------------------------------------------------------------------------------------------
# split
# ---------------------------------------------------------------------------------------------------------------------


class Renderer:
    def __init__(self, model: str, template: str) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model)
        self.tmpl = Path(template).read_text(encoding="utf-8")

    def length(self, messages: list[dict], effort) -> int:
        text = self.tok.apply_chat_template(messages, chat_template=self.tmpl, tokenize=False,
                                            reasoning_effort=effort)
        return len(self.tok.encode(text, add_special_tokens=False))

    def reply_tokens(self, messages: list[dict]) -> int:
        return sum(len(self.tok.encode(m.get("content") or "", add_special_tokens=False))
                   for m in messages if m["role"] == "assistant")


def exchanges(rest: list[dict]) -> list[list[dict]]:
    """Messages after the leading system ones, as exchanges. An exchange starts at a user message and runs to the
    next user message that follows an assistant reply, so a tool result always stays with the call before it.
    Trailing messages with no assistant reply (nothing to train) are left out."""
    out: list[list[dict]] = []
    cur: list[dict] = []
    for m in rest:
        if m["role"] == "user" and any(x["role"] == "assistant" for x in cur):
            out.append(cur)
            cur = []
        cur.append(m)
    if any(x["role"] == "assistant" for x in cur):
        out.append(cur)
    return out


def split_row(row: dict, rend: Renderer, limit: int) -> tuple[list[list[dict]], dict]:
    msgs = row["messages"]
    effort = row.get("reasoning_effort")
    k = 0
    while k < len(msgs) and msgs[k]["role"] == "system":
        k += 1
    head, rest = msgs[:k], msgs[k:]
    info = {"exchanges": 0, "exchanges_dropped": 0, "reply_tokens_dropped": 0}
    if not rest or rest[0]["role"] != "user":
        return [], {**info, "reason": "no first user message"}
    ex = exchanges(rest)
    info["exchanges"] = len(ex)
    anchor = rest[0]

    def build(group: list[int]) -> list[dict]:
        body = [m for i in group for m in ex[i]]
        return head + body if group[0] == 0 else head + [anchor] + body

    chunks: list[list[int]] = []
    cur: list[int] = []
    for i in range(len(ex)):
        if cur and rend.length(build(cur + [i]), effort) <= limit:
            cur.append(i)
            continue
        if cur:
            chunks.append(cur)
            cur = []
        if rend.length(build([i]), effort) <= limit:
            cur = [i]
        else:
            info["exchanges_dropped"] += 1
            info["reply_tokens_dropped"] += rend.reply_tokens(ex[i])
    if cur:
        chunks.append(cur)
    return [build(c) for c in chunks], info


def cmd_split(a) -> None:
    rend = Renderer(a.model, a.template)
    out = fresh_dir(Path(a.out_dir))
    dst = out / Path(a.src).name
    c: collections.Counter = collections.Counter()
    by_task: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    log = open(out / "split_rows.jsonl", "w", encoding="utf-8")
    t0 = time.time()
    with open(a.src, "rb") as fh, open(dst, "wb") as fo:
        for line in fh:
            if not line.strip():
                continue
            c["rows_in"] += 1
            if len(line) < a.min_bytes:
                fo.write(line)
                c["rows_out"] += 1
                continue
            row = json.loads(line)
            n = rend.length(row["messages"], row.get("reasoning_effort"))
            c["rows_tokenized"] += 1
            if n <= a.max_tokens:
                fo.write(line)
                c["rows_out"] += 1
                continue
            task = str(row.get("task"))
            reply = rend.reply_tokens(row["messages"])
            try:
                parts, info = split_row(row, rend, a.max_tokens)
            except Exception as e:  # a render error: the row is dropped whole, with the reason logged
                parts, info = [], {"exchanges": 0, "exchanges_dropped": 0, "reply_tokens_dropped": reply,
                                   "reason": f"render error: {type(e).__name__}: {str(e)[:200]}"}
                c["rows_render_error"] += 1
            if not parts:
                info["reply_tokens_dropped"] = reply
            elif task in a.first_chunk_only and len(parts) > 1:
                # Chat rows: a later chunk's user turns refer to replies it cannot see ("that script looks solid"),
                # so only the first chunk (the conversation from its start) is kept.
                info["chunks_left_out_first_only"] = len(parts) - 1
                info["reply_tokens_dropped"] += sum(rend.reply_tokens(p) for p in parts[1:])
                parts = parts[:1]
            t = by_task[task]
            t["rows_over"] += 1
            t["tokens_over"] += n
            t["reply_tokens_over"] += reply
            t["exchanges"] += info["exchanges"]
            t["exchanges_dropped"] += info["exchanges_dropped"]
            t["reply_tokens_dropped"] += info["reply_tokens_dropped"]
            t["chunks_left_out_first_only"] += info.get("chunks_left_out_first_only", 0)
            rec = {"id": row.get("id"), "task": task, "source": row.get("source"), "tokens": n, "reply_tokens": reply,
                   **info, "parts": []}
            if not parts:
                t["rows_dropped_whole"] += 1
                rec["dropped"] = True
            for j, msgs in enumerate(parts):
                new = dict(row)
                new["id"] = f"{row.get('id')}#part{j + 1}of{len(parts)}"
                new["messages"] = msgs
                ln = rend.length(msgs, row.get("reasoning_effort"))
                if ln > a.max_tokens:
                    raise SystemExit(f"{new['id']}: chunk of {ln} tokens over the limit")
                rt = rend.reply_tokens(msgs)
                t["chunks"] += 1
                t["chunk_tokens"] += ln
                t["chunk_reply_tokens"] += rt
                rec["parts"].append({"tokens": ln, "reply_tokens": rt, "messages": len(msgs)})
                fo.write((json.dumps(new, ensure_ascii=False) + "\n").encode("utf-8"))
                c["rows_out"] += 1
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
    log.close()
    tot = collections.Counter()
    for t in by_task.values():
        tot.update(t)
    sums = {dst.name: sha256_file(dst)}
    (out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums.items()))
    report = {"what": "SFT Stage 1 rows over max_tokens split at turn boundaries (see the script docstring)",
              "src": a.src, "src_sha256": sha256_file(a.src), "template": a.template,
              "template_sha256": sha256_file(a.template), "model": a.model, "max_tokens": a.max_tokens,
              "min_bytes_tokenized": a.min_bytes, "first_chunk_only": sorted(a.first_chunk_only), **git_meta(), "seconds": round(time.time() - t0), **dict(c),
              "over_limit_total": dict(tot), "over_limit_by_task": {k: dict(v) for k, v in sorted(by_task.items())},
              "outputs": sums}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({**dict(c), **dict(tot)}))


# ---------------------------------------------------------------------------------------------------------------------
# bakestats
# ---------------------------------------------------------------------------------------------------------------------


def cmd_bakestats(a) -> None:
    import numpy as np
    from datasets import load_from_disk

    p = Path(a.baked)
    ds = load_from_disk(str(p / "train") if (p / "train").exists() else str(p)).with_format("numpy")
    rows = len(ds)
    docs = tokens = trained = longest = 0
    for i in range(rows):
        r = ds[i]
        sl = r["seq_lengths"]
        docs += len(sl)
        tokens += int(len(r["input_ids"]))
        trained += int((r["labels"] != -100).sum())
        longest = max(longest, int(np.max(sl)) if len(sl) else 0)
    filt = ""
    if a.log and Path(a.log).is_file():
        for ln in Path(a.log).read_text(errors="replace").splitlines():
            if "Filtered out" in ln:
                filt = ln.split("INFO", 1)[-1].strip()
    out = {"baked": a.baked, "packed_rows": rows, "steps_at_4_ranks": -(-rows // 4), "documents": docs,
           "tokens": tokens, "trained_tokens": trained, "longest_document": longest, "length_filter": filt}
    print(json.dumps(out))


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("postcut")
    p.add_argument("--ids-json", required=True)
    p.add_argument("--src-dir", required=True)
    p.add_argument("--glob", default="*.jsonl")
    p.add_argument("--out-dir", default="")
    p.add_argument("--count-only", action="store_true")
    p.add_argument("--report-dir", default="")
    p.add_argument("--nproc", type=int, default=8)
    p = sub.add_parser("split")
    p.add_argument("--src", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--template", required=True)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--min-bytes", type=int, default=16000,
                   help="lines shorter than this many bytes are copied without tokenizing")
    p.add_argument("--first-chunk-only", default=set(), type=lambda s: {x for x in s.split(",") if x},
                   help="comma-separated tasks whose split rows keep only their first chunk")
    p = sub.add_parser("bakestats")
    p.add_argument("--baked", required=True)
    p.add_argument("--log", default="")
    a = ap.parse_args()
    if a.cmd == "postcut" and not a.count_only and not a.out_dir:
        raise SystemExit("--out-dir is required unless --count-only")
    if a.cmd == "postcut" and a.count_only and not a.report_dir:
        raise SystemExit("--report-dir is required with --count-only")
    {"postcut": cmd_postcut, "split": cmd_split, "bakestats": cmd_bakestats}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
