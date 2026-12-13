"""TF-SFT1 (thinking-off fix, SFT test 1) training data. CPU only, no model calls, no paid calls.

fetch  Range-reads seeded 16 MB windows of one nvidia/Nemotron-Cascade-2-SFT-Data file (NVIDIA Open Model License,
       approved in docs/decisions.md; --file, math/math_notool.jsonl by default, or science/science.jsonl with
       --kind science) with the reader of scripts/scaleup_fetch_hf.py, and keeps rows that pass every rule:
         - generator in --gen-allow (math: DeepSeek-V3.2 and -Speciale; science: GPT-OSS-120B, an open-weight model,
           allowed by the user clarification of Dec 13: the ban covers OpenAI and Meta API outputs);
         - one user turn and one assistant turn whose content is one closed <think> trace followed by the reply;
         - math: the reply keeps worked steps (at least --min-reply-chars characters and --min-reply-lines non-empty
           lines) and ends in \\boxed{...}; science: the reply boxes one option letter and the trace is at most
           --max-trace-chars characters;
         - the user text passes the global contamination blocklist (scripts/scaleup_fetch_hf.py build_global_blocklist:
           exact and 13-gram against every benchmark file including MMLU-Pro, MATH-500 and so the dev general slice,
           the Stage 3 test split, the Stage 4 general prompts) plus the full MMLU-Pro test split (exact and 13-gram),
           and is not an exact prompt of any earlier pool (Stage 1, Stage 2, mid-training v2 replay, RLVR pool) or of
           the v5 Stage 2 train file.
       Writes the kept rows with trace and reply to --out, and <out stem>_report.json next to it (drop counts).
build  Turns N kept rows into pairs (same prompt, both modes) and adds the v5 Stage 2 replay:
         - thinking on: the trace in the reasoning field (thought channel), the source reply as the content;
         - thinking off (reasoning_effort "off"): math: the source reply (working, then the boxed answer); science: the
           source trace as visible working, then the source reply (the boxed letter), since that reply has no working;
         - a share --json-share of the pairs is put in the eval's general prompt family: the MATH-500 JSON system
           prompt and user suffix (the MMLU-Pro family when the boxed answer is an option letter of a problem with
           listed options). Off rows: the source reply, then the answer as the last JSON object, templated from the
           reply's own \\boxed{} value. On rows: the trace, then the bare JSON object (as the v5 math_json rows).
         - replay: rows of outputs/scaleup/sft_stage2/final/cti_traces_v5/sft_train.jsonl whose task is a CTI task
           (t01 to t21, v5_*) or a teacher-written general family (general_math, general_math_json, general_tool_call);
           the Gemma-written general_chat and general_stem rows are left out. Rows are drawn by a seeded hash.
       Writes one train file (all rows carry reasoning_effort, null for thinking on), SHA256SUMS and build_report.json.

Usage (prod CPU node, repo root):
  PYTHONPATH=src:scripts python scripts/tf_sft1_build_data.py fetch --out data/raw/scaleup/general/tf_sft1/math_pairs_raw.jsonl
  PYTHONPATH=src:scripts python scripts/tf_sft1_build_data.py build --raw <fetch out> --out-dir outputs/scaleup/tf_sft1/data
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET = "nvidia/Nemotron-Cascade-2-SFT-Data"
FILE = "math/math_notool.jsonl"
GEN_ALLOW = ("DeepSeek-V3.2", "DeepSeek-V3.2-Speciale")
EARLIER_POOLS = (
    "data/raw/scaleup/general/sft_stage1_general_replay.jsonl",
    "data/raw/scaleup/general/sft_stage2_general_prompts.jsonl",
    "data/raw/scaleup/general/midtrain_v2_general_replay.jsonl",
    "data/raw/scaleup/general/rlvr_v2_general_pool.jsonl",
    "outputs/scaleup/sft_stage2/final/cti_traces_v5/sft_train.jsonl",
)
EXTRA_BLOCK = ("outputs/coordinator/mmlu_full/mmlu_pro_full.jsonl",)
V5_TRAIN = "outputs/scaleup/sft_stage2/final/cti_traces_v5/sft_train.jsonl"
REPLAY_GENERAL = ("general_math", "general_math_json", "general_tool_call")
MATH_SYS = ("Solve the math problem and return only the final answer in a single JSON object with "
            "format {\"answer\": \"<final_answer>\"}.")
MATH_SUFFIX = "\n\nOutput JSON format: {\"answer\": \"<final_answer>\"}"
MCQ_SYS = ("Answer the multiple-choice question carefully and return a single JSON object with "
           "format {\"choice\": \"<LETTER>\"}.")
MCQ_SUFFIX = "\n\nOutput JSON format: {\"choice\": \"<LETTER>\"}"
THINK_RE = re.compile(r"^\s*<think>(.*?)</think>(.*)$", re.DOTALL)


def git_info() -> tuple[str, int]:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "configs"], cwd=REPO,
                           capture_output=True, text=True).stdout
        return c, len([x for x in d.splitlines() if x.strip()])
    except Exception:  # noqa: BLE001
        return "unknown", -1


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(p: Path):
    with p.open(encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} with balanced braces."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k].strip()
    return None


def rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


# ------------------------------------------------------------------ fetch
def cmd_fetch(a: argparse.Namespace) -> None:
    import scaleup_fetch_hf as F  # noqa: PLC0415
    from huggingface_hub import HfApi  # noqa: PLC0415

    block, block_files = F.build_global_blocklist(
        benchmarks_glob=str(REPO / "data/processed/benchmarks/*.jsonl"),
        stage3_test_glob=str(REPO / "data/processed/stage3/2025-07-01/tasks/*_test.jsonl"),
        stage4_general_dir=None,
    )
    for f in EXTRA_BLOCK:
        texts = F._extract_texts_from_file(REPO / f)
        block.add_grouped_texts(Path(f).name, texts)
        block_files.append(f)
    earlier: set[bytes] = set()
    for f in EARLIER_POOLS:
        for r in read_jsonl(REPO / f):
            msgs = r.get("messages") or []
            txt = F.messages_user_text(msgs) if msgs else str(r.get("prompt", ""))
            if txt:
                earlier.add(F.prompt_digest(txt))
            if r.get("prompt"):
                earlier.add(F.prompt_digest(str(r["prompt"])))
    print(f"[fetch] blocklist files {len(block_files)}; earlier-pool prompts {len(earlier)}", flush=True)

    info = HfApi().dataset_info(DATASET, files_metadata=True)
    size = {s.rfilename: int(s.size) for s in info.siblings if s.size is not None}[a.file]
    reader = F.WindowedHttpJsonlReader(DATASET, a.file, size, seed=a.seed, chunk_bytes=16 << 20)
    allow = tuple(g.strip() for g in a.gen_allow.split(",") if g.strip())
    c: Counter[str] = Counter()
    reply_len_all: list[int] = []
    kept: list[dict] = []
    seen: set[bytes] = set()
    for obj in reader.iter_rows():
        c["scanned"] += 1
        gen = str(obj.get("generator") or "")
        c[f"generator:{gen or '-'}"] += 1
        if gen not in allow:
            c["drop_generator"] += 1
            continue
        msgs = obj.get("messages") or []
        users = [m for m in msgs if m.get("role") == "user"]
        asst = [m for m in msgs if m.get("role") == "assistant"]
        if len(users) != 1 or len(asst) != 1 or msgs[-1].get("role") != "assistant":
            c["drop_turns"] += 1
            continue
        m = THINK_RE.match(str(asst[0].get("content") or ""))
        if not m or "<think>" in m.group(2) or "</think>" in m.group(2):
            c["drop_think_format"] += 1
            continue
        trace, reply = m.group(1).strip(), m.group(2).strip()
        reply_len_all.append(len(reply))
        if not trace:
            c["drop_empty_trace"] += 1
            continue
        ans = last_boxed(reply)
        lines = [ln for ln in reply.splitlines() if ln.strip()]
        if ans is None or not ans:
            c["drop_no_boxed"] += 1
            continue
        if a.kind == "science":
            if not re.fullmatch(r"[A-J]", ans) or len(trace) > a.max_trace_chars:
                c["drop_science_shape"] += 1
                continue
        elif len(reply) < a.min_reply_chars or len(lines) < a.min_reply_lines:
            c["drop_reply_no_working"] += 1
            continue
        user = str(users[0]["content"])
        sys_msgs = [mm for mm in msgs if mm.get("role") == "system"]
        if len(user) + len(trace) + len(reply) > a.max_chars:
            c["drop_too_long"] += 1
            continue
        reason = block.match_reason(user)
        if reason:
            c[f"drop_blocklist_{reason}"] += 1
            continue
        d = F.prompt_digest(user)
        if d in earlier:
            c["drop_earlier_pool"] += 1
            continue
        if d in seen:
            c["drop_dup"] += 1
            continue
        seen.add(d)
        kept.append({"kind": a.kind, "source_dataset": f"{DATASET}:{a.file}", "source": str(obj.get("source") or ""),
                     "generator": gen, "license": "nvidia-open-model-license",
                     "system": str(sys_msgs[0]["content"]) if sys_msgs else None,
                     "user": user, "trace": trace, "reply": reply, "boxed": ans})
        if len(kept) >= a.target or reader.bytes_read >= a.max_bytes:
            break
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(kept):
        r["id"] = f"tf1_{a.kind}_src_{i:05d}"
    with out.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = sorted(reply_len_all)
    q = {f"p{p}": s[min(len(s) - 1, len(s) * p // 100)] for p in (10, 25, 50, 75, 90)} if s else {}
    commit, dirty = git_info()
    rep = {"dataset": DATASET, "file": a.file, "kind": a.kind, "file_size": size, "seed": a.seed, "bytes_read": reader.bytes_read,
           "kept": len(kept), "counts": dict(c), "reply_chars_quantiles_allowed_generators": q,
           "rules": {"generator_allow": allow, "min_reply_chars": a.min_reply_chars, "max_trace_chars": a.max_trace_chars,
                     "min_reply_lines": a.min_reply_lines, "max_chars": a.max_chars},
           "blocklist_files": len(block_files), "extra_blocklist": EXTRA_BLOCK, "earlier_pools": EARLIER_POOLS,
           "out": str(out), "out_sha256": sha256_file(out), "git_commit": commit, "git_dirty": dirty}
    out.with_name(out.stem + "_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------ build
NATIVE_INSTR = re.compile(r"^\s*please reason step by step[^\n]*\n+", re.I)
OPTIONS = re.compile(r"\(A\).*\(B\).*\(C\)", re.DOTALL)
LETTER = re.compile(r"^\(?\\?(?:text\{|textbf\{|mathrm\{)?\(?([A-E])\)?\}?\)?$")


def bare_problem(user: str) -> str:
    """The problem without the source's leading 'reason step by step ... boxed' instruction line."""
    return NATIVE_INSTR.sub("", user, count=1).strip()


def science_body(user: str) -> str | None:
    """Question and options of a science MCQ prompt without the leading answer-format instruction, options as
    'A) text' lines like the MMLU-Pro eval items; None when the prompt does not have that shape."""
    paras = user.split("\n\n")
    if len(paras) < 2 or not any(k in paras[0].lower() for k in ("boxed", "letter", "answer")):
        return None
    body = "\n\n".join(paras[1:]).strip()
    out, n_opt = [], 0
    for ln in body.splitlines():
        if ln.strip().lower() == "answer choices:":
            continue
        m = re.match(r"^\s*\(([A-J])\)\s*(.*)$", ln)
        if m:
            n_opt += 1
            ln = f"{m.group(1)}) {m.group(2)}"
        out.append(ln)
    if n_opt < 4 or any(k in out[-1].lower() for k in ("boxed", "final response")):
        return None
    return "\n".join(out).strip()


def pair_rows(r: dict, idx: str, use_json: bool, fam: Counter) -> list[dict]:
    """Thinking-on and thinking-off rows for one source row (see the module docstring)."""
    kind = r.get("kind", "math")
    system = [{"role": "system", "content": r["system"]}] if r.get("system") else []
    user = r["user"]
    meta = {"source_id": r["id"], "kind": kind, "generator": r["generator"], "source_dataset": r["source_dataset"],
            "license": r["license"]}
    ans = r["boxed"]
    # Visible working for the thinking-off row: the source reply for math (it carries the worked steps); for science
    # the reply is a bare boxed letter, so the source's own trace is the working, followed by that reply.
    working = r["reply"] if kind == "math" else r["trace"].strip() + "\n\n" + r["reply"]
    family = "native"
    if use_json:
        if kind == "science":
            body = science_body(user)
            if body is not None:
                family, key, val = "mmlu_json", "choice", ans
                prompt = [{"role": "system", "content": MCQ_SYS}, {"role": "user", "content": body + MCQ_SUFFIX}]
        else:
            problem = bare_problem(user)
            lm = LETTER.match(ans)
            if lm and OPTIONS.search(problem):
                family, key, val = "mmlu_json", "choice", lm.group(1)
                prompt = [{"role": "system", "content": MCQ_SYS}, {"role": "user", "content": problem + MCQ_SUFFIX}]
            elif len(ans) <= 80 and "\n" not in ans:
                family, key, val = "math_json", "answer", ans
                prompt = [{"role": "system", "content": MATH_SYS}, {"role": "user", "content": problem + MATH_SUFFIX}]
    if family == "native":
        prompt = system + [{"role": "user", "content": user}]
        on_content, off_content = r["reply"], working
        if kind == "science":
            off_content = working
    else:
        js = json.dumps({key: val}, ensure_ascii=False)
        on_content = js
        off_content = (r["reply"] if kind == "math" else r["trace"].strip()) + "\n\n" + js
    fam[f"{kind}:{family}"] += 1
    base = {"task": f"tf1_{kind}_{family}", "source": f"tf_sft1_{kind}_pairs", "meta": json.dumps(meta)}
    return [
        {**base, "id": f"tf1_{idx}_on", "reasoning_effort": None,
         "messages": prompt + [{"role": "assistant", "content": on_content, "reasoning": r["trace"]}]},
        {**base, "id": f"tf1_{idx}_off", "reasoning_effort": "off",
         "messages": prompt + [{"role": "assistant", "content": off_content}]},
    ]


def cmd_build(a: argparse.Namespace) -> None:
    rows: list[dict] = []
    fam = Counter()
    n_pairs = {"math": a.math_pairs, "science": a.science_pairs}
    used = {}
    raw_sha = {}
    for raw in a.raw.split(","):
        src = list(read_jsonl(Path(raw)))
        raw_sha[raw] = sha256_file(Path(raw))
        kind = src[0].get("kind", "math") if src else "math"
        src.sort(key=lambda r: rank(a.seed, r["id"]))
        src = src[: n_pairs[kind]]
        used[kind] = len(src)
        n_json = round(a.json_share * len(src))
        for i, r in enumerate(src):
            rows += pair_rows(r, f"{kind}_{i:05d}", i < n_json, fam)
    # Replay of v5 Stage 2 (CTI and teacher-written general families).
    cti, gen = [], []
    for r in read_jsonl(REPO / V5_TRAIN):
        t = str(r.get("task", ""))
        if re.fullmatch(r"t\d\d", t) or t.startswith("v5_"):
            cti.append(r)
        elif t in REPLAY_GENERAL:
            gen.append(r)
    cti.sort(key=lambda r: rank(a.seed, "cti:" + str(r["id"])))
    gen.sort(key=lambda r: rank(a.seed, "gen:" + str(r["id"])))
    replay = cti[: a.replay_cti] + gen[: a.replay_general]
    rep_counts = Counter()
    for r in replay:
        rep_counts[str(r.get("task"))] += 1
        rows.append({"id": f"replay_{r['id']}_{r.get('sample_idx', 0)}", "task": r.get("task"),
                     "source": f"v5_replay:{r.get('source')}", "reasoning_effort": None,
                     "meta": json.dumps({"v5_id": r["id"]}), "messages": r["messages"]})
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate row ids")
    rows.sort(key=lambda r: rank(a.seed, "mix:" + r["id"]))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = out / "tf_sft1_train.jsonl"
    with train.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    sha = sha256_file(train)
    (out / "SHA256SUMS").write_text(f"{sha}  {train.name}\n", encoding="utf-8")
    chars = Counter()
    for r in rows:
        k = "pairs_on" if r["id"].endswith("_on") and r["id"].startswith("tf1_") else (
            "pairs_off" if r["id"].startswith("tf1_") else "replay")
        for m in r["messages"]:
            chars[k] += len(m.get("content") or "") + len(m.get("reasoning") or "")
    commit, dirty = git_info()
    rep = {"raw": a.raw, "raw_sha256": raw_sha, "seed": a.seed, "pairs": used,
           "json_share": a.json_share, "families": dict(fam), "replay": dict(rep_counts),
           "replay_pool": {"cti": len(cti), "general": len(gen)}, "rows": len(rows),
           "chars": dict(chars), "tokens_est": {k: v // 4 for k, v in chars.items()},
           "token_note": "characters / 4, an estimate (math text runs nearer 3 characters per token)",
           "train": str(train), "train_sha256": sha, "git_commit": commit, "git_dirty": dirty}
    (out / "build_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--file", default=FILE)
    p.add_argument("--kind", choices=("math", "science"), default="math")
    p.add_argument("--gen-allow", default=",".join(GEN_ALLOW))
    p.add_argument("--max-trace-chars", type=int, default=10**9)
    p.add_argument("--target", type=int, default=4000)
    p.add_argument("--max-bytes", type=int, default=3 << 30)
    p.add_argument("--min-reply-chars", type=int, default=400)
    p.add_argument("--min-reply-lines", type=int, default=4)
    p.add_argument("--max-chars", type=int, default=36000)
    p = sub.add_parser("build")
    p.add_argument("--raw", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--math-pairs", type=int, default=2000)
    p.add_argument("--science-pairs", type=int, default=2000)
    p.add_argument("--json-share", type=float, default=0.4)
    p.add_argument("--replay-cti", type=int, default=5000)
    p.add_argument("--replay-general", type=int, default=800)
    a = ap.parse_args()
    {"fetch": cmd_fetch, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
