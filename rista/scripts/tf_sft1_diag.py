"""TF-SFT1 (thinking-off fix, SFT test 1) diagnostics. CPU only, no model calls.

Subcommands:
  lengths      completion tokens per benchmark for saved thinking-off runs, next to the lenient
               means already computed by scripts/stage5_lenient_rescore.py (--lenient NAME=JSON).
  probe-build  builds the probe items: 50 math and 50 MCQ prompts from the Nemotron-Cascade-2 RL
               general pool (not an eval source), each in three arms: native (the source's own
               "reason step by step ... boxed" instruction, no system prompt), plain (the bare
               question, no system prompt) and eval (the eval's JSON system prompt and user suffix,
               as for MATH-500 and MMLU-Pro). Prompts that appear in the v5 Stage 2 general rows are
               skipped.
  probe-score  strict and lenient (reply) means and completion tokens per arm and kind, from the
               predictions of scripts/slurm/tf_sft1_probe.sbatch.
  replay-len   reply length (characters) of the math and science rows of a general replay file.

Usage (prod CPU node, repo root, PYTHONPATH=src):
  python scripts/tf_sft1_diag.py lengths --run base=DIR ... --lenient base=JSON ... --out OUT.md
  python scripts/tf_sft1_diag.py probe-build --pool data/raw/scaleup/general/rlvr_v2_general_pool.jsonl \
      --v5 outputs/scaleup/sft_stage2/final/cti_traces_v5/sft_train.jsonl --out DIR --seed 42
  python scripts/tf_sft1_diag.py probe-score --run RISTA=DIR --out OUT.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MATH_SYS = ("Solve the math problem and return only the final answer in a single JSON object with "
            "format {\"answer\": \"<final_answer>\"}.")
MATH_SUFFIX = "\n\nOutput JSON format: {\"answer\": \"<final_answer>\"}"
MCQ_SYS = ("Answer the multiple-choice question carefully and return a single JSON object with "
           "format {\"choice\": \"<LETTER>\"}.")
MCQ_SUFFIX = "\n\nOutput JSON format: {\"choice\": \"<LETTER>\"}"
NATIVE_MATH = "Please reason step by step, and put your final answer within \\boxed{}.\n\n"
ARMS = ("native", "plain", "eval")
OPT_LINE = re.compile(r"^\s*\(?([A-J])[\).:]\s+\S")


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                yield json.loads(ln)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def tok_stats(vals: list[int]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {"n": len(s), "mean": statistics.fmean(s), "median": statistics.median(s),
            "p10": s[len(s) // 10], "p90": s[(9 * len(s)) // 10],
            "short_le16": sum(v <= 16 for v in s) / len(s)}


def pred_files(spec: str, part: str) -> list[Path]:
    files: list[Path] = []
    for d in spec.split("+"):
        files += sorted(Path(d, part).glob("predictions_seed*.jsonl"))
    return files


# ---------------------------------------------------------------- lengths
def cmd_lengths(a: argparse.Namespace) -> None:
    runs = dict(r.split("=", 1) for r in a.run)
    len_json = dict(r.split("=", 1) for r in a.lenient)
    stats: dict[str, dict[str, dict]] = {}
    for name, spec in runs.items():
        toks: dict[str, list[int]] = defaultdict(list)
        for f in pred_files(spec, a.part):
            for r in read_jsonl(f):
                u = r.get("usage") or {}
                ct = u.get("completion_tokens")
                if ct is not None:
                    toks[r["task"]].append(int(ct))
        stats[name] = {t: tok_stats(v) for t, v in toks.items()}
        if name in len_json:
            lj = json.loads(Path(len_json[name]).read_text())
            for t, e in lj.items():
                stats[name].setdefault(t, {"n": 0})
                stats[name][t]["lenient"] = e.get("lenient")
                stats[name][t]["strict"] = e.get("strict")
    names = list(runs)
    tasks = sorted({t for s in stats.values() for t in s})
    general = ("mmlu_pro", "math500", "ifeval", "bfcl", "refusal_set")
    order = [t for t in general if t in tasks] + [t for t in tasks if t not in general]
    lines = [f"# Thinking-off reply length and lenient score per benchmark ({a.part} part)", "",
             "Mean completion tokens per reply (all seeds), share of replies with at most 16 tokens, and the "
             "lenient (reply) mean x100 from scripts/stage5_lenient_rescore.py. Runs: "
             + "; ".join(f"{n} = {runs[n]}" for n in names), "",
             "| benchmark | " + " | ".join(f"{n} tok | {n} <=16 | {n} lenient" for n in names) + " |",
             "| --- | " + " | ".join("---: | ---: | ---:" for _ in names) + " |"]
    for t in order:
        cells = []
        for n in names:
            e = stats[n].get(t, {})
            cells.append(f"{e['mean']:.0f}" if e.get("n") else "")
            cells.append(f"{100 * e['short_le16']:.0f}%" if e.get("n") else "")
            cells.append(f"{100 * e['lenient']:.1f}" if e.get("lenient") is not None else "")
        lines.append(f"| {t} | " + " | ".join(cells) + " |")
    lines += ["", f"git commit {git_commit()}"]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- probe-build
def split_mcq(prompt: str) -> str | None:
    """The question and its options without the source's answer-format instruction (first paragraph)."""
    paras = prompt.split("\n\n")
    if len(paras) < 2:
        return None
    first = paras[0].lower()
    if len(paras[0]) > 400 or not any(k in first for k in ("boxed", "answer", "option")):
        return None
    body = "\n\n".join(paras[1:]).strip()
    letters = [m.group(1) for ln in body.splitlines() if (m := OPT_LINE.match(ln))]
    if len(letters) < 4 or letters[0] != "A":
        return None
    # The body must not carry a second format instruction after the options.
    tail = body.splitlines()[-1].lower()
    if any(k in tail for k in ("boxed", "answer:", "format")):
        return None
    return body


def make_item(iid: str, task: str, arm: str, kind: str, src: dict, prompt: list[dict], answer: dict) -> dict:
    return {"id": iid, "task": task, "split": "test", "prompt": prompt,
            "answer": json.dumps(answer, ensure_ascii=False),
            "meta": {"source": src["source"], "source_id": src["id"], "date": None,
                     "license": src["license"], "generator_version": "tf_sft1_probe_0.1",
                     "train_ok": False, "extra": {"arm": arm, "kind": kind}}}


def cmd_probe_build(a: argparse.Namespace) -> None:
    v5_users: list[str] = []
    for r in read_jsonl(Path(a.v5)):
        if str(r.get("task", "")).startswith("general"):
            v5_users += [norm(m["content"]) for m in r["messages"] if m["role"] == "user"]
    blob = "\n".join(v5_users)
    math, mcq = [], []
    skipped = defaultdict(int)
    for r in read_jsonl(Path(a.pool)):
        if r["bucket"] == "math_rl":
            exp = str(r.get("expected_answer", "")).strip()
            if not exp or len(exp) > 20 or len(r["prompt"]) > 1500:
                skipped["math_shape"] += 1
                continue
            if norm(r["prompt"]) in blob:
                skipped["math_in_v5"] += 1
                continue
            math.append(r)
        elif r.get("dataset") == "nano_v3_sft_profiled_stem_mcqa":
            body = split_mcq(r["prompt"])
            exp = str(r.get("expected_answer", "")).strip()
            if body is None or not re.fullmatch(r"[A-J]", exp) or len(body) > 2500:
                skipped["mcq_shape"] += 1
                continue
            if norm(body[:300]) in blob:
                skipped["mcq_in_v5"] += 1
                continue
            r["_body"] = body
            mcq.append(r)
    math.sort(key=lambda r: rank(a.seed, r["id"]))
    mcq.sort(key=lambda r: rank(a.seed, r["id"]))
    math, mcq = math[: a.n], mcq[: a.n]
    out = Path(a.out)
    arms: dict[str, list[dict]] = {arm: [] for arm in ARMS}
    for i, r in enumerate(math):
        q = r["prompt"].strip()
        ans = {"answer": str(r["expected_answer"]).strip()}
        arms["native"].append(make_item(f"probe_native_math_{i:03d}", "math500", "native", "math", r,
                                        [{"role": "user", "content": NATIVE_MATH + q}], ans))
        arms["plain"].append(make_item(f"probe_plain_math_{i:03d}", "math500", "plain", "math", r,
                                       [{"role": "user", "content": q}], ans))
        arms["eval"].append(make_item(f"probe_eval_math_{i:03d}", "math500", "eval", "math", r,
                                      [{"role": "system", "content": MATH_SYS},
                                       {"role": "user", "content": q + MATH_SUFFIX}], ans))
    for i, r in enumerate(mcq):
        ans = {"choice": r["expected_answer"]}
        arms["native"].append(make_item(f"probe_native_mcq_{i:03d}", "mmlu_pro", "native", "mcq", r,
                                        [{"role": "user", "content": r["prompt"].strip()}], ans))
        arms["plain"].append(make_item(f"probe_plain_mcq_{i:03d}", "mmlu_pro", "plain", "mcq", r,
                                       [{"role": "user", "content": r["_body"]}], ans))
        arms["eval"].append(make_item(f"probe_eval_mcq_{i:03d}", "mmlu_pro", "eval", "mcq", r,
                                      [{"role": "system", "content": MCQ_SYS},
                                       {"role": "user", "content": r["_body"] + MCQ_SUFFIX}], ans))
    for arm, items in arms.items():
        d = out / "inputs" / arm / "subset"
        d.mkdir(parents=True, exist_ok=True)
        with (d / f"probe_{arm}.jsonl").open("w", encoding="utf-8") as fh:
            for it in items:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    meta = {"pool": a.pool, "v5": a.v5, "seed": a.seed, "n_math": len(math), "n_mcq": len(mcq),
            "skipped": dict(skipped), "git_commit": git_commit()}
    (out / "probe_build.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


# ---------------------------------------------------------------- probe-score
def cmd_probe_score(a: argparse.Namespace) -> None:
    sys.path.insert(0, str(REPO / "scripts"))
    import yaml  # noqa: PLC0415
    from stage5_lenient_rescore import item_map, reply_keys, rescore_part  # noqa: PLC0415

    from cybercti.catalogs import CatalogBundle  # noqa: PLC0415

    keys = reply_keys(yaml.safe_load(Path(a.tasks).read_text()))
    cat = CatalogBundle.load_default(a.catalog_dir)
    rows = []
    detail = {}
    for spec in a.run:
        name, d = spec.split("=", 1)
        d = Path(d)
        items = item_map(Path(a.items) / "inputs")
        for arm in ARMS:
            f = d / arm / "predictions_seed42.jsonl"
            if not f.exists():
                continue
            preds = list(read_jsonl(f))
            for kind in ("math", "mcq"):
                sub = [p for p in preds if f"_{kind}_" in p["id"]]
                tmp = d / arm / f"_tmp_{kind}.jsonl"
                tmp.write_text("".join(json.dumps(p) + "\n" for p in sub), encoding="utf-8")
                res = rescore_part(tmp, items, cat, keys)
                tmp.unlink()
                e = next(iter(res.values()))
                toks = [int((p.get("usage") or {}).get("completion_tokens") or 0) for p in sub]
                st = tok_stats(toks)
                trunc = sum(p.get("finish_reason") == "length" for p in sub)
                rows.append((name, arm, kind, len(sub), e["strict"], e["lenient"], e["parse_fail"],
                             st["mean"], st["median"], st["short_le16"], trunc))
                detail[f"{name}/{arm}/{kind}"] = {"res": {k: v for k, v in e.items() if not k.startswith("item")},
                                                  "tokens": st, "truncated": trunc}
    lines = ["# TF-SFT1 thinking-off probe (non-eval prompts, seed 42)", "",
             "Arms: native = the source's own instruction to reason step by step and box the answer, no system "
             "prompt; plain = the bare question, no system prompt; eval = the eval's JSON system prompt and "
             "JSON user suffix (MATH-500 and MMLU-Pro shape). Lenient = last JSON object, last boxed or final "
             "answer line, or last option letter in the reply (scripts/stage5_lenient_rescore.py, reply level).",
             "",
             "| model | arm | kind | n | strict | lenient | parse fail strict | mean tokens | median tokens | <=16 tokens | truncated |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {100 * r[4]:.1f} | {100 * r[5]:.1f} | "
                     f"{100 * r[6]:.0f}% | {r[7]:.0f} | {r[8]:.0f} | {100 * r[9]:.0f}% | {r[10]} |")
    lines += ["", f"git commit {git_commit()}"]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps(detail, indent=1), encoding="utf-8")
    print("\n".join(lines))


# ---------------------------------------------------------------- replay-len
def cmd_replay_len(a: argparse.Namespace) -> None:
    by: dict[str, list[int]] = defaultdict(list)
    gen: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    boxed_only: dict[str, int] = defaultdict(int)
    for r in read_jsonl(Path(a.file)):
        dom = r.get("domain", "?")
        gen[dom][r.get("generator", "")] += 1
        reply = "".join(m["content"] for m in r["messages"] if m["role"] == "assistant")
        by[dom].append(len(reply))
        if len(reply) < 40:
            boxed_only[dom] += 1
    out = {d: {"chars": tok_stats(v), "under_40_chars": boxed_only[d], "generators": dict(gen[d])}
           for d, v in by.items()}
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- paired
def cmd_paired(a: argparse.Namespace) -> None:
    """Lenient (reply) means of the general slice per benchmark and overall, and paired item deltas with 2 SE,
    from scripts/stage5_lenient_rescore.py --run JSON outputs (one JSON per run)."""
    runs = dict(r.split("=", 1) for r in a.run)
    data = {n: json.loads(Path(p).read_text()) for n, p in runs.items()}
    tok = dict(r.split("=", 1) for r in a.tokens)
    names = list(runs)
    ref = a.ref
    benches = sorted(set.intersection(*[set(d) for d in data.values()]))
    lines = [f"# Dev general slice, lenient (reply) means x100, paired item deltas vs {ref} (2 SE)", "",
             "| benchmark | " + " | ".join(names) + " | " + " | ".join(f"{n} - {ref}" for n in names if n != ref) + " |",
             "| --- | " + " | ".join("---:" for _ in names) + " | " + " | ".join("---:" for n in names if n != ref) + " |"]
    allpairs: dict[str, list[float]] = defaultdict(list)
    allvals: dict[str, list[float]] = defaultdict(list)
    for b in benches + ["ALL"]:
        cells, dcells = [], []
        for n in names:
            if b == "ALL":
                v = allvals[n]
            else:
                v = list(data[n][b]["item_lenient"].values())
                allvals[n] += v
            cells.append(f"{100 * statistics.fmean(v):.1f}")
        for n in names:
            if n == ref:
                continue
            if b == "ALL":
                d = allpairs[n]
            else:
                ia, ir = data[n][b]["item_lenient"], data[ref][b]["item_lenient"]
                d = [ia[i] - ir[i] for i in ia if i in ir]
                allpairs[n] += d
            se = statistics.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan")
            dcells.append(f"{100 * statistics.fmean(d):+.1f} ({200 * se:.1f})")
        lines.append(f"| {b} | " + " | ".join(cells) + " | " + " | ".join(dcells) + " |")
    if tok:
        lines += ["", "Mean completion tokens per reply (MMLU-Pro, MATH-500, all five):", ""]
        for n, d in tok.items():
            t: dict[str, list[int]] = defaultdict(list)
            for f in sorted(Path(d, "general").glob("predictions_seed*.jsonl")):
                for r in read_jsonl(f):
                    t[r["task"]].append(int((r.get("usage") or {}).get("completion_tokens") or 0))
            allt = [x for v in t.values() for x in v]
            lines.append(f"- {n}: MMLU-Pro {statistics.fmean(t['mmlu_pro']):.0f}, MATH-500 "
                         f"{statistics.fmean(t['math500']):.0f}, all {statistics.fmean(allt):.0f}")
    lines += ["", f"git commit {git_commit()}"]
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lengths")
    p.add_argument("--run", action="append", default=[], metavar="NAME=DIR[+DIR]")
    p.add_argument("--lenient", action="append", default=[], metavar="NAME=JSON")
    p.add_argument("--part", default="final")
    p.add_argument("--out", required=True)
    p = sub.add_parser("probe-build")
    p.add_argument("--pool", required=True)
    p.add_argument("--v5", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("probe-score")
    p.add_argument("--run", action="append", default=[], metavar="NAME=DIR")
    p.add_argument("--items", required=True, help="the probe-build output folder")
    p.add_argument("--tasks", default=str(REPO / "configs/tasks.yaml"))
    p.add_argument("--catalog-dir", default=str(REPO / "data/raw/catalogs"))
    p.add_argument("--out", required=True)
    p = sub.add_parser("paired")
    p.add_argument("--run", action="append", default=[], metavar="NAME=LENIENT_JSON")
    p.add_argument("--ref", required=True)
    p.add_argument("--tokens", action="append", default=[], metavar="NAME=RUN_DIR")
    p.add_argument("--out", required=True)
    p = sub.add_parser("replay-len")
    p.add_argument("--file", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"lengths": cmd_lengths, "probe-build": cmd_probe_build, "probe-score": cmd_probe_score,
     "replay-len": cmd_replay_len, "paired": cmd_paired}[a.cmd](a)


if __name__ == "__main__":
    main()
