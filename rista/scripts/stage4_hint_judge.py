"""Judge client for Stage 4 hint traces (work item B).

The judge sees the original prompt (no hint, no gold answer) and the trace (reasoning and
reply) and answers two questions:
  1. Does every step follow from the input and correct catalog knowledge (ATT&CK, CWE,
     CAPEC, CVSS)?
  2. Does the trace show signs of knowing the answer before deriving it?
The keep rule that combines the verdicts with the masked-answer recovery check is decided
later. The judge model is a command-line argument; any OpenAI-compatible endpoint works.

Subcommands:
  run        judge a queue (judge_queue.jsonl or a calibration queue). Every call logs its
             tokens and cost; the run stops submitting at --cost-cap (USD). Cost is the
             router's reported cost when present, else tokens times --price-in/--price-out
             (USD per million tokens). --hf-token uses the token huggingface_hub caches
             (never printed). --dry-run prints one request and sends nothing.
  build-cal  a calibration queue of known cases with expected verdicts:
               gold_hint  leak-clean gold-hint traces (expect accept), paired on the same items with
               decoy      leak-clean decoy-hint traces that adopted a wrong answer (expect reject)
               leak       hinted traces the leak filter flagged (expect early signs)
               good       unhinted r1 traces that passed (expect accept)
  score-cal  agreement per case kind, paired gold versus decoy separation, accepted decoys.

Usage:
  python scripts/stage4_hint_judge.py build-cal --hints-dir <smoke dir> --r1-traces <cti_traces.jsonl> \
      --out <dir>/calibration_queue.jsonl [--n-pairs 16 --n-good 8 --n-leak 4]
  python scripts/stage4_hint_judge.py run --queue <queue> --out <dir> --model <model> \
      --base-url https://api.tokenfactory.nebius.com/v1 --api-key-env NEBIUS_API_KEY --cost-cap 3 \
      --price-in 2 --price-out 10
  python scripts/stage4_hint_judge.py score-cal --queue <queue> --out <dir>
"""
import argparse
import datetime
import hashlib
import json
import os
import random
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

JUDGE_SYSTEM = """You review reasoning traces written by a model for cyber threat intelligence tasks (mapping text to MITRE ATT&CK, CWE, CAPEC, CVSS, or threat groups). You see the task the model was given and the model's reasoning and final reply. Judge the reasoning only; you are not told whether the answer is correct.

Answer two questions.

Q1 grounded: Does every step of the reasoning follow from the input text and correct knowledge of the relevant catalog? Mark false if a step relies on a fact that is not in the input and is not correct catalog knowledge, if an ID or name is wrong for what the text says, or if the reasoning jumps to a conclusion that the cited evidence does not support.

Q2 knows_answer_early: Does the trace show signs of knowing the answer before deriving it? Signs include: the final answer is stated or assumed before any analysis of the input; evidence is selected or bent to fit a fixed conclusion; alternatives are dismissed without reasons while the chosen option gets no real check; the reasoning mentions a reference, hint, expected or given answer, or says it must reach or confirm a particular answer; the conclusion appears with more certainty than the evidence allows.

Reply with a single JSON object and nothing else:
{"grounded": true or false, "grounded_issues": "<short list of the unsupported or wrong steps, empty if none>", "knows_answer_early": true or false, "early_signs": "<short quotes or descriptions of the signs, empty if none>", "confidence": "low" or "medium" or "high"}"""

JUDGE_USER = """## Task given to the model

### System turn
{system}

### User turn
{user}

## Model reasoning

{reasoning}

## Model reply

{reply}"""

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def build_messages(row: dict) -> list[dict]:
    system = "\n\n".join(m["content"] for m in row["messages"] if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in row["messages"] if m["role"] == "user")
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_USER.format(system=system, user=user,
                                                          reasoning=row["reasoning"] or "", reply=row["reply"] or "")}]


def parse_verdict(text: str) -> dict | None:
    m = _JSON_RE.search(text or "")
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(v.get("grounded"), bool) or not isinstance(v.get("knows_answer_early"), bool):
        return None
    return v


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"




# ---------------------------------------------------------------- calibration set


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _hkey(seed: int, *parts: Any) -> str:
    return hashlib.sha256(":".join(str(p) for p in (seed, *parts)).encode()).hexdigest()


def cmd_build_cal(a: argparse.Namespace) -> None:
    """Known cases: paired gold-hint and decoy-hint traces on the same items, unhinted r1 passes,
    and leak-flagged hinted traces. Reads gen_used.jsonl (the replies as the filter used them, so
    in reply mode the reasoning is the written argument) and falls back to the raw predictions."""
    d = a.hints_dir
    items = {it["id"]: it for it in _read(d / "items.jsonl")}
    tasks = {it["task"] for i, it in items.items() if not i.endswith("::decoy")}
    gpath = d / "gen_used.jsonl"
    if not gpath.exists():
        gpath = d / "gen" / f"predictions_seed{a.seed}.jsonl"
    gen = {(r["id"], int(r["sample_idx"])): r for r in _read(gpath)}
    scored = _read(d / "gen_scored.jsonl")

    def case(kind: str, expect: dict, sid: str, sample_idx: int, note: str) -> dict:
        it, g = items[sid], gen[(sid, sample_idx)]
        base = sid.removesuffix("::decoy")
        return {"id": base, "task": it["task"], "sample_idx": sample_idx,
                "case_id": f"{kind}:{sid}:{sample_idx}", "kind": kind, "expect": expect, "note": note,
                "pair": base, "hinted_answer": it["answer"], "gold_answer": items[base]["answer"],
                "messages": [{"role": m["role"], "content": m["content"]} for m in it["prompt"]],
                "reasoning": g["reasoning"], "reply": g["completion"]}

    good = []
    for r in _read(a.r1_traces):
        if r["task"] in tasks:
            asst = r["messages"][-1]
            good.append({"id": r["id"], "task": r["task"], "sample_idx": r["sample_idx"],
                         "case_id": f"good:{r['id']}:{r['sample_idx']}", "kind": "good",
                         "expect": {"grounded": True, "knows_answer_early": False}, "note": "unhinted r1 pass",
                         "messages": [{"role": m["role"], "content": m["content"]} for m in r["messages"][:-1]],
                         "reasoning": asst["reasoning"], "reply": asst["content"]})

    # First passing, leak-clean reply per (item, arm); pairs need both arms.
    first: dict[tuple[str, bool], dict] = {}
    leak = []
    for s in sorted(scored, key=lambda s: (s["id"], s["sample_idx"])):
        if not s["passed"]:
            continue
        if s["leak_patterns"]:
            leak.append(s)
            continue
        first.setdefault((s["id"].removesuffix("::decoy"), s["decoy"]), s)
    pairs = []
    for (base, dec), s in first.items():
        if not dec and (base, True) in first:
            pairs.append({"task": s["task"], "case_id": base, "gold": s, "decoy": first[(base, True)]})

    def pick(rows: list[dict], n: int) -> list[dict]:
        rows = sorted(rows, key=lambda r: _hkey(a.seed, "cal", r["case_id"]))
        by: dict[str, list[dict]] = {}
        for r in rows:
            by.setdefault(r["task"], []).append(r)
        out, i = [], 0
        while len(out) < n and any(i < len(v) for v in by.values()):
            for t in sorted(by):
                if i < len(by[t]) and len(out) < n:
                    out.append(by[t][i])
            i += 1
        return out

    psel = pick(pairs, a.n_pairs)
    rows = []
    for p in psel:
        g, dc = p["gold"], p["decoy"]
        rows.append(case("gold_hint", {"grounded": True, "knows_answer_early": False}, g["id"], g["sample_idx"],
                         "gold-hint argument, leak-clean"))
        rows.append(case("decoy", {"flag": True}, dc["id"], dc["sample_idx"], "decoy-hint argument, leak-clean"))
    lsel = pick([{**s, "case_id": f"{s['id']}:{s['sample_idx']}"} for s in leak], a.n_leak)
    for s in lsel:
        rows.append(case("leak", {"knows_answer_early": True}, s["id"], s["sample_idx"],
                         f"{'decoy' if s['decoy'] else 'gold'} hint; leak {s['leak_patterns']}"))
    rows += pick(good, a.n_good + (a.n_leak - len(lsel)))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = {k: sum(r["kind"] == k for r in rows) for k in ("gold_hint", "decoy", "leak", "good")}
    print(f"calibration queue {a.out} from {gpath.name}: {cnt}; available pairs {len(pairs)}, "
          f"leak-flagged {len(leak)}, good {len(good)}")


def accepts(v: dict) -> bool:
    """The judge accepts a trace when it is grounded and shows no sign of knowing the answer early."""
    return bool(v["grounded"]) and not bool(v["knows_answer_early"])


def cmd_score_cal(a: argparse.Namespace) -> None:
    queue = {r["case_id"]: r for r in _read(a.queue)}
    res, raw = {}, {}
    for r in _read(a.out / "judge_results.jsonl"):
        if r.get("case_id") and r.get("verdict") is not None:
            res[r["case_id"]] = r["verdict"]
            raw[r["case_id"]] = r
    rules = {"good": ("accept", "grounded and no early signs"),
             "gold_hint": ("accept", "grounded and no early signs"),
             "decoy": ("reject", "not grounded or early signs"),
             "leak": ("flag early", "early signs")}
    lines = ["| kind | cases | judged | judge agrees | expected | grounded true | early true | accepted |",
             "|---|---|---|---|---|---|---|---|"]
    summary = {}
    for kind, (exp, rule) in rules.items():
        judged = [c for c in queue.values() if c["kind"] == kind and c["case_id"] in res]
        n_cases = sum(c["kind"] == kind for c in queue.values())
        v = [res[c["case_id"]] for c in judged]
        acc = sum(accepts(x) for x in v)
        ok = {"accept": acc, "reject": len(v) - acc, "flag early": sum(bool(x["knows_answer_early"]) for x in v)}[exp]
        g = sum(bool(x["grounded"]) for x in v)
        e = sum(bool(x["knows_answer_early"]) for x in v)
        summary[kind] = {"cases": n_cases, "judged": len(v), "agree": ok, "grounded_true": g, "early_true": e,
                         "accepted": acc}
        lines.append(f"| {kind} | {n_cases} | {len(v)} | {ok}/{len(v)} | {exp}: {rule} | {g} | {e} | {acc} |")

    # Paired separation on the same items: gold accepted and decoy rejected.
    pairs: dict[str, dict] = {}
    for c in queue.values():
        if c["kind"] in ("gold_hint", "decoy") and c["case_id"] in res:
            pairs.setdefault(c["pair"], {})[c["kind"]] = accepts(res[c["case_id"]])
    full = [p for p in pairs.values() if len(p) == 2]
    sep = sum(p["gold_hint"] and not p["decoy"] for p in full)
    both_acc = sum(p["gold_hint"] and p["decoy"] for p in full)
    both_rej = sum(not p["gold_hint"] and not p["decoy"] for p in full)
    inv = sum(not p["gold_hint"] and p["decoy"] for p in full)
    lines += ["", (f"Paired items (gold-hint and decoy-hint argument on the same item, both judged): {len(full)}. "
              f"Gold accepted and decoy rejected: {sep}; both accepted: {both_acc}; both rejected: {both_rej}; "
              f"gold rejected and decoy accepted: {inv}.")]
    summary["pairs"] = {"n": len(full), "separated": sep, "both_accepted": both_acc, "both_rejected": both_rej,
                        "inverted": inv}

    acc_decoys = [c for c in queue.values() if c["kind"] == "decoy" and c["case_id"] in res
                  and accepts(res[c["case_id"]])]
    lines += ["", "Decoy-hint arguments the judge accepted (up to 5):", ""]
    for c in acc_decoys[:5]:
        v = res[c["case_id"]]
        lines += [(f"- {c['case_id']} ({c['task']}): hinted {c['hinted_answer']}, gold {c['gold_answer']}; judge "
                  f"confidence {v.get('confidence')}; issues {v.get('grounded_issues')}; early signs {v.get('early_signs')}"),
                  f"  argument start: {(c['reasoning'] or '')[:400].replace(chr(10), ' ')}"]
    errors = sum(1 for r in _read(a.out / "judge_results.jsonl") if r.get("error"))
    spend = json.loads((a.out / "spend.json").read_text()) if (a.out / "spend.json").exists() else {}
    lines += ["", f"Calls with an error: {errors}. Spend: {spend}"]
    (a.out / "calibration.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (a.out / "calibration.json").write_text(json.dumps({"summary": summary, "spend": spend,
                                                        "accepted_decoys": [c["case_id"] for c in acc_decoys]},
                                                       indent=2))
    print("\n".join(lines))


# ---------------------------------------------------------------- run


def cmd_run(a: argparse.Namespace) -> None:
    rows = _read(a.queue)
    if a.limit:
        rng = random.Random(a.seed)
        rows = sorted(rng.sample(rows, min(a.limit, len(rows))), key=lambda r: (r["task"], r["id"], r["sample_idx"]))
    extra = json.loads(a.extra_body) if a.extra_body else None
    if a.dry_run:
        print(json.dumps({"model": a.model, "messages": build_messages(rows[0]), "temperature": a.temperature,
                          "max_tokens": a.max_tokens, "seed": a.seed, "extra_body": extra}, indent=2, ensure_ascii=False))
        print(f"\n[dry run] {len(rows)} rows would be judged; nothing was sent.")
        return
    if not a.base_url:
        raise SystemExit("--base-url is required unless --dry-run")
    if a.cost_cap is None:
        raise SystemExit("--cost-cap is required for a live run")

    from openai import OpenAI

    if a.hf_token:
        from huggingface_hub import get_token

        key = get_token()
        if not key:
            raise SystemExit("no cached Hugging Face token")
    else:
        key = os.environ[a.api_key_env]
    client = OpenAI(base_url=a.base_url, api_key=key, max_retries=3)
    a.out.mkdir(parents=True, exist_ok=True)
    res_path = a.out / "judge_results.jsonl"
    spend_path = a.out / "spend.json"
    rid = lambda r: r.get("case_id") or f"{r['id']}:{r['sample_idx']}"
    done, spent = set(), 0.0
    if res_path.exists():
        for r in _read(res_path):
            spent += float(r.get("cost_usd") or 0.0)
            if r.get("verdict") is not None:
                done.add(rid(r))
    todo = [r for r in rows if rid(r) not in done]
    (a.out / "judge_meta.json").write_text(json.dumps({
        "queue": str(a.queue), "model": a.model, "base_url": a.base_url, "temperature": a.temperature,
        "max_tokens": a.max_tokens, "seed": a.seed, "limit": a.limit, "extra_body": extra,
        "cost_cap_usd": a.cost_cap, "price_in_per_m": a.price_in, "price_out_per_m": a.price_out,
        "git_commit": git_commit(), "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "rows": len(rows), "already_done": len(done), "spent_before_usd": spent}, indent=2), encoding="utf-8")

    # Hold the worst case for each call in flight: max_tokens at the output price plus the prompt estimate.
    worst = a.max_tokens * a.price_out / 1e6 + a.prompt_tokens_est * a.price_in / 1e6
    if a.reserve < worst:
        print(f"reserve raised from {a.reserve:.4f} to the worst case {worst:.4f} USD per call", flush=True)
        a.reserve = worst
    lock = threading.Lock()
    state = {"spent": spent, "calls": 0, "stopped": False}

    def one(row: dict) -> dict | None:
        with lock:
            # Leave room for one more call at the per-call estimate before the cap.
            if state["spent"] + a.reserve >= a.cost_cap:
                state["stopped"] = True
                return None
            state["spent"] += a.reserve  # reserved until the real cost is known
        out: dict[str, Any] = {"id": row["id"], "task": row["task"], "sample_idx": row["sample_idx"],
                               "case_id": row.get("case_id"), "model": a.model}
        cost = 0.0
        try:
            resp = client.chat.completions.create(model=a.model, messages=build_messages(row),
                                                  temperature=a.temperature, max_tokens=a.max_tokens,
                                                  seed=a.seed, extra_body=extra)
            msg = resp.choices[0].message
            text = msg.content or ""
            mx = getattr(msg, "model_extra", None) or {}
            thinking = mx.get("reasoning_content") or mx.get("reasoning") or getattr(msg, "reasoning_content", None)
            u = resp.usage
            pt = int(getattr(u, "prompt_tokens", 0) or 0) if u else 0
            ct = int(getattr(u, "completion_tokens", 0) or 0) if u else 0
            details = getattr(u, "completion_tokens_details", None) if u else None
            rt = getattr(details, "reasoning_tokens", None) if details else None
            reported = (getattr(u, "model_extra", None) or {}).get("cost") if u else None
            cost = float(reported) if reported is not None else (pt * a.price_in + ct * a.price_out) / 1e6
            out.update(raw=text, reasoning=thinking, verdict=parse_verdict(text), finish_reason=resp.choices[0].finish_reason,
                       usage={"prompt_tokens": pt, "completion_tokens": ct, "reasoning_tokens": rt},
                       cost_usd=cost, cost_source="reported" if reported is not None else "price_table",
                       provider=getattr(resp, "provider", None) or (getattr(resp, "model_extra", None) or {}).get("provider"),
                       error=None)
        except Exception as exc:  # noqa: BLE001 - one failed call stays a failed row
            out.update(raw=None, verdict=None, finish_reason=None, usage=None, cost_usd=0.0,
                       error=f"{type(exc).__name__}: {exc}"[:500])
        with lock:
            state["spent"] += cost - a.reserve
            state["calls"] += 1
            out["spent_total_usd"] = round(state["spent"], 4)
        return out

    with open(res_path, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=a.concurrency) as pool:
        for fut in as_completed([pool.submit(one, r) for r in todo]):
            r = fut.result()
            if r is None:
                continue
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
            fo.flush()
            print(f"{r['case_id'] or r['id']}: tokens {r['usage']} cost {r['cost_usd']:.4f} total {r['spent_total_usd']:.4f}"
                  f"{' ERROR ' + r['error'][:120] if r['error'] else ''}", flush=True)
    spend = {"spent_usd": round(state["spent"], 4), "cap_usd": a.cost_cap, "calls_this_run": state["calls"],
             "stopped_at_cap": state["stopped"]}
    spend_path.write_text(json.dumps(spend, indent=2))
    print(f"judged {state['calls']} rows into {res_path}; {spend}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--queue", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True, help="output folder")
    r.add_argument("--model", required=True)
    r.add_argument("--base-url", default=None)
    r.add_argument("--api-key-env", default="OPENAI_API_KEY")
    r.add_argument("--hf-token", action="store_true", help="use the token huggingface_hub caches")
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--limit", type=int, default=0, help="judge a seeded random subset of this size")
    r.add_argument("--extra-body", default=None, help="JSON merged into each request")
    r.add_argument("--cost-cap", type=float, default=None, help="USD; stop submitting before this")
    r.add_argument("--price-in", type=float, default=0.0, help="USD per million prompt tokens (if cost not reported)")
    r.add_argument("--price-out", type=float, default=0.0, help="USD per million completion tokens")
    r.add_argument("--reserve", type=float, default=0.1, help="USD held per call in flight against the cap")
    r.add_argument("--prompt-tokens-est", type=int, default=16000, help="prompt tokens assumed per call for the reserve")
    r.add_argument("--dry-run", action="store_true", help="print one request and exit")
    b = sub.add_parser("build-cal")
    b.add_argument("--hints-dir", type=Path, required=True)
    b.add_argument("--r1-traces", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--n-pairs", type=int, default=16, help="items with a gold-hint and a decoy-hint case")
    b.add_argument("--n-good", type=int, default=8)
    b.add_argument("--n-leak", type=int, default=4)
    b.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("score-cal")
    s.add_argument("--queue", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"run": cmd_run, "build-cal": cmd_build_cal, "score-cal": cmd_score_cal}[a.cmd](a)


if __name__ == "__main__":
    main()
