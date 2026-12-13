"""Compare SFT versions per task: rows, trained tokens and item coverage (measurement only).

Each version is a token-capped folder (sft_train.jsonl and token_cap_report.json, whose trained
tokens per task are used) or an assembled folder (rows only). Coverage is the number of distinct
train items with at least one row, over the task's train items (from the r1 selection, which
lists every task's available train items) and over the non-RL train items.

Also per task and source group (Gemma original prompt, t14 catalog run, teacher; trained tokens
where the token cap report has them by source) and, with --items-dir, the share of a task's rows
whose item has the task's most common gold answer (label skew).

Usage: python scripts/stage4_compare_sft.py --version v1-tok25=<dir> --version v2-tok25=<dir> \
    --selection <r1>/selection.json --rl <rl_candidates.jsonl> --out <file.md> [--items-dir <tasks>]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

GROUPS = ("gemma", "catalog_run", "teacher")


def group(task: str, source: str) -> str:
    if task.startswith("general"):
        return "general"
    if source.startswith("teacher"):
        return "teacher"
    if source.startswith("t14cat"):
        return "catalog_run"
    return "gemma"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--selection", type=Path, required=True)
    ap.add_argument("--rl", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--items-dir", type=Path, default=None, help="Stage 3 tasks dir, for the top answer share")
    args = ap.parse_args(argv)

    sel = json.loads(args.selection.read_text(encoding="utf-8"))
    train = {t: v["available"] for t, v in sel["tasks"].items()}
    rl_by_task = collections.Counter()
    with open(args.rl, encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                rl_by_task[json.loads(ln)["task"]] += 1
    data = {}
    for spec in args.version:
        name, d = spec.split("=", 1)
        d = Path(d)
        rows, items = collections.Counter(), collections.defaultdict(set)
        src_rows: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        ids_rows: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        with open(d / "sft_train.jsonl", encoding="utf-8") as fh:
            for ln in fh:
                r = json.loads(ln)
                rows[r["task"]] += 1
                items[r["task"]].add(r["id"])
                src_rows[r["task"]][group(r["task"], str(r.get("source")))] += 1
                ids_rows[r["task"]][r["id"]] += 1
        tok_path = d / "token_cap_report.json"
        tok = json.loads(tok_path.read_text(encoding="utf-8")) if tok_path.exists() else None
        data[name] = (rows, items, tok, src_rows, ids_rows)
    names = [s.split("=", 1)[0] for s in args.version]
    tasks = sorted({t for v in data.values() for t in v[0]}, key=lambda t: (t.startswith("general"), t))
    L = ["# SFT versions per task", "",
         "Rows; trained tokens (assistant reply plus reasoning, Gemma tokenizer) where a token cap report "
         "exists; items = distinct train items with a row; coverage = items over train items (over non-RL "
         "train items in brackets).", ""]
    head = "| task | train items | RL items | " + " | ".join(
        f"{n} rows | {n} tokens | {n} items | {n} coverage" for n in names) + " |"
    L += [head, "|" + "---|" * (3 + 4 * len(names))]
    tot = {n: [0, 0] for n in names}
    for t in tasks:
        cells = [t, str(train.get(t, "")), str(rl_by_task.get(t, ""))]
        for n in names:
            rows, items, tok = data[n][:3]
            tt = (tok or {}).get("trained_tokens_by_task", {}).get(t)
            k = len(items[t])
            cov = ""
            if t in train and train[t]:
                cov = f"{k / train[t]:.1%} ({k / max(1, train[t] - rl_by_task.get(t, 0)):.1%})"
            cells += [str(rows[t]), f"{tt:,}" if tt is not None else "", str(k) if not t.startswith("general") else "", cov]
            tot[n][0] += rows[t]
            tot[n][1] += tt or 0
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    for n in names:
        tok = data[n][2]
        share = f", general share of trained tokens {tok['trained_tokens']['general_share']:.1%}" if tok else ""
        L.append(f"- {n}: {tot[n][0]:,} rows, {tot[n][1]:,} trained tokens{share}.")
    L.append("")

    # Per source group.
    L += ["## Rows (and trained tokens) per task and source", "",
          "Sources: gemma = Gemma replies to the original prompt (r1, r2, r3, rlfull); catalog_run = Gemma "
          "replies to the prompt with the mitigation block (SFT rows carry the original prompt); teacher = "
          "teacher-model replies. Share = teacher plus catalog-run rows over the task's CTI rows.", ""]
    L += ["| task | " + " | ".join(f"{n} {g}" for n in names for g in GROUPS) + " | "
          + " | ".join(f"{n} non-Gemma share" for n in names) + " |",
          "|" + "---|" * (1 + len(names) * (len(GROUPS) + 1))]
    for t in tasks:
        if t.startswith("general"):
            continue
        cells, shares = [t], []
        for n in names:
            src_rows, tok = data[n][3], data[n][2]
            ttok = ((tok or {}).get("trained_tokens_by_task_source") or {}).get(t)
            gt: collections.Counter = collections.Counter()
            if ttok:
                for s, v in ttok.items():
                    gt[group(t, s)] += v
            for g in GROUPS:
                c = src_rows[t][g]
                cells.append(f"{c} ({gt[g]:,})" if ttok and c else str(c))
            nt = sum(src_rows[t].values())
            shares.append(f"{(src_rows[t]['teacher'] + src_rows[t]['catalog_run']) / max(1, nt):.1%}")
        L.append("| " + " | ".join(cells + shares) + " |")
    L.append("")

    # Label skew: share of rows whose item has the task's most common gold answer.
    if args.items_dir:
        gold: dict[str, str] = {}
        need = {t for t in tasks if not t.startswith("general")}
        for t in sorted(need):
            p = args.items_dir / f"{t}_train.clean.jsonl"
            with open(p, encoding="utf-8") as fh:
                for ln in fh:
                    it = json.loads(ln)
                    gold[it["id"]] = it["answer"] if isinstance(it["answer"], str) else json.dumps(it["answer"], sort_keys=True)
        L += ["## Label skew: top gold answer per task", "",
              "Share of the task's rows whose item has the most common gold answer among those rows "
              "(rows counted, so items with two traces count twice).", "",
              "| task | " + " | ".join(f"{n} top share | {n} distinct answers" for n in names) + " |",
              "|" + "---|" * (1 + 2 * len(names))]
        for t in sorted(need):
            cells = [t]
            for n in names:
                c = collections.Counter()
                for i, k in data[n][4][t].items():
                    c[gold.get(i, "?")] += k
                n_rows = sum(c.values())
                top = c.most_common(1)[0] if c else ("", 0)
                ans = top[0] if len(top[0]) <= 40 else top[0][:37] + "..."
                cells += [f"{top[1] / max(1, n_rows):.1%} (`{ans}`)" if n_rows else "", str(len(c))]
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
