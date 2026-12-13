"""Stage 5 diagnostic: rebuild Stage 4 mid-training rows in their generation context.

For each row of a Stage 4 sample (fields id, text, form), rebuilds the exact request the row was
generated from (Stage 4's make_req: system prompt from the config, user = form prompt + "Record:" +
seed text) and writes {"messages": [system, user, assistant=text]} rows, so the text can be scored
as a reply in the turn format it was written in. Stdlib + PyYAML; run on a compute node.
"""
from __future__ import annotations

import argparse
import json

import yaml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, default=32)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    rows = [json.loads(l) for l, _ in zip(open(args.sample, encoding="utf-8"), range(args.rows))]
    want = {r["id"].split("|")[0] for r in rows}
    seeds = {}
    with open(args.seeds, encoding="utf-8") as f:
        for line in f:
            s = json.loads(line)
            if s["seed_id"] in want:
                seeds[s["seed_id"]] = s
    n = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            seed_id, form, _ = r["id"].split("|")
            s = seeds.get(seed_id)
            if s is None:
                print("missing seed", seed_id)
                continue
            if form == "analysis":
                amap = cfg["analysis_form_by_kind"]
                prompt = cfg["forms"][amap.get(s["kind"], amap["default"])]
            else:
                prompt = cfg["forms"][form]
            msgs = [
                {"role": "system", "content": cfg["system"].strip()},
                {"role": "user", "content": f"{prompt.strip()}\n\nRecord:\n{s['text']}"},
                {"role": "assistant", "content": r["text"]},
            ]
            f.write(json.dumps({"id": r["id"], "form": form, "messages": msgs}) + "\n")
            n += 1
    print("rows", n)


if __name__ == "__main__":
    main()
