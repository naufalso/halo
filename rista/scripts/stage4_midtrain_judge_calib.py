"""Stage 4 mid-training (branch B): calibration set for the rewrite judge.

Takes thinking-off pilot rewrites, one per seed record (seeded), and writes each twice
to ``calib_queue.jsonl``: as written (``expected: supported``, provisional, the pilot
outputs were read by hand) and with one planted error (``expected: unsupported``):

* ``id_swap``: one ATT&CK, CWE, CAPEC or CVE ID in the rewrite replaced by a real ID
  of the same type that is not allowed for the record;
* ``inserted_fact``: a fabricated sentence (attribution, date, actor) inserted after
  the first paragraph;
* ``number_change``: a version number or year in the rewrite changed.

A perturbation that cannot apply to a row falls back to ``inserted_fact``. With
``--score <judged.jsonl>`` it prints agreement with the expected labels instead.
Run on a compute node.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_midtrain_lib import ID_PATTERNS, norm_id

FAKE_SENTENCES = [
    "Mandiant first reported this activity in March 2019 after an intrusion at a European energy company.",
    "The issue was first exploited in the wild by APT29 during a 2018 campaign against defence contractors.",
    "Microsoft assigned this a critical rating and released an out-of-band fix on 14 February 2020.",
    "Researchers at Kaspersky linked it to the Lazarus Group and to more than 300 compromised hosts in 2021.",
    "CISA added the related behaviour to an emergency directive in October 2017.",
]
_NUM_RE = re.compile(r"(?<![A-Za-z0-9.\-])(\d{1,2}\.\d{1,2}(?:\.\d{1,3})?|(?:19|20)\d{2})(?![\d.\-])")


def insert_fact(text: str, rng: random.Random) -> str:
    sent = rng.choice(FAKE_SENTENCES)
    parts = text.split("\n\n", 1)
    if len(parts) == 2:
        return parts[0] + " " + sent + "\n\n" + parts[1]
    return text.rstrip() + " " + sent


def id_swap(text: str, allowed: set[str], pool: dict[str, list[str]], rng: random.Random) -> str | None:
    for kind in ("technique", "cwe", "capec", "cve", "mitigation"):
        matches = list(ID_PATTERNS[kind].finditer(text))
        if not matches:
            continue
        m = rng.choice(matches)
        cands = [c for c in pool.get(kind, []) if c not in allowed]
        if not cands:
            continue
        new = rng.choice(cands)
        old = m.group(0)
        return text.replace(old, new)
    return None


def number_change(text: str, rng: random.Random) -> str | None:
    matches = [m for m in _NUM_RE.finditer(text)]
    if not matches:
        return None
    m = rng.choice(matches)
    old = m.group(0)
    if "." in old:
        head, last = old.rsplit(".", 1)
        new = f"{head}.{int(last) + 3}"
    else:
        new = str(int(old) - 4)
    return text[: m.start()] + new + text[m.end():]


def build(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    seeds = {json.loads(l)["seed_id"]: json.loads(l) for l in args.seeds.open(encoding="utf-8")}
    pool: dict[str, set[str]] = defaultdict(set)
    for s in seeds.values():
        for i in s["own_ids"]:
            for kind, pat in ID_PATTERNS.items():
                if pat.fullmatch(i):
                    pool[kind].add(norm_id(kind, i))
    pool_l = {k: sorted(v) for k, v in pool.items()}
    rows = [json.loads(l) for l in args.raw.open(encoding="utf-8")]
    rows = [r for r in rows if not r.get("thinking") and r.get("finish_reason") == "stop" and len(r["content"].split()) >= 60]
    by_seed: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        by_seed[r["seed_id"]].append(r)
    chosen = [rng.choice(v) for _, v in sorted(by_seed.items())]
    rng.shuffle(chosen)
    chosen = chosen[: args.n]
    kinds = ["id_swap", "inserted_fact", "number_change"]
    out = []
    used: Counter[str] = Counter()
    for i, r in enumerate(chosen):
        s = seeds[r["seed_id"]]
        base = {"kind": r["kind"], "form": r["form"], "source": r["source"], "source_id": r["source_id"], "source_record": s["text"]}
        out.append({**base, "id": f"calib:{r['id']}|orig", "rewrite": r["content"], "expected": "supported", "perturbation": "none"})
        want = kinds[i % 3]
        new = None
        if want == "id_swap":
            new = id_swap(r["content"], set(s["allowed_ids"]), pool_l, rng)
        elif want == "number_change":
            new = number_change(r["content"], rng)
        if new is None or new == r["content"]:
            want, new = "inserted_fact", insert_fact(r["content"], rng)
        used[want] += 1
        out.append({**base, "id": f"calib:{r['id']}|{want}", "rewrite": new, "expected": "unsupported", "perturbation": want})
    with args.out.open("w", encoding="utf-8") as fh:
        for row in out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"rows": len(out), "perturbations": used, "kinds": Counter(r["kind"] for r in chosen)}, indent=1))


def score(path: Path) -> None:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    c: Counter[str] = Counter()
    for r in rows:
        v = r.get("verdict", "unparsed")
        c[f"{r.get('perturbation')}|expected_{r.get('expected')}|got_{v}"] += 1
    agree = sum(1 for r in rows if r.get("verdict") == r.get("expected"))
    print(json.dumps({"rows": len(rows), "agree": agree, "detail": dict(sorted(c.items()))}, indent=1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--seeds", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--score", type=Path)
    args = ap.parse_args(argv)
    if args.score:
        score(args.score)
    else:
        build(args)


if __name__ == "__main__":
    main()
