"""Stage 5: does the v1-chat mid-training corpus already teach the ATT&CK technique-to-mitigation mapping?

Ground truth is each row's own seed record (`midtrain/seeds/seeds.jsonl`): an ATT&CK technique seed lists its
mitigations on a `Mitigations: M1017 User Training; ...` line, and a mitigation seed lists the techniques it addresses
(`Techniques this mitigation addresses:` then `- T1003 ...` lines). For every corpus
row from `mitre_attack_enterprise_stix` the script finds the reply's mentions of the seed's mitigations, by ID
(`M1017`) or by name ("User Training", case-insensitive, whole words), and counts:
- technique rows whose seed has mitigations, rows that state at least one of them, and rows that state all of them,
  by form (lesson, qa, analysis, paraphrase), with tokens (Gemma tokenizer, reply only);
- the (technique, mitigation) pairs of all technique seeds and how many are stated in at least one row, by ID or by
  name, and the techniques with at least one pair stated;
- mitigation rows, rows that name at least one technique their seed lists, the pairs stated from that side, tokens;
- rows of any kind that mention any mitigation ID (M1xxx).
Writes JSON and prints a markdown summary. Runs in .venv-vllm (tokenizer) on a compute node.

Usage: python scripts/stage5_midtrain_mitigation_scan.py --seeds <seeds.jsonl> --corpus <dir> --model <snapshot> --out <json>
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

from transformers import AutoTokenizer

MID = re.compile(r"\bM1\d{3}\b")
TID = re.compile(r"\bT1\d{3}(?:\.\d{3})?\b")


def seed_mitigations(text: str) -> dict[str, str]:
    m = re.search(r"^Mitigations: (.*)$", text, re.M)
    if not m:
        return {}
    out = {}
    for part in m.group(1).split(";"):
        part = part.strip()
        mm = re.match(r"(M1\d{3}) (.+)", part)
        if mm:
            out[mm.group(1)] = mm.group(2).strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)

    seeds = {}
    for line in open(a.seeds, encoding="utf-8"):
        s = json.loads(line)
        if s.get("source") == "mitre_attack_enterprise_stix":
            seeds[s["seed_id"]] = s
    tech_mits = {sid: seed_mitigations(s["text"]) for sid, s in seeds.items() if s["kind"] == "attack_technique"}
    all_pairs = {(sid, m) for sid, ms in tech_mits.items() for m in ms}
    mit_techs = {sid: set(re.findall(r"^- (T1\d{3}(?:\.\d{3})?) ", s["text"], re.M))
                 for sid, s in seeds.items() if s["kind"] == "attack_mitigation"}
    mit_pairs: set = set()
    name_re = {}

    c = collections.Counter()
    tokens = collections.Counter()
    by_form = collections.defaultdict(collections.Counter)
    pairs_id, pairs_any = set(), set()
    examples = []
    for shard in sorted(a.corpus.glob("corpus-*.jsonl")):
        for line in open(shard, encoding="utf-8"):
            r = json.loads(line)
            reply = r["messages"][-1]["content"]
            if MID.search(reply):
                c["rows of any source mentioning an M1xxx ID"] += 1
            if r.get("source") != "mitre_attack_enterprise_stix":
                continue
            kind, sid = r["id"].split(":", 1)[0], r["id"].split("|", 1)[0]
            c[f"rows {kind}"] += 1
            if kind == "attack_mitigation":
                techs = mit_techs.get(sid, set())
                got = {t for t in techs if re.search(r"\b" + re.escape(t) + r"\b", reply)}
                n_tok = len(tok(reply, add_special_tokens=False)["input_ids"])
                c["mitigation rows"] += 1
                tokens["mitigation rows"] += n_tok
                if got:
                    c["mitigation rows naming >= 1 technique their seed lists"] += 1
                    tokens["those mitigation rows"] += n_tok
                mit_pairs |= {(t, sid.split(":", 1)[1]) for t in got}
                continue
            if kind != "attack_technique":
                if MID.search(reply):
                    c[f"{kind} rows mentioning an M1xxx ID"] += 1
                continue
            mits = tech_mits.get(sid, {})
            if not mits:
                c["technique rows whose seed lists no mitigation"] += 1
                continue
            form = r.get("form", "?")
            n_tok = len(tok(reply, add_special_tokens=False)["input_ids"])
            by_form[form]["rows"] += 1
            by_form[form]["tokens"] += n_tok
            got_id, got_any = set(), set()
            for m, name in mits.items():
                if m not in name_re:
                    name_re[m] = re.compile(r"\b" + re.escape(name) + r"\b", re.I)
                if re.search(r"\b" + m + r"\b", reply):
                    got_id.add(m)
                    got_any.add(m)
                elif name_re[m].search(reply):
                    got_any.add(m)
            pairs_id |= {(sid, m) for m in got_id}
            pairs_any |= {(sid, m) for m in got_any}
            if got_any:
                by_form[form]["rows stating >= 1 mitigation (ID or name)"] += 1
                by_form[form]["tokens of those rows"] += n_tok
            if got_id:
                by_form[form]["rows stating >= 1 mitigation ID"] += 1
            if got_any == set(mits):
                by_form[form]["rows stating all seed mitigations"] += 1
            if got_id and len(examples) < 3:
                examples.append({"id": r["id"], "seed_mitigations": sorted(mits), "stated_by_id": sorted(got_id)})
    tot = collections.Counter()
    for f in by_form.values():
        tot.update(f)
    techs_any = {sid for sid, _ in pairs_any}
    res = {"counts": dict(c), "technique_rows_by_form": {k: dict(v) for k, v in by_form.items()},
           "technique_rows_total": dict(tot), "technique_seeds": len(tech_mits),
           "technique_seeds_with_mitigations": sum(bool(v) for v in tech_mits.values()),
           "pairs_in_seeds": len(all_pairs), "pairs_stated_by_id": len(pairs_id), "pairs_stated_by_id_or_name": len(pairs_any),
           "techniques_with_a_pair_stated": len(techs_any), "examples": examples,
           "mitigation_seed_pairs": sum(len(v) for v in mit_techs.values()), "mitigation_side_pairs_stated": len(mit_pairs),
           "tokens": dict(tokens),
           "pairs_stated_either_side": len({(s.split(":", 1)[1], m) for s, m in pairs_id} | mit_pairs)}
    json.dump(res, open(a.out, "w"), indent=1)

    print("| Measure | Value |\n|---|---|")
    print(f"| ATT&CK technique seeds (with a Mitigations line) | {res['technique_seeds']:,} ({res['technique_seeds_with_mitigations']:,}) |")
    print(f"| (technique, mitigation) pairs in those seeds | {len(all_pairs):,} |")
    print(f"| pairs stated in at least one corpus row, by ID / by ID or name | {len(pairs_id):,} / {len(pairs_any):,} |")
    print(f"| techniques with at least one pair stated | {len(techs_any):,} |")
    print(f"| technique rows (seed has mitigations) | {tot['rows']:,} rows, {tot['tokens']:,} tokens |")
    print(f"| of those, stating at least one of the seed's mitigations (ID or name) | {tot['rows stating >= 1 mitigation (ID or name)']:,} rows, "
          f"{tot['tokens of those rows']:,} tokens |")
    print(f"| of those, stating one by ID | {tot['rows stating >= 1 mitigation ID']:,} |")
    print(f"| of those, stating all the seed's mitigations | {tot['rows stating all seed mitigations']:,} |")
    print(f"| mitigation rows / naming >= 1 technique their seed lists | {c['mitigation rows']:,} rows, {tokens['mitigation rows']:,} tokens"
          f" / {c['mitigation rows naming >= 1 technique their seed lists']:,} rows, {tokens['those mitigation rows']:,} tokens |")
    print(f"| (technique, mitigation) pairs in mitigation seeds / stated in a mitigation row | {res['mitigation_seed_pairs']:,} / {len(mit_pairs):,} |")
    print(f"| distinct pairs stated by ID from either side | {res['pairs_stated_either_side']:,} |")
    for k, v in sorted(c.items()):
        print(f"| {k} | {v:,} |")
    print("\n| Form | Rows | Tokens | Rows stating >= 1 (ID or name) | Rows stating >= 1 ID | Rows stating all |\n|---|---|---|---|---|---|")
    for f, v in sorted(by_form.items()):
        print(f"| {f} | {v['rows']:,} | {v['tokens']:,} | {v['rows stating >= 1 mitigation (ID or name)']:,} | "
              f"{v['rows stating >= 1 mitigation ID']:,} | {v['rows stating all seed mitigations']:,} |")


if __name__ == "__main__":
    main()
