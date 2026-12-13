"""Stage 4 mid-training (branch B): summary of a judge run (no API calls).

Per seed kind x form: rows judged, unsupported rate, parse failures; the same for
rows whose seed record is over ``--long-chars`` characters, separately. Writes
``judge_report.json`` and ``flagged_samples.md`` (seeded sample of flagged rows from
the group with the highest unsupported rate) next to the judged file.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

_MAP_RE = re.compile(r"ATT&CK|\btechniques?\b|\btactics?\b|\bmaps?\b|\bmapp(?:ed|ing)\b", re.IGNORECASE)
_ATTACK_ID_RE = re.compile(r"\b(?:TA\d{4}|T\d{4}(?:\.\d{3})?)\b")


def flag_types(statements: list) -> set[str]:
    """Heuristic classes of a row's flagged statements: mapping claims with and without an ATT&CK ID."""
    out: set[str] = set()
    for s in statements or []:
        s = str(s)
        if _ATTACK_ID_RE.search(s):
            out.add("attack_id")
        elif _MAP_RE.search(s):
            out.add("mapping_no_id")
        else:
            out.add("other")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--judged", required=True, type=Path)
    ap.add_argument("--queue", required=True, type=Path)
    ap.add_argument("--long-chars", type=int, default=8000)
    ap.add_argument("--min-group", type=int, default=50, help="smallest group for picking the worst one")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    judged = [json.loads(l) for l in args.judged.open(encoding="utf-8") if l.strip()]
    want = {r["id"] for r in judged}
    queue = {}
    for l in args.queue.open(encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in want:
            queue[r["id"]] = r
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for r in judged:
        q = queue.get(r["id"], {})
        long = len(q.get("source_record", "")) > args.long_chars
        verdict = r.get("verdict") if r.get("parsed") else "unparsed"
        for key in (f"{r['kind']}|{r['form']}", f"ALL|{r['form']}", f"{r['kind']}|ALL", "ALL|ALL"):
            k = key + ("|long" if long else "|short")
            for kk in (k, key + "|any"):
                groups[kk]["rows"] += 1
                groups[kk][verdict] += 1
                if verdict == "unsupported":
                    for t in flag_types(r.get("unsupported")):
                        groups[kk]["flag_" + t] += 1
    table = {}
    for k, c in sorted(groups.items()):
        judged_n = c["supported"] + c["unsupported"]
        table[k] = {
            "rows": c["rows"],
            "unsupported": c["unsupported"],
            "parse_failures": c["unparsed"],
            "unsupported_rate": round(c["unsupported"] / judged_n, 4) if judged_n else None,
            "flagged_rows_with_mapping_claim_no_id": c["flag_mapping_no_id"],
            "flagged_rows_with_attack_id_claim": c["flag_attack_id"],
            "flagged_rows_with_other_claim": c["flag_other"],
        }
    cand = [(v["unsupported_rate"], k) for k, v in table.items()
            if k.endswith("|any") and not k.startswith("ALL") and "|ALL|" not in k
            and v["rows"] >= args.min_group and v["unsupported_rate"] is not None]
    worst = max(cand)[1] if cand else None
    usage_in = sum((r.get("usage") or {}).get("prompt_tokens") or 0 for r in judged)
    usage_out = sum((r.get("usage") or {}).get("completion_tokens") or 0 for r in judged)
    report = {"judged_rows": len(judged), "input_tokens": usage_in, "output_tokens": usage_out,
              "long_chars": args.long_chars, "worst_group": worst, "groups": table}
    out_dir = args.judged.parent
    (out_dir / "judge_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = [f"# Flagged rows from the group with the highest unsupported rate: {worst}", ""]
    if worst:
        kind, form = worst.split("|")[:2]
        flagged = [r for r in judged if r["kind"] == kind and r["form"] == form and r.get("verdict") == "unsupported"]
        for r in random.Random(args.seed).sample(flagged, min(args.samples, len(flagged))):
            q = queue[r["id"]]
            lines += [f"## {r['id']}", "", "Judge: " + json.dumps(r.get("unsupported"), ensure_ascii=False), "",
                      "Seed record:", "", "```", q["source_record"], "```", "", "Rewrite:", "", q["rewrite"], ""]
    (out_dir / "flagged_samples.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in table.items() if k.endswith("|any")}, indent=1))


if __name__ == "__main__":
    main()
