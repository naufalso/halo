"""Render the overlap JSON files of scripts/stage5_overlap.py as markdown tables (counts only).

Usage: python scripts/stage5_overlap_report.py <overlap_dart.json> [<ours_vs_minerva_dev.json> ...] > overlap_dart.md
"""

from __future__ import annotations

import collections
import json
import sys

COLS = ("ngram13_raw", "ngram13", "cve", "ghsa", "rule_title", "same_text_line", "label_actor", "label_capec")


def table(res: dict) -> list[str]:
    out = ["| Eval file | Items | Any 13-gram, no template removal | Any 13-gram | 13-gram coverage >= 50% | Coverage >= 80% | CVE | GHSA "
           "| Rule title | Same text line | Main list | Share | Label only: actor | Label only: CAPEC |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = collections.Counter()
    for name, r in res["files"].items():
        c = r["counts"]
        n, m = r["items"], len(r["main"])
        lab = set(r["label_only"])
        la = len(lab & set(r["by_measure"].get("label_actor", [])))
        lc = len(lab & set(r["by_measure"].get("label_capec", [])))
        dec = r.get("coverage_deciles_of_items_with_any_shared_13gram", {})
        cov80 = dec.get("0.8", 0) + dec.get("0.9", 0)
        out.append(f"| {name} | {n:,} | {c.get('ngram13_raw', 0):,} | {c.get('ngram13', 0):,} | "
                   f"{c.get('ngram13_cov50', 0):,} | {cov80:,} | {c.get('cve', 0):,} | {c.get('ghsa', 0):,} | "
                   f"{c.get('rule_title', 0):,} | {c.get('same_text_line', 0):,} | {m:,} | {m / max(1, n):.1%} | "
                   f"{la:,} | {lc:,} |")
        tot["items"] += n
        tot["main"] += m
        tot["any"] += c.get("ngram13", 0)
    out.append(f"| all | {tot['items']:,} | | {tot['any']:,} | | | | | | | {tot['main']:,} | "
               f"{tot['main'] / max(1, tot['items']):.1%} | | |")
    pairs = collections.Counter()
    for r in res["files"].values():
        pairs.update(r.get("main_by_task_pair", {}))
    out.append("\nMain-list items by eval task and the train task of the matched row (top 25):\n")
    out.append("| Eval task <- train task | Items |\n|---|---|")
    out += [f"| {k} | {v:,} |" for k, v in pairs.most_common(25)]
    return out


def main() -> None:
    for path in sys.argv[1:]:
        res = json.load(open(path, encoding="utf-8"))
        t = res["train"]
        print(f"\n## Train set `{t['label']}` ({t['rows']:,} rows used, source file sha256 `{t['sha256']}`)\n")
        print(f"Source of these numbers: `{path}` (git {res['git']}).\n")
        print("\n".join(table(res)))
        suites = collections.defaultdict(lambda: [0, 0])
        for r in res["files"].values():
            suites[r["suite"]][0] += r["items"]
            suites[r["suite"]][1] += len(r["main"])
        print("\n| Suite | Items | In the main list |\n|---|---|---|")
        for s, (n, m) in sorted(suites.items()):
            print(f"| {s} | {n:,} | {m:,} ({m / max(1, n):.1%}) |")


if __name__ == "__main__":
    main()
