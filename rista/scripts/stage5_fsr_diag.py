"""Foundation-Sec-8B-Reasoning vs Instruct: truncation, parse failures, reasoning-field answers (saved replies only)."""
import collections, json, sys
R = "outputs/stage5/open_models/runs/"
SU = {"athenabench": "Athena", "ctibench": "CTIBench", "cybermetric": "CyberMetric", "aptner": "NER", "annoctr": "NER",
      "azerg": "NER", "ifeval": "General", "mmlu": "General", "math500": "General", "bfcl": "General", "refusal": "General"}
for run in ("cmp1_foundationsec8b", "pairs_foundationsec8b_reasoning"):
    n = collections.Counter(); tr = collections.Counter(); pf = collections.Counter()
    emptycont = rs_has_json = rs_only = 0
    for part in ("t1", "cti", "general"):
        for ln in open(f"{R}{run}/{part}/predictions_seed42.jsonl"):
            r = json.loads(ln)
            s = next((v for k, v in SU.items() if r["task"].startswith(k)), "other")
            n[s] += 1
            tr[s] += r.get("finish_reason") == "length"
            pf[s] += bool(r.get("parse_failed"))
            if r.get("parse_failed"):
                comp = (r.get("completion") or "").strip(); rs = r.get("reasoning")
                if not comp:
                    emptycont += 1
                    if rs and "{" in rs:
                        rs_has_json += 1
                if rs is not None and not comp:
                    rs_only += 1
    print(run, "replies", sum(n.values()), "trunc%", {k: round(100 * tr[k] / n[k], 1) for k in n},
          "parsefail%", {k: round(100 * pf[k] / n[k], 1) for k in n},
          "parse-failed with empty content", emptycont, "of which reasoning holds a JSON brace", rs_has_json)
