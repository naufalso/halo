"""Assemble v5 Stage 2 data (Dec 11). Plain concatenation, no token capper.
# Copy of outputs/coordinator/v5_assemble/assemble.py used for the Dec 11 SFT v5 Stage 2 build (run with .venv-vllm/bin/python on prod).

Main file: v4 Stage 2 (all rows) + v5 template t14 rows + v5 teacher rows.
CC-BY-SA file: v5 AnnoCTR template rows + the AZERG rows of the old v3c CC-BY-SA file
(its old AnnoCTR rows are dropped so their low-empty labels do not dilute the new ones).
Rows are written with one key set. Rows longer than MAXTOK tokens (content + reasoning) are dropped.
"""
import json, os, sys, hashlib, collections

R = "$PROJECT_DIR/workspace/CyberCTI/outputs"
OUT = f"{R}/scaleup/sft_stage2/final/cti_traces_v5"
TOK = f"{R}/stage5/compare/scaleup_sft_stage1_v3_full/checkpoint-2644"
MAXTOK = 15500
KEYS = ("id", "task", "source", "sample_idx", "messages")
GENERAL = ("general_",)

MAIN = [
    ("v4", f"{R}/scaleup/sft_stage2/final/cti_traces_v4-tok25/sft_train.jsonl", None),
    ("mit_table", f"{R}/scaleup/v5_rows/template/attack_mitigation_table_v5.jsonl", None),
    ("t14_extra", f"{R}/scaleup/v5_rows/template/t14_procedure_extra_v5.jsonl", None),
]
for n in ["mcq", "misp_mcq", "scenario_ate_rms", "tool", "math_boxed", "math_json"]:
    MAIN.append((n, f"{R}/scaleup/v5_rows/teacher/final_v5/{n}.jsonl", None))
CC = [
    ("annoctr_v5", f"{R}/scaleup/v5_rows/template/annoctr_cc_by_sa_v5.jsonl", None),
    ("v3c_azerg", f"{R}/scaleup/sft_v3_train/sft_stage2_annoctr_cc_by_sa_v3c.jsonl",
     lambda r: r["id"].startswith("t20_train_azerg")),
]

try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK)
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
    tok_kind = "gemma tokenizer"
except Exception as e:  # fallback: chars / 3.2
    ntok = lambda s: int(len(s) / 3.2)
    tok_kind = f"chars/3.2 ({type(e).__name__})"


def text(r):
    return "".join((m.get("content") or "") + (m.get("reasoning") or "") for m in r["messages"])


def build(specs, path):
    stats = collections.defaultdict(lambda: [0, 0])
    fam = collections.Counter()
    dropped = collections.Counter()
    seen = collections.Counter()
    maxt = 0
    with open(path + ".tmp", "w") as w:
        for name, p, keep in specs:
            with open(p) as f:
                for line in f:
                    r = json.loads(line)
                    if keep and not keep(r):
                        dropped[(name, "filter")] += 1
                        continue
                    t = ntok(text(r))
                    if t > MAXTOK:
                        dropped[(name, "too_long")] += 1
                        continue
                    maxt = max(maxt, t)
                    seen[(r["id"], r.get("sample_idx", 0))] += 1
                    out = {k: r.get(k) for k in KEYS}
                    w.write(json.dumps(out, ensure_ascii=False) + "\n")
                    stats[r["task"]][0] += 1
                    stats[r["task"]][1] += t
                    fam[name] += 1
    os.replace(path + ".tmp", path)
    dups = sum(1 for v in seen.values() if v > 1)
    return stats, fam, dropped, dups, maxt


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


os.makedirs(OUT, exist_ok=False)
report = {"tokenizer": tok_kind, "max_tokens_kept": MAXTOK}
files = {"main": f"{OUT}/sft_train.jsonl", "cc": f"{OUT}/sft_stage2_cc_by_sa_v5.jsonl"}
allstats = collections.defaultdict(lambda: [0, 0])
for key, specs in (("main", MAIN), ("cc", CC)):
    stats, fam, dropped, dups, maxt = build(specs, files[key])
    report[key] = {"families": dict(fam), "dropped": {f"{a}:{b}": v for (a, b), v in dropped.items()},
                   "dup_id_sample": dups, "max_tokens": maxt,
                   "tasks": {t: {"rows": v[0], "tokens": v[1]} for t, v in sorted(stats.items())}}
    for t, v in stats.items():
        allstats[t][0] += v[0]
        allstats[t][1] += v[1]
tot = sum(v[1] for v in allstats.values())
gen = sum(v[1] for t, v in allstats.items() if t.startswith(GENERAL))
report["total_rows"] = sum(v[0] for v in allstats.values())
report["total_tokens"] = tot
report["general_token_share"] = round(gen / tot, 4)
with open(f"{OUT}/SHA256SUMS", "w") as f:
    for p in files.values():
        f.write(f"{sha(p)}  {os.path.basename(p)}\n")
with open(f"{OUT}/assembly_report.json", "w") as f:
    json.dump(report, f, indent=1)
print(json.dumps({k: v for k, v in report.items() if k not in ("main", "cc")}, indent=1))
for key in ("main", "cc"):
    print(key, report[key]["families"], report[key]["dropped"], "dups", report[key]["dup_id_sample"],
          "max_tokens", report[key]["max_tokens"])
print(f"{'task':22s} {'rows':>7s} {'tokens':>11s} {'share':>6s}")
for t, v in sorted(allstats.items(), key=lambda kv: -kv[1][1]):
    print(f"{t:22s} {v[0]:7d} {v[1]:11d} {v[1] / tot:6.3f}")
print(open(f"{OUT}/SHA256SUMS").read())
