"""Assemble v5.1 and v5.1n Stage 2 SFT sets from v5 (Dec 11).

v5.1:  v5 with the short-reasoning rows of three families swapped for the v5.1 teacher rewrites,
       matched on (id, old source). Rows without a passing rewrite keep their v5 version, so row
       counts are unchanged. System and user messages and the final answer must be identical.
v5.1n: v5.1 plus the dense NER rows (permissive rows to the main file, CC-BY-SA rows to the
       CC-BY-SA file).

Run on a compute node:
  srun -p prod -A "$SLURM_ACCOUNT" -c 2 --mem 32G .venv/bin/python scripts/v51_assemble.py
"""
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

R = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup")
V5 = R / "sft_stage2/final/cti_traces_v5"
REW = R / "v5_rows/teacher_v51/final_v51"
NER = R / "v5_rows/ner_v51"
OUT51 = R / "sft_stage2/final/cti_traces_v51"
OUT51N = R / "sft_stage2/final/cti_traces_v51n"
MAIN, CC = "sft_train.jsonl", "sft_stage2_cc_by_sa_v5.jsonl"

FAMILIES = {  # old v5 source -> v5.1 rewrite file
    "teacher_v5_fast_rewrite": "scenario_rms_v51.jsonl",
    "template_gold_t14_extra": "t14_procedure_extra_v51.jsonl",
    "template_attack_table_17_1": "attack_mitigation_table_v51.jsonl",
}


def read(p):
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def write(p, rows):
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def frame(r):
    """Everything except the assistant reasoning: system/user turns and assistant content."""
    return [(m["role"], m["content"]) for m in r["messages"]]


def sums(d):
    with open(d / "SHA256SUMS", "w") as f:
        for p in sorted(d.glob("*.jsonl")):
            f.write(f"{sha(p)}  {p.name}\n")


def main():
    v5 = read(V5 / MAIN)
    new = {}
    for old_src, fn in FAMILIES.items():
        rows = read(REW / fn)
        ids = [r["id"] for r in rows]
        assert len(ids) == len(set(ids)), f"duplicate ids in {fn}"
        new[old_src] = {r["id"]: r for r in rows}

    out, swapped, problems = [], Counter(), []
    seen = Counter()
    for r in v5:
        src = r.get("source")
        if src in new and r["id"] in new[src]:
            seen[(src, r["id"])] += 1
            n = new[src][r["id"]]
            if frame(n) != frame(r):
                problems.append(r["id"])
                out.append(r)
                continue
            out.append(n)
            swapped[src] += 1
        else:
            out.append(r)
    dup = [k for k, c in seen.items() if c > 1]
    assert not dup, f"v5 has repeated (source, id): {dup[:5]}"
    assert not problems, f"{len(problems)} rewrites change system/user/answer, e.g. {problems[:5]}"
    for src, m in new.items():
        assert swapped[src] == len(m), f"{src}: swapped {swapped[src]} of {len(m)} rewrites"
    assert len(out) == len(v5)

    OUT51.mkdir(parents=True, exist_ok=False)
    write(OUT51 / MAIN, out)
    shutil.copyfile(V5 / CC, OUT51 / CC)
    sums(OUT51)

    ner = read(NER / "ner_v51.jsonl")
    ner_cc = read(NER / "ner_v51_cc_by_sa.jsonl")
    ids = {r["id"] for r in out} | {r["id"] for r in read(V5 / CC)}
    clash = [r["id"] for r in ner + ner_cc if r["id"] in ids]
    assert not clash, f"NER ids already present: {clash[:5]}"
    OUT51N.mkdir(parents=True, exist_ok=False)
    write(OUT51N / MAIN, out + ner)
    write(OUT51N / CC, read(V5 / CC) + ner_cc)
    sums(OUT51N)

    def short(rows, src_set):
        sel = [len(m.get("reasoning") or "") for r in rows if r.get("source") in src_set
               for m in r["messages"] if m["role"] == "assistant"]
        sel.sort()
        return {"rows": len(sel), "reasoning_chars_p50": sel[len(sel) // 2] if sel else 0}

    rep = {
        "v5_rows_main": len(v5),
        "swapped_by_old_source": dict(swapped),
        "kept_v5_version_by_old_source": {
            s: sum(1 for r in out if r.get("source") == s) for s in FAMILIES},
        "v51_rows_main": len(out),
        "v51_rows_cc": sum(1 for _ in open(OUT51 / CC)),
        "v51n_rows_main": len(out) + len(ner),
        "v51n_rows_cc": sum(1 for _ in open(OUT51N / CC)),
        "ner_rows_added": {"main": len(ner), "cc_by_sa": len(ner_cc)},
        "reasoning_v5_families_in_v5": short(v5, set(FAMILIES)),
        "reasoning_v51_rewrites_in_v51": short(out, {r["source"] for m in new.values() for r in m.values()}),
        "sources": {"v5": str(V5), "rewrites": str(REW), "ner": str(NER)},
    }
    for d in (OUT51, OUT51N):
        (d / "assembly_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
