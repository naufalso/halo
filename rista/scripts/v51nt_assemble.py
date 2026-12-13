"""Assemble the v5.1n NER arm with teacher-hinted NER reasoning (Dec 11).

v5.1nt = v5.1 (cti_traces_v51, unchanged, as the first lines of each file) plus the teacher-reasoning
NER rows of outputs/scaleup/v5_rows/ner_v51_teacher/ (permissive rows to the main file, CC-BY-SA rows
to the CC-BY-SA file). Checks that the v5.1 prefix is byte-identical so the pair differs only by NER.

Run on a compute node:
  srun -p prod -A "$SLURM_ACCOUNT" -c 2 --mem 16G .venv/bin/python scripts/v51nt_assemble.py
"""
import hashlib
import json
from pathlib import Path

R = Path("$PROJECT_DIR/workspace/CyberCTI/outputs/scaleup")
V51 = R / "sft_stage2/final/cti_traces_v51"
NER = R / "v5_rows/ner_v51_teacher"
OUT = R / "sft_stage2/final/cti_traces_v51nt"
FILES = {"sft_train.jsonl": "ner_v51t.jsonl", "sft_stage2_cc_by_sa_v5.jsonl": "ner_v51t_cc_by_sa.jsonl"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    rep, ids = {}, set()
    for base in FILES:
        for line in (V51 / base).read_bytes().splitlines():
            ids.add(json.loads(line)["id"])
    for base, add in FILES.items():
        b = (V51 / base).read_bytes()
        a = (NER / add).read_bytes()
        assert b.endswith(b"\n") and a.endswith(b"\n")
        rows = [json.loads(x) for x in a.splitlines()]
        clash = [r["id"] for r in rows if r["id"] in ids]
        assert not clash, f"NER ids already in v5.1: {clash[:5]}"
        assert all(r.get("task") == "t20" for r in rows)
        out = b + a
        (OUT / base).write_bytes(out)
        assert (OUT / base).read_bytes()[: len(b)] == b, "v5.1 prefix changed"
        rep[base] = {"v51_rows": b.count(b"\n"), "ner_rows": len(rows), "total": out.count(b"\n"),
                     "v51_sha256": sha(b), "out_sha256": sha(out)}
    with open(OUT / "SHA256SUMS", "w") as f:
        for base in sorted(FILES):
            f.write(f"{rep[base]['out_sha256']}  {base}\n")
    rep["sources"] = {"v51": str(V51), "ner": str(NER)}
    (OUT / "assembly_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
