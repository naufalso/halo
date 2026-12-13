"""Build MINERVA's AnnoCTR and AZERG test sets: the four STIX subtasks of QCRI/AZERG-Dataset.

MINERVA's Table 15 sizes (AnnoCTR 1,230, AZERG 1,333) equal the sums of old/test/annoctr_T1..T4 and
old/test/azerg_T1..T4 in QCRI/AZERG-Dataset at revision 7c2abf6 (Apache-2.0); see
outputs/stage5/compare/ner_metric_check.md. Subtasks: T1 extract the STIX entities of a passage,
T2 type a given entity, T3 decide whether two entities are related (YES/NO), T4 name the relation.

Prompt: the row's own instruction, a blank line and its input, as one user turn; the gold is the
row's output with its tag (<entities>a|b</entities>, <entity_type>X</entity_type>,
<related>YES</related>, <label>uses</label>). Writes, under --out:
  annoctr_stix.jsonl, azerg_stix.jsonl   every item (id, index, task, data_source, prompt,
                                          messages, answer, ground_truth, passage_id)
  passages/<bench>.jsonl                  one row per unique passage (the bare passage text), for
                                          the 13-gram and ID overlap check: T2 to T4 repeat
                                          passages, which a per-file template filter would drop
  stix_items.jsonl                        the eval items: per subtask the first --cap ranked by
                                          sha256('<seed>:<task>:<id>'), the rule of our caps
  manifest.json                           revision, file sha256, licences, counts
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

REVISION = "7c2abf6913a95430165e431c27980b1f592a7782"
BENCHES = {"annoctr_stix": "annoctr", "azerg_stix": "azerg"}
PASSAGE = re.compile(r"### Text Passage:\s*(.*)", re.DOTALL)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, help="local copy of the dataset repo")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cap", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--propagate", type=Path, default=None,
                    help="overlap list dir: map passage lists to item ids instead of building")
    a = ap.parse_args(argv)
    if a.propagate:
        a.lists = a.propagate
        cmd_propagate(a)
        return
    index = 0
    manifest: dict[str, Any] = {"source": "https://huggingface.co/datasets/QCRI/AZERG-Dataset",
                                "revision": REVISION, "license": "Apache-2.0 (dataset card)",
                                "note": ("AnnoCTR-derived rows: AnnoCTR itself is CC-BY-SA-4.0; eval only, "
                                         "never in training data"),
                                "files": {}, "tasks": {}}
    capped: list[dict[str, Any]] = []
    for bench, stem in BENCHES.items():
        rows: list[dict[str, Any]] = []
        passages: dict[str, str] = {}
        for k in (1, 2, 3, 4):
            src = a.raw / f"old/test/{stem}_T{k}_test.json"
            manifest["files"][str(src.relative_to(a.raw))] = sha256_file(src)
            task = f"{bench}_t{k}"
            items = []
            for i, r in enumerate(json.loads(src.read_text(encoding="utf-8"))):
                m = PASSAGE.search(r["input"])
                if m is None:
                    raise SystemExit(f"{src} row {i}: no '### Text Passage:'")
                text = m.group(1).strip()
                pid = hashlib.sha256(text.encode()).hexdigest()[:16]
                passages[pid] = text
                user = f"{r['instruction'].strip()}\n\n{r['input'].strip()}"
                msgs = [{"role": "user", "content": user}]
                items.append({"id": f"{task}_{i:04d}", "index": index, "task": task, "data_source": bench,
                              "prompt": msgs, "messages": msgs, "answer": r["output"].strip(),
                              "ground_truth": r["output"].strip(), "passage_id": pid})
                index += 1
            rows += items
            ranked = sorted(items, key=lambda it: hashlib.sha256(
                f"{a.seed}:{it['task']}:{it['id']}".encode()).hexdigest())
            pick = {it["id"] for it in ranked[: a.cap]}
            capped += [it for it in items if it["id"] in pick]
            manifest["tasks"][task] = {"items": len(items), "eval_items": len(pick),
                                       "passages": len({it["passage_id"] for it in items}),
                                       "eval_passages": len({it["passage_id"] for it in items if it["id"] in pick})}
        write_jsonl(a.out / f"{bench}.jsonl", rows)
        write_jsonl(a.out / f"passages/{bench}.jsonl",
                    [{"id": pid, "task": bench, "prompt": [{"role": "user", "content": t}], "answer": ""}
                     for pid, t in sorted(passages.items())])
        manifest["tasks"][bench] = {"items": len(rows), "passages": len(passages)}
    newer = sorted(a.raw.glob("test/azerg_T*_test.json"))
    manifest["newer_test_files_not_used"] = {
        str(p.relative_to(a.raw)): {"sha256": sha256_file(p), "rows": len(json.loads(p.read_text()))} for p in newer}
    write_jsonl(a.out / "stix_items.jsonl", capped)
    manifest["stix_items_sha256"] = sha256_file(a.out / "stix_items.jsonl")
    manifest["cap"], manifest["seed"] = a.cap, a.seed
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["tasks"], indent=1))
    print("newer test/ files:", {k: v["rows"] for k, v in manifest["newer_test_files_not_used"].items()})
    print("eval items", len(capped), "sha256", manifest["stix_items_sha256"])



def cmd_propagate(a: argparse.Namespace) -> None:
    """Passage-level overlap lists (<label>__<bench>.txt, passage ids) to item ids: an item is in
    overlap when its passage is. Writes <label>__<bench>.items.txt and the union stix_items.txt."""
    union: set[str] = set()
    counts: dict[str, dict[str, Any]] = {}
    for bench in BENCHES:
        items = [json.loads(ln) for ln in (a.out / f"{bench}.jsonl").read_text().splitlines() if ln.strip()]
        evals = {json.loads(ln)["id"] for ln in (a.out / "stix_items.jsonl").read_text().splitlines() if ln.strip()}
        for lst in sorted(a.lists.glob(f"*__{bench}.txt")):
            pids = {ln.strip() for ln in lst.read_text().splitlines() if ln.strip()}
            ids = sorted(it["id"] for it in items if it["passage_id"] in pids)
            lst.with_suffix(".items.txt").write_text("".join(i + "\n" for i in ids))
            union |= set(ids)
            counts[lst.stem] = {"passages": len(pids), "items": len(ids),
                                "eval_items": len(set(ids) & evals)}
    (a.lists / "stix_items.txt").write_text("".join(i + "\n" for i in sorted(union)))
    (a.lists / "propagate.json").write_text(json.dumps(counts, indent=1) + "\n")
    print(json.dumps(counts, indent=1), "\nunion items", len(union))

if __name__ == "__main__":
    main()
