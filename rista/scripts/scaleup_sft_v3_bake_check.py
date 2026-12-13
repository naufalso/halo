"""Scale-up SFT v3 bake check (run inside the Halo image on a compute node; see
scripts/slurm/scaleup_sft_v3_bake_check.sbatch).

Subcommands:
  source   per-file source stats: rows, tasks, reasoning_effort values, assistant rows with and without reasoning.
  loader   Halo's own list loader (halo.data.sources.loading.load_datasets) on the config's dataset list: rows,
           columns, and whether messages[].reasoning and reasoning_effort survive the concatenation.
  probes   pick sample rows from the source files into one JSONL (row order = probe order).
  analyze  read a packed prepare_dataset.py bake (whole corpus, split by seq_lengths) and an unpacked bake of the
           probe rows; per-document trained-span checks, token counts, probe decodes, and probe-in-corpus match.
Seed: none needed (no sampling; probes are the first matching rows).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys

IGNORE = -100


def asst_of(row):
    return [m for m in row["messages"] if m["role"] == "assistant"]


def nonempty(x):
    return bool((x or "").strip()) if isinstance(x, str) else bool(x)


def cmd_source(a):
    out = {}
    for path in a.files:
        n = 0
        tasks = collections.Counter()
        effort = collections.Counter()
        reasoning = collections.Counter()
        empty_content = 0
        turns = collections.Counter()
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            n += 1
            tasks[r.get("task")] += 1
            effort[str(r.get("reasoning_effort", "<absent>"))] += 1
            asst = asst_of(r)
            turns[len(asst)] += 1
            has = any(nonempty(m.get("reasoning")) or nonempty(m.get("reasoning_content")) for m in asst)
            reasoning["with" if has else "without"] += 1
            empty_content += not any(nonempty(m.get("content")) for m in asst)
        out[path] = {"rows": n, "reasoning_effort": dict(effort), "assistant_reasoning": dict(reasoning),
                     "rows_with_empty_assistant_content": empty_content, "assistant_turns_per_row": dict(turns),
                     "tasks": dict(sorted(tasks.items(), key=lambda kv: str(kv[0])))}
    print(json.dumps(out, indent=1))


def cmd_loader(a):
    from halo.data.conversation import TEMPLATE_COLUMN_KNOBS
    from halo.data.sources.loading import load_datasets

    cols = {k: None for k in TEMPLATE_COLUMN_KNOBS}
    if a.reasoning_effort_field:
        cols["reasoning_effort_field"] = a.reasoning_effort_field
    ds = load_datasets(a.paths, test_size=None, dataset_ratio=None, conversation_field="messages", seed=42,
                       template_columns=cols)
    tr = ds["train"]
    feat = tr.features
    msg_feat = str(feat.get("messages"))
    rep = {"train_rows": len(tr), "test_rows": len(ds["test"]), "columns": tr.column_names,
           "messages_feature": msg_feat, "reasoning_in_messages_feature": "reasoning" in msg_feat,
           "reasoning_effort_column": "reasoning_effort" in tr.column_names}
    # rows with assistant reasoning after the load, and the row at each file boundary
    with_r = 0
    eff = collections.Counter()
    for r in tr.select_columns([c for c in ("messages", "reasoning_effort") if c in tr.column_names]):
        with_r += any(nonempty(m.get("reasoning")) for m in r["messages"] if m["role"] == "assistant")
        if "reasoning_effort" in r:
            eff[str(r["reasoning_effort"])] += 1
    rep["train_rows_with_assistant_reasoning"] = with_r
    rep["train_reasoning_effort"] = dict(eff)
    print(json.dumps(rep, indent=1))


def cmd_probes(a):
    picks = []
    for spec in a.pick:
        label, path, rule = spec.split("|", 2)
        for i, line in enumerate(open(path, encoding="utf-8")):
            r = json.loads(line)
            task = str(r.get("task"))
            asst = asst_of(r)
            if len(asst) != 1:
                continue
            chars = sum(len(m.get("content") or "") + len(m.get("reasoning") or "") for m in r["messages"])
            if chars > a.max_chars:
                continue
            ok = {"any": True, "general": task.startswith("general"),
                  "cti": not task.startswith("general")}[rule]
            if ok:
                r["_probe"] = {"label": label, "file": path, "line": i}
                picks.append(r)
                break
        else:
            sys.exit(f"no row for probe {spec}")
    with open(a.out, "w", encoding="utf-8") as fo:
        for r in picks:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(json.dumps([r["_probe"] | {"id": r.get("id"), "task": r.get("task")} for r in picks], indent=1))


def load_split(path):
    import glob
    import os

    from datasets import concatenate_datasets, load_from_disk
    shards = sorted(glob.glob(os.path.join(path, "train", "shard_*"))) or [os.path.join(path, "train")]
    return concatenate_datasets([load_from_disk(s) for s in shards])


def cmd_analyze(a):
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    enc = lambda s: tok.encode(s, add_special_tokens=False)  # noqa: E731
    ON = enc("<|turn>model\n<|channel>thought\n")
    OFF = enc("<|turn>model\n<|channel>thought\n<channel|>")
    CH_CLOSE = enc("<channel|>")
    THINK = enc("<|think|>")
    TURN_END = enc("<turn|>")
    assert len(CH_CLOSE) == 1 and len(THINK) == 1 and len(TURN_END) == 1, (CH_CLOSE, THINK, TURN_END)
    ch_close, think_id, turn_end = CH_CLOSE[0], THINK[0], TURN_END[0]
    rep = {"marker_ids": {"on_open": ON, "off_open": OFF, "channel_close": ch_close, "think": think_id,
                          "turn_end": turn_end}}

    # ---- whole packed corpus
    ds = load_split(a.packed).with_format("numpy") if a.packed else []
    rep["packed_columns"] = ds.column_names if a.packed else None
    rep["packed_rows"] = len(ds)
    docs = 0
    tokens = trained = reasoning_trained = 0
    c = collections.Counter()
    doc_index = {}
    longest = 0
    for i in range(len(ds)):
        row = ds[i]
        ids, lab, sl = row["input_ids"], row["labels"], row["seq_lengths"]
        if int(sl.sum()) != len(ids):
            c["row seq_lengths do not sum to the row length"] += 1
        tokens += len(ids)
        start = 0
        for L in sl.tolist():
            d_ids, d_lab = ids[start:start + L], lab[start:start + L]
            key = hashlib.blake2b(d_ids.astype("<i8").tobytes(), digest_size=16).digest()
            doc_index[key] = (i, start, L, hashlib.blake2b(d_lab.astype("<i8").tobytes(), digest_size=16).digest())
            start += L
            docs += 1
            longest = max(longest, L)
            m = d_lab != IGNORE
            nt = int(m.sum())
            trained += nt
            if nt == 0:
                c["doc with no trained token"] += 1
                continue
            spans = int(m[0]) + int(np.sum(m[1:] & ~m[:-1]))
            c[f"trained spans per doc = {spans}"] += 1
            j = int(np.argmax(m))
            head = d_ids[j:j + len(OFF)].tolist()
            prefix = d_ids[:j]
            has_think = bool((prefix == think_id).any())
            c[f"<|think|> in masked prompt = {has_think}"] += 1
            if head == OFF:
                kind = "off: model turn opens with the empty thought channel"
            elif head[:len(ON)] == ON:
                kind = "on: model turn opens a non-empty thought channel"
                # trained tokens between the thought opener and the first <channel|>
                after = d_ids[j + len(ON):]
                closes = np.nonzero(after == ch_close)[0]
                if len(closes) == 0:
                    c["on doc without <channel|>"] += 1
                else:
                    k = int(closes[0])
                    seg = d_lab[j + len(ON):j + len(ON) + k]
                    reasoning_trained += int((seg != IGNORE).sum())
                    if (seg == IGNORE).any():
                        c["on doc with a masked token inside the reasoning"] += 1
            else:
                kind = "other: trained span does not open <|turn>model\\n<|channel>thought\\n"
            c[kind] += 1
            last = int(len(m) - 1 - np.argmax(m[::-1]))
            c[f"trained span ends with <turn|> = {int(d_ids[last]) == turn_end}"] += 1
    rep["corpus"] = {"docs": docs, "tokens": tokens, "trained_tokens": trained,
                     "trained_share": round(trained / max(1, tokens), 4),
                     "reasoning_tokens_trained (on docs, opener to first <channel|>)": reasoning_trained,
                     "longest_doc": longest, "checks": dict(sorted(c.items()))}

    # ---- separately baked unpacked parts (e.g. the AnnoCTR file alone)
    rep["parts"] = {}
    for spec in a.part or []:
        name, path = spec.split("=", 1)
        p = load_split(path).with_format("numpy")
        n_tok = n_tr = 0
        for i in range(len(p)):
            r = p[i]
            n_tok += len(r["input_ids"])
            n_tr += int((r["labels"] != IGNORE).sum())
        rep["parts"][name] = {"rows": len(p), "tokens": n_tok, "trained_tokens": n_tr}

    # ---- probes
    src = [json.loads(x) for x in open(a.probes_jsonl, encoding="utf-8")]
    pb = load_split(a.probes_baked).with_format("numpy")
    tmpl = open(a.template, encoding="utf-8").read()
    probes = []
    lines = []
    if len(pb) != len(src):
        rep["probe_error"] = f"baked probes {len(pb)} != source probes {len(src)} (a probe row was dropped)"
    for r, b in zip(src, pb):
        ids, lab = b["input_ids"], b["labels"]
        m = lab != IGNORE
        j = int(np.argmax(m))
        tr_ids = ids[m]
        trained_text = tok.decode(tr_ids.tolist())
        masked_text = tok.decode(ids[~m].tolist())
        asst = asst_of(r)[-1]
        sysm = [x for x in r["messages"] if x["role"] == "system"]
        user = [x for x in r["messages"] if x["role"] == "user"][-1]
        reasoning = asst.get("reasoning") or ""
        content = asst.get("content") or ""
        b_close = trained_text.find("<channel|>")
        kw = {}
        if a.reasoning_effort_field and r.get(a.reasoning_effort_field) is not None:
            kw["reasoning_effort"] = r[a.reasoning_effort_field]
        direct = tok.apply_chat_template([{k: v for k, v in x.items()} for x in r["messages"]], chat_template=tmpl,
                                         tokenize=False, **kw)
        direct_ids = enc(direct)
        key = hashlib.blake2b(ids.astype("<i8").tobytes(), digest_size=16).digest()
        hit = doc_index.get(key)
        res = {
            "label": r["_probe"]["label"], "id": r.get("id"), "task": r.get("task"), "source": r.get("source"),
            "reasoning_effort": r.get("reasoning_effort"),
            "tokens": int(len(ids)), "trained_tokens": int(m.sum()),
            "trained_spans": int(m[0]) + int(np.sum(m[1:] & ~m[:-1])),
            "first_trained_index": j,
            "source_reasoning_chars": len(reasoning), "source_content_chars": len(content),
            "reasoning_rendered": bool(reasoning) and reasoning in tok.decode(ids.tolist()),
            "reasoning_fully_inside_trained_span": bool(reasoning) and reasoning in trained_text,
            "reasoning_before_channel_close": bool(reasoning) and 0 <= trained_text.find(reasoning) < b_close,
            "answer_fully_inside_trained_span": bool(content) and content in trained_text,
            "answer_after_channel_close": b_close >= 0 and content in trained_text[b_close:],
            "think_marker_in_prompt": "<|think|>" in masked_text,
            "empty_thought_channel": trained_text.startswith("<|turn>model\n<|channel>thought\n<channel|>"),
            "system_text_masked": all((x["content"] or "").strip() in masked_text for x in sysm),
            "system_text_not_trained": all((x["content"] or "").strip()[:200] not in trained_text for x in sysm),
            "user_text_masked": user["content"].strip() in masked_text,
            "user_text_not_trained": user["content"].strip()[:200] not in trained_text,
            "bake_ids_equal_direct_template_render": direct_ids == ids.tolist(),
            "same_doc_in_corpus_bake": hit is not None,
            "same_labels_in_corpus_bake": hit is not None and hit[3] == hashlib.blake2b(
                lab.astype("<i8").tobytes(), digest_size=16).digest(),
        }
        probes.append(res)
        lines += [f"===== {res['label']}  id={res['id']} task={res['task']} source={res['source']}",
                  f"tokens {res['tokens']}, trained {res['trained_tokens']}, first trained index {j}",
                  "--- MASKED (labels -100), full:", masked_text,
                  "--- TRAINED (labels != -100), full:", trained_text, ""]
    rep["probes"] = probes
    with open(a.decodes, "w", encoding="utf-8") as fo:
        fo.write("\n".join(lines))
    print(json.dumps(rep, indent=1, ensure_ascii=False, default=str))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("source")
    s.add_argument("files", nargs="+")
    s = sp.add_parser("loader")
    s.add_argument("paths", nargs="+")
    s.add_argument("--reasoning-effort-field")
    s = sp.add_parser("probes")
    s.add_argument("--pick", action="append", required=True, help="label|path|any|cti|general")
    s.add_argument("--max-chars", type=int, default=20000)
    s.add_argument("--out", required=True)
    s = sp.add_parser("analyze")
    s.add_argument("--model", required=True)
    s.add_argument("--packed")
    s.add_argument("--part", action="append")
    s.add_argument("--probes-jsonl", required=True)
    s.add_argument("--probes-baked", required=True)
    s.add_argument("--template", required=True)
    s.add_argument("--reasoning-effort-field")
    s.add_argument("--decodes", required=True)
    a = ap.parse_args()
    {"source": cmd_source, "loader": cmd_loader, "probes": cmd_probes, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
