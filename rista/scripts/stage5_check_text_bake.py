#!/usr/bin/env python
"""Stage 5 raw-text bake check, run inside the Halo image on a CPU node.

Halo's text bake tokenizes each document with add_special_tokens=False and appends <eos>
(halo/data/pipeline/text_rows.py), so documents carry no <bos>. This script:
  1. confirms that the literal string "<bos>" at the start of a text tokenizes to the single
     BOS id under add_special_tokens=False (the way to put <bos> into a Halo text bake);
  2. for each baked folder given, decodes the head of the first packed rows and counts BOS and
     EOS ids per row, so one can see whether each document in a pack starts with <bos>.
Writes a plain-text report to --out.
"""

from __future__ import annotations

import argparse
import glob

from datasets import load_from_disk
from transformers import AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--baked", nargs="+", required=True, help="Baked text folders (prepare_dataset.py --mode text)")
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    lines: list[str] = []

    def log(s: str = "") -> None:
        lines.append(s)
        print(s)

    tok = AutoTokenizer.from_pretrained(args.model)
    bos, eos = tok.bos_token_id, tok.eos_token_id
    log(f"bos_token={tok.bos_token!r} id={bos}; eos_token={tok.eos_token!r} id={eos}")
    probe = tok("<bos>Credential dumping from LSASS.", add_special_tokens=False)["input_ids"]
    log(f'tokenize("<bos>Credential dumping ...", add_special_tokens=False)[:6] = {probe[:6]}')
    log(f"literal '<bos>' maps to the single BOS id: {probe[:1] == [bos] and probe[1] != bos}")
    default = tok("Credential dumping from LSASS.")["input_ids"]
    log(f"tokenizer default (add_special_tokens=True) starts with BOS: {default[:1] == [bos]}")

    for folder in args.baked:
        shards = sorted(glob.glob(f"{folder}/train/shard_*")) or [f"{folder}/train"]
        ds = load_from_disk(shards[0])
        log("")
        log(f"=== {folder}: {len(ds)} packed rows in first shard, columns {ds.column_names} ===")
        for i in range(min(args.rows, len(ds))):
            ids = ds[i]["input_ids"]
            n_bos, n_eos = ids.count(bos), ids.count(eos)
            log(f"row {i}: {len(ids)} tokens, {n_bos} <bos>, {n_eos} <eos>; first 12 ids {ids[:12]}")
            log(f"  head: {tok.decode(ids[:40])!r}")
            if eos in ids:
                j = ids.index(eos)
                log(f"  after first <eos>: {tok.decode(ids[j:j + 12])!r}")

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
