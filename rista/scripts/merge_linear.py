"""Linear weight merge of two sharded safetensors checkpoints with the same layout.

merged = w * A + (1 - w) * B, tensor by tensor, computed in float32 and written as bfloat16.
Floating tensors are blended. Non-floating tensors must be equal in A and B and are copied.
The two checkpoints must have the same tensor names, shapes and dtypes and the same shard
layout (same index weight_map). Everything is verified from the safetensors headers before any
output folder is created. Shards are streamed one pair at a time and every requested weight is
written in the same pass, so each source shard is read once.

The safetensors file format is read and written here with the standard library and torch, so the
script runs in the main .venv, which has no safetensors package. The format is an 8-byte
little-endian header length, a JSON header, then the raw tensor bytes.

Run it on a compute node (srun --partition=prod), not on the login node:

    python scripts/merge_linear.py --a NEW_CKPT --b OTHER_CKPT \
        --merge 0.5=/path/out_a/checkpoint-1 --merge 0.7=/path/out_b/checkpoint-1

--verify-only stops after the header checks and writes nothing.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

import torch

DTYPES: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
NAMES = {v: k for k, v in DTYPES.items()}
FLOATS = {"F64", "F32", "F16", "BF16"}
INDEX = "model.safetensors.index.json"
# Small files copied from the A checkpoint (config, tokenizer, chat template).
COPY_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "processor_config.json",
)


class MergeError(SystemExit):
    """A verification failure; the exit status is nonzero."""


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """Return (tensor entries by name, data start offset) and check the offsets fit the file."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        if hlen > size - 8:
            raise MergeError(f"{path}: header length {hlen} exceeds the file")
        header = json.loads(fh.read(hlen))
    header.pop("__metadata__", None)
    start = 8 + hlen
    end = 0
    for name, ent in header.items():
        lo, hi = ent["data_offsets"]
        count = 1
        for dim in ent["shape"]:
            count *= dim
        if ent["dtype"] not in DTYPES:
            raise MergeError(f"{path}: {name} has unsupported dtype {ent['dtype']}")
        want = count * DTYPES[ent["dtype"]].itemsize
        if hi - lo != want:
            raise MergeError(f"{path}: {name} spans {hi - lo} bytes, shape and dtype need {want}")
        end = max(end, hi)
    if start + end != size:
        raise MergeError(f"{path}: data ends at {start + end}, file is {size} bytes")
    return header, start


def load_tensors(path: Path) -> dict[str, torch.Tensor]:
    """Read a whole shard once and return its tensors in file order."""
    header, start = read_header(path)
    buf = bytearray(path.stat().st_size - start)
    with path.open("rb") as fh:
        fh.seek(start)
        fh.readinto(buf)
    out: dict[str, torch.Tensor] = {}
    for name, ent in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        lo, hi = ent["data_offsets"]
        dtype = DTYPES[ent["dtype"]]
        if hi == lo:
            out[name] = torch.empty(ent["shape"], dtype=dtype)
        else:
            raw = torch.frombuffer(buf, dtype=torch.uint8, count=hi - lo, offset=lo)
            out[name] = raw.view(dtype).reshape(ent["shape"])
    return out


def save_tensors(tensors: dict[str, torch.Tensor], path: Path) -> int:
    """Write a safetensors file atomically (temp name, then rename). Returns the data bytes."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        header[name] = {
            "dtype": NAMES[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("xb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for t in tensors.values():
            flat = t.contiguous().reshape(-1)
            if flat.numel():
                fh.write(flat.view(torch.uint8).numpy().data)
    os.replace(tmp, path)
    return offset


def blend(a: torch.Tensor, b: torch.Tensor, w: float) -> torch.Tensor:
    """w * a + (1 - w) * b in float32, cast to bfloat16. Written as b + w * (a - b) so that
    equal inputs stay exactly equal."""
    af = a.to(torch.float32)
    bf = b.to(torch.float32)
    return (bf + w * (af - bf)).to(torch.bfloat16)


def merge_shard(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], weights: list[float]
) -> tuple[list[dict[str, torch.Tensor]], int]:
    """Merge one shard for every weight. Returns the merged dicts and how many tensors differ."""
    outs: list[dict[str, torch.Tensor]] = [{} for _ in weights]
    differ = 0
    for name, ta in a.items():
        tb = b[name]
        if NAMES[ta.dtype] in FLOATS:
            if not torch.equal(ta, tb):
                differ += 1
            for out, w in zip(outs, weights):
                out[name] = blend(ta, tb, w)
        else:
            if not torch.equal(ta, tb):
                raise MergeError(f"non-floating tensor {name} differs between A and B")
            for out in outs:
                out[name] = ta
    return outs, differ


def verify(a_dir: Path, b_dir: Path) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """Check layout, names, shapes and dtypes of every shard pair from the headers alone.

    Returns the weight_map and, per shard, a summary of dtypes (counts of tensors).
    """
    ia = json.loads((a_dir / INDEX).read_text())
    ib = json.loads((b_dir / INDEX).read_text())
    if ia["weight_map"] != ib["weight_map"]:
        raise MergeError("the two index weight_maps differ")
    wmap: dict[str, str] = ia["weight_map"]
    shards = sorted(set(wmap.values()))
    dtype_counts: dict[str, dict[str, int]] = {}
    for shard in shards:
        ha, _ = read_header(a_dir / shard)
        hb, _ = read_header(b_dir / shard)
        expected = {n for n, s in wmap.items() if s == shard}
        if set(ha) != expected or set(hb) != expected:
            raise MergeError(f"{shard}: tensor names differ from the index or between A and B")
        counts: dict[str, int] = {}
        for name in expected:
            if ha[name]["shape"] != hb[name]["shape"]:
                raise MergeError(f"{shard}: {name} shape {ha[name]['shape']} vs {hb[name]['shape']}")
            if ha[name]["dtype"] != hb[name]["dtype"]:
                raise MergeError(f"{shard}: {name} dtype {ha[name]['dtype']} vs {hb[name]['dtype']}")
            counts[ha[name]["dtype"]] = counts.get(ha[name]["dtype"], 0) + 1
        dtype_counts[shard] = counts
    return wmap, dtype_counts


def run(a_dir: Path, b_dir: Path, merges: list[tuple[float, Path]], verify_only: bool) -> None:
    wmap, dtype_counts = verify(a_dir, b_dir)
    shards = sorted(set(wmap.values()))
    total: dict[str, int] = {}
    for counts in dtype_counts.values():
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
    print(f"verified {len(wmap)} tensors in {len(shards)} shards; source dtypes {total}", flush=True)
    for _, out in merges:
        if out.exists():
            raise MergeError(f"output {out} already exists")
    if verify_only:
        return
    weights = [w for w, _ in merges]
    for _, out in merges:
        out.mkdir(parents=True, exist_ok=False)
    differ_total = 0
    written = [0] * len(merges)
    for i, shard in enumerate(shards, 1):
        a = load_tensors(a_dir / shard)
        b = load_tensors(b_dir / shard)
        outs, differ = merge_shard(a, b, weights)
        del a, b
        differ_total += differ
        for k, ((_, out), tensors) in enumerate(zip(merges, outs)):
            written[k] += save_tensors(tensors, out / shard)
        del outs
        print(f"[{i}/{len(shards)}] {shard}: {differ} floating tensors differ", flush=True)
    index = json.loads((a_dir / INDEX).read_text())
    for k, (w, out) in enumerate(merges):
        index["metadata"] = {**index.get("metadata", {}), "total_size": written[k]}
        (out / INDEX).write_text(json.dumps(index, indent=2) + "\n")
        for name in COPY_FILES:
            if (a_dir / name).exists():
                (out / name).write_bytes((a_dir / name).read_bytes())
        info = {
            "method": "linear, w * A + (1 - w) * B, float32 arithmetic, bfloat16 output",
            "w_on_a": w,
            "a": str(a_dir),
            "b": str(b_dir),
            "tensors": len(wmap),
            "shards": len(shards),
            "floating_tensors_differing": differ_total,
            "source_dtypes": total,
            "data_bytes": written[k],
        }
        (out / "merge_info.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"w={w}: wrote {out} ({written[k]} data bytes)", flush=True)


def parse_merge(text: str) -> tuple[float, Path]:
    w, _, path = text.partition("=")
    weight = float(w)
    if not 0.0 <= weight <= 1.0 or not path:
        raise argparse.ArgumentTypeError(f"--merge expects W=PATH with 0 <= W <= 1, got {text!r}")
    return weight, Path(path)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--a", type=Path, required=True, help="checkpoint that gets weight w")
    p.add_argument("--b", type=Path, required=True, help="checkpoint that gets weight 1 - w")
    p.add_argument("--merge", type=parse_merge, action="append", default=[], help="W=OUTDIR")
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args(argv)
    if not args.merge and not args.verify_only:
        p.error("give at least one --merge W=OUTDIR or --verify-only")
    run(args.a, args.b, args.merge, args.verify_only)
    return 0


if __name__ == "__main__":
    sys.exit(main())
