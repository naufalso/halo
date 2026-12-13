"""Convert a training checkpoint to an all-bfloat16 release copy and verify it.

The training checkpoints keep the MoE expert tensors (experts.gate_up_proj, experts.down_proj) in
float32; config.json says bfloat16 and serving already runs bfloat16. This tool writes each source
shard again under the same file name with every non-bf16 floating tensor cast to bfloat16, tensor
names unchanged, safetensors metadata {"format": "pt"}, and an index whose weight_map is the
source's with the new total_size. Shards are written to a work folder first and moved into the
destination when complete, so the destination never holds a partial shard. A shard that already
verifies by header is skipped, so a failed job can simply be run again.

Subcommands (run with the vLLM venv, which carries torch and safetensors; never on the login node):
  convert  cast and write the shards and the index
  verify   check the written files against the source and the base model, write a JSON report

Usage:
  python scripts/release_to_bf16.py convert --src CKPT --dst STAGE --work WORKDIR
  python scripts/release_to_bf16.py verify --src CKPT --dst STAGE --base BASE_SNAPSHOT --out report.json
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

INDEX = "model.safetensors.index.json"
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def read_header(path: Path) -> dict[str, Any]:
    """The safetensors JSON header of a shard (tensor name -> dtype, shape, offsets)."""
    with path.open("rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        return json.loads(fh.read(n))


def tensors(header: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {k: v for k, v in header.items() if k != "__metadata__"}


def numel(shape: list[int]) -> int:
    out = 1
    for d in shape:
        out *= d
    return out


def shard_names(index: dict[str, Any]) -> list[str]:
    return sorted(set(index["weight_map"].values()))


def header_ok(src: Path, dst: Path) -> bool:
    """dst holds the same tensor names and shapes as src, every tensor bf16, format pt."""
    if not dst.exists():
        return False
    try:
        hs, hd = read_header(src), read_header(dst)
    except (OSError, ValueError, struct.error):
        return False
    ts, td = tensors(hs), tensors(hd)
    if set(ts) != set(td) or (hd.get("__metadata__") or {}).get("format") != "pt":
        return False
    return all(td[k]["shape"] == ts[k]["shape"] and td[k]["dtype"] == "BF16" for k in ts)


def cmd_convert(args: argparse.Namespace) -> None:
    src, dst, work = args.src, args.dst, args.work
    dst.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    index = json.loads((src / INDEX).read_text(encoding="utf-8"))
    total_bytes = 0
    total_params = 0
    for name in shard_names(index):
        s, d = src / name, dst / name
        if header_ok(s, d):
            print(f"skip {name} (already converted)", flush=True)
        else:
            t0 = time.time()
            out: dict[str, torch.Tensor] = {}
            cast = 0
            with safe_open(str(s), framework="pt") as fh:
                for key in fh.keys():
                    t = fh.get_tensor(key)
                    if t.is_floating_point() and t.dtype != torch.bfloat16:
                        t = t.to(torch.bfloat16)
                        cast += 1
                    elif t.dtype != torch.bfloat16:
                        raise SystemExit(f"{name}:{key} has non-float dtype {t.dtype}; not expected")
                    out[key] = t.contiguous()
            tmp = work / name
            save_file(out, str(tmp), metadata={"format": "pt"})
            os.replace(tmp, d)
            print(f"wrote {name}: {len(out)} tensors, {cast} cast, {time.time() - t0:.0f}s", flush=True)
            del out
        for v in tensors(read_header(d)).values():
            n = numel(v["shape"])
            total_params += n
            total_bytes += n * DTYPE_BYTES[v["dtype"]]
    new_index = {
        "metadata": {"total_parameters": total_params, "total_size": total_bytes},
        "weight_map": index["weight_map"],
    }
    (dst / INDEX).write_text(json.dumps(new_index, indent=2) + "\n", encoding="utf-8")
    print(f"index: {len(index['weight_map'])} tensors, total_size {total_bytes}, total_parameters {total_params}")


def cmd_verify(args: argparse.Namespace) -> None:
    src, dst, base = args.src, args.dst, args.base
    t0 = time.time()
    s_index = json.loads((src / INDEX).read_text(encoding="utf-8"))
    d_index = json.loads((dst / INDEX).read_text(encoding="utf-8"))
    b_index = json.loads((base / INDEX).read_text(encoding="utf-8"))
    problems: list[str] = []

    def note(msg: str) -> None:
        if len(problems) < 50:
            problems.append(msg)

    if d_index["weight_map"] != s_index["weight_map"]:
        note("weight_map differs from the source index")
    # Headers of every written shard: names, shapes, dtypes, and that the index points at the right file.
    d_meta: dict[str, dict[str, Any]] = {}
    for name in shard_names(d_index):
        h = read_header(dst / name)
        if (h.get("__metadata__") or {}).get("format") != "pt":
            note(f"{name}: metadata format is not pt")
        for k, v in tensors(h).items():
            if k in d_meta:
                note(f"{k}: in more than one shard")
            d_meta[k] = {**v, "file": name}
    s_meta: dict[str, dict[str, Any]] = {}
    for name in shard_names(s_index):
        for k, v in tensors(read_header(src / name)).items():
            s_meta[k] = v
    b_meta: dict[str, dict[str, Any]] = {}
    for name in shard_names(b_index):
        for k, v in tensors(read_header(base / name)).items():
            b_meta[k] = v
    for k, v in d_meta.items():
        if d_index["weight_map"].get(k) != v["file"]:
            note(f"{k}: index says {d_index['weight_map'].get(k)}, found in {v['file']}")
    names_same_src = set(d_meta) == set(s_meta) == set(d_index["weight_map"])
    names_same_base = set(d_meta) == set(b_meta)
    shape_src = sum(d_meta[k]["shape"] == s_meta[k]["shape"] for k in d_meta if k in s_meta)
    shape_base = sum(d_meta[k]["shape"] == b_meta[k]["shape"] for k in d_meta if k in b_meta)
    dtypes: dict[str, int] = {}
    src_dtypes: dict[str, int] = {}
    base_dtypes: dict[str, int] = {}
    for v in d_meta.values():
        dtypes[v["dtype"]] = dtypes.get(v["dtype"], 0) + 1
    for v in s_meta.values():
        src_dtypes[v["dtype"]] = src_dtypes.get(v["dtype"], 0) + 1
    for v in b_meta.values():
        base_dtypes[v["dtype"]] = base_dtypes.get(v["dtype"], 0) + 1
    total = sum(numel(v["shape"]) * DTYPE_BYTES[v["dtype"]] for v in d_meta.values())
    params = sum(numel(v["shape"]) for v in d_meta.values())
    file_bytes = sum((dst / n).stat().st_size for n in shard_names(d_index))
    # Values: untouched tensors bit-equal, cast tensors equal src.to(bfloat16).
    equal_untouched = equal_cast = 0
    if not args.headers_only:
        by_file: dict[str, list[str]] = {}
        for k, v in d_meta.items():
            by_file.setdefault(v["file"], []).append(k)
        for name, keys in sorted(by_file.items()):
            with safe_open(str(src / name), framework="pt") as fs, safe_open(str(dst / name), framework="pt") as fd:
                for k in keys:
                    a, b = fs.get_tensor(k), fd.get_tensor(k)
                    if a.dtype == torch.bfloat16:
                        ok = torch.equal(a, b)
                        equal_untouched += int(ok)
                    else:
                        ok = torch.equal(a.to(torch.bfloat16), b)
                        equal_cast += int(ok)
                    if not ok:
                        note(f"{name}:{k}: values differ")
            print(f"values checked {name}", flush=True)
    report = {
        "src": str(src),
        "dst": str(dst),
        "base": str(base),
        "tensors": len(d_meta),
        "names_equal_source_and_index": names_same_src,
        "names_equal_base": names_same_base,
        "shapes_equal_source": shape_src,
        "shapes_equal_base": shape_base,
        "dtypes": dtypes,
        "source_dtypes": src_dtypes,
        "base_dtypes": base_dtypes,
        "index_total_size": d_index["metadata"].get("total_size"),
        "computed_total_size": total,
        "base_total_size": b_index["metadata"].get("total_size"),
        "total_parameters": params,
        "base_total_parameters": b_index["metadata"].get("total_parameters"),
        "shard_file_bytes": file_bytes,
        "shards": len(shard_names(d_index)),
        "values_checked": not args.headers_only,
        "values_equal_untouched_bf16": equal_untouched,
        "values_equal_cast_from_f32": equal_cast,
        "problems": problems,
        "seconds": round(time.time() - t0),
    }
    report["ok"] = (
        not problems
        and names_same_src
        and names_same_base
        and shape_src == len(d_meta)
        and shape_base == len(d_meta)
        and set(dtypes) == {"BF16"}
        and d_index["metadata"].get("total_size") == total
        and (args.headers_only or equal_untouched + equal_cast == len(d_meta))
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=1))
    if problems:
        print("problems:", *problems, sep="\n  ")
    if not report["ok"]:
        raise SystemExit("verify failed")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="unused (deterministic cast); kept for the project rule")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert")
    c.add_argument("--src", type=Path, required=True)
    c.add_argument("--dst", type=Path, required=True)
    c.add_argument("--work", type=Path, required=True, help="same filesystem as --dst; holds shards while written")
    v = sub.add_parser("verify")
    v.add_argument("--src", type=Path, required=True)
    v.add_argument("--dst", type=Path, required=True)
    v.add_argument("--base", type=Path, required=True)
    v.add_argument("--out", type=Path, required=True)
    v.add_argument("--headers-only", action="store_true")
    args = p.parse_args()
    {"convert": cmd_convert, "verify": cmd_verify}[args.cmd](args)


if __name__ == "__main__":
    main()
