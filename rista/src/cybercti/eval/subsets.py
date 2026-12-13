"""Capped benchmark subsets that a later run can complete to the full set.

``build`` picks at most ``cap`` items per benchmark file. The pick does not depend on
file order: items are ranked by ``sha256("<seed>:<task>:<id>")`` and the first ``cap``
are kept, which is a uniform random sample without replacement. Each capped benchmark
gets a ``subset`` file (the picked items) and a ``rest`` file (every other item), both
in source order, and ``manifest.json`` records the source sha256 and the picked ids.

``merge`` joins the prediction files of the subset run and the rest run for one seed,
and refuses duplicate, missing or unknown items, so the merged file can be rescored
against the full benchmarks with ``python -m cybercti.eval --score-only``.

Usage:
    python -m cybercti.eval.subsets build --benchmark ctibench,athenabench --cap 500 \
        --seed 42 --out-dir outputs/stage2/cap500
    python -m cybercti.eval.subsets merge --benchmark ctibench,athenabench \
        --predictions RUN1/predictions_seed42.jsonl RUN2/predictions_seed42.jsonl \
        --out MERGED/predictions_seed42.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from cybercti.eval.runner import (
    DEFAULT_BENCHMARK_DIR,
    _sha256_file,
    resolve_benchmark_paths,
)

SUBSET_SUITES: dict[str, tuple[str, ...]] = {
    "ctibench": ("ctibench_mcq", "ctibench_rcm", "ctibench_vsp", "ctibench_ate", "ctibench_taa"),
    "athenabench": (
        "athenabench_ckt",
        "athenabench_rcm",
        "athenabench_vsp",
        "athenabench_rms",
        "athenabench_ate",
        "athenabench_taa",
    ),
}


def _expand(benchmark_arg: str) -> str:
    tokens = [tok.strip() for tok in benchmark_arg.split(",") if tok.strip()]
    return ",".join(",".join(SUBSET_SUITES.get(tok, (tok,))) for tok in tokens)


def _rank(seed: int, task: str, item_id: str) -> str:
    return hashlib.sha256(f"{seed}:{task}:{item_id}".encode()).hexdigest()


def _read_rows(path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Return (raw line, parsed row) pairs, so written files keep the source bytes."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append((line, json.loads(line)))
    return rows


def build(
    benchmark_arg: str,
    *,
    cap: int,
    seed: int,
    out_dir: Path,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> dict[str, Any]:
    """Write ``subset/`` and ``rest/`` JSONL files and ``manifest.json`` under ``out_dir``."""
    if cap < 1:
        raise ValueError("cap must be at least 1")
    paths = resolve_benchmark_paths(_expand(benchmark_arg), benchmark_dir=benchmark_dir)
    # Outputs are named by file name, so two inputs with the same name would overwrite each other.
    names = [path.name for path in paths]
    dupes = sorted({name for name in names if names.count(name) > 1})
    if dupes:
        raise ValueError(f"benchmark files share a file name: {', '.join(dupes)}")
    (out_dir / "subset").mkdir(parents=True, exist_ok=True)
    (out_dir / "rest").mkdir(parents=True, exist_ok=True)
    entries = []
    for path in paths:
        rows = _read_rows(path)
        keys = [(str(row["task"]), str(row["id"])) for _, row in rows]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{path} has duplicate (task, id) pairs")
        ranked = sorted(keys, key=lambda key: _rank(seed, *key))
        picked = set(ranked[:cap])
        subset = [line for (line, _), key in zip(rows, keys, strict=True) if key in picked]
        rest = [line for (line, _), key in zip(rows, keys, strict=True) if key not in picked]
        subset_path = out_dir / "subset" / path.name
        subset_path.write_text("\n".join(subset) + "\n", encoding="utf-8")
        rest_path = None
        if rest:
            rest_path = out_dir / "rest" / path.name
            rest_path.write_text("\n".join(rest) + "\n", encoding="utf-8")
        else:
            # A rebuild with a larger cap must not leave the old complement behind.
            (out_dir / "rest" / path.name).unlink(missing_ok=True)
        entries.append(
            {
                "benchmark": path.stem,
                "source": str(path),
                "source_sha256": _sha256_file(path),
                "rows": len(rows),
                "subset_rows": len(subset),
                "rest_rows": len(rest),
                "capped": bool(rest),
                "subset": str(subset_path),
                "subset_sha256": _sha256_file(subset_path),
                "rest": str(rest_path) if rest_path else None,
                "rest_sha256": _sha256_file(rest_path) if rest_path else None,
                "subset_ids": (
                    [row["id"] for (_, row), key in zip(rows, keys, strict=True) if key in picked]
                    if rest
                    else None
                ),
            }
        )
    manifest = {
        "rule": "keep the first `cap` items of each file ranked by sha256('<seed>:<task>:<id>')",
        "cap": cap,
        "seed": seed,
        "benchmarks": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def merge(
    benchmark_arg: str,
    prediction_paths: list[Path],
    out_path: Path,
    *,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> int:
    """Join prediction files and check they cover the full benchmarks exactly once."""
    expected: set[tuple[str, str]] = set()
    for path in resolve_benchmark_paths(_expand(benchmark_arg), benchmark_dir=benchmark_dir):
        expected.update((str(row["id"]), str(row["task"])) for _, row in _read_rows(path))
    rows: list[dict[str, Any]] = []
    for path in prediction_paths:
        if path.name.endswith(".partial"):
            raise ValueError(f"{path} is an unfinished run")
        rows.extend(row for _, row in _read_rows(path))
    seeds = {row.get("seed") for row in rows}
    if len(seeds) > 1:
        raise ValueError(f"prediction files mix seeds: {sorted(map(str, seeds))}")
    counts = Counter((str(r["id"]), str(r["task"]), r.get("sample_idx", 0)) for r in rows)
    dupes = [key for key, n in counts.items() if n > 1]
    if dupes:
        raise ValueError(f"{len(dupes)} predictions appear more than once (first: {dupes[0]})")
    got = {(item_id, task) for item_id, task, _ in counts}
    unknown = got - expected
    if unknown:
        raise ValueError(f"{len(unknown)} predictions are not in the benchmarks (first: "
                         f"{min(unknown)})")
    missing = expected - got
    if missing:
        raise ValueError(f"{len(missing)} of {len(expected)} items have no prediction (first: "
                         f"{min(missing)})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write capped subsets, their complements and a manifest")
    b.add_argument("--benchmark", required=True, help="names, paths, or ctibench/athenabench")
    b.add_argument("--cap", type=int, required=True)
    b.add_argument("--seed", type=int, required=True)
    b.add_argument("--out-dir", type=Path, required=True)
    b.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    m = sub.add_parser("merge", help="join a subset run and a rest run for one seed")
    m.add_argument("--benchmark", required=True, help="the full benchmarks the runs cover")
    m.add_argument("--predictions", type=Path, nargs="+", required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        manifest = build(
            args.benchmark,
            cap=args.cap,
            seed=args.seed,
            out_dir=args.out_dir,
            benchmark_dir=args.benchmark_dir,
        )
        for e in manifest["benchmarks"]:
            print(f"{e['benchmark']}: {e['subset_rows']} of {e['rows']} (rest {e['rest_rows']})")
        print(f"subset files: {','.join(e['subset'] for e in manifest['benchmarks'])}")
    else:
        n = merge(args.benchmark, args.predictions, args.out, benchmark_dir=args.benchmark_dir)
        print(f"merged {n} predictions into {args.out}")


if __name__ == "__main__":
    main()
