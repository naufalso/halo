"""Run the three judges on track A requests through the labelling kit (paid calls).

Run on a compute node (srun, prod partition) with PYTHONPATH=src. Every call goes through
cybercti.benchlabel (ledger reserved before each call, track A sub-caps). Resumable: a
(request, voter) pair with a vote row is skipped.

  bsu2_track_a_votes.py --requests <requests.jsonl> --track-dir <folder under track_A>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cybercti.benchlabel.votes import run_votes
from cybercti.data.config import GenContext, load_data_config
from cybercti.benchlabel.config import load_config
from cybercti.data.ctid_judge import PROMPT_VERSIONS, kit_checker, kit_parser
from cybercti.data.nvd import load_technique_resolver

ROOT = Path("$PROJECT_DIR/workspace/CyberCTI")
TRACK_ROOT = ROOT / "outputs/benchmark_scaleup/phase2/track_A"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=Path, required=True)
    ap.add_argument("--track-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--voters", nargs="+", help="voter or alternate names, for example V1 V2_terra V3")
    ap.add_argument(
        "--v2-substitutes",
        nargs="*",
        help="override the V2 substitute chain (empty for none); muse-wonder-1.0 is dropped by default",
    )
    args = ap.parse_args()
    if not args.track_dir.resolve().is_relative_to(TRACK_ROOT.resolve()):
        raise SystemExit(f"{args.track_dir} is not under {TRACK_ROOT}")
    with args.requests.open(encoding="utf-8") as fh:
        versions = {json.loads(line)["prompt_version"] for line in fh if line.strip()}
    if len(versions) != 1 or not versions <= set(PROMPT_VERSIONS):
        raise SystemExit(f"requests carry prompt versions {versions}")
    # Orchestrator decision (Dec 10): muse-wonder-1.0 leaves the track A V2 chain (it refused
    # 23 of 24 v1 prompts and reserves about 0.20 USD per call). The shared yaml is unchanged;
    # track A passes its own chain to the runner.
    cfg = load_config()
    subs = dict(cfg.get("substitutes") or {})
    subs["V2"] = list(args.v2_substitutes) if args.v2_substitutes is not None else ["V2_terra"]
    cfg["substitutes"] = subs
    ctx = GenContext.from_config(load_data_config(), cutoff_date="2025-07-01", raw_dir=ROOT / "data/raw")
    resolver = load_technique_resolver(ctx)
    kw = {"limit": args.limit, "cfg": cfg}
    print(json.dumps({"versions": sorted(versions), "voters": args.voters, "v2_substitutes": subs["V2"]}))
    if args.voters:
        kw["voters"] = args.voters
    summary = run_votes(
        str(args.requests),
        track_dir=str(args.track_dir),
        track="A",
        parser=kit_parser(resolver),
        evidence_checker=kit_checker,
        **kw,
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
